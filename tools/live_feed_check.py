"""Live-feed check: how fast and how right is OpenPitch's EPL score during a real match?

Polls three things every few seconds while Premier League matches are on:
  * OpenPitch's own API (what a user sees),
  * the Premier League's fixture feed directly (the source of OpenPitch's EPL fast path),
  * ESPN's scoreboard directly (an independent second feed).
For every score change it records when each one first showed it, then reports how far OpenPitch
lags the quickest raw feed, whether the clock agrees, and whether all three end on the same score.

    python tools/live_feed_check.py --minutes 120 --out live-check
Needs `openpitch serve` running (default http://127.0.0.1:8787).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

PL = "https://footballapi.pulselive.com/football/fixtures/{}"
PL_HDR = {"Origin": "https://www.premierleague.com", "Referer": "https://www.premierleague.com/"}
ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard"
UA = {"User-Agent": "openpitch-live-check/1.0", "Accept": "application/json"}


def now() -> datetime:
    return datetime.now(timezone.utc)


def iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def get(c: httpx.Client, url: str, **kw):
    try:
        r = c.get(url, timeout=8, **kw)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def openpitch_matches(c: httpx.Client, base: str) -> list[dict]:
    t = now()
    rows = get(c, f"{base}/v1/matches", params={
        "competition": "epl", "date_start>": iso(t - timedelta(hours=3)), "date_start<": iso(t + timedelta(minutes=20)),
        "fields": "match_key,home_team_name,away_team_name,home_score,away_score,status_state,status,"
                  "clock_display,live_clock_source,pl_fixture_id,date_start"})
    return rows if isinstance(rows, list) else []


def pl_state(c: httpx.Client, pl_id) -> dict | None:
    f = get(c, PL.format(pl_id), headers={**UA, **PL_HDR}, params={"altIds": "true"})
    if not f:
        return None
    t = f.get("teams") or []
    sc = lambda i: t[i].get("score") if len(t) > i else None
    return {"status": f.get("status"), "home": sc(0), "away": sc(1), "clock": (f.get("clock") or {}).get("label")}


def espn_states(c: httpx.Client) -> dict[int, dict]:
    d = get(c, ESPN, headers=UA) or {}
    out = {}
    for e in d.get("events", []):
        comp = (e.get("competitions") or [{}])[0]
        cs = {x.get("homeAway"): x.get("score") for x in comp.get("competitors", [])}
        st = (e.get("status") or {})
        out[int(e["id"])] = {"status": (st.get("type") or {}).get("state"), "clock": st.get("displayClock"),
                             "home": cs.get("home"), "away": cs.get("away")}
    return out


def score(h, a) -> str | None:
    try:
        return f"{int(h)}-{int(a)}"
    except (TypeError, ValueError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=120)
    ap.add_argument("--interval", type=float, default=5)
    ap.add_argument("--base", default="http://127.0.0.1:8787")
    ap.add_argument("--out", default="live-check")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    first_seen: dict[tuple, dict[str, str]] = {}      # (match_key, score) -> {source: iso time}
    last: dict[int, dict] = {}
    clock_pairs: list[tuple] = []
    polls = errors = 0
    end = time.time() + a.minutes * 60
    with httpx.Client(headers=UA, follow_redirects=True) as c:
        if get(c, f"{a.base}/health") is None:
            raise SystemExit(f"OpenPitch is not answering at {a.base}; start `python -m openpitch serve` first")
        while time.time() < end:
            t0 = time.time()
            polls += 1
            ts = iso(now())
            ops = openpitch_matches(c, a.base)
            esp = espn_states(c)
            for m in ops:
                mk = m["match_key"]
                seen = {"openpitch": (score(m.get("home_score"), m.get("away_score")), m.get("status_state"),
                                      m.get("clock_display"))}
                p = pl_state(c, m["pl_fixture_id"]) if m.get("pl_fixture_id") else None
                if p:
                    seen["premierleague"] = (score(p["home"], p["away"]), p["status"], p["clock"])
                else:
                    errors += m.get("status_state") == "in"
                e = esp.get(mk)
                if e:
                    seen["espn"] = (score(e["home"], e["away"]), e["status"], e["clock"])
                live = any(v[1] in ("in", "L") for v in seen.values())
                if not live and mk not in last:
                    continue
                for src, (sc, _, _) in seen.items():
                    if sc is not None:
                        first_seen.setdefault((mk, sc), {}).setdefault(src, ts)
                if "premierleague" in seen and seen["openpitch"][2] and seen["premierleague"][2]:
                    clock_pairs.append((mk, ts, seen["openpitch"][2], seen["premierleague"][2]))
                last[mk] = {"teams": f"{m['home_team_name']} v {m['away_team_name']}",
                            **{s: {"score": v[0], "status": v[1], "clock": v[2]} for s, v in seen.items()}}
            (out / "state.json").write_text(json.dumps({"at": ts, "polls": polls, "matches": last}, indent=1))
            time.sleep(max(0.0, a.interval - (time.time() - t0)))

    # ---- report
    lags, rows = [], []
    for (mk, sc), seen in sorted(first_seen.items(), key=lambda kv: min(kv[1].values())):
        if sc == "0-0":
            continue
        t = {k: datetime.fromisoformat(v.replace("Z", "+00:00")) for k, v in seen.items()}
        raw = [t[k] for k in ("premierleague", "espn") if k in t]
        lag = (t["openpitch"] - min(raw)).total_seconds() if "openpitch" in t and raw else None
        if lag is not None:
            lags.append(lag)
        rows.append({"match_key": mk, "teams": last.get(mk, {}).get("teams"), "score": sc,
                     **{k: v for k, v in seen.items()}, "openpitch_lag_s": lag})
    finals = []
    for mk, st in last.items():
        scs = {s: st[s]["score"] for s in ("openpitch", "premierleague", "espn") if s in st}
        finals.append({"match_key": mk, "teams": st["teams"], **scs, "agree": len(set(scs.values())) == 1})
    rep = {"polls": polls, "interval_s": a.interval, "missing_pl_reads_while_live": errors,
           "score_changes": rows, "final": finals,
           "openpitch_lag_s": {"n": len(lags), "median": statistics.median(lags) if lags else None,
                               "max": max(lags) if lags else None},
           "clock_samples": clock_pairs[-40:]}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    lines = [f"# Live EPL feed check, {iso(now())}", "",
             f"{polls} polls every {a.interval:g} s. Matches seen live: {len(last)}.", ""]
    if not last:
        lines.append("No EPL match was live during the check.")
    else:
        lines += [f"OpenPitch lag behind the quickest raw feed per score change: median {rep['openpitch_lag_s']['median']} s, "
                  f"max {rep['openpitch_lag_s']['max']} s over {len(lags)} changes.", "",
                  "| Match | Score | Premier League feed | ESPN | OpenPitch | Lag (s) |", "|---|---|---|---|---|---|"]
        lines += [f"| {r['teams']} | {r['score']} | {r.get('premierleague', '-')} | {r.get('espn', '-')} | "
                  f"{r.get('openpitch', 'never')} | {r['openpitch_lag_s']} |" for r in rows]
        lines += ["", "| Match | OpenPitch | Premier League | ESPN | All agree |", "|---|---|---|---|---|"]
        lines += [f"| {f['teams']} | {f.get('openpitch')} | {f.get('premierleague')} | {f.get('espn')} | "
                  f"{'yes' if f['agree'] else 'NO'} |" for f in finals]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
