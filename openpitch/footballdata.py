"""Closing betting prices from football-data.co.uk, linked onto our ESPN `results`.

ESPN only stores bookmaker prices from about 2021 (none at all for the EPL before then). football-data.co.uk
publishes one free CSV per league-season with, among others:

* Pinnacle closing 1X2 (PSCH/PSCD/PSCA) since 2012-13: the sharpest closing line, the standard benchmark;
* market-average and Bet365 closing 1X2, and closing over/under 2.5 and Asian handicap, since 2019-20;
* "pre-closing" prices, collected Friday afternoon for weekend games and Tuesday for midweek games.

Every row is kept in `fd_odds`. Rows are then linked to an ESPN match by league, date (+/- 1 day) and a team-name
map learned per league from games whose date and score agree. Linked matches get:

* results.mkt_pin_home/draw/away and mkt_pin_over25: de-vigged Pinnacle closing prices (the extra benchmark);
* results.mkt_home/draw/away, mkt_total_line/mkt_over: filled from Pinnacle closing ONLY where ESPN had none
  (mkt_source says which), so the model backtest reaches back to 2012. The files carry no Pinnacle prices after
  part of 2025-26, so from there the market-average close fills the gap (mkt_source avg_close);
* shots, shots on target, corners and fouls where ESPN had no box score.

The CSVs are free to download; the site states no licence, so check with its owner before redistributing.
"""
from __future__ import annotations

import csv
import hashlib
import io
import logging
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher

from . import db, net
from .history import devig

log = logging.getLogger("openpitch.footballdata")

BASE = "https://www.football-data.co.uk"
# football-data division code -> ESPN league slug
DIVS = {"E0": "eng.1", "E1": "eng.2", "SP1": "esp.1", "SP2": "esp.2", "D1": "ger.1", "D2": "ger.2",
        "I1": "ita.1", "I2": "ita.2", "F1": "fra.1", "F2": "fra.2", "N1": "ned.1", "B1": "bel.1",
        "P1": "por.1", "T1": "tur.1", "G1": "gre.1", "SC0": "sco.1"}
# one file per country, all seasons, closing prices only
EXTRA = {"AUT": "aut.1", "SWZ": "sui.1", "DNK": "den.1", "NOR": "nor.1", "SWE": "swe.1", "RUS": "rus.1", "ROU": "rou.1"}
FIRST_SEASON = 1993          # results from 1993-94, bookmaker prices from 2000-01, Pinnacle closing from 2012-13

# our column -> candidate CSV columns, first present non-empty wins
COLS = {
    "pin_close_h": ["PSCH"], "pin_close_d": ["PSCD"], "pin_close_a": ["PSCA"],
    "pin_h": ["PSH", "PH"], "pin_d": ["PSD", "PD"], "pin_a": ["PSA", "PA"],
    "avg_close_h": ["AvgCH"], "avg_close_d": ["AvgCD"], "avg_close_a": ["AvgCA"],
    "max_close_h": ["MaxCH"], "max_close_d": ["MaxCD"], "max_close_a": ["MaxCA"],
    "avg_h": ["AvgH", "BbAvH"], "avg_d": ["AvgD", "BbAvD"], "avg_a": ["AvgA", "BbAvA"],
    "b365_h": ["B365H"], "b365_d": ["B365D"], "b365_a": ["B365A"],
    "b365_close_h": ["B365CH"], "b365_close_d": ["B365CD"], "b365_close_a": ["B365CA"],
    "pin_close_over25": ["PC>2.5"], "pin_close_under25": ["PC<2.5"],
    "avg_close_over25": ["AvgC>2.5"], "avg_close_under25": ["AvgC<2.5"],
    "pin_over25": ["P>2.5"], "pin_under25": ["P<2.5"],
    "avg_over25": ["Avg>2.5", "BbAv>2.5"], "avg_under25": ["Avg<2.5", "BbAv<2.5"],
    "ah_close_line": ["AHCh"], "pin_close_ah_home": ["PCAHH"], "pin_close_ah_away": ["PCAHA"],
    "avg_close_ah_home": ["AvgCAHH"], "avg_close_ah_away": ["AvgCAHA"],
    "ah_line": ["AHh", "BbAHh"], "avg_ah_home": ["AvgAHH", "BbAvAHH"], "avg_ah_away": ["AvgAHA", "BbAvAHA"],
    "ht_home_goals": ["HTHG"], "ht_away_goals": ["HTAG"], "referee": ["Referee"],
    "home_shots": ["HS"], "away_shots": ["AS"], "home_sot": ["HST"], "away_sot": ["AST"],
    "home_corners": ["HC"], "away_corners": ["AC"], "home_fouls": ["HF"], "away_fouls": ["AF"],
    "home_yellow": ["HY"], "away_yellow": ["AY"], "home_red": ["HR"], "away_red": ["AR"],
    "home_xg": ["HxG"], "away_xg": ["AxG"],
}
TEXT_COLS = {"referee"}
TYPES = {k: ("TEXT" if k in TEXT_COLS else "REAL") for k in COLS} | {
    "league": "TEXT", "season": "INTEGER", "kickoff_time": "TEXT", "home_goals": "INTEGER", "away_goals": "INTEGER",
    "match_key": "INTEGER", "source_file": "TEXT", "fetched_at": "TEXT"}


def season_code(s: int) -> str:
    return f"{s % 100:02d}{(s + 1) % 100:02d}"


def current_season(today: date | None = None) -> int:
    d = today or datetime.now(timezone.utc).date()
    return d.year if d.month >= 7 else d.year - 1


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def _date(v: str) -> str | None:
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(v.strip(), fmt).date().isoformat()
        except (ValueError, AttributeError):
            continue
    return None


def parse_csv(text: str, div: str, season: int | None, source: str) -> list[dict]:
    """One row per match. `div` is our code (E0 ... or AUT ...); `season` None = read it from the file."""
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
    out = []
    for r in reader:
        # rows longer than the header (some 1990s-2000s files) put the extras under None as a list: drop them
        r = {k.strip(): (v or "").strip() for k, v in r.items() if k and isinstance(v, (str, type(None)))}
        d = _date(r.get("Date", ""))
        home = r.get("HomeTeam") or r.get("Home") or r.get("HT")          # Greece 2000-05 uses HT / AT
        away = r.get("AwayTeam") or r.get("Away") or r.get("AT")
        if not d or not home or not away:
            continue
        if r.get("Div") and div in DIVS and r["Div"] != div:
            continue                                   # another league's file served under this name
        hg, ag = _num(r.get("FTHG", r.get("HG"))), _num(r.get("FTAG", r.get("AG")))
        s = season
        if s is None:
            m = re.match(r"(\d{4})", r.get("Season", ""))
            s = int(m.group(1)) if m else int(d[:4])
        row = {"div": div, "league": DIVS.get(div) or EXTRA.get(div), "season": s, "date": d, "home": home,
               "away": away, "kickoff_time": r.get("Time") or None,
               "home_goals": int(hg) if hg is not None else None, "away_goals": int(ag) if ag is not None else None,
               "source_file": source}
        for col, cands in COLS.items():
            for c in cands:
                if r.get(c):
                    row[col] = r[c] if col in TEXT_COLS else _num(r[c])
                    break
        out.append(row)
    return out


async def _get_text(url: str) -> tuple[int, str | None]:
    try:
        r = await net.client().get(url, headers={"Accept": "text/csv,*/*"})
    except Exception as e:                         # a missing file never stops the crawl
        log.warning("football-data %s: %s", url, e)
        return 0, None
    net._log("football_data", url, r.status_code, len(r.content), 0)
    if r.status_code != 200 or not r.content:
        return r.status_code, None
    if str(r.url).rsplit("/", 1)[-1].lower() != url.rsplit("/", 1)[-1].lower():
        # a missing season redirects to another league's file (9394/SP2.csv -> SP1.csv): treat it as missing
        log.info("football-data %s redirected to %s: treated as missing", url, r.url)
        return 404, None
    try:
        return 200, r.content.decode("utf-8-sig")
    except UnicodeDecodeError:                     # older files are Windows-1252 (Atlético, Málaga)
        return 200, r.content.decode("cp1252", errors="replace")


def _done() -> set[str]:
    return {r["key"] for r in db.query("SELECT key FROM crawl_log WHERE job='football_data' AND ok=1")}


async def crawl(first_season: int = FIRST_SEASON, refresh_current: bool = True) -> int:
    """Download every league-season file not yet stored; the current season is always refetched."""
    db.init()
    cur = current_season()
    done = _done()
    jobs = [(div, s) for s in range(cur, first_season - 1, -1) for div in DIVS
            if f"{div}:{s}" not in done or (refresh_current and s == cur)]
    jobs += [(x, None) for x in EXTRA]                            # one file each, all seasons, small
    total = 0
    for div, s in jobs:
        if s is None:
            url, key = f"{BASE}/new/{div}.csv", f"{div}:all"
        else:
            url, key = f"{BASE}/mmz4281/{season_code(s)}/{div}.csv", f"{div}:{s}"
        status, text = await _get_text(url)
        if text is None:
            # a past season the site never had (404) is final; anything else is retried next run
            final = status == 404 and s is not None and s < cur
            db.upsert("crawl_log", [{"job": "football_data", "key": key, "n": 0, "ok": int(final),
                                     "fetched_at": db.now_iso()}], merge=False)
            continue
        rows = parse_csv(text, div, s, url)
        if s is None:
            rows = [r for r in rows if r["season"] >= first_season]
        rows = [r for r in rows if r["home_goals"] is not None]          # unplayed or blank lines
        stamp = db.now_iso()
        if not rows and len(text) > 2000:
            log.warning("football-data %s: %d bytes but no rows parsed; will retry", url, len(text))
            db.upsert("crawl_log", [{"job": "football_data", "key": key, "n": 0, "ok": 0, "fetched_at": stamp}],
                      merge=False)
            continue
        for r in rows:
            r["fetched_at"] = stamp
        db.upsert("fd_odds", rows)
        total += len(rows)
        db.upsert("crawl_log", [{"job": "football_data", "key": key, "n": len(rows),
                                 "ok": int(s is not None and s < cur), "fetched_at": stamp}], merge=False)
    log.info("football-data: %d files, %d rows", len(jobs), total)
    return total


# ------------------------------------------------------------------ linking to ESPN matches
_DROP = {"fc", "afc", "cf", "sc", "ac", "as", "ss", "us", "sv", "fk", "sk", "if", "bk", "cd", "ud", "rc", "rcd",
         "club", "de", "the", "calcio", "1", "07", "04", "05", "1899", "1846", "1848", "1860", "spvgg", "vfl",
         "tsg", "vfb", "fsv", "bsc", "ssc", "osc", "ogc", "stade", "olympique", "real", "deportivo", "sporting",
         "athletic", "atletico", "town", "city", "united", "utd", "hove", "albion", "and", "&"}


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    toks = [t for t in s.split() if t not in _DROP]
    return " ".join(toks) or s.strip()


def _sim(a: str, b: str) -> float:
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    if a in b or b in a:
        return 0.95
    return SequenceMatcher(None, a, b).ratio()


def _days(iso: str) -> int:
    return date.fromisoformat(iso[:10]).toordinal()


# divisions whose clubs move between them share one name map (Sheffield Wednesday's 1990s Premier League games
# are named from their later Championship games)
COUNTRY = {"eng.1": "eng", "eng.2": "eng", "esp.1": "esp", "esp.2": "esp", "ger.1": "ger", "ger.2": "ger",
           "ita.1": "ita", "ita.2": "ita", "fra.1": "fra", "fra.2": "fra"}


def link(league: str | None = None, log_fn=log.info) -> dict:
    """Learn football-data name -> ESPN team id(s) per country, set fd_odds.match_key, and add the games ESPN lacks.

    ESPN gives some clubs a new team id over time (Kasimpasa 7912 until 2015, 6870 after), so a name maps to every
    id that earns votes. Games ESPN never stored (everything before Aug 2001; the Swiss league after Sept 2025)
    become results rows of their own, with a negative match_key and result_source='football_data'. A club ESPN never
    had at all (Wimbledon, 1990s) gets a negative team id of its own, so those seasons stay complete."""
    groups = defaultdict(list)
    for lg in sorted(set(DIVS.values()) | set(EXTRA.values())):
        groups[COUNTRY.get(lg, lg)].append(lg)
    report = {}
    for g, lgs in groups.items():
        if league and league not in lgs:
            continue
        report.update(_link_group(g, lgs, log_fn))
    return report


def team_key(country: str, name: str) -> int:
    return -int(hashlib.sha1(f"{country}|{name}".encode()).hexdigest()[:12], 16)


def _link_group(g: str, lgs: list[str], log_fn) -> dict:
    fd = {lg: db.query("SELECT * FROM fd_odds WHERE league=?", (lg,)) for lg in lgs}
    es = {lg: db.query("SELECT match_key, date, season, home_team_id, away_team_id, home_team_name, away_team_name, "
                       "home_goals, away_goals FROM results WHERE league=? AND completed=1 AND match_key>0", (lg,))
          for lg in lgs}
    by_day = {lg: defaultdict(list) for lg in lgs}
    span: dict[int, list[int]] = {}
    names: dict[int, str] = {}
    for lg in lgs:
        for e in es[lg]:
            d = _days(e["date"])
            by_day[lg][d].append(e)
            for t, nm in ((e["home_team_id"], e["home_team_name"]), (e["away_team_id"], e["away_team_name"])):
                names[t] = nm
                lo, hi = span.get(t, (d, d))
                span[t] = [min(lo, d), max(hi, d)]
    same = lambda r, e: e["home_goals"] == r["home_goals"] and e["away_goals"] == r["away_goals"]
    near_days = lambda lg, r: (lambda d: [e for k in (d - 1, d, d + 1) for e in by_day[lg].get(k, [])])(_days(r["date"]))
    every = [(lg, r) for lg in lgs for r in fd[lg] if r["home_goals"] is not None]
    # pass 1: votes from games whose date and score agree and whose names look alike
    votes: dict[str, Counter] = defaultdict(Counter)
    for lg, r in every:
        scored = sorted(((_sim(r["home"], e["home_team_name"]) + _sim(r["away"], e["away_team_name"]), e)
                         for e in near_days(lg, r) if same(r, e)), key=lambda x: -x[0])
        if scored and scored[0][0] >= 0.9 and (len(scored) == 1 or scored[0][0] - scored[1][0] > 0.25):
            e = scored[0][1]
            votes[r["home"]][e["home_team_id"]] += 1
            votes[r["away"]][e["away_team_id"]] += 1
    rows_of = Counter([r["home"] for lg in lgs for r in fd[lg]] + [r["away"] for lg in lgs for r in fd[lg]])

    def settle():
        # every id with two agreeing games (one when the name barely appears: a single season, a test fixture)
        out = {}
        for n, c in votes.items():
            ids = [t for t, v in c.items() if v >= (2 if rows_of[n] > 3 else 1)]
            if ids:
                out[n] = set(ids)
        return out
    team_of = settle()
    # pass 1b: one side known -> the unique same-day, same-score ESPN game of that team names the other side
    for _ in range(4):
        for lg, r in every:
            h, a = team_of.get(r["home"]), team_of.get(r["away"])
            for known, side, other in ((h, "home", "away"), (a, "away", "home")):
                if not known:
                    continue
                cands = [e for e in near_days(lg, r) if same(r, e) and e[f"{side}_team_id"] in known]
                if len(cands) == 1 and cands[0][f"{other}_team_id"] not in (team_of.get(r[other]) or ()):
                    votes[r[other]][cands[0][f"{other}_team_id"]] += 1
        new = settle()
        if new == team_of:
            break
        team_of = new
    trusted = set(team_of)        # vote-mapped names (and clubs ESPN never had) may create rows of their own
    # names never voted on: a close name among the country's ESPN clubs links games but never creates rows;
    # a name with no ESPN club at all, all of whose games predate ESPN or fall in its gaps, gets an id of its own
    own_teams = []
    pairs = {(e["home_team_id"], e["away_team_id"], _days(e["date"])) for lg in lgs for e in es[lg]}

    def links_any(n, tid):    # does guessing n = tid link at least one game of n's (other side already known)?
        for lg, r in every:
            if n not in (r["home"], r["away"]):
                continue
            other = team_of.get(r["away"] if r["home"] == n else r["home"]) or ()
            d = _days(r["date"])
            for o in other:
                h, a = (tid, o) if r["home"] == n else (o, tid)
                if any((h, a, d + k) in pairs for k in (-1, 0, 1)):
                    return True
        return False
    for n in rows_of:
        if n in team_of:
            continue
        best = max(((t, _sim(n, nm)) for t, nm in names.items()), key=lambda x: x[1], default=(None, 0))
        # a spelling match counts only if it links a game: 1990s VfB Leipzig is not RB Leipzig (founded 2009)
        if best[1] >= 0.85 and links_any(n, best[0]):
            team_of[n] = {best[0]}
        else:
            tid = team_key(g, n)
            team_of[n], names[tid] = {tid}, n
            trusted.add(n)
            own_teams.append({"team_id": tid, "name": n, "source": "football_data"})
    if own_teams:
        db.upsert("teams", own_teams)
    report = {}
    for lg in lgs:
        idx = defaultdict(list)
        for e in es[lg]:
            idx[(e["home_team_id"], e["away_team_id"])].append(e)
        updates, linked, gap_rows = [], 0, []
        for r in fd[lg]:
            hs, as_ = team_of.get(r["home"]), team_of.get(r["away"])
            best = None
            if hs and as_:
                d = _days(r["date"])
                pair = [e for h in hs for a in as_ for e in idx.get((h, a), [])]
                near = [e for e in pair if abs(_days(e["date"]) - d) <= 1]
                if len(near) == 1:
                    best = near[0]["match_key"]
                elif (not any(abs(_days(e["date"]) - d) <= 10 for e in pair) and r["home_goals"] is not None
                      and r["home"] in trusted and r["away"] in trusted):
                    gap_rows.append((r, _pick(hs, span, d), _pick(as_, span, d)))
            linked += best is not None
            updates.append({"div": r["div"], "date": r["date"], "home": r["home"], "away": r["away"], "match_key": best})
        db.upsert("fd_odds", updates, merge=False)        # a re-link may clear a match_key
        added = _add_gaps(lg, gap_rows, names)
        bad = db.scalar("SELECT COUNT(*) FROM fd_odds f JOIN results x USING(match_key) WHERE f.league=? AND "
                        "f.match_key>0 AND (f.home_goals<>x.home_goals OR f.away_goals<>x.away_goals)", (lg,))
        n = len(fd[lg]) or 1
        report[lg] = {"rows": len(fd[lg]), "linked": linked, "added_from_fd": added, "left_out": len(fd[lg]) - linked - added,
                      "teams_mapped": len(team_of), "own_team_ids": len(own_teams), "score_mismatch": bad}
        log_fn(f"  {lg}: {linked} linked to ESPN, {added} added (ESPN lacks them), {len(fd[lg]) - linked - added} left out "
               f"of {len(fd[lg])}; {bad} score mismatches")
    return report


def _pick(ids: set, span: dict, d: int) -> int:
    """The id the club carried closest to this date (inside its first..last ESPN game if possible)."""
    if len(ids) == 1:
        return next(iter(ids))
    return min(ids, key=lambda t: (0 if span[t][0] <= d <= span[t][1] else min(abs(d - span[t][0]), abs(d - span[t][1])), -span[t][1]))


def gap_key(r: dict) -> int:
    return -int(hashlib.sha1(f"{r['div']}|{r['date']}|{r['home']}|{r['away']}".encode()).hexdigest()[:15], 16)


def _add_gaps(lg: str, gap_rows: list, names: dict) -> int:
    """Results rows for games football-data has and ESPN does not; old ones that ESPN now has are removed."""
    from .history import LEAGUES
    rows, links = [], []
    for r, h, a in gap_rows:
        mk = gap_key(r)
        hg, ag = r["home_goals"], r["away_goals"]
        rows.append({"match_key": mk, "league": lg, "league_name": LEAGUES.get(lg, lg), "kind": "league",
                     "season": r["season"], "date": f"{r['date']}T{(r.get('kickoff_time') or '12:00')[:5]}Z",
                     "status": "STATUS_FULL_TIME", "state": "post", "completed": 1, "neutral": 0,
                     "home_team_id": h, "away_team_id": a, "home_team_name": names.get(h, r["home"]),
                     "away_team_name": names.get(a, r["away"]), "home_goals": hg, "away_goals": ag,
                     "winner": "home" if hg > ag else "away" if ag > hg else "draw", "extra_time": 0, "penalties": 0,
                     "result_source": "football_data"})
        links.append({"div": r["div"], "date": r["date"], "home": r["home"], "away": r["away"], "match_key": mk})
    keep = {x["match_key"] for x in rows}
    with db.writer() as conn:
        stale = [k["match_key"] for k in db.query("SELECT match_key FROM results WHERE league=? AND match_key<0", (lg,), conn)
                 if k["match_key"] not in keep]
        conn.executemany("DELETE FROM results WHERE match_key=?", [(k,) for k in stale])
    db.upsert("results", rows)
    db.upsert("fd_odds", links, merge=False)
    return len(rows)


def apply() -> dict:
    """Copy linked prices and box-score gaps onto `results`."""
    rows = db.query("SELECT f.*, x.mkt_home x_mkt, x.mkt_over x_over, x.home_shots x_shots, x.home_sot x_sot, "
                    "x.home_corners x_corners, x.home_fouls x_fouls "
                    "FROM fd_odds f JOIN results x USING(match_key) WHERE f.match_key IS NOT NULL")
    ups, n_1x2, n_tot, n_stats = [], 0, 0, 0
    for r in rows:
        u = {"match_key": r["match_key"]}
        p, _ = devig([r.get("pin_close_h"), r.get("pin_close_d"), r.get("pin_close_a")])
        if p:
            u["mkt_pin_home"], u["mkt_pin_draw"], u["mkt_pin_away"] = (round(x, 5) for x in p)
        # Pinnacle prices stop part-way through 2025-26 in these files; the market-average close carries on
        fill, src = (p, "pinnacle_close") if p else (devig([r.get("avg_close_h"), r.get("avg_close_d"),
                                                             r.get("avg_close_a")])[0], "avg_close")
        # an ESPN close more than 10 points from Pinnacle's is a bad ESPN record (3 such games, e.g. Arsenal v
        # Everton 2024-05-19 at 54% on two books vs Pinnacle's 79%): Pinnacle replaces it
        bad_espn = bool(p and r["x_mkt"] is not None and abs(r["x_mkt"] - p[0]) > 0.10)
        if fill and (r["x_mkt"] is None or bad_espn):
            u["mkt_home"], u["mkt_draw"], u["mkt_away"] = (round(x, 5) for x in fill)
            u["mkt_books"], u["mkt_source"] = 1, src + ("_over_espn" if bad_espn else "")
            n_1x2 += 1
        o, _ = devig([r.get("pin_close_over25"), r.get("pin_close_under25")])
        if not o:
            o, _ = devig([r.get("avg_close_over25"), r.get("avg_close_under25")])
        if o:
            u["mkt_pin_over25"] = round(o[0], 5)
            if r["x_over"] is None:
                u["mkt_total_line"], u["mkt_over"], u["mkt_total_books"] = 2.5, u["mkt_pin_over25"], 1
                n_tot += 1
        filled = False
        for k in ("shots", "sot", "corners", "fouls"):          # each stat only where ESPN has none
            if r[f"x_{k}"] is None and r.get(f"home_{k}") is not None and r.get(f"away_{k}") is not None:
                u[f"home_{k}"], u[f"away_{k}"] = r[f"home_{k}"], r[f"away_{k}"]
                filled = True
        n_stats += filled
        if len(u) > 1:
            ups.append(u)
    db.upsert("results", ups)
    with db.writer() as conn:
        conn.execute("UPDATE results SET mkt_source='espn' WHERE mkt_home IS NOT NULL AND mkt_source IS NULL")
    out = {"linked_matches": len(rows), "closing_1x2_filled": n_1x2, "totals_filled": n_tot, "box_scores_filled": n_stats}
    log.info("football-data applied: %s", out)
    return out


async def run(first_season: int = FIRST_SEASON, log_fn=print) -> dict:
    from . import audit
    n = await crawl(first_season)
    log_fn(f"football-data: {n} rows downloaded")
    audit.dedupe_results(log_fn=log_fn)          # one record per game before linking
    rep = link(log_fn=log_fn)
    audit.retire_unplayed_records(log_fn=log_fn)  # an empty ESPN record beside the football-data game
    audit.apply_corrections(log_fn=log_fn)       # hand-checked scores, duplicates, known faults
    out = apply()
    db.upsert("model_params", [{"name": "football_data_link", "value": __import__("json").dumps({"leagues": rep, **out}),
                                "note": "football-data.co.uk rows linked to ESPN results", "updated_at": db.now_iso()}],
              merge=False)
    log_fn(f"football-data: {out}")
    return {"leagues": rep, **out}
