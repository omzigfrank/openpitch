"""Premier League official feed (footballapi.pulselive.com): ~170 stats per team per match,
officials, half-time score, attendance, Opta ids."""
from __future__ import annotations

import logging

from .. import db, linker, net
from ..stats import write_team_stats

log = logging.getLogger("openpitch.pl")
BASE = "https://footballapi.pulselive.com/football"
HDR = {"Origin": "https://www.premierleague.com", "Referer": "https://www.premierleague.com/"}

_comp_season: dict[int, int] = {}


async def comp_season(espn_season: int) -> int | None:
    """ESPN 2026 -> PL label 2026/2027 -> compSeason id."""
    if espn_season in _comp_season:
        return _comp_season[espn_season]
    data = await net.get_json(f"{BASE}/competitions/1/compseasons", "pl", headers=HDR, params={"page": 0, "pageSize": 100})
    for c in (data or {}).get("content", []):
        lbl = c.get("label", "")
        if f"{espn_season}/{espn_season + 1}" in lbl or f"{espn_season}/{str(espn_season + 1)[2:]}" in lbl:
            _comp_season[espn_season] = int(c["id"])
            return _comp_season[espn_season]
    return None


async def fixtures(espn_season: int) -> int:
    cs = await comp_season(espn_season)
    if not cs:
        return 0
    allf, page = [], 0
    while True:
        data = await net.get_json(f"{BASE}/fixtures", "pl", headers=HDR, params={
            "comps": 1, "compSeasons": cs, "page": page, "pageSize": 100, "sort": "asc", "altIds": "true"})
        if not data:
            break
        allf.extend(data.get("content", []))
        if page + 1 >= (data.get("pageInfo") or {}).get("numPages", 0):
            break
        page += 1
    cands = []
    for f in allf:
        ko = (f.get("kickoff") or {}).get("millis")
        teams = f.get("teams") or []
        if not ko or len(teams) < 2:
            continue
        h, a = teams[0]["team"], teams[1]["team"]
        cands.append({"source_id": int(f["id"]), "kickoff": linker.iso(linker.parse_ts(ko)),
                      "home_names": [h.get("name"), h.get("shortName"), (h.get("club") or {}).get("name")],
                      "away_names": [a.get("name"), a.get("shortName"), (a.get("club") or {}).get("name")],
                      "home_source_team_id": int(h["id"]), "away_source_team_id": int(a["id"])})
    links = linker.link_fixtures("epl", cands, "pl_fixture_id", "pl_team_id", window_min=60)
    rows = []
    for f in allf:
        mk = links.get(int(f["id"]))
        if not mk:
            continue
        rows.append(_row(mk, f))
    db.upsert("matches", rows)
    return len(rows)


def _row(mk: int, f: dict) -> dict:
    offs = f.get("matchOfficials") or []
    main = next((o for o in offs if o.get("role") == "MAIN"), None)
    ht = f.get("halfTimeScore") or {}
    row = {"match_key": mk, "pl_fixture_id": str(int(f["id"])), "pl_gameweek": (f.get("gameweek") or {}).get("gameweek"),
           "pl_status": f.get("status"), "pl_phase": f.get("phase"), "pl_clock": (f.get("clock") or {}).get("label"),
           "attendance": int(f["attendance"]) if f.get("attendance") else None,
           "opta_match_id": (f.get("altIds") or {}).get("opta"), "behind_closed_doors": f.get("behindClosedDoors"),
           "home_ht_score": ht.get("homeScore"), "away_ht_score": ht.get("awayScore")}
    if main:
        row["referee"] = (main.get("name") or {}).get("display")
    if offs:
        row["officials_pl"] = [{"name": (o.get("name") or {}).get("display"), "role": o.get("role")} for o in offs]
    return row


async def match_stats(mk: int, pl_id: str, live: bool = False, clock=None) -> int:
    data = await net.get_json(f"{BASE}/stats/match/{pl_id}", "pl", headers=HDR)
    if not data:
        return 0
    ent = data.get("entity") or {}
    if ent:
        try:
            db.upsert("matches", [_row(mk, {**ent, "id": pl_id})])
        except Exception as e:  # entity shape can differ while live
            log.debug("pl entity: %s", e)
    n = 0
    for pl_team_id, blob in (data.get("data") or {}).items():
        tid = linker.espn_team_for(pl_team_id, "pl_team_id")
        stats = {s["name"]: s.get("value") for s in blob.get("M", []) if s.get("name")}
        write_team_stats(mk, tid, "pl", stats, source_team_id=pl_team_id, live=live, clock_seconds=clock)
        n += len(stats)
    return n


async def live_fixture(mk: int, pl_id: str) -> dict | None:
    """Fast path (EPL): premierleague.com's own fixture feed, clock to the second."""
    from .espn import _publish_match_changes
    f = await net.get_json(f"{BASE}/fixtures/{pl_id}", "pl", headers=HDR, params={"altIds": "true"})
    if not f or f.get("status") != "L":
        return None
    known = db.query("SELECT competition, home_team_name, away_team_name, status, period FROM matches WHERE match_key=?", (mk,))
    teams = f.get("teams") or []
    clock = f.get("clock") or {}
    row = {"match_key": mk, **(known[0] if known else {}),
           "home_score": int(teams[0]["score"]) if teams and teams[0].get("score") is not None else None,
           "away_score": int(teams[1]["score"]) if len(teams) > 1 and teams[1].get("score") is not None else None,
           "clock_seconds": clock.get("secs"), "clock_display": clock.get("label"), "pl_phase": f.get("phase"),
           "live_clock_source": "pl", "live_clock_at": db.now_iso()}
    _publish_match_changes([row])
    db.upsert("matches", [row])
    return row
