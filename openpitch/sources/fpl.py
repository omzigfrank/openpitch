"""Fantasy Premier League (EPL only): live gameweek player stats incl. bonus, BPS, ICT,
xG/xA, defensive contributions; player prices, ownership, form, injury news."""
from __future__ import annotations

import logging

from .. import db, linker, net
from ..stats import write_player_stats

log = logging.getLogger("openpitch.fpl")
BASE = "https://fantasy.premierleague.com/api"

_boot: dict | None = None


async def bootstrap(force: bool = False) -> dict | None:
    global _boot
    if _boot is not None and not force:
        return _boot
    data = await net.get_json(f"{BASE}/bootstrap-static/", "fpl")
    if not data:
        return _boot
    _boot = data
    _store_elements(data)
    return data


def _store_elements(data: dict):
    teams = {t["id"]: t for t in data.get("teams", [])}
    rows = []
    for e in data.get("elements", []):
        row = {k: v for k, v in e.items() if not isinstance(v, (dict, list))}
        row["element_id"] = row.pop("id")
        row["fpl_team_id"] = row.pop("team")
        row["fpl_team_name"] = teams.get(row["fpl_team_id"], {}).get("name")
        row["position"] = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}.get(e.get("element_type"))
        row["team_id"] = linker.espn_team_for(row["fpl_team_id"], "fpl_team_id")
        rows.append(row)
    db.upsert("fpl_players", rows)


def current_event(boot: dict) -> int | None:
    evs = boot.get("events", [])
    cur = next((e for e in evs if e.get("is_current")), None)
    return cur["id"] if cur else None


async def fixtures() -> list[dict]:
    boot = await bootstrap()
    data = await net.get_json(f"{BASE}/fixtures/", "fpl")
    if not boot or not data:
        return []
    teams = {t["id"]: t for t in boot.get("teams", [])}
    cands = []
    for f in data:
        if not f.get("kickoff_time"):
            continue
        h, a = teams.get(f["team_h"], {}), teams.get(f["team_a"], {})
        cands.append({"source_id": f["id"], "kickoff": f["kickoff_time"],
                      "home_names": [h.get("name"), h.get("short_name")], "away_names": [a.get("name"), a.get("short_name")],
                      "home_source_team_id": f["team_h"], "away_source_team_id": f["team_a"]})
    links = linker.link_fixtures("epl", cands, "fpl_fixture_id", "fpl_team_id", window_min=30)
    rows = []
    for f in data:
        mk = links.get(f["id"])
        if not mk:
            continue
        rows.append({"match_key": mk, "fpl_fixture_id": str(f["id"]), "fpl_event": f.get("event"),
                     "fpl_code": f.get("code"), "home_difficulty": f.get("team_h_difficulty"),
                     "away_difficulty": f.get("team_a_difficulty"), "pulse_id": f.get("pulse_id"),
                     "fpl_finished": f.get("finished"), "fpl_minutes": f.get("minutes")})
    db.upsert("matches", rows)
    # refresh team ids on fpl_players now that the team map exists
    for t in boot.get("teams", []):
        tid = linker.espn_team_for(t["id"], "fpl_team_id")
        if tid:
            db.upsert("teams", [{"team_id": tid, "fpl_short_name": t.get("short_name"), "fpl_strength": t.get("strength"),
                                 "fpl_strength_attack_home": t.get("strength_attack_home"),
                                 "fpl_strength_attack_away": t.get("strength_attack_away"),
                                 "fpl_strength_defence_home": t.get("strength_defence_home"),
                                 "fpl_strength_defence_away": t.get("strength_defence_away")}])
    _store_elements(boot)  # now that the FPL->ESPN team map exists
    return rows


def _map_elements(mk: int, team_id: int, fpl_team_id: int) -> dict:
    """{element_id: espn player_id} for one team in one match."""
    pool = linker.match_players_by_name(mk, team_id)
    if not pool:
        return {}
    out = {}
    known = {r["element_id"]: r["player_id"] for r in db.query(
        "SELECT element_id, player_id FROM fpl_players WHERE fpl_team_id=? AND player_id IS NOT NULL", (fpl_team_id,))}
    updates, pupdates = [], []
    for e in db.query("SELECT element_id, web_name, first_name, second_name, known_name FROM fpl_players WHERE fpl_team_id=?", (fpl_team_id,)):
        if e["element_id"] in known:
            out[e["element_id"]] = known[e["element_id"]]
            continue
        names = [f"{e['first_name']} {e['second_name']}", e["web_name"], e.get("known_name")]
        pid = linker.best_player([n for n in names if n], pool, threshold=0.8)
        if pid:
            out[e["element_id"]] = pid
            updates.append({"element_id": e["element_id"], "player_id": pid})
            pupdates.append({"player_id": pid, "fpl_element_id": e["element_id"]})
    db.upsert("fpl_players", updates)
    db.upsert("players", pupdates)
    return out


async def live(event: int, live_flag: bool = True) -> int:
    data = await net.get_json(f"{BASE}/event/{event}/live/", "fpl")
    if not data or not data.get("elements"):
        return 0
    # fixtures in this gameweek -> match_key per fpl team
    fx = db.query("SELECT match_key, fpl_fixture_id, home_team_id, away_team_id FROM matches WHERE competition='epl' AND fpl_event=?", (event,))
    by_fixture = {int(r["fpl_fixture_id"]): r for r in fx if r["fpl_fixture_id"]}
    elem_team = {r["element_id"]: r["fpl_team_id"] for r in db.query("SELECT element_id, fpl_team_id FROM fpl_players")}
    rows, per_match = [], {}
    maps: dict = {}
    for el in data["elements"]:
        eid = el["id"]
        st = el.get("stats") or {}
        explain = el.get("explain") or []
        fixtures_played = [x.get("fixture") for x in explain]
        mk = None
        if len(fixtures_played) == 1 and fixtures_played[0] in by_fixture:
            mk = by_fixture[fixtures_played[0]]["match_key"]
        rows.append({"event": event, "element_id": eid, "match_key": mk, **st,
                     "fixtures": fixtures_played or None,
                     "explain": [{"fixture": x.get("fixture"), **{s["identifier"]: s.get("value") for s in x.get("stats", [])},
                                  "points": sum(s.get("points", 0) for s in x.get("stats", []))} for x in explain] or None})
        if mk and st.get("minutes", 0) > 0:
            m = by_fixture[fixtures_played[0]]
            fteam = elem_team.get(eid)
            espn_team = linker.espn_team_for(fteam, "fpl_team_id")
            key = (mk, espn_team)
            if key not in maps:
                maps[key] = _map_elements(mk, espn_team, fteam) if espn_team else {}
            pid = maps[key].get(eid)
            per_match.setdefault(mk, []).append({"source_player_id": eid, "player_id": pid, "team_id": espn_team,
                                                 "player_name": None, "stats": st})
    pid_map = {r["element_id"]: r["player_id"] for r in db.query("SELECT element_id, player_id FROM fpl_players WHERE player_id IS NOT NULL")}
    names = {r["element_id"]: r["web_name"] for r in db.query("SELECT element_id, web_name FROM fpl_players")}
    for r in rows:
        r["player_id"] = pid_map.get(r["element_id"])
    db.upsert("fpl_live", rows, merge=False)
    for mk, players in per_match.items():
        for p in players:
            p["player_name"] = names.get(p["source_player_id"])
        write_player_stats(mk, "fpl", players, live=live_flag)
    return len(rows)
