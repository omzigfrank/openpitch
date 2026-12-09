"""UEFA (uefa.com feeds): official UCL fixtures, officials, pitch condition, stadium GPS,
tactical lineups with pitch coordinates, and Opta/tracking team + player stats
(distance covered, top speed, sprints, heatmaps; 400+ stats per team, 380+ per player).
"""
from __future__ import annotations

import logging

from .. import db, linker, net
from ..config import COMPETITIONS
from ..stats import write_player_stats, write_team_stats

log = logging.getLogger("openpitch.uefa")

MATCH = "https://match.uefa.com/v5"
STATS = "https://matchstats.uefa.com/v1"


def _en(obj: dict | None, key: str):
    if not obj:
        return None
    return ((obj.get("translations") or {}).get(key) or {}).get("EN")


def season_year(espn_season: int) -> int:
    """ESPN labels 2026-27 as 2026; UEFA labels it 2027."""
    return espn_season + 1


async def fixtures(comp: str, from_date: str, to_date: str) -> list[dict]:
    cid = COMPETITIONS[comp].get("uefa_competition_id")
    if not cid:
        return []
    out, offset = [], 0
    while True:
        page = await net.get_json(f"{MATCH}/matches", "uefa", params={
            "competitionId": cid, "fromDate": from_date, "toDate": to_date, "limit": 100, "offset": offset, "order": "ASC"})
        if not page:
            break
        out.extend(page)
        if len(page) < 100:
            break
        offset += 100
    if not out:
        return []
    cands = []
    for m in out:
        h, a = m.get("homeTeam") or {}, m.get("awayTeam") or {}
        if h.get("isPlaceHolder") or a.get("isPlaceHolder"):
            continue
        cands.append({"source_id": m["id"], "kickoff": (m.get("kickOffTime") or {}).get("dateTime"),
                      "home_names": [h.get("internationalName"), _en(h, "displayName"), _en(h, "displayOfficialName")],
                      "away_names": [a.get("internationalName"), _en(a, "displayName"), _en(a, "displayOfficialName")],
                      "home_source_team_id": h.get("id"), "away_source_team_id": a.get("id")})
    links = linker.link_fixtures(comp, [c for c in cands if c["kickoff"]], "uefa_match_id", "uefa_team_id")
    rows = []
    for m in out:
        mk = links.get(m["id"])
        if mk:
            rows.append(_match_row(mk, m))
    db.upsert("matches", rows)
    _stadiums(out, links)
    return rows


def _match_row(mk: int, m: dict) -> dict:
    refs = m.get("referees") or []
    cond = m.get("condition") or {}
    rnd = m.get("round") or {}
    md = m.get("matchday") or {}
    stadium = m.get("stadium") or {}
    geo = stadium.get("geolocation") or {}
    score = m.get("score") or {}
    row = {
        "match_key": mk, "uefa_match_id": str(m["id"]), "uefa_status": m.get("status"), "uefa_phase": m.get("phase"),
        "uefa_minute": (m.get("minute") or {}).get("normal"), "uefa_minute_injury": (m.get("minute") or {}).get("injury"),
        "round_name": (rnd.get("metaData") or {}).get("name"), "round_mode": rnd.get("mode"),
        "matchday": _en(md, "longName") or _en(md, "name"), "group_name": _en(m.get("group"), "name"),
        "leg": (m.get("leg") or {}).get("number") if isinstance(m.get("leg"), dict) else None,
        "lineup_status": m.get("lineupStatus"), "behind_closed_doors": m.get("behindClosedDoors"),
        "attendance": m.get("matchAttendance") or None,
        "pitch_condition": cond.get("pitchCondition"), "official_weather": cond.get("weatherCondition"),
        "official_temperature_c": cond.get("temperature"), "official_humidity": cond.get("humidity"),
        "official_wind_speed": cond.get("windSpeed"),
        "stadium_lat": geo.get("latitude"), "stadium_lon": geo.get("longitude"),
        "stadium_capacity": stadium.get("capacity"), "pitch_length_m": (stadium.get("pitch") or {}).get("length"),
        "pitch_width_m": (stadium.get("pitch") or {}).get("width"),
        "home_score_regular": (score.get("regular") or {}).get("home"), "away_score_regular": (score.get("regular") or {}).get("away"),
        "home_score_penalty": (score.get("penalty") or {}).get("home"), "away_score_penalty": (score.get("penalty") or {}).get("away"),
        "officials_uefa": [{"name": _en(r.get("person"), "name"), "role": r.get("role"), "country": (r.get("person") or {}).get("countryCode"),
                            "uefa_id": (r.get("person") or {}).get("id")} for r in refs] or None,
    }
    main = next((r for r in refs if r.get("role") == "REFEREE"), None)
    if main:
        row["referee"] = _en(main.get("person"), "name")
        row["referee_country"] = (main.get("person") or {}).get("countryCode")
    return row


def _stadiums(out: list[dict], links: dict):
    rows = []
    for m in out:
        mk = links.get(m["id"])
        st = m.get("stadium") or {}
        geo = st.get("geolocation") or {}
        if not mk or not geo:
            continue
        vid = db.scalar("SELECT venue_id FROM matches WHERE match_key=?", (mk,))
        if vid:
            rows.append({"venue_id": vid, "lat": geo.get("latitude"), "lon": geo.get("longitude"),
                         "capacity": st.get("capacity"), "uefa_stadium_id": st.get("id"), "address": st.get("address"),
                         "opening_date": st.get("openingDate"), "pitch_length_m": (st.get("pitch") or {}).get("length"),
                         "pitch_width_m": (st.get("pitch") or {}).get("width"), "geo_source": "uefa"})
    db.upsert("venues", rows)


async def match_detail(mk: int, uefa_id: str):
    m = await net.get_json(f"{MATCH}/matches/{uefa_id}", "uefa")
    if m:
        db.upsert("matches", [_match_row(mk, m)])
    return m


def _player_names(p: dict) -> list[str]:
    return [p.get("internationalName"), _en(p, "name"), p.get("clubShirtName"), _en(p, "shortName")]


async def lineups(mk: int, uefa_id: str) -> dict:
    """Enrich ESPN lineups with UEFA ids, bio, pitch coordinates; return {uefa_player_id: espn_player_id}."""
    data = await net.get_json(f"{MATCH}/matches/{uefa_id}/lineups", "uefa")
    if not data:
        return {}
    mapping, lu_rows, players = {}, [], []
    for side in ("homeTeam", "awayTeam"):
        t = data.get(side) or {}
        uteam = (t.get("team") or {}).get("id")
        tid = linker.espn_team_for(uteam, "uefa_team_id")
        by_jersey = linker.match_players_by_jersey(mk, tid)
        pool = linker.match_players_by_name(mk, tid)
        for group in ("field", "bench"):
            for e in t.get(group) or []:
                p = e.get("player") or {}
                upid = p.get("id")
                if not upid:
                    continue
                pid = by_jersey.get(e.get("jerseyNumber")) or linker.best_player(_player_names(p), pool)
                if pid is None:
                    continue
                mapping[str(upid)] = pid
                fc = e.get("fieldCoordinate") or {}
                lu_rows.append({"match_key": mk, "player_id": pid, "uefa_player_id": str(upid),
                                "uefa_field_x": fc.get("x"), "uefa_field_y": fc.get("y"),
                                "uefa_position": e.get("type") or p.get("fieldPosition"),
                                "detailed_position": p.get("detailedFieldPosition"),
                                "is_booked": e.get("isBooked"), "is_late_update": e.get("isLateUpdate")})
                players.append({"player_id": pid, "uefa_player_id": str(upid), "date_of_birth": p.get("birthDate"),
                                "country_code": p.get("countryCode"), "uefa_name": p.get("internationalName"),
                                "image_url": p.get("imageUrl"), "field_position": p.get("fieldPosition"),
                                "detailed_position": p.get("detailedFieldPosition")})
        coaches = [{"name": " ".join(filter(None, [_en(c.get("person"), "firstName"), _en(c.get("person"), "lastName")])),
                    "country": (c.get("person") or {}).get("countryCode")} for c in t.get("coaches") or []]
        if tid and coaches:
            col = "home_coach" if side == "homeTeam" else "away_coach"
            db.upsert("matches", [{"match_key": mk, col: coaches[0]["name"]}])
    db.upsert("lineups", lu_rows)
    db.upsert("players", players)
    return mapping


def _uefa_to_espn_players(mk: int) -> dict:
    return {r["uefa_player_id"]: r["player_id"] for r in db.query(
        "SELECT uefa_player_id, player_id FROM lineups WHERE match_key=? AND uefa_player_id IS NOT NULL", (mk,))}


async def team_stats(mk: int, uefa_id: str, live: bool = False, clock=None) -> int:
    data = await net.get_json(f"{STATS}/team-statistics/{uefa_id}", "uefa")
    if not data:
        return 0
    n = 0
    for t in data:
        tid = linker.espn_team_for(t.get("teamId"), "uefa_team_id")
        stats = {s["name"]: s.get("value") for s in t.get("statistics") or [] if s.get("name")}
        write_team_stats(mk, tid, "uefa", stats, source_team_id=t.get("teamId"), live=live, clock_seconds=clock)
        n += len(stats)
    return n


async def player_stats(mk: int, uefa_id: str, live: bool = False, clock=None) -> int:
    data = await net.get_json(f"{STATS}/player-statistics/{uefa_id}", "uefa")
    if not data:
        return 0
    mapping = _uefa_to_espn_players(mk)
    names = {r["uefa_player_id"]: r["player_name"] for r in db.query(
        "SELECT l.uefa_player_id, l.player_name FROM lineups l WHERE match_key=? AND uefa_player_id IS NOT NULL", (mk,))}
    players = []
    for p in data:
        upid = str(p.get("playerId"))
        players.append({"source_player_id": upid, "player_id": mapping.get(upid),
                        "team_id": linker.espn_team_for(p.get("teamId"), "uefa_team_id"),
                        "player_name": names.get(upid),
                        "stats": {s["name"]: s.get("value") for s in p.get("statistics") or [] if s.get("name")}})
    write_player_stats(mk, "uefa", players, live=live, clock_seconds=clock)
    return sum(len(p["stats"]) for p in players)


async def livescore() -> int:
    """Fast path (UCL): UEFA's livescore runs ~1 min ahead of ESPN for score + minute."""
    from .espn import _publish_match_changes
    data = await net.get_json(f"{MATCH}/livescore", "uefa")
    if not data:
        return 0
    linked = {r["uefa_match_id"]: r for r in db.query(
        "SELECT match_key, uefa_match_id, competition, home_team_name, away_team_name, status, period FROM matches "
        "WHERE uefa_match_id IS NOT NULL AND status_state='in'")} if "uefa_match_id" in db.table_columns(db.writer(), "matches") else {}
    rows = []
    for m in data:
        r = linked.get(str(m.get("id")))
        if not r or m.get("status") != "LIVE":
            continue
        mn = m.get("minute") or {}
        tot = (m.get("score") or {}).get("total") or {}
        clock = f"{mn.get('normal')}'" + (f"+{mn['injury']}'" if mn.get("injury") else "") if mn.get("normal") else None
        phase = m.get("phase") or ""
        if "HALF_TIME" in phase or phase in ("END_SECOND_HALF", "END_FIRST_EXTRA_TIME", "EXTRA_TIME_BREAK", "PENALTY_BREAK"):
            clock = {"END_SECOND_HALF": "FT", "END_FIRST_EXTRA_TIME": "ET HT", "EXTRA_TIME_BREAK": "ET", "PENALTY_BREAK": "PENS"}.get(phase, "HT")
        rows.append({"match_key": r["match_key"], "competition": r["competition"], "home_team_name": r["home_team_name"],
                     "away_team_name": r["away_team_name"], "status": r["status"], "period": r["period"],
                     "home_score": tot.get("home"), "away_score": tot.get("away"), "clock_display": clock,
                     "clock_seconds": (mn.get("normal", 0) + (mn.get("injury") or 0)) * 60 if mn.get("normal") else None,
                     "uefa_minute": mn.get("normal"), "uefa_minute_injury": mn.get("injury"), "uefa_phase": m.get("phase"),
                     "live_clock_source": "uefa", "live_clock_at": db.now_iso()})
    _publish_match_changes(rows)
    db.upsert("matches", rows)
    return len(rows)
