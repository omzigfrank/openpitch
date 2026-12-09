"""ESPN: fixtures, live score/clock, lineups, box scores, key events, commentary, odds,
standings, squads and the full play-by-play (every touch with pitch coordinates and xG).

Covers both competitions; ESPN event ids are the canonical match_key.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone

from .. import bus, db, net
from ..config import COMPETITIONS
from ..stats import to_num, write_player_stats, write_team_stats

log = logging.getLogger("openpitch.espn")

SITE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
SITE_V2 = "https://site.api.espn.com/apis/v2/sports/soccer"
CORE = "https://sports.core.api.espn.com/v2/sports/soccer/leagues"

LIVE_STATES = {"in"}
SHOT_TYPES = {"Goal", "Shot On Target", "Shot Off Target", "Shot Blocked", "Shot Hit Woodwork", "Penalty - Scored",
              "Penalty - Missed", "Penalty - Saved", "Own Goal", "Shot Hit Post", "Shot Hit Crossbar"}

_ref_re = re.compile(r"/(athletes|teams|positions)/(\d+)")


def _ref_id(obj, kind: str):
    if not obj:
        return None
    ref = obj.get("$ref") if isinstance(obj, dict) else obj
    if not ref:
        return obj.get("id") if isinstance(obj, dict) else None
    for k, v in _ref_re.findall(ref):
        if k == kind:
            return int(v)
    return None


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _clock_from_display(s: str | None):
    """'45'+2'' -> 2820 seconds (approximate, minute resolution)."""
    if not s:
        return None
    m = re.match(r"(\d+)'?(?:\+(\d+))?", s.replace(" ", ""))
    if not m:
        return None
    return (int(m.group(1)) + int(m.group(2) or 0)) * 60


def team_row(t: dict) -> dict:
    logo = t.get("logo") or ((t.get("logos") or [{}])[0].get("href"))
    return {"team_id": _int(t.get("id")), "name": t.get("displayName") or t.get("name"),
            "short_name": t.get("shortDisplayName"), "abbreviation": t.get("abbreviation"),
            "location": t.get("location"), "color": t.get("color"), "alt_color": t.get("alternateColor"),
            "logo": logo, "espn_slug": t.get("slug")}


# ---------------------------------------------------------------- scoreboard
def match_from_event(comp: str, e: dict) -> tuple[dict, list[dict]]:
    c = e["competitions"][0]
    st = c.get("status") or e.get("status") or {}
    stype = st.get("type") or {}
    venue = c.get("venue") or e.get("venue") or {}
    addr = venue.get("address") or {}
    home = next((x for x in c["competitors"] if x.get("homeAway") == "home"), c["competitors"][0])
    away = next((x for x in c["competitors"] if x.get("homeAway") == "away"), c["competitors"][-1])
    season = e.get("season") or {}
    teams = [team_row(home["team"]), team_row(away["team"])]
    row = {
        "match_key": int(e["id"]), "competition": comp, "season": season.get("year"),
        "season_slug": season.get("slug"), "name": e.get("name"), "short_name": e.get("shortName"),
        "date_start": c.get("date") or e.get("date"),
        "status": stype.get("name"), "status_state": stype.get("state"), "status_detail": stype.get("detail"),
        "completed": stype.get("completed"), "period": st.get("period"),
        "clock_seconds": to_num(st.get("clock")), "clock_display": st.get("displayClock"),
        "home_team_id": _int(home.get("id")), "away_team_id": _int(away.get("id")),
        "home_team_name": home["team"].get("displayName"), "away_team_name": away["team"].get("displayName"),
        "home_team_abbr": home["team"].get("abbreviation"), "away_team_abbr": away["team"].get("abbreviation"),
        "home_score": _int(home.get("score")), "away_score": _int(away.get("score")),
        "home_shootout": _int(home.get("shootoutScore")), "away_shootout": _int(away.get("shootoutScore")),
        "home_form": home.get("form"), "away_form": away.get("form"),
        "winner": "home" if home.get("winner") else ("away" if away.get("winner") else None),
        "venue_id": _int(venue.get("id")), "venue_name": venue.get("fullName"),
        "venue_city": addr.get("city"), "venue_country": addr.get("country"),
        "attendance": c.get("attendance") or None, "neutral_site": c.get("neutralSite"),
        "note": "; ".join(n.get("headline", "") for n in (c.get("notes") or []) if n.get("headline")) or None,
        "leg": (c.get("leg") or {}).get("value") if isinstance(c.get("leg"), dict) else c.get("leg"),
        "series_summary": (c.get("series") or {}).get("summary") if isinstance(c.get("series"), dict) else None,
    }
    return row, teams


async def scoreboard(comp: str, dates: str | list[str]) -> list[dict]:
    """dates: one token or a list of tokens, each 'YYYYMMDD' or 'YYYYMM'. (ESPN currently rejects
    'YYYYMMDD-YYYYMMDD' ranges with HTTP 400, so ranges are walked token by token.)"""
    tokens = [dates] if isinstance(dates, str) else list(dates)
    events = {}
    for slug in COMPETITIONS[comp].get("espn_slugs") or [COMPETITIONS[comp]["espn_slug"]]:
        for tok in tokens:
            data = await net.get_json(f"{SITE}/{slug}/scoreboard", "espn", params={"dates": tok, "limit": 1000})
            for e in (data or {}).get("events", []):
                events[e["id"]] = (slug, e)
    matches, teams, venues = [], {}, {}
    for slug, e in events.values():
        try:
            row, ts = match_from_event(comp, e)
            row["espn_league"] = slug
        except (KeyError, IndexError) as ex:
            log.warning("bad event %s: %s", e.get("id"), ex)
            continue
        matches.append(row)
        for t in ts:
            teams[t["team_id"]] = t
        if row["venue_id"]:
            venues[row["venue_id"]] = {"venue_id": row["venue_id"], "name": row["venue_name"],
                                       "city": row["venue_city"], "country": row["venue_country"]}
    db.upsert("teams", list(teams.values()))
    db.upsert("venues", list(venues.values()))
    _respect_fast(matches)
    _publish_match_changes(matches)
    db.upsert("matches", matches)
    return matches


FAST_KEYS = ("clock_display", "clock_seconds", "home_score", "away_score")


def _respect_fast(rows: list[dict]) -> list[dict]:
    """Don't let ESPN's ~60 s-behind clock/score overwrite a fresher UEFA / Premier League fast-path value."""
    if not rows or "live_clock_at" not in db.table_columns(db.writer(), "matches"):
        return rows
    keys = [r["match_key"] for r in rows]
    cutoff = (datetime.now(timezone.utc) - timedelta(seconds=30)).strftime("%Y-%m-%dT%H:%M:%S")
    fresh = {r["match_key"] for r in db.query(
        f"SELECT match_key FROM matches WHERE live_clock_at >= ? AND match_key IN ({','.join('?' * len(keys))})", (cutoff, *keys))}
    for r in rows:
        if r["match_key"] in fresh and r.get("status_state") in ("in", None):
            for k in FAST_KEYS:
                r.pop(k, None)
    return rows


def _publish_match_changes(matches: list[dict]):
    """Record + broadcast score/clock/status changes."""
    if not matches:
        return
    keys = [m["match_key"] for m in matches]
    old = {r["match_key"]: r for r in db.query(
        f"SELECT match_key, status, home_score, away_score, clock_display, period FROM matches WHERE match_key IN ({','.join('?'*len(keys))})", keys)}
    changed = []
    now = db.now_iso()
    for m in matches:
        o = old.get(m["match_key"])
        if o is not None:  # fields a writer skipped keep their stored value
            m = {**m, **{k: o[k] for k in ("status", "home_score", "away_score", "clock_display", "period") if k not in m}}
        sig = (m.get("status"), m.get("home_score"), m.get("away_score"), m.get("clock_display"), m.get("period"))
        if o is None or sig != (o["status"], o["home_score"], o["away_score"], o["clock_display"], o["period"]):
            if o is None and m.get("status_state") == "pre":
                continue
            changed.append({"match_key": m["match_key"], "captured_at": now, "competition": m.get("competition"),
                            "status": m.get("status"), "status_detail": m.get("status_detail"),
                            "period": m.get("period"), "clock_seconds": m.get("clock_seconds"),
                            "clock_display": m.get("clock_display"),
                            "home_score": m.get("home_score"), "away_score": m.get("away_score"),
                            "home_team_name": m.get("home_team_name"), "away_team_name": m.get("away_team_name")})
    if changed:
        db.upsert("match_state", changed, merge=False)
        bus.publish("matches", changed)


# ---------------------------------------------------------------- summary
def _slug(comp: str, match_key: int) -> str:
    """The ESPN league a match lives in (UCL qualifiers sit under uefa.champions_qual)."""
    if "espn_league" in db.table_columns(db.writer(), "matches"):
        s = db.scalar("SELECT espn_league FROM matches WHERE match_key=?", (match_key,))
        if s:
            return s
    return COMPETITIONS[comp]["espn_slug"]


async def summary(comp: str, match_key: int, live: bool = False) -> dict | None:
    slug = _slug(comp, match_key)
    s = await net.get_json(f"{SITE}/{slug}/summary", "espn", params={"event": match_key})
    if not s:
        return None
    hdr = (s.get("header") or {}).get("competitions", [{}])[0]
    st = hdr.get("status") or {}
    stype = st.get("type") or {}
    comps = hdr.get("competitors") or []
    home = next((x for x in comps if x.get("homeAway") == "home"), {})
    away = next((x for x in comps if x.get("homeAway") == "away"), {})
    gi = s.get("gameInfo") or {}
    venue = gi.get("venue") or {}
    officials = gi.get("officials") or []
    clock_display = st.get("displayClock")
    m = {
        "match_key": match_key, "competition": comp,
        "season": ((s.get("header") or {}).get("season") or {}).get("year"),
        "stage": ((s.get("header") or {}).get("season") or {}).get("name"),
        "status": stype.get("name"), "status_state": stype.get("state"), "status_detail": stype.get("detail"),
        "completed": stype.get("completed"), "period": st.get("period"), "clock_display": clock_display,
        "clock_seconds": to_num(st.get("clock")) if st.get("clock") is not None else _clock_from_display(clock_display),
        "home_score": _int(home.get("score")), "away_score": _int(away.get("score")),
        "home_shootout": _int(home.get("shootoutScore")), "away_shootout": _int(away.get("shootoutScore")),
        "attendance": gi.get("attendance") or None,
        "referee": ", ".join(o.get("displayName", "") for o in officials if "referee" in (o.get("position") or {}).get("name", "").lower()) or (officials[0].get("displayName") if officials else None),
        "officials": [{"name": o.get("displayName"), "role": (o.get("position") or {}).get("name")} for o in officials] or None,
        "venue_id": _int(venue.get("id")), "venue_name": venue.get("fullName"),
        "venue_city": (venue.get("address") or {}).get("city"), "venue_country": (venue.get("address") or {}).get("country"),
        "first_play_wallclock": (s.get("meta") or {}).get("firstPlayWallClock"),
        "last_play_wallclock": (s.get("meta") or {}).get("lastPlayWallClock"),
        "espn_last_updated": (s.get("meta") or {}).get("lastUpdatedAt"),
    }
    # names for the state log
    known = db.query("SELECT home_team_name, away_team_name FROM matches WHERE match_key=?", (match_key,))
    if known:
        m.update({k: v for k, v in known[0].items() if v})
    clock = m["clock_seconds"]

    # rosters -> lineups, players, ESPN player stats
    lineups, players, pstats = [], [], []
    for ro in s.get("rosters") or []:
        tid = _int((ro.get("team") or {}).get("id"))
        side = ro.get("homeAway")
        if ro.get("formation"):
            m[f"{side}_formation"] = ro["formation"]
        for p in ro.get("roster") or []:
            a = p.get("athlete") or {}
            pid = _int(a.get("id"))
            if pid is None:
                continue
            pos = p.get("position") or {}
            lineups.append({"match_key": match_key, "player_id": pid, "team_id": tid, "home_away": side,
                            "player_name": a.get("displayName"), "jersey": _int(p.get("jersey")),
                            "position": pos.get("name"), "position_abbr": pos.get("abbreviation"),
                            "formation_place": _int(p.get("formationPlace")), "starter": p.get("starter"),
                            "active": p.get("active"), "subbed_in": p.get("subbedIn"), "subbed_out": p.get("subbedOut")})
            players.append({"player_id": pid, "full_name": a.get("fullName") or a.get("displayName"),
                            "display_name": a.get("displayName"), "short_name": a.get("shortName"),
                            "last_name": a.get("lastName"), "espn_guid": a.get("guid"), "current_team_id": tid})
            st_map = {x["name"]: x.get("value", x.get("displayValue")) for x in p.get("stats") or [] if x.get("name")}
            if st_map:
                pstats.append({"source_player_id": pid, "player_id": pid, "team_id": tid,
                               "player_name": a.get("displayName"), "stats": st_map})
    db.upsert("players", players)
    db.upsert("lineups", lineups)
    write_player_stats(match_key, "espn", pstats, live=live, clock_seconds=clock)

    # box score team stats
    for bt in (s.get("boxscore") or {}).get("teams") or []:
        tid = _int((bt.get("team") or {}).get("id"))
        stats = {x["name"]: x.get("displayValue") for x in bt.get("statistics") or [] if x.get("name")}
        write_team_stats(match_key, tid, "espn", stats, source_team_id=tid, live=live, clock_seconds=clock)

    # key events
    kes = []
    for k in s.get("keyEvents") or []:
        parts = k.get("participants") or []
        kes.append({"match_key": match_key, "event_id": _int(k.get("id")), "type": (k.get("type") or {}).get("text"),
                    "type_code": (k.get("type") or {}).get("type"), "text": k.get("text"), "short_text": k.get("shortText"),
                    "period": (k.get("period") or {}).get("number"), "clock_seconds": to_num((k.get("clock") or {}).get("value")),
                    "clock_display": (k.get("clock") or {}).get("displayValue"), "wallclock": k.get("wallclock"),
                    "team_id": _int((k.get("team") or {}).get("id")), "team_name": (k.get("team") or {}).get("displayName"),
                    "player_id": _int(((parts[0] if parts else {}).get("athlete") or {}).get("id")),
                    "player_name": ((parts[0] if parts else {}).get("athlete") or {}).get("displayName"),
                    "player2_id": _int(((parts[1] if len(parts) > 1 else {}).get("athlete") or {}).get("id")),
                    "player2_name": ((parts[1] if len(parts) > 1 else {}).get("athlete") or {}).get("displayName"),
                    "scoring_play": k.get("scoringPlay"), "shootout": k.get("shootout"),
                    "x": k.get("fieldPositionX"), "y": k.get("fieldPositionY"),
                    "end_x": k.get("fieldPosition2X"), "end_y": k.get("fieldPosition2Y"), "goal_y": k.get("goalPositionY")})
    _upsert_new("key_events", kes, ["match_key", "event_id"], "key_events")

    # commentary
    com = []
    for c in s.get("commentary") or []:
        com.append({"match_key": match_key, "sequence": _int(c.get("sequence")), "clock_display": (c.get("time") or {}).get("displayValue"),
                    "clock_seconds": to_num((c.get("time") or {}).get("value")), "text": c.get("text"),
                    "play_id": _int((c.get("play") or {}).get("id")), "play_type": ((c.get("play") or {}).get("type") or {}).get("text")})
    _upsert_new("commentary", [c for c in com if c["sequence"] is not None], ["match_key", "sequence"], "commentary")

    # odds (insert only when a line moves)
    odds_rows = []
    for o in s.get("odds") or []:
        prov = (o.get("provider") or {}).get("name")
        if not prov:
            continue
        odds_rows.append({"match_key": match_key, "provider": prov, "details": o.get("details"),
                          "over_under": o.get("overUnder"), "spread": o.get("spread"),
                          "over_odds": o.get("overOdds"), "under_odds": o.get("underOdds"),
                          "home_moneyline": (o.get("homeTeamOdds") or {}).get("moneyLine"),
                          "away_moneyline": (o.get("awayTeamOdds") or {}).get("moneyLine"),
                          "draw_moneyline": (o.get("drawOdds") or {}).get("moneyLine")})
    _odds_changes(match_key, odds_rows)

    _respect_fast([m])
    _publish_match_changes([m])
    db.upsert("matches", [m])
    if venue.get("id"):
        db.upsert("venues", [{"venue_id": _int(venue["id"]), "name": venue.get("fullName"),
                              "city": (venue.get("address") or {}).get("city"),
                              "country": (venue.get("address") or {}).get("country"),
                              "capacity": venue.get("capacity"), "grass": venue.get("grass")}])
    return m


def _upsert_new(table: str, rows: list[dict], pk: list[str], topic: str):
    if not rows:
        return
    mk = rows[0]["match_key"]
    seen = {tuple(r[c] for c in pk) for r in db.query(f'SELECT {",".join(pk)} FROM "{table}" WHERE match_key=?', (mk,))}
    new = [r for r in rows if tuple(r[c] for c in pk) not in seen]
    db.upsert(table, rows)
    bus.publish(topic, new)


def _odds_changes(match_key: int, rows: list[dict]):
    if not rows:
        return
    latest = {}
    for r in db.query("SELECT * FROM odds WHERE match_key=? ORDER BY captured_at", (match_key,)):
        latest[r["provider"]] = r
    now = db.now_iso()
    out = []
    fields = ["details", "over_under", "spread", "over_odds", "under_odds", "home_moneyline", "away_moneyline", "draw_moneyline"]
    for r in rows:
        old = latest.get(r["provider"])
        if old is None or any(str(old.get(f)) != str(r.get(f)) for f in fields if r.get(f) is not None):
            out.append({**r, "captured_at": now})
    db.upsert("odds", out, merge=False)


# ---------------------------------------------------------------- play-by-play
async def plays(comp: str, match_key: int, live: bool = False, page_size: int = 1000) -> int:
    """Incrementally fetch the full event stream. Returns number of new plays."""
    slug = _slug(comp, match_key)
    have = db.scalar("SELECT COUNT(*) FROM plays WHERE match_key=?", (match_key,)) or 0
    base = f"{CORE}/{slug}/events/{match_key}/competitions/{match_key}/plays"
    start_page = max(1, have // page_size + 1) if live else 1
    page, page_count, new_rows = start_page, start_page, []
    while page <= page_count:
        data = await net.get_json(base, "espn", params={"limit": page_size, "page": page})
        if not data:
            break
        page_count = data.get("pageCount") or 1
        for i, p in enumerate(data.get("items") or []):
            new_rows.append(_play_row(match_key, (page - 1) * page_size + i, p))
        page += 1
    if not new_rows:
        return 0
    known = {r["play_id"] for r in db.query("SELECT play_id FROM plays WHERE match_key=?", (match_key,))}
    fresh = [r for r in new_rows if r["play_id"] not in known]
    db.upsert("plays", new_rows)
    shots = [r for r in new_rows if r.get("is_shot")]
    db.upsert("shots", shots)
    if fresh:
        bus.publish("plays", fresh)
        fresh_shots = [r for r in fresh if r.get("is_shot")]
        if fresh_shots:
            bus.publish("shots", fresh_shots)
    return len(fresh)


def _play_row(match_key: int, seq: int, p: dict) -> dict:
    parts = sorted(p.get("participants") or [], key=lambda x: x.get("order") or 0)
    p1 = parts[0] if parts else {}
    p2 = parts[1] if len(parts) > 1 else {}
    typ = (p.get("type") or {}).get("text")
    code = (p.get("type") or {}).get("type", "")
    is_shot = (typ in SHOT_TYPES or p.get("expectedGoals") is not None
               or (code.startswith("shot") or code in ("goal", "own-goal") or code.startswith("penalty"))) and "assist" not in code
    return {
        "match_key": match_key, "play_id": _int(p.get("id")), "sequence": seq,
        "type": typ, "type_id": _int((p.get("type") or {}).get("id")), "type_code": (p.get("type") or {}).get("type"),
        "text": p.get("text"), "short_text": p.get("shortText"),
        "period": (p.get("period") or {}).get("number"),
        "clock_seconds": to_num((p.get("clock") or {}).get("value")), "clock_display": (p.get("clock") or {}).get("displayValue"),
        "added_clock_seconds": to_num((p.get("addedClock") or {}).get("value")),
        "wallclock": p.get("wallclock"), "modified": p.get("modified"),
        "team_id": _ref_id(p.get("team"), "teams"),
        "player_id": _ref_id(p1.get("athlete"), "athletes"), "player_jersey": _int(p1.get("jersey")),
        "player_role": p1.get("type"),
        "player2_id": _ref_id(p2.get("athlete"), "athletes"), "player2_jersey": _int(p2.get("jersey")),
        "player2_role": p2.get("type"),
        "x": p.get("fieldPositionX"), "y": p.get("fieldPositionY"),
        "end_x": p.get("fieldPosition2X"), "end_y": p.get("fieldPosition2Y"),
        "goal_y": p.get("goalPositionY"), "goal_z": p.get("goalPositionZ"),
        "xg": p.get("expectedGoals"), "xgot": p.get("expectedGoalsOnTarget"),
        "body_part": (p.get("contactType") or {}).get("text"), "shot_situation": (p.get("shotInfo") or {}).get("text"),
        "target_zone": (p.get("targetZone") or {}).get("text"), "distance_yards": p.get("statYardage"),
        "home_score": p.get("homeScore"), "away_score": p.get("awayScore"),
        "scoring_play": p.get("scoringPlay"), "penalty_kick": p.get("penaltyKick"), "own_goal": p.get("ownGoal"),
        "yellow_card": p.get("yellowCard"), "red_card": p.get("redCard"), "substitution": p.get("substitution"),
        "shootout": p.get("shootout"), "possession_id": p.get("possessionId"), "valid": p.get("valid"),
        "is_shot": is_shot,
    }


# ---------------------------------------------------------------- standings & squads
async def standings(comp: str, season: int | None = None) -> int:
    slug = COMPETITIONS[comp]["espn_slug"]
    params = {"season": season} if season else None
    data = await net.get_json(f"{SITE_V2}/{slug}/standings", "espn", params=params)
    if not data:
        return 0
    rows = []
    groups = data.get("children") or [data]
    for g in groups:
        gname = g.get("name") or g.get("abbreviation") or "League"
        st = g.get("standings") or {}
        yr = st.get("season") or season
        for e in st.get("entries") or []:
            t = e.get("team") or {}
            stats = {x.get("name") or x.get("type"): x.get("value", x.get("displayValue")) for x in e.get("stats") or []}
            note = e.get("note") or {}
            row = {"competition": comp, "season": yr, "group_name": gname, "team_id": _int(t.get("id")),
                   "team_name": t.get("displayName"), "abbreviation": t.get("abbreviation"),
                   "note": note.get("description"), "note_color": note.get("color")}
            for k, v in stats.items():
                if k:
                    row[re.sub(r"[^a-zA-Z0-9_]", "_", k)] = v
            rows.append(row)
    db.upsert("standings", rows, merge=False)
    return len(rows)


async def squad(comp: str, team_id: int, season: int | None) -> int:
    slug = COMPETITIONS[comp]["espn_slug"]
    params = {"season": season} if season else None
    data = await net.get_json(f"{SITE}/{slug}/teams/{team_id}/roster", "espn", params=params)
    if not data:
        return 0
    rows, players = [], []
    for a in data.get("athletes") or []:
        pid = _int(a.get("id"))
        if pid is None:
            continue
        bp = a.get("birthPlace") or {}
        row = {"competition": comp, "season": season or (data.get("season") or {}).get("year"), "team_id": team_id,
               "player_id": pid, "name": a.get("displayName"), "jersey": _int(a.get("jersey")),
               "position": (a.get("position") or {}).get("name"), "age": a.get("age"),
               "date_of_birth": a.get("dateOfBirth"), "height_in": a.get("height"), "weight_lb": a.get("weight"),
               "display_height": a.get("displayHeight"), "display_weight": a.get("displayWeight"),
               "nationality": a.get("citizenship"), "birth_place": ", ".join(v for v in [bp.get("city"), bp.get("country")] if v) or None,
               "gender": a.get("gender")}
        for cat in ((a.get("statistics") or {}).get("splits") or {}).get("categories") or []:
            for s in cat.get("stats") or []:
                if s.get("name"):
                    row[f"season_{s['name']}"] = s.get("value")
        rows.append(row)
        players.append({"player_id": pid, "full_name": a.get("fullName") or a.get("displayName"),
                        "display_name": a.get("displayName"), "date_of_birth": a.get("dateOfBirth"),
                        "nationality": a.get("citizenship"), "height_in": a.get("height"), "weight_lb": a.get("weight"),
                        "position": (a.get("position") or {}).get("name"), "current_team_id": team_id})
    db.upsert("squads", rows, merge=False)
    db.upsert("players", players)
    return len(rows)
