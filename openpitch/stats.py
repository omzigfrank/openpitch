"""Long-format stat writers with change-only history (the live time series)."""
from __future__ import annotations

from . import bus, db
from .config import PLAYER_HISTORY_STATS


def to_num(v):
    if v is None or isinstance(v, bool):
        return None if v is None else int(v)
    if isinstance(v, (int, float)):
        return v
    s = str(v).strip().rstrip("%")
    if not s:
        return None
    try:
        f = float(s)
        return int(f) if f.is_integer() and "." not in s else f
    except ValueError:
        return None


def _text(v):
    if v is None:
        return None
    return v if isinstance(v, str) else str(v)


def write_team_stats(match_key: int, team_id, source: str, stats: dict, source_team_id=None,
                     live: bool = False, clock_seconds=None):
    if not stats:
        return
    existing = {}
    if live:
        for r in db.query('SELECT stat, value_text FROM team_stats WHERE match_key=? AND team_id IS ? AND source=?',
                          (match_key, team_id, source)):
            existing[r["stat"]] = r["value_text"]
    now = db.now_iso()
    rows, hist = [], []
    for stat, value in stats.items():
        vt = _text(value)
        row = {"match_key": match_key, "team_id": team_id, "source": source, "stat": stat,
               "value_num": to_num(value), "value_text": vt, "source_team_id": source_team_id}
        rows.append(row)
        if live and existing.get(stat) != vt:
            hist.append({**row, "captured_at": now, "clock_seconds": clock_seconds})
    db.upsert("team_stats", rows, merge=False)
    if hist:
        db.upsert("team_stats_history", hist, merge=False)
        bus.publish("team_stats", hist)


def write_player_stats(match_key: int, source: str, players: list[dict], live: bool = False, clock_seconds=None):
    """players: [{source_player_id, player_id, team_id, player_name, stats: {name: value}}]"""
    if not players:
        return
    existing = {}
    if live:
        for r in db.query('SELECT source_player_id, stat, value_text FROM player_stats WHERE match_key=? AND source=?',
                          (match_key, source)):
            existing[(r["source_player_id"], r["stat"])] = r["value_text"]
    now = db.now_iso()
    rows, hist = [], []
    for p in players:
        spid = str(p["source_player_id"])
        for stat, value in p["stats"].items():
            vt = _text(value)
            row = {"match_key": match_key, "source": source, "source_player_id": spid,
                   "player_id": p.get("player_id"), "team_id": p.get("team_id"),
                   "player_name": p.get("player_name"), "stat": stat,
                   "value_num": to_num(value), "value_text": vt}
            rows.append(row)
            if live and stat in PLAYER_HISTORY_STATS and existing.get((spid, stat)) != vt:
                hist.append({**row, "captured_at": now, "clock_seconds": clock_seconds})
    db.upsert("player_stats", rows, merge=False)
    if hist:
        db.upsert("player_stats_history", hist, merge=False)
        bus.publish("player_stats", hist)
