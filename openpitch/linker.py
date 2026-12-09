"""Cross-source identity: link UEFA / FPL / Premier League fixtures, teams and players to ESPN keys."""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher

from . import db

STOP = {"fc", "cf", "afc", "sc", "ac", "as", "club", "de", "the", "sk", "fk", "bk", "kv", "rc", "rcd", "ssc", "calcio",
        "football", "futbol", "1", "04", "05", "09"}
ALIASES = {
    "man utd": "manchester united", "man united": "manchester united", "man city": "manchester city",
    "spurs": "tottenham hotspur", "wolves": "wolverhampton wanderers", "nott'm forest": "nottingham forest",
    "nottm forest": "nottingham forest", "newcastle": "newcastle united", "west ham": "west ham united",
    "brighton": "brighton hove albion", "leeds": "leeds united", "paris": "paris saint germain", "psg": "paris saint germain",
    "inter": "internazionale", "bayern munchen": "bayern munich", "bayern m": "bayern munich", "leipzig": "rb leipzig",
    "slavia praha": "slavia prague", "sparta praha": "sparta prague", "atleti": "atletico madrid",
    "sporting cp": "sporting cp", "sheffield utd": "sheffield united", "luton": "luton town", "ipswich": "ipswich town",
    "leicester": "leicester city", "norwich": "norwich city", "spurs": "tottenham hotspur",
}


def norm(s: str | None) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " ").replace("-", " ").replace(".", " ")
    s = re.sub(r"[^a-z0-9' ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = ALIASES.get(s, s)
    return " ".join(w for w in s.split() if w not in STOP)


def name_score(a_names: list[str], b_names: list[str]) -> float:
    best = 0.0
    for a in a_names:
        na = norm(a)
        if not na:
            continue
        for b in b_names:
            nb = norm(b)
            if not nb:
                continue
            if na == nb:
                return 1.0
            r = SequenceMatcher(None, na, nb).ratio()
            ta, tb = set(na.split()), set(nb.split())
            if ta and tb:
                j = len(ta & tb) / len(ta | tb)
                if ta <= tb or tb <= ta:
                    j = max(j, 0.85)
                r = max(r, j)
            best = max(best, r)
    return best


def team_names(team_id: int) -> list[str]:
    rows = db.query("SELECT name, short_name, abbreviation, location FROM teams WHERE team_id=?", (team_id,))
    return [v for v in rows[0].values() if v] if rows else []


def parse_ts(s) -> datetime:
    """ISO-8601 in any of the upstream flavours ('...Z', '...+0000', '...T17:45Z') or epoch millis -> aware UTC."""
    if isinstance(s, (int, float)):
        return datetime.fromtimestamp(s / 1000, tz=timezone.utc)
    s = str(s).strip().replace("Z", "+00:00")
    m = re.search(r"([+-])(\d\d)(\d\d)$", s)
    if m:
        s = s[: m.start()] + f"{m.group(1)}{m.group(2)}:{m.group(3)}"
    m = re.match(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d)([+-].*)?$", s)
    if m:
        s = m.group(1) + ":00" + (m.group(2) or "")
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def iso(d: datetime) -> str:
    return d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def link_fixtures(competition: str, candidates: list[dict], id_col: str, team_map_col: str, window_min: int = 150) -> dict:
    """candidates: [{source_id, kickoff (ISO), home_names, away_names, home_source_team_id, away_source_team_id}]
    Writes matches.<id_col> and teams.<team_map_col>; returns {source_id: match_key}."""
    if not candidates:
        return {}
    out = {}
    pending = []
    for c in candidates:
        mk = db.scalar(f'SELECT match_key FROM matches WHERE "{id_col}"=?', (str(c["source_id"]),)) if _has_col("matches", id_col) else None
        if mk:
            out[c["source_id"]] = mk
        else:
            pending.append(c)
    if not pending:
        return out
    known_team = {}
    if _has_col("teams", team_map_col):
        for r in db.query(f'SELECT team_id, "{team_map_col}" AS s FROM teams WHERE "{team_map_col}" IS NOT NULL'):
            known_team[str(r["s"])] = r["team_id"]
    team_updates, match_updates = {}, []
    for c in pending:
        ko = parse_ts(c["kickoff"])
        lo = (ko - timedelta(minutes=window_min)).strftime("%Y-%m-%dT%H:%M")
        hi = (ko + timedelta(minutes=window_min)).strftime("%Y-%m-%dT%H:%M")
        rows = db.query("SELECT match_key, home_team_id, away_team_id, home_team_name, away_team_name, date_start FROM matches "
                        "WHERE competition=? AND date_start BETWEEN ? AND ?", (competition, lo, hi + "Z"))
        best, best_score = None, 0.0
        for r in rows:
            hs_known = known_team.get(str(c.get("home_source_team_id")))
            as_known = known_team.get(str(c.get("away_source_team_id")))
            if hs_known and as_known:
                sc = 2.0 if (hs_known == r["home_team_id"] and as_known == r["away_team_id"]) else 0.0
            else:
                hs = 1.0 if hs_known == r["home_team_id"] else name_score(c["home_names"], [r["home_team_name"]] + team_names(r["home_team_id"]))
                as_ = 1.0 if as_known == r["away_team_id"] else name_score(c["away_names"], [r["away_team_name"]] + team_names(r["away_team_id"]))
                sc = hs + as_
            if sc > best_score:
                best, best_score = r, sc
        if best and best_score >= 1.2:
            out[c["source_id"]] = best["match_key"]
            match_updates.append({"match_key": best["match_key"], id_col: str(c["source_id"])})
            if c.get("home_source_team_id"):
                team_updates[best["home_team_id"]] = {"team_id": best["home_team_id"], team_map_col: str(c["home_source_team_id"])}
            if c.get("away_source_team_id"):
                team_updates[best["away_team_id"]] = {"team_id": best["away_team_id"], team_map_col: str(c["away_source_team_id"])}
    db.upsert("matches", match_updates)
    db.upsert("teams", list(team_updates.values()))
    return out


def _has_col(table: str, col: str) -> bool:
    return col in db.table_columns(db.writer(), table)


def espn_team_for(source_team_id, team_map_col: str):
    if source_team_id is None or not _has_col("teams", team_map_col):
        return None
    return db.scalar(f'SELECT team_id FROM teams WHERE "{team_map_col}"=?', (str(source_team_id),))


def match_players_by_jersey(match_key: int, team_id: int | None) -> dict:
    """{jersey: player_id} for one side of a match from ESPN lineups."""
    if team_id is None:
        return {}
    return {r["jersey"]: r["player_id"] for r in db.query(
        "SELECT jersey, player_id FROM lineups WHERE match_key=? AND team_id=? AND jersey IS NOT NULL", (match_key, team_id))}


def match_players_by_name(match_key: int, team_id: int | None) -> list[tuple[int, str]]:
    if team_id is None:
        return []
    return [(r["player_id"], r["player_name"]) for r in db.query(
        "SELECT player_id, player_name FROM lineups WHERE match_key=? AND team_id=?", (match_key, team_id))]


def best_player(names: list[str], pool: list[tuple[int, str]], threshold: float = 0.78):
    best, score = None, 0.0
    for pid, pname in pool:
        s = name_score(names, [pname])
        # surname match is strong evidence
        last = norm(pname).split()[-1:] if pname else []
        if last and any(norm(n).split()[-1:] == last for n in names if n):
            s = max(s, 0.85)
        if s > score:
            best, score = pid, s
    return best if score >= threshold else None
