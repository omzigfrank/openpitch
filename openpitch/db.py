"""SQLite storage with self-extending tables.

Every table is declared once in TABLES (primary key + indexes). Columns are
created on the fly from whatever fields a source returns, so a new field in an
upstream feed becomes a new queryable column instead of being dropped.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

DATA_DIR = Path(os.environ.get("OPENPITCH_DATA") or Path(os.environ.get("LOCALAPPDATA", Path.home())) / "openpitch" / "data")
DB_PATH = Path(os.environ.get("OPENPITCH_DB") or DATA_DIR / "openpitch.db")

# table -> (primary key columns, extra indexes, description)
TABLES: dict[str, tuple[list[str], list[list[str]], str]] = {
    "competitions": (["competition"], [], "Competitions covered (epl, ucl) and their ids in each upstream source."),
    "matches": (["match_key"], [["competition", "season"], ["date_start"], ["status"]],
                "One row per match (the OpenF1 'sessions' equivalent): teams, score, clock, venue, officials and cross-source ids."),
    "match_state": (["match_key", "captured_at"], [["match_key"]],
                    "Time series of score / clock / status, one row each time the live state changes."),
    "teams": (["team_id"], [], "Clubs, keyed by ESPN team id, with UEFA / FPL / Premier League ids."),
    "players": (["player_id"], [["uefa_player_id"], ["fpl_element_id"]],
                "Players keyed by ESPN athlete id, enriched with UEFA bio and FPL ids."),
    "lineups": (["match_key", "player_id"], [["match_key"], ["team_id"]],
                "Match squads: starters, bench, positions, formation slot, pitch coordinates, sub status."),
    "plays": (["match_key", "play_id"], [["match_key", "sequence"], ["player_id"], ["type"]],
              "Every on-ball event (passes, touches, tackles, shots...) with x/y and end x/y, xG and xGOT. The OpenF1 'location' + 'car_data' equivalent."),
    "shots": (["match_key", "play_id"], [["match_key"], ["player_id"], ["team_id"]],
              "Shots only, with xG, xGOT, body part, situation, goal-mouth y/z."),
    "key_events": (["match_key", "event_id"], [["match_key"]],
                   "Goals, cards, substitutions, VAR, period changes. The OpenF1 'race_control' equivalent."),
    "commentary": (["match_key", "sequence"], [["match_key"]], "Minute-by-minute text commentary."),
    "team_stats": (["match_key", "team_id", "source", "stat"], [["match_key"], ["stat"]],
                   "Latest team match stats in long format from every source (ESPN, UEFA incl. tracking, Premier League)."),
    "team_stats_history": (["match_key", "team_id", "source", "stat", "captured_at"], [["match_key", "stat"]],
                           "Every change to a team stat during a live match, timestamped."),
    "player_stats": (["match_key", "source", "source_player_id", "stat"], [["match_key"], ["player_id"], ["stat"]],
                     "Latest player match stats in long format: ESPN box score, UEFA (383 stats incl. distance, top speed, heatmaps), FPL."),
    "player_stats_history": (["match_key", "source", "source_player_id", "stat", "captured_at"], [["match_key", "stat"], ["player_id"]],
                             "Live time series for physical / key player stats (distance, top speed, sprints, passes, xG...)."),
    "standings": (["competition", "season", "group_name", "team_id"], [["competition", "season"]], "League tables."),
    "odds": (["match_key", "provider", "captured_at"], [["match_key"]], "Betting lines, a row each time a line moves (used to anchor the forecasts; served only with OPENPITCH_PRICES=on)."),
    "weather": (["match_key", "captured_at"], [["match_key"]], "Venue weather sampled before and during the match (Open-Meteo)."),
    "venues": (["venue_id"], [], "Stadiums with geocoded coordinates."),
    "fpl_players": (["element_id"], [["player_id"], ["team_id"]],
                    "Fantasy Premier League player state: price, ownership, form, injury news, season totals (EPL only)."),
    "fpl_live": (["event", "element_id"], [["match_key"], ["player_id"]],
                 "FPL live gameweek stats per player incl. bonus / BPS / ICT / xG (EPL only)."),
    "squads": (["competition", "season", "team_id", "player_id"], [["player_id"]],
               "Season squads with bio (age, height, weight, nationality, position)."),
    "source_log": (["source", "url"], [], "Last fetch per upstream URL: status, bytes, latency."),
    # ---- history + prediction layer
    "results": (["match_key"], [["league", "season"], ["date"], ["home_team_id"], ["away_team_id"]],
                "Every match of 38 leagues and European cups from ESPN since Aug 2001, plus games ESPN never stored from "
                "football-data.co.uk back to 1993-94 (negative match_key, result_source football_data): score, shots, "
                "shots on target, corners, possession (null when unknown), "
                "plus de-vigged closing and opening 1X2 market probabilities (mkt_source: espn, or pinnacle_close from "
                "football-data.co.uk where ESPN has none) and de-vigged Pinnacle closing prices (mkt_pin_*). "
                "The rating model's training data."),
    "team_ratings": (["team_id"], [["league"]],
                     "Current model ratings for every club on one cross-league scale: attack, defence, expected goals vs an average side."),
    "team_ratings_history": (["team_id", "as_of"], [["as_of"]], "Daily snapshots of team_ratings."),
    "predictions": (["match_key"], [["competition"], ["date_start"]],
                    "Latest Monte Carlo forecast per upcoming or live match: 1X2 (model, market, blend), expected goals, "
                    "scorelines, over/under, both teams to score, qualification odds."),
    "predictions_history": (["match_key", "captured_at"], [["match_key"]],
                            "Every forecast issued for a match, pre-match and in-play, timestamped."),
    "market_probs": (["match_key", "market", "selection"], [["market"], ["player_id"], ["date_start"]],
                     "Every betting market for each upcoming or live match, settled on the same 20,000 simulated matches: "
                     "spread, totals, game result, winner, double chance, draw no bet, 2 up, correct score, half time / full "
                     "time, team totals, BTTS, first team to score, corners, goalscorers, assists. p = win, push = stake back."),
    "top_picks": (["match_key"], [["date_start"]],
                  "Each upcoming match's best bet, from our probabilities alone (no bookmaker prices): among outcomes "
                  "more likely than not, the one whose probability (p) stands furthest above how often it happens in an "
                  "average game of the league over the last four seasons (base_rate; lift = p - base_rate). Settled "
                  "after full time: hit = 1 if it won. value_*: the bet with the most expected profit per unit of risk against "
                  "the best bookmaker price on offer (value_ev = expected return per unit staked, value_ratio = value_ev "
                  "divided by the standard deviation of one bet's return; prices are used but not stored), settled to "
                  "value_hit and value_profit (units)."),
    "backtest": (["run_id", "scope"], [["run_id"]],
                 "Walk-forward out-of-sample scores (RPS, log loss, Brier) for the model, the betting market and the blend."),
    "model_params": (["name"], [], "Fitted / tuned model hyperparameters."),
    "crawl_log": (["job", "key"], [], "Progress of the history crawls (league-months, odds, deep seasons)."),
    "results_rejected": (["match_key"], [], "ESPN result records removed as duplicates of another record of the same "
                         "game (ESPN lists most 2009-10 and 2010-11 Premier League games twice, the second copy with a "
                         "wrong score), and ESPN records of past games left scheduled, postponed or abandoned with no score where "
                         "football-data.co.uk has the game played; kept_key is the record kept. The history crawl never "
                         "re-adds them."),
    "fd_odds": (["div", "date", "home", "away"], [["match_key"], ["league", "season"]],
                "football-data.co.uk prices per match since 2012-13 (Pinnacle closing 1X2; average, Bet 365 and Pinnacle "
                "closing over/under 2.5 and Asian handicap since 2019-20; Friday 'pre-closing' prices), linked to "
                "results by match_key. Free CSVs, no stated licence: check before redistributing."),
}

# columns that must exist before any source writes them (cross-source keys, state flags)
REQUIRED: dict[str, dict[str, str]] = {
    "matches": {"competition": "TEXT", "season": "INTEGER", "date_start": "TEXT", "status": "TEXT", "status_state": "TEXT",
                "home_team_id": "INTEGER", "away_team_id": "INTEGER", "home_team_name": "TEXT", "away_team_name": "TEXT",
                "home_score": "INTEGER", "away_score": "INTEGER", "clock_display": "TEXT", "clock_seconds": "REAL", "period": "INTEGER",
                "venue_id": "INTEGER", "uefa_match_id": "TEXT", "fpl_fixture_id": "TEXT", "fpl_event": "INTEGER",
                "pl_fixture_id": "TEXT", "finalized_at": "TEXT", "live_clock_at": "TEXT", "live_clock_source": "TEXT",
                "stadium_lat": "REAL", "stadium_lon": "REAL", "last_play_wallclock": "TEXT", "name": "TEXT"},
    "teams": {"name": "TEXT", "uefa_team_id": "TEXT", "fpl_team_id": "TEXT", "pl_team_id": "TEXT"},
    "players": {"uefa_player_id": "TEXT", "fpl_element_id": "INTEGER"},
    "lineups": {"starter": "INTEGER", "team_id": "INTEGER", "player_name": "TEXT", "jersey": "INTEGER", "uefa_player_id": "TEXT"},
    "plays": {"sequence": "INTEGER", "type": "TEXT", "player_id": "INTEGER", "wallclock": "TEXT"},
    "shots": {"player_id": "INTEGER", "team_id": "INTEGER", "xg": "REAL", "shootout": "INTEGER", "own_goal": "INTEGER"},
    "team_stats": {"value_text": "TEXT"},
    "player_stats": {"player_id": "INTEGER", "team_id": "INTEGER", "player_name": "TEXT", "value_num": "REAL", "value_text": "TEXT"},
    "fpl_players": {"player_id": "INTEGER", "team_id": "INTEGER", "fpl_team_id": "INTEGER", "web_name": "TEXT",
                    "first_name": "TEXT", "second_name": "TEXT", "known_name": "TEXT"},
    "fpl_live": {"match_key": "INTEGER", "player_id": "INTEGER"},
    "venues": {"lat": "REAL", "lon": "REAL"},
    "weather": {}, "odds": {"provider": "TEXT"},
    "results": {"league": "TEXT", "status": "TEXT", "season_slug": "TEXT", "season": "INTEGER", "date": "TEXT", "state": "TEXT", "completed": "INTEGER",
                "neutral": "INTEGER", "leg": "INTEGER", "home_team_id": "INTEGER", "away_team_id": "INTEGER",
                "home_team_name": "TEXT", "away_team_name": "TEXT", "home_goals": "INTEGER", "away_goals": "INTEGER",
                "home_shots": "REAL", "away_shots": "REAL", "home_sot": "REAL", "away_sot": "REAL",
                "home_corners": "REAL", "away_corners": "REAL", "home_fouls": "REAL", "away_fouls": "REAL",
                "home_goals_90": "INTEGER", "away_goals_90": "INTEGER", "periods_checked_at": "TEXT",
                "extra_time": "INTEGER", "penalties": "INTEGER", "winner": "TEXT", "kind": "TEXT",
                "mkt_home": "REAL", "mkt_draw": "REAL", "mkt_away": "REAL", "mkt_books": "INTEGER",
                "mkt_open_home": "REAL", "mkt_open_draw": "REAL", "mkt_open_away": "REAL", "odds_checked_at": "TEXT",
                "mkt_total_line": "REAL", "mkt_over": "REAL", "mkt_total_books": "INTEGER", "mkt_open_total_line": "REAL",
                "mkt_open_over": "REAL", "totals_checked_at": "TEXT", "mkt_source": "TEXT", "mkt_pin_home": "REAL",
                "mkt_pin_draw": "REAL", "mkt_pin_away": "REAL", "mkt_pin_over25": "REAL", "result_source": "TEXT"},
    "crawl_log": {"n": "INTEGER", "ok": "INTEGER", "fetched_at": "TEXT"},
    "fd_odds": {"match_key": "INTEGER", "league": "TEXT", "season": "INTEGER", "home_goals": "INTEGER", "away_goals": "INTEGER"},
    "team_ratings": {"name": "TEXT", "league": "TEXT", "attack": "REAL", "defence": "REAL"},
    "predictions": {"competition": "TEXT", "date_start": "TEXT", "phase": "TEXT", "p_home": "REAL", "p_draw": "REAL",
                    "p_away": "REAL", "market_home": "REAL", "market_draw": "REAL", "market_away": "REAL",
                    "market_books": "INTEGER", "home_team": "TEXT", "away_team": "TEXT", "minute": "REAL",
                    "market_total_line": "REAL", "market_over": "REAL"},
    "predictions_history": {"market_home": "REAL", "market_draw": "REAL", "market_away": "REAL", "market_books": "INTEGER",
                            "market_total_line": "REAL", "market_over": "REAL", "phase": "TEXT", "p_home": "REAL", "p_draw": "REAL", "p_away": "REAL", "minute": "REAL"},
    "model_params": {"value": "TEXT", "note": "TEXT", "updated_at": "TEXT"},
    "market_probs": {"market": "TEXT", "selection": "TEXT", "side": "TEXT", "line": "REAL", "player_id": "INTEGER",
                     "team_id": "INTEGER", "p": "REAL", "push": "REAL", "half_win": "REAL", "half_loss": "REAL",
                     "phase": "TEXT", "issued_at": "TEXT", "competition": "TEXT", "date_start": "TEXT",
                     "home_team": "TEXT", "away_team": "TEXT", "n_sims": "INTEGER", "minute": "REAL", "score": "TEXT", "ord": "INTEGER"},
    "top_picks": {"market": "TEXT", "selection": "TEXT", "line": "REAL", "p": "REAL", "base_rate": "REAL",
                  "lift": "REAL", "base_games": "INTEGER", "league": "TEXT", "date_start": "TEXT", "competition": "TEXT",
                  "home_team": "TEXT", "away_team": "TEXT", "issued_at": "TEXT", "hit": "INTEGER",
                  "final_score": "TEXT", "settled_at": "TEXT", "value_market": "TEXT", "value_selection": "TEXT",
                  "value_line": "REAL", "value_p": "REAL", "value_ev": "REAL", "value_ratio": "REAL",
                  "value_priced": "INTEGER", "value_hit": "INTEGER", "value_profit": "REAL"},
}
PK_TYPES = {"match_key": "INTEGER", "team_id": "INTEGER", "player_id": "INTEGER", "play_id": "INTEGER", "event_id": "INTEGER",
            "sequence": "INTEGER", "season": "INTEGER", "venue_id": "INTEGER", "element_id": "INTEGER", "event": "INTEGER"}

_local = threading.local()
_schema_lock = threading.Lock()
_columns: dict[str, set[str]] = {}
_indexed: set[str] = set()


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def connect(readonly: bool = False) -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if readonly:
        conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True, check_same_thread=False, timeout=30)
    else:
        conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=30)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    conn.row_factory = sqlite3.Row
    return conn


def writer() -> sqlite3.Connection:
    conn = getattr(_local, "conn", None)
    if conn is None:
        conn = connect()
        _local.conn = conn
    return conn


def _sql_type(v) -> str:
    if isinstance(v, bool) or isinstance(v, int):
        return "INTEGER"
    if isinstance(v, float):
        return "REAL"
    return "TEXT"


def _norm(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    return v


def table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    cols = _columns.get(table)
    if cols is None:
        cols = {r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')}
        _columns[table] = cols
    return cols


def ensure_table(conn: sqlite3.Connection, table: str, sample: dict) -> None:
    pk, indexes, _ = TABLES[table]
    with _schema_lock:
        cols = table_columns(conn, table)
        if not cols:
            defs = []
            for c in pk:
                defs.append(f'"{c}" {PK_TYPES.get(c) or _sql_type(sample.get(c))}')
            defs.append('"_updated_at" TEXT')
            pkdef = ", ".join(f'"{c}"' for c in pk)
            conn.execute(f'CREATE TABLE IF NOT EXISTS "{table}" ({", ".join(defs)}, PRIMARY KEY ({pkdef}))')
            _columns.pop(table, None)
            cols = table_columns(conn, table)
        added = False
        for k, t in REQUIRED.get(table, {}).items():
            if k not in cols:
                conn.execute(f'ALTER TABLE "{table}" ADD COLUMN "{k}" {t}')
                cols.add(k)
                added = True
        for k, v in sample.items():
            if k not in cols and v is not None:
                conn.execute(f'ALTER TABLE "{table}" ADD COLUMN "{k}" {_sql_type(v)}')
                cols.add(k)
                added = True
        if added or table not in _indexed:
            for idx in indexes:
                if all(c in cols for c in idx):
                    name = f"ix_{table}_{'_'.join(idx)}"
                    cl = ", ".join(f'"{c}"' for c in idx)
                    conn.execute(f'CREATE INDEX IF NOT EXISTS "{name}" ON "{table}" ({cl})')
            _indexed.add(table)


def init(conn: sqlite3.Connection | None = None) -> None:
    """Create every table with its key and required columns so queries never hit a missing column."""
    conn = conn or writer()
    for t in TABLES:
        ensure_table(conn, t, {})
    conn.commit()


def upsert(table: str, rows: list[dict], conn: sqlite3.Connection | None = None, merge: bool = True) -> int:
    """Insert or update rows. With merge=True, NULL incoming values never overwrite stored values."""
    if not rows:
        return 0
    conn = conn or writer()
    pk = TABLES[table][0]
    stamp = now_iso()
    # union of keys, first non-null sample per key for typing
    sample: dict = {}
    for r in rows:
        for k, v in r.items():
            if sample.get(k) is None and v is not None:
                sample[k] = v
            elif k not in sample:
                sample[k] = None
    ensure_table(conn, table, sample)
    cols = table_columns(conn, table)
    keys = [k for k in sample.keys() if k in cols]  # all-null fields wait until a value shows up
    allcols = keys + ["_updated_at"]
    placeholders = ", ".join("?" for _ in allcols)
    collist = ", ".join(f'"{c}"' for c in allcols)
    updates = []
    for c in allcols:
        if c in pk:
            continue
        if merge and c != "_updated_at":
            updates.append(f'"{c}"=COALESCE(excluded."{c}", "{table}"."{c}")')
        else:
            updates.append(f'"{c}"=excluded."{c}"')
    conflict = ", ".join(f'"{c}"' for c in pk)
    sql = f'INSERT INTO "{table}" ({collist}) VALUES ({placeholders}) ON CONFLICT ({conflict}) DO '
    sql += ("UPDATE SET " + ", ".join(updates)) if updates else "NOTHING"
    data = [tuple(_norm(r.get(k)) for k in keys) + (stamp,) for r in rows]
    with conn:
        conn.executemany(sql, data)
    return len(rows)


def query(sql: str, params=(), conn: sqlite3.Connection | None = None) -> list[dict]:
    conn = conn or writer()
    try:
        return [dict(r) for r in conn.execute(sql, params)]
    except sqlite3.OperationalError as e:
        if "no such table" in str(e):
            return []
        raise


def scalar(sql: str, params=(), conn: sqlite3.Connection | None = None):
    rows = query(sql, params, conn)
    if not rows:
        return None
    return next(iter(rows[0].values()))
