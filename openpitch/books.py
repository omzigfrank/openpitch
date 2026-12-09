"""Bookmaker prices for upcoming matches, and the expected return of each priced bet under our probabilities.

Only pre-match prices are used, and only before kickoff (ESPN's in-play feeds leak results, see history.py).

Sources, all from ESPN's core odds endpoint:
  * DraftKings (and any other regular provider): 1X2, the main spread and the main total, current price;
    DraftKings prop bets whose selection the feed actually identifies: first team to score and double chance
    (a team tag names the side). Every other prop arrives as a bare "over" price with no side: a "Total
    Corners 8.5" item can be the over or the under (both are listed under one name), so corner, team-goal,
    correct-score and BTTS props are skipped rather than guessed. Props not updated for 36 hours are dropped.
  * Bet 365 pre-match block: 1X2, double chance, the Asian goal line, first / anytime / last goalscorer.

Expected return of a 1-unit stake at decimal odds o:
    EV = p (o - 1) + half_win (o - 1) / 2 - half_loss / 2 - lose
"""
from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timezone

from . import db, net
from .history import CORE, _american
from .linker import norm

log = logging.getLogger("openpitch.books")

PROP_PAGES = 12
CACHE_S = 900
MIN_EV = 0.03          # below this a "value" signal is within simulation noise and price rounding
_cache: dict[int, tuple[float, list]] = {}

# markets the simulation is anchored to (1X2 and the main goal line, both de-vigged across books): an edge here is a
# price gap between books, not a model opinion. Everything else rests on the model and is untested against prices.
BASIS = {m: "consensus" for m in ("game_result", "double_chance", "winner_push_if_tied", "total", "spread")}
PLAYER = {"anytime_scorer", "first_scorer", "last_scorer"}


def _frac(v) -> float | None:
    """'11/4' -> 3.75 (decimal), 'EVS' -> 2.0."""
    if v is None:
        return None
    s = str(v).strip().upper()
    if s in ("EVS", "EVENS"):
        return 2.0
    m = re.fullmatch(r"(\d+)/(\d+)", s)
    if m and int(m.group(2)):
        return round(1 + int(m.group(1)) / int(m.group(2)), 4)
    try:
        x = float(s)
        return x if x > 1 else None
    except ValueError:
        return None


def _dec(d) -> float | None:
    if isinstance(d, dict):
        v = d.get("decimal") or d.get("value")
        try:
            v = float(v)
            return v if v > 1 else None
        except (TypeError, ValueError):
            return None
    return None


def _line(v) -> float | None:
    try:
        return float(str(v).replace("+", ""))
    except (TypeError, ValueError):
        return None


def _team(ref: dict | None) -> int | None:
    m = re.search(r"/teams/(\d+)", (ref or {}).get("$ref", ""))
    return int(m.group(1)) if m else None


def _row(mk, book, market, selection, odds, line=None):
    return {"match_key": mk, "book": book, "market": market, "selection": selection, "line": line, "odds": odds}


def parse_main(mk: int, it: dict, book: str) -> list[dict]:
    """1X2, main spread and main total from a regular provider (current prices)."""
    out = []
    cur = it.get("current") or {}
    h, a = it.get("homeTeamOdds") or {}, it.get("awayTeamOdds") or {}
    ph = _dec(((h.get("current") or {}).get("moneyLine"))) or _american(h.get("moneyLine"))
    pa = _dec(((a.get("current") or {}).get("moneyLine"))) or _american(a.get("moneyLine"))
    pd = _dec(cur.get("draw")) or _american((it.get("drawOdds") or {}).get("moneyLine"))
    for sel, p in (("home", ph), ("draw", pd), ("away", pa)):
        if p:
            out.append(_row(mk, book, "game_result", sel, p))
    for side, s in (("home", h), ("away", a)):
        c = s.get("current") or {}
        ln = _line(((c.get("pointSpread") or {}).get("american")))
        p = _dec(c.get("spread"))
        if ln is not None and p:
            out.append(_row(mk, book, "spread", f"{side} {ln:+g}", p, ln))
    tl = _line(((cur.get("total") or {}).get("american")))
    if tl is not None:
        for side in ("over", "under"):
            p = _dec(cur.get(side))
            if p:
                out.append(_row(mk, book, "total", f"{side} {tl:g}", p, tl))
    return out


def parse_bet365(mk: int, it: dict, h: int, a: int) -> list[dict]:
    bo = it.get("bettingOdds") or {}
    t = {k: (v or {}).get("value") for k, v in (bo.get("teamOdds") or {}).items()}
    book = "Bet 365"
    out = []
    for key, mkt, sel in (("preMatchFullTimeResultHome", "game_result", "home"), ("preMatchFullTimeResultDraw", "game_result", "draw"),
                          ("preMatchFullTimeResultAway", "game_result", "away"),
                          ("preMatchDoubleChanceHomeOrDraw", "double_chance", "home_or_draw"),
                          ("preMatchDoubleChanceDrawOrAway", "double_chance", "draw_or_away"),
                          ("preMatchDoubleChanceHomeOrAway", "double_chance", "home_or_away")):
        p = _frac(t.get(key))
        if p:
            out.append(_row(mk, book, mkt, sel, p))
    gl = _line(t.get("preMatchOverUnderHandicap"))
    if gl is not None and "," not in str(t.get("preMatchOverUnderHandicap")):
        for key, side in (("preMatchGoalLineOver", "over"), ("preMatchGoalLineUnder", "under")):
            p = _frac(t.get(key))
            if p:
                out.append(_row(mk, book, "total", f"{side} {gl:g}", p, gl))
    for key, mkt in (("preMatchAnyTimeGoalScorer", "anytime_scorer"), ("preMatchFirstGoalScorer", "first_scorer"),
                     ("preMatchLastGoalScorer", "last_scorer")):
        for x in (bo.get("playerOdds") or {}).get(key) or []:
            p = _frac(x.get("value"))
            if p and x.get("player"):
                out.append(_row(mk, book, mkt, x["player"], p))
    return out


PROP_MAX_AGE_H = 36


def _fresh(it: dict, now: datetime | None = None) -> bool:
    ts = it.get("lastUpdated")
    if not ts:
        return True
    try:
        t = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return True
    return ((now or datetime.now(timezone.utc)) - t).total_seconds() < PROP_MAX_AGE_H * 3600


def parse_props(mk: int, items: list[dict], book: str, h: int, a: int, now: datetime | None = None) -> list[dict]:
    side_of = {h: "home", a: "away"}
    found: dict[tuple, list] = {}
    for it in items:
        name = ((it.get("type") or {}).get("name") or "")
        cur = it.get("current") or {}
        p = _dec(cur.get("over"))
        team = side_of.get(_team(it.get("team")))
        key = None
        if not p or not _fresh(it, now):
            continue
        if name == "First Goal (Team)":
            key = ("first_team_to_score", team or "no_goal", None)
        elif name == "Double Chance":
            key = ("double_chance", {"home": "home_or_draw", "away": "draw_or_away"}.get(team, "home_or_away"), None)
        if key:
            found.setdefault(key, []).append(p)
    # a selection listed twice is an over and an under we cannot tell apart: skip it
    return [_row(mk, book, k[0], k[1], v[0], k[2]) for k, v in found.items() if len(v) == 1]


async def fetch(m: dict, slug: str) -> list[dict]:
    """Every usable pre-match price for an upcoming match (cached 15 minutes)."""
    mk = m["match_key"]
    kickoff = m.get("date_start")
    if not kickoff or datetime.fromisoformat(kickoff) <= datetime.now(timezone.utc) or m.get("status_state") not in (None, "pre"):
        return []
    hit = _cache.get(mk)
    if hit and time.time() - hit[0] < CACHE_S:
        return hit[1]
    h, a = m.get("home_team_id"), m.get("away_team_id")
    data = await net.get_json(f"{CORE}/{slug}/events/{mk}/competitions/{mk}/odds", "espn_odds", params={"limit": 100})
    rows: list[dict] = []
    for it in (data or {}).get("items") or []:
        prov = it.get("provider") or {}
        pid, pname = str(prov.get("id")), str(prov.get("name") or prov.get("id"))
        if pid == "59" or "live" in pname.lower():
            continue
        if pid == "2000":
            rows += parse_bet365(mk, it, h, a)
            continue
        rows += parse_main(mk, it, pname)
        ref = (it.get("propBets") or {}).get("$ref")
        if ref:
            items = []
            for page in range(1, PROP_PAGES + 1):
                pg = await net.get_json(ref, "espn_props", params={"limit": 25, "page": page})
                items += (pg or {}).get("items") or []
                if not pg or page >= int(pg.get("pageCount") or 1):
                    break
            rows += parse_props(mk, items, pname, h, a)
    if datetime.fromisoformat(kickoff) <= datetime.now(timezone.utc):
        return []
    stamp = db.now_iso()
    for r in rows:
        r["captured_at"] = stamp
    _cache[mk] = (time.time(), rows)
    return rows


def store(mk: int, rows: list[dict]):
    """Latest prices per match (book_prices); book_prices_history keeps each price when it first appears or moves,
    so the best-bet signals can be settled against results later."""
    if not rows:
        return
    try:
        before = {(r["book"], r["market"], r["selection"]): r["odds"]
                  for r in db.query("SELECT book, market, selection, odds FROM book_prices WHERE match_key=?", (mk,))}
    except Exception:
        before = {}
    moved = [r for r in rows if before.get((r["book"], r["market"], r["selection"])) != r["odds"]]
    with db.writer() as conn:
        conn.execute("DELETE FROM book_prices WHERE match_key=?", (mk,))
    db.upsert("book_prices", rows, merge=False)
    if moved:
        db.upsert("book_prices_history", moved, merge=False)


def expected_return(r: dict, odds: float) -> float:
    lose = max(1 - r["p"] - r["push"] - r["half_win"] - r["half_loss"], 0.0)
    return r["p"] * (odds - 1) + r["half_win"] * (odds - 1) / 2 - r["half_loss"] / 2 - lose


def best_bets(res: dict, prices: list[dict], top: int = 6) -> list[dict]:
    """The game's most profitable priced bet (rank 1, always returned, even when no bet has a positive expected
    return), followed by every other bet at +MIN_EV or better. `value` marks the ones at +MIN_EV or better.
    Player markets only once both line-ups are out (before that, injured or rested players still carry a share)."""
    if not prices or res.get("in_play"):
        return []
    ours = {(r["market"], r["selection"]): r for r in res.get("markets") or []}
    by_name: dict[tuple, dict] = {}
    for r in res.get("markets") or []:
        if r["market"] in PLAYER:
            by_name[(r["market"], norm(r["selection"].split(" (")[0]))] = r
    lineups = bool((res.get("markets_info") or {}).get("player_data", {}).get("lineups"))
    best: dict[tuple, dict] = {}
    for b in prices:
        if b["market"] in PLAYER:
            if not lineups:
                continue
            r = by_name.get((b["market"], norm(b["selection"])))
        else:
            r = ours.get((b["market"], b["selection"]))
        if not r:
            continue
        ev = expected_return(r, b["odds"])
        key = (r["market"], r["selection"])
        if key not in best or ev > best[key]["expected_return"]:
            best[key] = {"market": r["market"], "selection": r["selection"], "line": r.get("line"), "p": r["p"],
                         "push": r["push"], "half_win": r["half_win"], "half_loss": r["half_loss"],
                         "book": b["book"], "odds": b["odds"], "expected_return": round(ev, 4),
                         "basis": BASIS.get(r["market"], "model"), "value": int(ev >= MIN_EV)}
    ranked = sorted(best.values(), key=lambda x: -x["expected_return"])
    return ranked[:1] + [b for b in ranked[1:top] if b["value"]]


# ---------------------------------------------------------------- track record
def _asian_profit(margin: float, odds: float) -> float:
    """Profit of 1 unit on a bet that wins when margin > 0 (margin = value + line); quarter lines split the stake."""
    q = round(margin * 4)
    halves = [margin - 0.25, margin + 0.25] if q % 2 else [margin]
    return sum((odds - 1) if m > 1e-9 else 0.0 if abs(m) <= 1e-9 else -1.0 for m in halves) / len(halves)


def settle_one(b: dict, h: int, a: int) -> float | None:
    """Profit per unit staked for a flagged bet, from the 90-minute score; None for markets the score cannot settle."""
    m, s, o = b["market"], b["selection"], b["odds"]
    won = lambda c: (o - 1) if c else -1.0
    res = "home" if h > a else "away" if a > h else "draw"
    if m == "game_result":
        return won(s == res)
    if m == "double_chance":
        return won(res in s.split("_or_"))
    if m == "winner_push_if_tied":
        return 0.0 if res == "draw" else won(s == res)
    if m == "btts":
        return won((h > 0 and a > 0) == (s == "yes"))
    parts = s.split(" ")
    if len(parts) == 2 and parts[0] in ("over", "under", "home", "away"):
        try:
            line = float(parts[1])
        except ValueError:
            return None
        value = {"total": h + a, "home_total_goals": h, "away_total_goals": a}.get(m)
        if value is not None and parts[0] in ("over", "under"):
            return _asian_profit((value - line) if parts[0] == "over" else (line - value), o)
        if m == "spread" and parts[0] in ("home", "away"):
            return _asian_profit(((h - a) if parts[0] == "home" else (a - h)) + line, o)
    return None


def settle() -> dict:
    """Settle every flagged bet whose match has finished in regulation time; returns the running record."""
    rows = db.query("SELECT b.*, m.home_score h, m.away_score a, m.period FROM best_bets b JOIN matches m USING (match_key) "
                    "WHERE b.settled_at IS NULL AND m.status_state='post' AND m.home_score IS NOT NULL")
    done = []
    for b in rows:
        if (b.get("period") or 2) > 2:              # extra time: the 90-minute score is not on the match row
            continue
        pr = settle_one(b, int(b["h"]), int(b["a"]))
        done.append({"match_key": b["match_key"], "market": b["market"], "selection": b["selection"],
                     "profit": None if pr is None else round(pr, 4), "settled_at": db.now_iso()})
    if done:
        db.upsert("best_bets", done)
    return record()


def record(conn=None) -> dict:
    """Running profit of the flagged value bets (+3% or better) and of every game's top pick."""
    out = {}
    for name, cond in (("value_bets", "value=1"), ("top_pick_per_game", '"rank"=1')):
        r = db.query(f"SELECT COUNT(*) n, SUM(profit) profit, MIN(issued_at) since FROM best_bets "
                     f"WHERE profit IS NOT NULL AND {cond}", (), conn)[0]
        n = r["n"] or 0
        out[name] = {"settled": n, "profit_units": round(r["profit"] or 0, 2),
                     "roi": round((r["profit"] or 0) / n, 4) if n else None, "since": r["since"]}
    return out
