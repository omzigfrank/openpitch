"""Each game's best bet, chosen from our probabilities alone (no bookmaker prices).

Without a price nothing can be called profitable, so the pick is the strongest call instead: among outcomes that
are more likely than not, the one this game's probability lifts furthest above how often it happens in an average
game of that league (last four seasons). "Over 1.5 goals" at 76% in a league where 75% of games have two goals is
no call at all; "Home win" at 74% where home sides win 45% is.

Candidates are outcomes the 90-minute score settles with no push: match result, double chance, both teams to
score, and the half-goal lines of total goals, team goals and the spread. Picks are settled after full time;
the record compares how often they won with the probability we gave them.
"""
from __future__ import annotations

import logging
import math
import time
from datetime import date, timedelta

import numpy as np

from . import db

log = logging.getLogger("openpitch.picks")

MIN_P = 0.5
BASE_YEARS = 4
_base_cache: dict[str, tuple[float, int, dict]] = {}
GOAL_LINE_MARKETS = {"total", "home_total_goals", "away_total_goals", "spread"}


def eligible(market: str, selection: str, line) -> bool:
    if market in ("game_result", "double_chance", "btts"):
        return True
    if market in GOAL_LINE_MARKETS and line is not None:
        return abs(abs(float(line)) % 1 - 0.5) < 1e-9        # x.5 lines only: never a push
    return False


def won(market: str, selection: str, h, a):
    """Did the selection win on the 90-minute score h-a? Works on numbers or numpy arrays; None if not settleable."""
    res = {"home": h > a, "away": a > h, "draw": h == a}
    if market == "game_result":
        return res.get(selection)
    if market == "double_chance":
        x, y = selection.split("_or_")
        return res[x] | res[y]
    if market == "btts":
        both = (h > 0) & (a > 0)
        return both if selection == "yes" else ~both if isinstance(both, np.ndarray) else not both
    side, _, num = selection.partition(" ")
    try:
        line = float(num)
    except ValueError:
        return None
    if market in ("total", "home_total_goals", "away_total_goals"):
        v = {"total": h + a, "home_total_goals": h, "away_total_goals": a}[market]
        return v > line if side == "over" else v < line
    if market == "spread":
        margin = (h - a) if side == "home" else (a - h)
        return margin + line > 0
    return None


def base_rates(league: str, today: date | None = None) -> tuple[int, dict]:
    """(games, {(market, selection): share of games the selection won}) for the league's last BASE_YEARS years."""
    hit = _base_cache.get(league)
    if hit and time.time() - hit[0] < 86400:
        return hit[1], hit[2]
    since = ((today or date.today()) - timedelta(days=365 * BASE_YEARS)).isoformat()
    rows = db.query("SELECT home_goals h, away_goals a FROM results WHERE league=? AND completed=1 AND date>=? "
                    "AND home_goals IS NOT NULL AND away_goals IS NOT NULL", (league, since))
    h = np.array([r["h"] for r in rows], dtype=float)
    a = np.array([r["a"] for r in rows], dtype=float)
    rates = {}
    if len(h):
        sels = [("game_result", s) for s in ("home", "draw", "away")]
        sels += [("double_chance", s) for s in ("home_or_draw", "draw_or_away", "home_or_away")]
        sels += [("btts", "yes"), ("btts", "no")]
        for m in ("total", "home_total_goals", "away_total_goals"):
            for x in np.arange(0.5, 6.51, 1.0):
                sels += [(m, f"over {x:g}"), (m, f"under {x:g}")]
        for x in np.arange(-3.5, 3.51, 1.0):
            sels += [("spread", f"home {x:+g}"), ("spread", f"away {x:+g}")]
        for m, s in sels:
            w = won(m, s, h, a)
            if w is not None:
                rates[(m, s)] = float(np.mean(w))
    _base_cache[league] = (time.time(), len(h), rates)
    return len(h), rates


def _key(market: str, selection: str) -> tuple[str, str]:
    """market_probs writes spread lines as "home -1.5" / "away +1.5"; normalise the sign format."""
    if market == "spread":
        side, _, num = selection.partition(" ")
        try:
            return market, f"{side} {float(num):+g}"
        except ValueError:
            pass
    return market, selection


def best_pick(markets: list[dict], league: str) -> dict | None:
    """The strongest call among the match's probabilities (see the module note), or None if there is no candidate."""
    n, base = base_rates(league)
    if not base:
        return None
    cands = []
    for r in markets or []:
        if r.get("p") is None or r["p"] < MIN_P or not eligible(r["market"], r["selection"], r.get("line")):
            continue
        b = base.get(_key(r["market"], r["selection"]))
        if b is None:
            continue
        cands.append({"market": r["market"], "selection": r["selection"], "line": r.get("line"),
                      "p": round(float(r["p"]), 4), "base_rate": round(b, 4), "lift": round(float(r["p"]) - b, 4),
                      "base_games": n, "league": league})
    return max(cands, key=lambda c: (c["lift"], c["p"])) if cands else None


def best_value(markets: list[dict], prices: list[dict]) -> dict | None:
    """The priced bet with the most expected profit per unit of risk: (p * price - 1) / (price * sqrt(p (1 - p))),
    i.e. expected return divided by the standard deviation of one bet's return, at the best price on offer.
    Prices come from the books and are never stored or shown; p is our probability."""
    probs = {_key(r["market"], r["selection"]): float(r["p"]) for r in markets or [] if r.get("p") is not None}
    best: dict = {}
    for q in prices or []:
        k = _key(q["market"], q["selection"])
        if k not in best or q["price"] > best[k]["price"]:
            best[k] = q
    cands = []
    for k, q in best.items():
        p = probs.get(k)
        if p is None or not 0.02 < p < 0.98:
            continue
        o = q["price"]
        ev = p * o - 1
        cands.append({"value_market": k[0], "value_selection": k[1], "value_line": q.get("line"),
                      "value_p": round(p, 4), "value_ev": round(ev, 4),
                      "value_ratio": round(ev / (o * math.sqrt(p * (1 - p))), 4), "value_priced": len(best)})
    return max(cands, key=lambda c: c["value_ratio"]) if cands else None


def settle() -> dict:
    """Settle every pick whose match has finished in regulation time; returns the running record."""
    rows = db.query("SELECT t.*, m.home_score h, m.away_score a, m.period FROM top_picks t JOIN matches m USING (match_key) "
                    "WHERE t.settled_at IS NULL AND m.status_state='post' AND m.home_score IS NOT NULL")
    done = []
    for t in rows:
        if (t.get("period") or 2) > 2:              # extra time: the 90-minute score is not on the match row
            continue
        h, a = int(t["h"]), int(t["a"])
        row = {"match_key": t["match_key"], "final_score": f"{h}-{a}", "settled_at": db.now_iso()}
        w = won(t["market"], t["selection"], h, a) if t.get("market") else None
        if w is not None:
            row["hit"] = int(bool(w))
        if t.get("value_market") and t.get("value_p"):
            vw = won(t["value_market"], t["value_selection"], h, a)
            if vw is not None:
                # profit per unit staked at the price the pick was made at: price = (1 + ev) / p
                row["value_hit"] = int(bool(vw))
                row["value_profit"] = round((1 + t["value_ev"]) / t["value_p"] - 1, 4) if vw else -1.0
        if len(row) > 3:
            done.append(row)
    if done:
        db.upsert("top_picks", done)
    return record()


def record(conn=None) -> dict:
    r = db.query("SELECT COUNT(*) n, SUM(hit) hits, AVG(p) avg_p, MIN(issued_at) since FROM top_picks "
                 "WHERE hit IS NOT NULL", (), conn)[0]
    n = r["n"] or 0
    v = db.query("SELECT COUNT(*) n, SUM(value_hit) hits, SUM(value_profit) profit FROM top_picks "
                 "WHERE value_hit IS NOT NULL", (), conn)[0]
    vn = v["n"] or 0
    return {"settled": n, "won": int(r["hits"] or 0), "win_rate": round((r["hits"] or 0) / n, 4) if n else None,
            "average_probability": round(r["avg_p"], 4) if n else None, "since": r["since"],
            "profit_to_risk": {"settled": vn, "won": int(v["hits"] or 0),
                               "profit_units": round(v["profit"] or 0, 2) if vn else None,
                               "return_per_bet": round((v["profit"] or 0) / vn, 4) if vn else None}}
