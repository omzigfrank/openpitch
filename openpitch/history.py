"""Multi-season history that runs beside live ingestion.

Three crawls, all resumable (progress lives in crawl_log):

* results  - every match of ~35 leagues and European cups since 2001 (ESPN's first season) from ESPN month scoreboards:
             score, shots, shots on target, corners, possession, fouls. One call per league-month.
             This is what the rating model learns from; it links every club onto one scale.
* odds     - closing (and opening) 1X2 prices from up to ~10 bookmakers per match, from ESPN's odds
             endpoint, for the leagues used to benchmark the model against the market.
* deep     - full EPL / UCL match detail (lineups, play-by-play, box scores, UEFA tracking, weather)
             for past seasons, through the same finalize() path live matches use.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from collections import OrderedDict
from datetime import datetime, timezone

from . import db, net
from .stats import to_num

log = logging.getLogger("openpitch.history")

SITE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
CORE = "https://sports.core.api.espn.com/v2/sports/soccer/leagues"

# ESPN league slug -> short description. Domestic leagues of every regular UCL / UEL entrant,
# second tiers of the big five (promoted clubs), domestic cups (link tiers) and the UEFA cups (link countries).
LEAGUES: dict[str, str] = {
    "eng.1": "Premier League", "eng.2": "Championship", "eng.fa": "FA Cup", "eng.league_cup": "League Cup",
    "esp.1": "LaLiga", "esp.2": "LaLiga 2", "esp.copa_del_rey": "Copa del Rey",
    "ger.1": "Bundesliga", "ger.2": "2. Bundesliga", "ger.dfb_pokal": "DFB-Pokal",
    "ita.1": "Serie A", "ita.2": "Serie B", "ita.coppa_italia": "Coppa Italia",
    "fra.1": "Ligue 1", "fra.2": "Ligue 2", "fra.coupe_de_france": "Coupe de France",
    "por.1": "Primeira Liga", "ned.1": "Eredivisie", "bel.1": "Belgian Pro League", "tur.1": "Super Lig",
    "sco.1": "Scottish Premiership", "aut.1": "Austrian Bundesliga", "sui.1": "Swiss Super League",
    "gre.1": "Greek Super League", "den.1": "Danish Superliga", "nor.1": "Eliteserien", "swe.1": "Allsvenskan",
    "rus.1": "Russian Premier League", "rou.1": "Romanian Liga I", "isr.1": "Israeli Premier League",
    "uefa.champions": "UEFA Champions League", "uefa.champions_qual": "UCL qualifying",
    "uefa.europa": "UEFA Europa League", "uefa.europa_qual": "UEL qualifying",
    "uefa.europa.conf": "UEFA Conference League", "uefa.europa.conf_qual": "UECL qualifying",
    "uefa.super_cup": "UEFA Super Cup", "fifa.cwc": "FIFA Club World Cup",
}
EUROPEAN = {"uefa.champions", "uefa.champions_qual", "uefa.europa", "uefa.europa_qual", "uefa.europa.conf",
            "uefa.europa.conf_qual", "uefa.super_cup", "fifa.cwc"}
CUPS = {"eng.fa", "eng.league_cup", "esp.copa_del_rey", "ger.dfb_pokal", "ita.coppa_italia", "fra.coupe_de_france"}

# market benchmark: closing odds are fetched for these leagues from this ESPN season on
ODDS_LEAGUES = ["eng.1", "uefa.champions", "uefa.champions_qual", "uefa.europa", "esp.1", "ger.1", "ita.1", "fra.1"]
HISTORY_FROM = os.environ.get("OPENPITCH_HISTORY_FROM", "2001-07")          # first month of results
ODDS_FROM_SEASON = int(os.environ.get("OPENPITCH_ODDS_FROM", "2021"))        # first ESPN season with odds pulled
DEEP_FROM_SEASON = int(os.environ.get("OPENPITCH_DEEP_FROM", "2025"))        # first past season pulled in full detail
FUTURE_MONTHS = 9  # scheduled fixtures this far ahead feed the season simulations
LIVE_BOOK_IDS = {"2000", "59"}  # 2000 "Bet 365" and 59 "ESPN BET - Live Odds" are in-play / settled prices


def _now() -> datetime:
    return datetime.now(timezone.utc)


def months(start: str = HISTORY_FROM, end: datetime | None = None) -> list[str]:
    y, m = (int(x) for x in start.split("-"))
    end = end or _now()
    out = []
    while (y, m) <= (end.year, end.month):
        out.append(f"{y}{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _done(job: str) -> set[str]:
    return {r["key"] for r in db.query("SELECT key FROM crawl_log WHERE job=? AND ok=1", (job,))}


def _mark(job: str, key: str, n: int, ok: bool = True):
    db.upsert("crawl_log", [{"job": job, "key": key, "n": n, "ok": int(ok), "fetched_at": db.now_iso()}], merge=False)


def _stats(comp: dict) -> dict:
    return {s.get("name"): to_num(s.get("displayValue")) for s in comp.get("statistics") or []}


def result_row(slug: str, e: dict) -> dict | None:
    c = (e.get("competitions") or [None])[0]
    if not c or len(c.get("competitors") or []) != 2:
        return None
    st = (c.get("status") or e.get("status") or {}).get("type") or {}
    home = next((x for x in c["competitors"] if x.get("homeAway") == "home"), c["competitors"][0])
    away = next((x for x in c["competitors"] if x.get("homeAway") == "away"), c["competitors"][1])
    hs, as_ = _stats(home), _stats(away)
    done = bool(st.get("completed"))
    name = st.get("name") or ""
    season = e.get("season") or {}
    leg = c.get("leg") or {}
    notes = c.get("notes") or []
    row = {
        "match_key": int(e["id"]), "league": slug, "league_name": LEAGUES.get(slug, slug),
        "kind": "europe" if slug in EUROPEAN else "cup" if slug in CUPS else "league",
        "season": season.get("year"), "season_slug": season.get("slug"),
        "date": c.get("date") or e.get("date"), "status": name, "state": st.get("state"), "completed": int(done),
        "neutral": int(bool(c.get("neutralSite"))), "venue_id": to_num((c.get("venue") or {}).get("id")),
        "leg": to_num(leg.get("value")), "note": (notes[0].get("headline") if notes else None),
        "home_team_id": to_num(home["team"].get("id")), "away_team_id": to_num(away["team"].get("id")),
        "home_team_name": home["team"].get("displayName"), "away_team_name": away["team"].get("displayName"),
        "extra_time": int(name in ("STATUS_FINAL_AET", "STATUS_FINAL_PEN", "STATUS_END_OF_EXTRATIME")),
        "penalties": int(name == "STATUS_FINAL_PEN"),
        "home_shootout": to_num(home.get("shootoutScore")), "away_shootout": to_num(away.get("shootoutScore")),
        "winner": "home" if home.get("winner") else "away" if away.get("winner") else ("draw" if done else None),
    }
    if done:
        row["home_goals"], row["away_goals"] = to_num(home.get("score")), to_num(away.get("score"))
    for side, s in (("home", hs), ("away", as_)):
        row[f"{side}_shots"] = s.get("totalShots")
        row[f"{side}_sot"] = s.get("shotsOnTarget")
        row[f"{side}_corners"] = s.get("wonCorners")
        row[f"{side}_possession"] = s.get("possessionPct")
        row[f"{side}_fouls"] = s.get("foulsCommitted")
    # ESPN fills 0 for matches it has no box score for; 0 shots from both sides means "unknown"
    if not (row["home_shots"] or row["away_shots"]):
        for side in ("home", "away"):
            for k in ("shots", "sot", "corners", "possession", "fouls"):
                row[f"{side}_{k}"] = None
    # ESPN also writes 0-0 for single stats it lacks: 0-0 corners, fouls or possession is "unknown"
    # (on 8,310 such games football-data had real corners for all but 5; fouls averaged 28)
    for k in ("corners", "fouls", "possession"):
        if row.get(f"home_{k}") == 0 and row.get(f"away_{k}") == 0:
            row[f"home_{k}"] = row[f"away_{k}"] = None
    if 0 in (row.get("home_possession"), row.get("away_possession")):          # no side has 0%: "no data"
        row["home_possession"] = row["away_possession"] = None
    return row


async def crawl_month(slug: str, ym: str) -> int | None:
    data = await net.get_json(f"{SITE}/{slug}/scoreboard", "espn_history", params={"dates": ym, "limit": 1000})
    if data is None:
        return None
    rows = [r for r in (result_row(slug, e) for e in data.get("events") or []) if r]
    rejected = {r["match_key"] for r in db.query("SELECT match_key FROM results_rejected")} if rows else set()
    rows = [r for r in rows if r["match_key"] not in rejected]
    db.upsert("results", rows)
    teams = {}
    for e in data.get("events") or []:
        for x in ((e.get("competitions") or [{}])[0].get("competitors") or []):
            t = x.get("team") or {}
            if t.get("id"):
                teams[int(t["id"])] = {"team_id": int(t["id"]), "name": t.get("displayName"),
                                       "abbreviation": t.get("abbreviation"), "short_name": t.get("shortDisplayName")}
    if teams:
        db.upsert("teams", list(teams.values()))
    return len(rows)


async def crawl_results(start: str = HISTORY_FROM, leagues: list[str] | None = None, concurrency: int = 6,
                        refresh_recent: bool = True, budget: int | None = None, ahead: int = None) -> int:
    """Fetch every league-month not yet stored. The current and previous month are always refetched."""
    leagues = leagues or list(LEAGUES)
    now = _now()
    k = FUTURE_MONTHS if ahead is None else ahead
    ms = months(start, datetime(now.year + (now.month + k - 1) // 12, (now.month + k - 1) % 12 + 1, 1, tzinfo=timezone.utc))
    cur = now.strftime("%Y%m")
    # the last two finished months and every future month (fixtures move) are refetched each pass
    recent = ({m for m in ms if m >= cur} | set([m for m in ms if m < cur][-1:])) if refresh_recent else set()
    done = _done("results")
    todo = [(s, m) for m in reversed(ms) for s in leagues if f"{s}:{m}" not in done or m in recent]
    if budget is not None:
        todo = todo[:budget]
    sem = asyncio.Semaphore(concurrency)
    total = 0

    async def one(s, m):
        nonlocal total
        async with sem:
            n = await crawl_month(s, m)
        if n is not None:
            total += n
            # a month is final once it is over
            _mark("results", f"{s}:{m}", n, ok=m not in recent)
    await asyncio.gather(*(one(s, m) for s, m in todo))
    if todo:
        log.info("history results: %d league-months, %d matches", len(todo), total)
    return total


# ---------------------------------------------------------------- odds
def _american(v):
    v = to_num(v)
    if v is None or v == 0:
        return None
    return 1 + v / 100 if v > 0 else 1 + 100 / -v


def _price(side: dict, when: str):
    """Decimal price for one side at 'close' / 'open' (falls back to current / top-level moneyline)."""
    if not side:
        return None
    for key in ([when] if when == "open" else [when, "current"]):
        ml = ((side.get(key) or {}).get("moneyLine") or {})
        if isinstance(ml, dict) and to_num(ml.get("value")):
            return float(ml["value"])
    return _american(side.get("moneyLine")) if when != "open" else None


def devig(prices: list[float | None]):
    if any(p is None or p <= 1.0 for p in prices):
        return None, None
    inv = [1 / p for p in prices]
    s = sum(inv)
    if not (0.98 < s < 1.3):
        return None, None
    return [x / s for x in inv], s


def _total(it: dict, when: str):
    """(line, de-vigged P(over)) for a provider's main goal total at 'close' / 'open'; x.5 lines only (no push)."""
    for key in ([when] if when == "open" else [when, "current"]):
        blk = it.get(key) or {}
        tot = blk.get("total") or {}
        line = to_num(tot.get("american") or tot.get("alternateDisplayValue"))
        o = to_num((blk.get("over") or {}).get("decimal") or (blk.get("over") or {}).get("value"))
        u = to_num((blk.get("under") or {}).get("decimal") or (blk.get("under") or {}).get("value"))
        if line is None or not o or not u:
            continue
        if abs(line * 2 - round(line * 2)) > 1e-9 or round(line * 2) % 2 == 0:
            return None
        p, _ = devig([o, u])
        return (float(line), p[0]) if p else None
    return None


def _total_consensus(found: list[tuple]) -> tuple | None:
    """Most common line across books, mean P(over) of the books on it."""
    if not found:
        return None
    lines = [f[0] for f in found]
    line = max(set(lines), key=lambda x: (lines.count(x), -abs(x - 2.5)))
    ps = [f[1] for f in found if f[0] == line]
    return line, sum(ps) / len(ps), len(ps)


def parse_odds(items: list[dict]) -> dict:
    books, opens = [], []
    totals, open_totals = [], []
    seen_books, seen_opens = set(), set()
    for it in items:
        prov = it.get("provider") or {}
        # in-play feeds (e.g. "ESPN BET - Live Odds") carry prices from during / after the match
        if str(prov.get("id")) in LIVE_BOOK_IDS or "live" in str(prov.get("name", "")).lower():
            continue
        h, a, d = it.get("homeTeamOdds") or {}, it.get("awayTeamOdds") or {}, it.get("drawOdds") or {}
        p, over = devig([_price(h, "close"), _price(d, "close"), _price(a, "close")])
        book = str(prov.get("id") or prov.get("name") or "")
        if p and book and book not in seen_books:
            books.append((p, over))
            seen_books.add(book)
        po, _ = devig([_price(h, "open"), _price(d, "open"), _price(a, "open")])
        if po and book and book not in seen_opens:
            opens.append(po)
            seen_opens.add(book)
        t, to = _total(it, "close"), _total(it, "open")
        if t:
            totals.append(t)
        if to:
            open_totals.append(to)
    out: dict = {"mkt_books": len(books)}
    for pre, found in (("mkt_", totals), ("mkt_open_", open_totals)):
        c = _total_consensus(found)
        if c:
            out[f"{pre}total_line"], out[f"{pre}over"] = c[0], round(c[1], 5)
            if pre == "mkt_":
                out["mkt_total_books"] = c[2]
    if books:
        for i, k in enumerate(("home", "draw", "away")):
            out[f"mkt_{k}"] = round(sum(b[0][i] for b in books) / len(books), 5)
        out["mkt_overround"] = round(sum(b[1] for b in books) / len(books), 4)
    if opens:
        for i, k in enumerate(("home", "draw", "away")):
            out[f"mkt_open_{k}"] = round(sum(b[i] for b in opens) / len(opens), 5)
    return out


async def fetch_odds(match_key: int, slug: str) -> dict | None:
    data = await net.get_json(f"{CORE}/{slug}/events/{match_key}/competitions/{match_key}/odds", "espn_odds",
                              params={"limit": 100})
    if data is None:
        return None
    items = data.get("items") or []
    _remember_prices(match_key, items)
    return parse_odds(items)


# ------------------------------------------------------------------ each book's prices (never served)
# Kept in memory only, for the profit-to-risk pick (picks.best_value): the page and the API show no odds.
_PRICES: "OrderedDict[int, tuple[float, list[dict]]]" = OrderedDict()
_PRICES_MAX = 400
B365_KEYS = {"preMatchFullTimeResultHome": ("game_result", "home"), "preMatchFullTimeResultDraw": ("game_result", "draw"),
             "preMatchFullTimeResultAway": ("game_result", "away"),
             "preMatchDoubleChanceHomeOrDraw": ("double_chance", "home_or_draw"),
             "preMatchDoubleChanceDrawOrAway": ("double_chance", "draw_or_away"),
             "preMatchDoubleChanceHomeOrAway": ("double_chance", "home_or_away")}


def _frac(v) -> float | None:
    """Fractional odds ("31/10", "EVS") as a decimal price."""
    s = str(v or "").strip().lower()
    if s in ("evs", "evens", "even"):
        return 2.0
    if "/" in s:
        a, _, b = s.partition("/")
        try:
            return 1 + float(a) / float(b)
        except (ValueError, ZeroDivisionError):
            return None
    x = to_num(s)
    return x if x and x > 1 else None


def _half(line) -> bool:
    return line is not None and abs(abs(float(line)) % 1 - 0.5) < 1e-9          # x.5 lines never push


def _dec(blk) -> float | None:
    if isinstance(blk, dict):
        return to_num(blk.get("decimal") or blk.get("value"))
    return None


def parse_prices(items: list[dict]) -> list[dict]:
    """Every pre-match price in an ESPN odds feed, mapped to our markets: match result, double chance, and the
    x.5 lines of total goals and spread. One row per book and selection."""
    out = []
    for it in items:
        prov = it.get("provider") or {}
        pid, name = str(prov.get("id") or ""), str(prov.get("name") or "")
        if pid == "59" or "live" in name.lower():
            continue
        book = name or pid

        def add(market, sel, line, price):
            if price and 1.01 < price < 1000:
                out.append({"market": market, "selection": sel, "line": line, "price": round(float(price), 3),
                            "book": book})

        team = (it.get("bettingOdds") or {}).get("teamOdds") or {}
        if team:                       # Bet 365: only its explicitly pre-match keys
            for key, (m, s) in B365_KEYS.items():
                if key in team:
                    add(m, s, None, _frac(team[key].get("value")))
            gl = to_num((team.get("preMatchOverUnderHandicap") or {}).get("value"))
            if _half(gl):
                for side, key in (("over", "preMatchGoalLineOver"), ("under", "preMatchGoalLineUnder")):
                    if key in team:
                        add("total", f"{side} {gl:g}", gl, _frac(team[key].get("value")))
            continue
        if pid in LIVE_BOOK_IDS:
            continue
        cur = it.get("current") or {}
        for side in ("home", "away"):
            odds = it.get(f"{side}TeamOdds") or {}
            c = odds.get("current") or {}
            ml = _dec(c.get("moneyLine")) or _american(odds.get("moneyLine"))
            add("game_result", side, None, ml)
            ps = to_num((c.get("pointSpread") or {}).get("american"))
            if _half(ps):
                add("spread", f"{side} {ps:+g}", ps, _dec(c.get("spread")))
        add("game_result", "draw", None, _dec(cur.get("draw")))
        line = to_num((cur.get("total") or {}).get("american"))
        if _half(line):
            for side in ("over", "under"):
                add("total", f"{side} {line:g}", line, _dec(cur.get(side)))
    return out


def _remember_prices(match_key: int, items: list[dict]) -> None:
    _PRICES[match_key] = (time.time(), parse_prices(items))
    _PRICES.move_to_end(match_key)
    while len(_PRICES) > _PRICES_MAX:
        _PRICES.popitem(last=False)


def prices_for(match_key: int, max_age: float = 1800) -> list[dict]:
    hit = _PRICES.get(match_key)
    return hit[1] if hit and time.time() - hit[0] < max_age else []


async def crawl_odds(leagues: list[str] | None = None, from_season: int = ODDS_FROM_SEASON, concurrency: int = 6,
                     budget: int | None = None, totals: bool = False) -> int:
    """1X2 consensus for finished matches. totals=True re-reads matches crawled before goal totals were kept
    (only 2025 onwards carries structured closing totals)."""
    leagues = leagues or ODDS_LEAGUES
    cond = ("odds_checked_at IS NULL" if not totals else
            "(totals_checked_at IS NULL AND date>='2025-07-01' AND mkt_books>0)")
    rows = db.query(f"SELECT match_key, league FROM results WHERE completed=1 AND {cond} AND season>=? "
                    "AND league IN (%s) ORDER BY date DESC" % ",".join("?" * len(leagues)), (from_season, *leagues))
    if budget is not None:
        rows = rows[:budget]
    sem = asyncio.Semaphore(concurrency)
    got = 0

    async def one(r):
        nonlocal got
        async with sem:
            o = await fetch_odds(r["match_key"], r["league"])
        if o is None:
            return
        got += bool(o.get("mkt_books"))
        stamp = db.now_iso()
        db.upsert("results", [{"match_key": r["match_key"], **o, "odds_checked_at": stamp, "totals_checked_at": stamp}])
    await asyncio.gather(*(one(r) for r in rows))
    if rows:
        log.info("history odds: %d matches checked, %d with prices", len(rows), got)
    return got


def regulation_score(competition: dict):
    """Use the two regulation periods only. ESPN can include a fifth shootout period."""
    sides = {team.get("homeAway"): team for team in competition.get("competitors", [])}
    result = []
    for side in ("home", "away"):
        team = sides.get(side, {})
        periods = team.get("linescores") or []
        if len(periods) < 2:
            return None
        try:
            goals = [int(p["displayValue"]) for p in periods[:4]]
            if min(goals) < 0 or sum(goals) != int(team["score"]):
                return None
        except (KeyError, TypeError, ValueError):
            return None
        result.append(sum(goals[:2]))
    return tuple(result)


async def crawl_regulation_scores(budget=None, concurrency=4):
    sql = ("SELECT match_key,league FROM results WHERE completed=1 "
           "AND status IN ('STATUS_FINAL_AET','STATUS_FINAL_PEN','STATUS_FINAL_AGT') "
           "AND home_goals_90 IS NULL AND (periods_checked_at IS NULL OR "
           "date(periods_checked_at)<date('now','-30 days')) ORDER BY date DESC")
    rows = db.query(sql + (" LIMIT ?" if budget is not None else ""), (budget,) if budget is not None else ())
    sem = asyncio.Semaphore(concurrency)

    async def fetch(row):
        async with sem:
            data = await net.get_json(f"{SITE}/{row['league']}/summary", "espn_periods", params={"event":row["match_key"]})
            if not data:
                return False
            comp = next((c for c in (data.get("header") or {}).get("competitions", [])
                         if str(c.get("id")) == str(row["match_key"])), {})
            score = regulation_score(comp)
            update = {"match_key": row["match_key"], "periods_checked_at": db.now_iso()}
            if score is not None:
                update["home_goals_90"], update["away_goals_90"] = score
            db.upsert("results", [update])
            return score is not None

    return sum(await asyncio.gather(*(fetch(row) for row in rows)))


async def run_all(start: str = HISTORY_FROM, concurrency: int = 8, odds: bool = True):
    db.init()
    await crawl_results(start, concurrency=concurrency)
    await crawl_regulation_scores(concurrency=concurrency)
    if odds:
        await crawl_odds(concurrency=concurrency)
