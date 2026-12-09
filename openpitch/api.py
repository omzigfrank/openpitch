"""OpenF1-style REST API.

GET /v1/<table>?field=value&field>=value&field<value ... (&csv=true &order_by=-field &limit= &offset= &fields=a,b)
match_key=latest | live  resolve to the most recent started match / all in-progress matches.
GET /v1/stream  Server-Sent Events of new plays, shots, key events, score/clock changes, stat changes, weather.
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import re
from datetime import datetime, timezone
from urllib.parse import unquote_plus

import orjson
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response, StreamingResponse

from . import auth, bus, db

# Bookmaker prices feed the forecasts but are not served: they belong to the bookmakers and data providers.
# Set OPENPITCH_PRICES=on (your own copy, your own analysis) to query them.
PRICE_TABLES = {"odds", "fd_odds"}


def served(table: str) -> bool:
    return table in db.TABLES and (table not in PRICE_TABLES or os.environ.get("OPENPITCH_PRICES", "off").lower() == "on")
from .engine import STATUS

app = FastAPI(title="OpenPitch", version="0.1.0",
              description="Open, live football data for the Premier League and UEFA Champions League. "
                          "Modelled on the OpenF1 API: every endpoint is a table, every column is a filter.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])

RESERVED = {"csv", "limit", "offset", "order_by", "fields", "api_key"}
DEFAULT_CAP = 50000
MAX_LIMIT = 500000
FILTER_RE = re.compile(r"^([A-Za-z0-9_]+)(>=|<=|!=|>|<|=)(.*)$", re.S)

_tl = __import__("threading").local()


def ro():
    """One read-only connection per worker thread (WAL lets readers run alongside the ingest writer)."""
    conn = getattr(_tl, "conn", None)
    if conn is None:
        conn = db.connect(readonly=True)
        _tl.conn = conn
    return conn


def jresp(obj, status: int = 200, headers: dict | None = None, request: Request | None = None) -> Response:
    h = dict(headers or {})
    if request is not None:
        h.update(getattr(request.state, "rate", {}) or {})
        auth.record(request, len(obj) if isinstance(obj, list) else 1)
    return Response(orjson.dumps(obj, option=orjson.OPT_NON_STR_KEYS), status_code=status,
                    media_type="application/json", headers=h)


Guard = Depends(auth.guard)
_cat_cache: dict = {"at": 0.0, "data": None}


def parse_query(raw: str) -> list[tuple[str, str, str]]:
    out = []
    for part in raw.split("&"):
        if not part:
            continue
        part = unquote_plus(part)
        m = FILTER_RE.match(part)
        if m:
            out.append((m.group(1), m.group(2), m.group(3)))
        else:
            out.append((part, "=", "true"))
    return out


def coltypes(table: str) -> dict[str, str]:
    return {r[1]: (r[2] or "TEXT").upper() for r in ro().execute(f'PRAGMA table_info("{table}")')}


def coerce(val: str, typ: str):
    v = val.strip()
    if v.lower() in ("true", "false") and typ == "INTEGER":
        return 1 if v.lower() == "true" else 0
    if typ in ("INTEGER", "REAL"):
        try:
            f = float(v)
            return int(f) if f.is_integer() and typ == "INTEGER" else f
        except ValueError:
            return v
    return v


def resolve_match_key(val: str, filters: list) -> list | None:
    comp = next((v for k, op, v in filters if k == "competition" and op == "="), None)
    cw, cp = (" AND competition=?", [comp]) if comp else ("", [])
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    if val == "latest":
        r = db.query(f"SELECT match_key FROM matches WHERE date_start<=?{cw} AND status_state IN ('in','post') "
                     f"ORDER BY date_start DESC, match_key DESC LIMIT 1", (now, *cp), ro())
        return [r[0]["match_key"]] if r else []
    if val == "live":
        return [r["match_key"] for r in db.query(f"SELECT match_key FROM matches WHERE status_state='in'{cw}", tuple(cp), ro())]
    return None


@app.get("/", include_in_schema=False)
def index():
    f = __import__("pathlib").Path(__file__).parent / "static" / "index.html"
    return HTMLResponse(f.read_text(encoding="utf-8") if f.exists() else "<a href='/docs'>API docs</a>")


@app.get("/health", include_in_schema=False)
def health():
    return {"ok": True, "time": db.now_iso()}


@app.get("/v1")
def catalogue(request: Request, client=Guard):
    """Every endpoint with its row count and fields."""
    import time as _t
    if _cat_cache["data"] is not None and _t.monotonic() - _cat_cache["at"] < 60:
        return jresp(_cat_cache["data"], request=request)
    out = []
    conn = ro()
    existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for name, (pk, _, desc) in db.TABLES.items():
        if name not in existing or not served(name):
            continue
        cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{name}")')]
        n = conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
        out.append({"endpoint": f"/v1/{name}", "description": desc, "primary_key": pk, "rows": n,
                    "columns": len(cols), "fields": cols})
    _cat_cache.update(at=_t.monotonic(), data=out)
    return jresp(out, request=request)


@app.get("/v1/status")
def status(request: Request, client=Guard):
    """Ingestion loops, live matches being tracked, per-source health."""
    conn = ro()
    try:
        src = [dict(r) for r in conn.execute(
            "SELECT source, COUNT(*) urls, SUM(status>=400) errors, MAX(fetched_at) last_fetch, CAST(AVG(latency_ms) AS INT) avg_ms "
            "FROM source_log GROUP BY source")]
    except Exception:
        src = []
    return jresp({"engine": STATUS, "sources": src, "auth_mode": auth.MODE, "server_time": db.now_iso()}, request=request)


@app.get("/v1/live")
def live(request: Request, client=Guard):
    """Matches in progress with key events, xG and the latest play."""
    conn = ro()
    ms = db.query("SELECT * FROM matches WHERE status_state='in' ORDER BY date_start", (), conn)
    for m in ms:
        mk = m["match_key"]
        m["key_events"] = db.query("SELECT type, clock_display, team_name, player_name, short_text FROM key_events "
                                   "WHERE match_key=? ORDER BY period, clock_seconds", (mk,), conn)
        m["xg"] = db.query("SELECT team_id, ROUND(SUM(xg),2) xg, COUNT(*) shots FROM shots WHERE match_key=? GROUP BY team_id", (mk,), conn)
        m["plays_ingested"] = db.scalar("SELECT COUNT(*) FROM plays WHERE match_key=?", (mk,), conn)
        m["last_play"] = (db.query("SELECT wallclock, clock_display, type, text FROM plays WHERE match_key=? "
                                   "ORDER BY sequence DESC LIMIT 1", (mk,), conn) or [None])[0]
    return jresp(ms, request=request)


@app.get("/v1/stream")
async def stream(request: Request, topic: str | None = None, match_key: str | None = None,
                 competition: str | None = None, replay: int = 0, client=Guard):
    """SSE. topic = comma list of plays,shots,key_events,commentary,matches,team_stats,player_stats,weather."""
    topics = set(topic.split(",")) if topic else None
    mks = None
    if match_key:
        r = resolve_match_key(match_key, [("competition", "=", competition)] if competition else [])
        mks = set(r) if r is not None else {int(x) for x in match_key.split(",") if x.isdigit()}
    comp_keys = None
    if competition:
        comp_keys = {r["match_key"] for r in db.query("SELECT match_key FROM matches WHERE competition=?", (competition,), ro())}

    def wanted(msg) -> bool:
        if topics and msg["topic"] not in topics:
            return False
        mk = msg["data"].get("match_key")
        if mks is not None and mk not in mks:
            return False
        if comp_keys is not None and mk is not None and mk not in comp_keys:
            return False
        return True

    auth.open_stream(client)
    auth.record(request)
    q = bus.subscribe()

    async def gen():
        try:
            yield "retry: 3000\n\n"
            if replay:
                for msg in list(bus.recent)[-replay:]:
                    if wanted(msg):
                        yield f"event: {msg['topic']}\ndata: {orjson.dumps(msg['data']).decode()}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                if wanted(msg):
                    yield f"event: {msg['topic']}\ndata: {orjson.dumps(msg['data']).decode()}\n\n"
        finally:
            bus.unsubscribe(q)
            auth.close_stream(client)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                                      **(getattr(request.state, "rate", {}) or {})})


SIM_MAX = 200_000
# simulations are CPU-bound: on a small shared server run at most this many at once
_SIM_SLOTS = asyncio.Semaphore(int(os.environ.get("OPENPITCH_SIM_CONCURRENCY", "2")))


@app.get("/v1/simulate")
async def simulate(request: Request, match_key: int | None = None, home: str | None = None, away: str | None = None,
                   n: int = 20000, neutral: bool = False, knockout: bool = False, league: str | None = None,
                   market: bool = True, client=Guard):
    """Monte Carlo forecast. Either match_key (uses venue, leg, live score and the betting market) or
    home + away (team names or ESPN ids; optional neutral, knockout, league slug for home advantage)."""
    from . import history, predict
    n = max(100, min(int(n), SIM_MAX))
    try:
        f = await asyncio.to_thread(predict.current_fit)
        if match_key:
            rows = db.query("SELECT * FROM matches WHERE match_key=?", (match_key,), ro()) or db.query(
                "SELECT match_key, league espn_league, date date_start, home_team_id, away_team_id, neutral, "
                "state status_state, home_goals home_score, away_goals away_score FROM results WHERE match_key=?", (match_key,), ro())
            if not rows:
                raise HTTPException(404, "unknown match_key")
            m = rows[0]
            mkt = None
            slug = predict.match_context(match_key).get("league") or m.get("espn_league")
            if market and slug and m.get("status_state") != "post":
                mkt = await predict.match_market(m, slug)
            async with _SIM_SLOTS:
                res = await asyncio.to_thread(predict.forecast_match, m, mkt, n, f)
            if res is None:
                raise HTTPException(422, "one of the teams has no rating yet")
        else:
            if not (home and away):
                raise HTTPException(400, "give match_key, or home and away")
            h, a = predict.team_id(home, f), predict.team_id(away, f)
            if not (f.has(h) and f.has(a)):
                raise HTTPException(422, "one of the teams has no rating yet")
            grp = league or (f.tleague[f.tix[h]] if f.tleague[f.tix[h]] == f.tleague[f.tix[a]] else "uefa.champions")
            async with _SIM_SLOTS:
                res = await asyncio.to_thread(predict.simulate, f, h, a, n, neutral, grp, knockout)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except KeyError as e:
        raise HTTPException(404, str(e))
    return jresp(res, request=request)


@app.get("/v1/simulate/table")
async def simulate_table(request: Request, competition: str = "epl", season: int | None = None, n: int = 20000, client=Guard):
    """Simulate the rest of a league season: competition = epl | ucl (league phase) | any ESPN league slug in results."""
    from . import predict
    league = {"epl": "eng.1", "ucl": "uefa.champions"}.get(competition, competition)
    n = max(100, min(int(n), 100_000))
    try:
        f = await asyncio.to_thread(predict.current_fit)
        async with _SIM_SLOTS:
            res = await asyncio.to_thread(predict.simulate_table, f, league, season, n)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return jresp(res, request=request)


@app.get("/v1/model")
def model_info(request: Request, client=Guard):
    """Current fit summary, settings and the latest walk-forward backtest against the betting market."""
    conn = ro()
    params = {r["name"]: json.loads(r["value"]) for r in db.query("SELECT name, value FROM model_params", (), conn) if r.get("value")}
    run = db.scalar("SELECT MAX(run_id) FROM backtest", (), conn)
    bt = db.query("SELECT * FROM backtest WHERE run_id=? ORDER BY scope", (run,), conn) if run else []
    from . import picks
    best = picks.record(conn)
    return jresp({"fit": params.get("fit"), "settings": params.get("settings"), "backtest_run": run, "backtest": bt,
                  "totals_backtest": params.get("totals_backtest"), "top_pick_record": best,
                  "market_benchmark": "Archived 1X2 selected by match (see results.mkt_source). ESPN draw prices can lack quote timestamps.",
                  "period_convention": "New runs use [start,end) in UTC."}, request=request)


@app.get("/v1/{table}")
def table_query(table: str, request: Request, client=Guard):
    """Query any table. Filters: field=value, field>=value, field<value, field!=value, field=null;
    options: csv=true, order_by=-field, limit, offset, fields=a,b. See /v1 for tables and fields."""
    if not served(table):
        raise HTTPException(404, f"unknown endpoint /v1/{table}; see /v1 for the catalogue")
    types = coltypes(table)
    if not types:
        return jresp([])
    filters = parse_query(request.url.query)
    where, params = [], []
    opts = {}
    for k, op, v in filters:
        if k in RESERVED:
            opts[k] = v
            continue
        if k not in types:
            raise HTTPException(400, f"unknown field '{k}' for /v1/{table}")
        if k == "match_key" and op == "=" and v in ("latest", "live"):
            keys = resolve_match_key(v, filters)
            if not keys:
                return jresp([])
            where.append(f'"match_key" IN ({",".join("?" * len(keys))})')
            params.extend(keys)
            continue
        if op == "=" and "," in v and types[k] in ("INTEGER", "REAL"):
            vals = [coerce(x, types[k]) for x in v.split(",")]
            where.append(f'"{k}" IN ({",".join("?" * len(vals))})')
            params.extend(vals)
            continue
        if v.lower() == "null" and op in ("=", "!="):
            where.append(f'"{k}" IS {"NOT " if op == "!=" else ""}NULL')
            continue
        where.append(f'"{k}" {op} ?')
        params.append(coerce(v, types[k]))
    fields = "*"
    if opts.get("fields"):
        fl = [f for f in opts["fields"].split(",") if f in types]
        if fl:
            fields = ", ".join(f'"{f}"' for f in fl)
    sql = f'SELECT {fields} FROM "{table}"'
    if where:
        sql += " WHERE " + " AND ".join(where)
    pk = db.TABLES[table][0]
    if opts.get("order_by"):
        ob = []
        for f in opts["order_by"].split(","):
            desc = f.startswith("-")
            f = f.lstrip("-+")
            if f in types:
                ob.append(f'"{f}" {"DESC" if desc else "ASC"}')
        if ob:
            sql += " ORDER BY " + ", ".join(ob)
    else:
        if "sequence" in types and table in ("plays", "shots"):
            sql += ' ORDER BY "match_key", "sequence"'
        elif "captured_at" in types:
            sql += ' ORDER BY "captured_at"'
        elif "date_start" in types:
            sql += ' ORDER BY "date_start"'
    limit = None
    try:
        limit = min(int(opts["limit"]), MAX_LIMIT) if "limit" in opts else None
    except ValueError:
        raise HTTPException(400, "limit must be an integer")
    truncated = False
    if limit is None:
        limit = DEFAULT_CAP + 1
        truncated = None
    sql += " LIMIT ?"
    params.append(limit)
    if opts.get("offset", "").isdigit():
        sql += " OFFSET ?"
        params.append(int(opts["offset"]))
    rows = [dict(r) for r in ro().execute(sql, params)]
    headers = {}
    if truncated is None and len(rows) > DEFAULT_CAP:
        rows = rows[:DEFAULT_CAP]
        headers["X-Truncated"] = f"true; capped at {DEFAULT_CAP} rows, add filters or limit/offset"
    if opts.get("csv", "").lower() == "true":
        buf = io.StringIO()
        if rows:
            w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        auth.record(request, len(rows))
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={**headers, **(getattr(request.state, "rate", {}) or {})})
    return jresp(rows, headers=headers, request=request)
