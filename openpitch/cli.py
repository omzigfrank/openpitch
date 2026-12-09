"""openpitch command line.

  python -m openpitch serve      API + live ingestion in one process (default http://127.0.0.1:8787)
  python -m openpitch ingest     live ingestion only
  python -m openpitch backfill   pull every finished match of the current season (or --season 2025)
  python -m openpitch once       one discovery + one live tick, then exit (smoke test)
  python -m openpitch history    crawl multi-season results + closing odds for ~35 leagues (resumable)
  python -m openpitch odds-history  football-data.co.uk closing prices since 2012-13, linked onto results
  python -m openpitch fit        refit team ratings now
  python -m openpitch backtest   walk-forward test of the model vs the betting market (--tune to search settings)
  python -m openpitch simulate "Arsenal" "Chelsea" [--n 20000] [--neutral]   or   simulate --match-key 760123
  python -m openpitch table epl [--n 20000]   simulate the rest of a league season (epl | ucl league phase)
  python -m openpitch keys create --name "Alice" [--contact a@b.c] [--rpm 120] [--daily 50000] [--streams 3]
  python -m openpitch keys list | keys revoke op_XXXXXXXX
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
from contextlib import asynccontextmanager

from . import db, net
from .engine import Engine


def _logging(verbose: bool):
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="openpitch")
    ap.add_argument("command", choices=["serve", "ingest", "backfill", "once", "keys", "history", "odds-history", "fit", "backtest", "simulate", "table"])
    ap.add_argument("action", nargs="?", help="keys: create | list | revoke")
    ap.add_argument("target", nargs="?", help="keys revoke: key prefix (op_XXXXXXXX)")
    ap.add_argument("--auth", choices=["off", "open", "keys"], help="serve: access mode (default $OPENPITCH_AUTH or off)")
    ap.add_argument("--name"); ap.add_argument("--contact"); ap.add_argument("--note")
    ap.add_argument("--rpm", type=int); ap.add_argument("--daily", type=int); ap.add_argument("--streams", type=int)
    ap.add_argument("--host", default=os.environ.get("OPENPITCH_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("OPENPITCH_PORT", "8787")))
    ap.add_argument("--comp", action="append", choices=["epl", "ucl"], help="limit to a competition (repeatable)")
    ap.add_argument("--season", type=int, help="ESPN season year, e.g. 2026 for 2026-27")
    ap.add_argument("--limit", type=int, help="backfill at most N matches per competition")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--no-engine", action="store_true", help="serve the API without live ingestion")
    ap.add_argument("--from", dest="from_month", help="history: first month YYYY-MM (default 2001-07); backtest: first month tested (default 2023-08)")
    ap.add_argument("--step", type=int, help="backtest: refit every N days (default 7)")
    ap.add_argument("--no-odds", action="store_true", help="history: skip the closing-odds crawl")
    ap.add_argument("--n", type=int, default=20000, help="simulate / table: number of Monte Carlo runs")
    ap.add_argument("--match-key", type=int, help="simulate: an ESPN match key")
    ap.add_argument("--neutral", action="store_true", help="simulate: neutral venue")
    ap.add_argument("--knockout", action="store_true", help="simulate: extra time + penalties if level")
    ap.add_argument("--tune", action="store_true", help="backtest: grid-search the model settings first")
    ap.add_argument("--tune-alpha", action="store_true", help="backtest: re-pick only the model/market weight")
    ap.add_argument("--json", action="store_true", help="simulate / table: print JSON")
    ap.add_argument("--markets", action="store_true", help="simulate: print every market (spread, totals, corners, scorers...)")
    ap.add_argument("--corners", action="store_true", help="backtest: walk-forward test of the corners model")
    ap.add_argument("--totals", action="store_true", help="backtest: P(over the main goal line) vs the closing totals market")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    _logging(a.verbose)
    if a.auth:
        os.environ["OPENPITCH_AUTH"] = a.auth  # must be set before openpitch.auth is imported
    db.init()  # create the database + every table before readers open it
    from . import auth
    auth.init()
    eng = Engine(a.comp)

    if a.command == "keys":
        _keys(a, auth)
        return

    if a.command == "serve":
        import uvicorn
        from .api import app

        @asynccontextmanager
        async def lifespan(_app):
            task = None if a.no_engine else asyncio.create_task(eng.run())
            flusher = asyncio.create_task(auth.flush_loop())
            logging.getLogger("openpitch").info("serving on http://%s:%s (auth=%s)", a.host, a.port, auth.MODE)
            yield
            flusher.cancel()
            auth.flush()
            if task:
                task.cancel()
            await net.close()
        app.router.lifespan_context = lifespan
        uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
    elif a.command == "ingest":
        asyncio.run(_wrap(eng.run()))
    elif a.command == "backfill":
        asyncio.run(_wrap(eng.backfill(season=a.season, concurrency=a.concurrency, limit=a.limit)))
    elif a.command == "history":
        from . import history
        asyncio.run(_wrap(history.run_all(a.from_month or history.HISTORY_FROM, concurrency=max(a.concurrency, 6),
                                          odds=not a.no_odds)))
    elif a.command == "odds-history":
        from . import footballdata
        asyncio.run(_wrap(footballdata.run()))
    elif a.command in ("fit", "backtest", "simulate", "table"):
        from . import predict
        predict.cli(a)
    elif a.command == "once":
        async def once():
            await eng.discover()
            await eng.live_tick()
            await eng.slow_tick()
        asyncio.run(_wrap(once()))


def _keys(a, auth):
    if a.action == "create":
        if not a.name:
            raise SystemExit("keys create needs --name")
        key = auth.create_key(a.name, a.contact, a.rpm, a.daily, a.streams, a.note)
        print(f"API key for {a.name} (shown once, store it now):")
        print(key)
    elif a.action == "list":
        rows = auth.list_keys()
        if not rows:
            print("no keys")
        for r in rows:
            state = "REVOKED" if r["revoked_at"] else "active"
            print(f"{r['prefix']}  {state:7}  {r['name']!s:24} rpm={r['rpm']} daily={r['daily_quota']} "
                  f"streams={r['max_streams']} requests={r['requests_total']} last={r['last_used'] or '-'}")
    elif a.action == "revoke":
        if not a.target:
            raise SystemExit("keys revoke needs the key prefix, e.g. op_AbCdEfGh")
        print("revoked" if auth.revoke_key(a.target) else "no active key with that prefix")
    else:
        raise SystemExit("keys needs an action: create | list | revoke")


async def _wrap(coro):
    try:
        await coro
    finally:
        await net.close()


if __name__ == "__main__":
    main()
