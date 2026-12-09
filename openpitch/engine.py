"""Ingestion engine: discovery, live polling, finalisation and backfill."""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import time
from datetime import datetime, timedelta, timezone

from . import books, bus, db, footballdata, history, linker, predict
from .config import COMPETITIONS, HOT_AFTER_FULLTIME, HOT_BEFORE_KICKOFF, POLL
from .sources import espn, fpl, pl, uefa, weather

log = logging.getLogger("openpitch.engine")

STATUS = {"started_at": None, "loops": {}, "last_errors": []}
MIN_FREE_GB = float(os.environ.get("OPENPITCH_MIN_FREE_GB", "10"))   # the deep backfill stops below this


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def current_season(comp: str, d: datetime | None = None) -> int:
    d = d or utcnow()
    return d.year if d.month >= COMPETITIONS[comp]["season_start_month"] else d.year - 1


def _err(where: str, e: Exception):
    log.exception("%s failed", where)
    STATUS["last_errors"] = (STATUS["last_errors"] + [{"at": db.now_iso(), "where": where, "error": repr(e)[:300]}])[-25:]


class Engine:
    def __init__(self, competitions: list[str] | None = None):
        self.comps = competitions or list(COMPETITIONS)
        self._last: dict[tuple, float] = {}
        self._inflight: set[tuple] = set()
        self._fit_seen = None

    def due(self, key: tuple, every: float) -> bool:
        now = time.monotonic()
        if now - self._last.get(key, 0) >= every:
            self._last[key] = now
            return True
        return False

    # ------------------------------------------------------------ discovery
    async def discover(self):
        now = utcnow()
        days = [(now + timedelta(days=i)).strftime("%Y%m%d") for i in range(-1, 3)]
        db.upsert("competitions", [{"competition": c, **{k: v for k, v in COMPETITIONS[c].items() if k != "season_start_month"}} for c in self.comps])
        for comp in self.comps:
            try:
                await espn.scoreboard(comp, days)
                if COMPETITIONS[comp].get("uefa_competition_id"):
                    await uefa.fixtures(comp, (now - timedelta(days=1)).date().isoformat(), (now + timedelta(days=2)).date().isoformat())
                if COMPETITIONS[comp].get("fpl") and self.due(("fpl_fixtures",), 1800):
                    await fpl.bootstrap(force=True)
                    await fpl.fixtures()
                if COMPETITIONS[comp].get("pl_comp_id") and self.due(("pl_fixtures",), 3600):
                    await pl.fixtures(current_season(comp))
            except Exception as e:
                _err(f"discover:{comp}", e)

    def hot_matches(self) -> list[dict]:
        now = utcnow()
        lo = (now - timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M")
        hi = (now + timedelta(seconds=HOT_BEFORE_KICKOFF)).strftime("%Y-%m-%dT%H:%MZ")
        rows = db.query("SELECT * FROM matches WHERE date_start BETWEEN ? AND ? AND competition IN (%s)" % ",".join("?" * len(self.comps)),
                        (lo, hi, *self.comps))
        hot = []
        for m in rows:
            state = m.get("status_state")
            if state == "in":
                hot.append(m)
            elif state == "pre":
                hot.append(m)
            elif state == "post" and not m.get("finalized_at"):
                try:
                    if m.get("last_play_wallclock"):
                        ended = linker.parse_ts(m["last_play_wallclock"])
                    else:  # postponed / no play-by-play: assume ~115 min after kickoff
                        ended = linker.parse_ts(m["date_start"]) + timedelta(minutes=115)
                    age = (now - ended).total_seconds()
                except (ValueError, TypeError):
                    age = HOT_AFTER_FULLTIME + 1
                m["_post_age"] = age
                hot.append(m)
        return hot

    # ------------------------------------------------------------ per match
    async def poll_match(self, m: dict):
        mk, comp = m["match_key"], m["competition"]
        key = ("match", mk)
        if key in self._inflight:
            return
        self._inflight.add(key)
        try:
            state = m.get("status_state")
            live = state == "in"
            if state == "pre":
                # lineups are published ~1h before kickoff
                if self.due(("pre", mk), 120):
                    await espn.summary(comp, mk)
                    await self._uefa(m, team=False, players=False, lineup=True)
                    if self.due(("wx", mk), POLL["weather"]):
                        await weather.sample_live(mk)
                return
            if state == "post" and m.get("_post_age", 0) > HOT_AFTER_FULLTIME:
                await self.finalize(m)
                return
            every = POLL["live_summary"] if live else 60
            if self.due(("summary", mk), every):
                fresh = await espn.summary(comp, mk, live=live)
                if fresh:
                    m.update(fresh)
                await espn.plays(comp, mk, live=live)
            clock = m.get("clock_seconds")
            await self._uefa(m, live=live, clock=clock)
            if m.get("pl_fixture_id") and self.due(("pl", mk), POLL["pl_stats"]):
                await pl.match_stats(mk, m["pl_fixture_id"], live=live, clock=clock)
            if comp == "epl" and m.get("fpl_event") and self.due(("fpl", m["fpl_event"]), POLL["fpl_live"]):
                await fpl.live(int(m["fpl_event"]), live_flag=live)
            if self.due(("wx", mk), POLL["weather"]):
                await weather.sample_live(mk)
        except Exception as e:
            _err(f"poll_match:{mk}", e)
        finally:
            self._inflight.discard(key)

    async def _uefa(self, m: dict, live: bool = False, clock=None, team=True, players=True, lineup=True):
        uid = m.get("uefa_match_id")
        if not uid:
            return
        mk = m["match_key"]
        if lineup and self.due(("uefa_lu", mk), POLL["uefa_team"]):
            await uefa.match_detail(mk, uid)
            await uefa.lineups(mk, uid)
        if team and self.due(("uefa_team", mk), POLL["uefa_team"]):
            await uefa.team_stats(mk, uid, live=live, clock=clock)
        if players and self.due(("uefa_player", mk), POLL["uefa_player"]):
            await uefa.player_stats(mk, uid, live=live, clock=clock)

    async def finalize(self, m: dict):
        """Full, non-incremental pull of a finished match from every source."""
        mk, comp = m["match_key"], m["competition"]
        try:
            await espn.summary(comp, mk)
            await espn.plays(comp, mk, live=False)
            uid = m.get("uefa_match_id")
            if uid:
                await uefa.match_detail(mk, uid)
                await uefa.lineups(mk, uid)
                await uefa.team_stats(mk, uid)
                await uefa.player_stats(mk, uid)
            if m.get("pl_fixture_id"):
                await pl.match_stats(mk, m["pl_fixture_id"])
            if not db.scalar("SELECT COUNT(*) FROM weather WHERE match_key=?", (mk,)):
                await weather.backfill(mk)
            db.upsert("matches", [{"match_key": mk, "finalized_at": db.now_iso()}])
            log.info("finalized %s %s", mk, m.get("name") or "")
        except Exception as e:
            _err(f"finalize:{mk}", e)

    # ------------------------------------------------------------ loops
    async def _loop(self, name: str, every: float, fn):
        STATUS["loops"][name] = {"every_s": every, "runs": 0}
        while True:
            t0 = time.monotonic()
            try:
                await fn()
                STATUS["loops"][name].update(last_ok=db.now_iso(), runs=STATUS["loops"][name]["runs"] + 1,
                                             last_ms=int((time.monotonic() - t0) * 1000))
            except asyncio.CancelledError:
                raise
            except Exception as e:
                _err(name, e)
            await asyncio.sleep(max(1.0, every - (time.monotonic() - t0)))

    async def live_tick(self):
        hot = self.hot_matches()
        STATUS["hot_matches"] = [{"match_key": m["match_key"], "name": m.get("name"), "state": m.get("status_state"),
                                  "clock": m.get("clock_display")} for m in hot]
        await asyncio.gather(*(self.poll_match(m) for m in hot))
        # flip pre -> in quickly around kickoff: refresh scoreboard often while anything is hot
        if hot and self.due(("sb_hot",), 30):
            now = utcnow()
            d = now.strftime("%Y%m%d")
            for comp in {m["competition"] for m in hot}:
                await espn.scoreboard(comp, d)

    async def slow_tick(self):
        for comp in self.comps:
            if self.due(("standings", comp), POLL["standings"]):
                await espn.standings(comp)
            if COMPETITIONS[comp].get("fpl") and self.due(("fpl_boot",), 1800):
                await fpl.bootstrap(force=True)
            if self.due(("squads", comp), POLL["daily"]):
                await self.squads(comp)

    async def squads(self, comp: str):
        season = current_season(comp)
        teams = {r["t"] for r in db.query(
            "SELECT home_team_id t FROM matches WHERE competition=? AND season=? UNION SELECT away_team_id FROM matches WHERE competition=? AND season=?",
            (comp, season, comp, season)) if r["t"]}
        sem = asyncio.Semaphore(4)

        async def one(t):
            async with sem:
                await espn.squad(comp, t, season)
        await asyncio.gather(*(one(t) for t in teams))

    async def run(self):
        STATUS["started_at"] = db.now_iso()
        await self.discover()
        await asyncio.gather(
            self._loop("discovery", POLL["discovery"], self.discover),
            self._loop("live", min(POLL["live_summary"], 5), self.live_tick),
            self._loop("slow", 60, self.slow_tick),
            self._loop("fast", 5, self.fast_tick),
            self._loop("history", 900, self.history_tick),
            self._loop("deep_history", 30, self.deep_tick),
            self._loop("model", 600, self.model_tick),
            self._loop("in_play_model", 15, self.inplay_tick),
        )

    # ------------------------------------------------------------ history (runs beside the live loops)
    async def history_tick(self):
        """New results for every league (this + last month), future fixtures every 6 h, closing odds."""
        now = utcnow()
        prev = (now.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
        await history.crawl_results(prev, concurrency=4, ahead=9 if self.due(("hist_future",), 6 * 3600) else 0)
        await history.crawl_odds(concurrency=4, budget=300)
        await history.crawl_regulation_scores(budget=30)
        if self.due(("football_data",), 24 * 3600):     # this season's football-data.co.uk files, once a day
            try:
                await footballdata.run(log_fn=log.info)
            except Exception as e:
                _err("football_data", e)

    async def discover_season(self, comp: str, s: int):
        start_month = COMPETITIONS[comp]["season_start_month"]
        months = [f"{s + (m - 1) // 12}{(m - 1) % 12 + 1:02d}" for m in range(start_month, 12 + 8)]
        await espn.scoreboard(comp, months)
        if COMPETITIONS[comp].get("uefa_competition_id"):
            await uefa.fixtures(comp, f"{s}-{start_month:02d}-01", f"{s + 1}-07-31")
        if COMPETITIONS[comp].get("pl_comp_id"):
            try:
                await pl.fixtures(s)
            except Exception as e:  # older Premier League seasons are best-effort
                _err(f"pl_fixtures:{s}", e)
        await espn.standings(comp, s)

    async def deep_tick(self, per_tick: int = 2):
        """Full detail (lineups, play-by-play, tracking, weather) for past EPL / UCL seasons, newest first.
        Pauses while any match is live so the live feeds keep every upstream slot."""
        free_gb = shutil.disk_usage(db.DB_PATH.parent).free / 1e9
        if free_gb < MIN_FREE_GB:                       # full detail is ~1 GB per UCL season: never fill the disk
            if self.due(("deep_disk_warn",), 3600):
                log.warning("Deep backfill paused: %.1f GB free, below the %.0f GB floor", free_gb, MIN_FREE_GB)
            STATUS["deep_backfill"] = {"paused": True, "free_gb": round(free_gb, 1), "min_free_gb": MIN_FREE_GB}
            return
        STATUS["deep_backfill"] = {"paused": False, "free_gb": round(free_gb, 1), "min_free_gb": MIN_FREE_GB}
        if db.scalar("SELECT COUNT(*) FROM matches WHERE status_state='in'"):
            return
        done = history._done("deep_season")
        for comp in self.comps:
            for s in range(current_season(comp) - 1, history.DEEP_FROM_SEASON - 1, -1):
                if f"{comp}:{s}" not in done:
                    await self.discover_season(comp, s)
                    history._mark("deep_season", f"{comp}:{s}", db.scalar(
                        "SELECT COUNT(*) FROM matches WHERE competition=? AND season=?", (comp, s)) or 0)
                    return
        cur = min(current_season(c) for c in self.comps)
        todo = db.query("SELECT * FROM matches WHERE status_state='post' AND finalized_at IS NULL AND season>=? AND season<? "
                        "AND competition IN (%s) ORDER BY date_start DESC LIMIT ?" % ",".join("?" * len(self.comps)),
                        (history.DEEP_FROM_SEASON, cur, *self.comps, per_tick))
        await asyncio.gather(*(self.finalize(m) for m in todo))

    # ------------------------------------------------------------ forecasts
    def _store_prediction(self, m: dict, res: dict):
        row = predict.prediction_row(m, res)
        db.upsert("predictions", [row], merge=False)
        lite = {k: v for k, v in row.items() if k != "detail"}
        db.upsert("predictions_history", [{**lite, "captured_at": row["issued_at"]}], merge=False)
        bus.publish("predictions", [lite])
        rows = predict.market_rows(m, res)
        if rows:
            with db.writer() as conn:
                conn.execute("DELETE FROM market_probs WHERE match_key=?", (m["match_key"],))
            db.upsert("market_probs", rows, merge=False)
            bus.publish("market_probs", rows)

    async def _store_best_bets(self, m: dict, res: dict, slug: str):
        """Pre-match bookmaker prices for the match, and the selections our probabilities price above them."""
        try:
            prices = await books.fetch(m, slug)
        except Exception as exc:                      # a missing price feed never stops the forecasts
            log.info("Book prices unavailable for %s: %s", m["match_key"], exc)
            return
        if not prices:
            return
        books.store(m["match_key"], prices)
        picks = books.best_bets(res, prices)
        ctx = {"match_key": m["match_key"], "date_start": m.get("date_start"), "competition": m.get("competition"),
               "home_team": res["home"]["name"], "away_team": res["away"]["name"], "issued_at": db.now_iso()}
        with db.writer() as conn:
            conn.execute("DELETE FROM best_bets WHERE match_key=?", (m["match_key"],))
        if picks:
            rows = [{**ctx, **b, "rank": i + 1} for i, b in enumerate(picks)]
            db.upsert("best_bets", rows, merge=False)
            bus.publish("best_bets", rows)

    async def model_tick(self):
        """Refit when new results land; 20,000-run forecasts for every match in the next 8 days."""
        await asyncio.to_thread(books.settle)
        f = await asyncio.to_thread(predict.current_fit)
        if f is not self._fit_seen:
            await asyncio.to_thread(predict.store_ratings, f)
            self._fit_seen = f
        now = utcnow()
        ms = db.query("SELECT * FROM matches WHERE status_state='pre' AND date_start BETWEEN ? AND ? AND competition IN (%s) "
                      "ORDER BY date_start" % ",".join("?" * len(self.comps)),
                      (now.strftime("%Y-%m-%dT%H:%M"), (now + timedelta(days=8)).strftime("%Y-%m-%dT%H:%M"), *self.comps))
        for m in ms:
            slug = m.get("espn_league") or COMPETITIONS[m["competition"]]["espn_slug"]
            market = await predict.match_market(m, slug)
            try:
                res = await asyncio.to_thread(predict.forecast_match, m, market, 20000, f, m["match_key"])
            except ValueError as exc:
                log.info("Forecast skipped for %s: %s", m["match_key"], exc)
                continue
            if res:
                self._store_prediction(m, res)
                await self._store_best_bets(m, res, slug)

    async def inplay_tick(self):
        """In-play win probabilities from the live score, minute and red cards, every 15 s."""
        live = db.query("SELECT * FROM matches WHERE status_state='in' AND competition IN (%s)" % ",".join("?" * len(self.comps)),
                        tuple(self.comps))
        if not live:
            return
        f = await asyncio.to_thread(predict.current_fit)
        for m in live:
            if (m.get("period") or 0) > 2 or m.get("clock_seconds") is None:
                continue
            slug = m.get("espn_league") or COMPETITIONS[m["competition"]]["espn_slug"]
            market = await predict.match_market(m, slug)
            try:
                res = await asyncio.to_thread(predict.forecast_match, m, market, 20000, f, m["match_key"])
            except ValueError as exc:
                log.info("Forecast skipped for %s: %s", m["match_key"], exc)
                continue
            if res:
                self._store_prediction(m, res)

    async def fast_tick(self):
        """Score + clock every 5 s from the quickest official feed for each competition."""
        live = [m for m in self.hot_matches() if m.get("status_state") == "in"]
        if not live:
            return
        jobs = []
        if any(m.get("uefa_match_id") for m in live):
            jobs.append(uefa.livescore())
        jobs += [pl.live_fixture(m["match_key"], m["pl_fixture_id"]) for m in live if m.get("pl_fixture_id")]
        await asyncio.gather(*jobs)

    # ------------------------------------------------------------ backfill
    async def backfill(self, season: int | None = None, concurrency: int = 4, limit: int | None = None,
                       include_uefa_players: bool = True):
        for comp in self.comps:
            s = season or current_season(comp)
            start_month = COMPETITIONS[comp]["season_start_month"]
            months = [f"{s + (m - 1) // 12}{(m - 1) % 12 + 1:02d}" for m in range(start_month, 12 + 8)]
            log.info("backfill %s season %s (%s..%s)", comp, s, months[0], months[-1])
            await self.discover_season(comp, s)
            if COMPETITIONS[comp].get("fpl") and s == current_season(comp):
                await fpl.bootstrap(force=True)
                await fpl.fixtures()
            todo = db.query("SELECT * FROM matches WHERE competition=? AND season=? AND status_state='post' AND finalized_at IS NULL "
                            "ORDER BY date_start DESC", (comp, s)) if "finalized_at" in db.table_columns(db.writer(), "matches") else \
                db.query("SELECT * FROM matches WHERE competition=? AND season=? AND status_state='post' ORDER BY date_start DESC", (comp, s))
            if limit:
                todo = todo[:limit]
            log.info("%s: %d finished matches to pull", comp, len(todo))
            sem = asyncio.Semaphore(concurrency)
            done = 0

            async def one(m):
                nonlocal done
                async with sem:
                    await self.finalize(m)
                    done += 1
                    if done % 10 == 0:
                        log.info("%s: %d/%d", comp, done, len(todo))
            await asyncio.gather(*(one(m) for m in todo))
            if COMPETITIONS[comp].get("fpl") and s == current_season(comp):
                boot = await fpl.bootstrap()
                cur = fpl.current_event(boot) if boot else None
                for ev in range(1, (cur or 0) + 1):
                    await fpl.live(ev, live_flag=False)
            await self.squads(comp)
