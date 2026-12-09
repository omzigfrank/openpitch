"""Betting-market probabilities, every one settled on the same simulated matches.

`predict.simulate` draws n full-time scores. This module turns each of those runs into a whole match
story and settles every market on it:

  * goal times: each goal gets a minute on a 95-minute clock whose scoring intensity rises through
    the match (the same curve the in-play model uses), so half-time scores, the first team to score
    and "2 up" (a side leading by two at any point) come from the order of goals in each run;
  * scorers and assisters: each goal goes to a player in proportion to his expected goals per
    appearance (for assists, key passes per appearance) in recent matches with play-by-play, shrunk
    toward the average for his position and weighted by how often he plays (or, once the line-up is
    out, whether he starts); about 3% of goals are own goals and about 60% of the rest are assisted,
    both measured from our own data;
  * corners: a second rating model of the same form as the goals model, fitted on corners won, with
    negative-binomial over-dispersion measured from the residuals.

So the probabilities of every market add up the way the real ones must (the 1X2 is the sum of the
correct scores, BTTS-yes is consistent with both team totals, and so on). In play, goals already
scored (with their real scorer and minute) are fixed and only the rest of the match is simulated.

Settlement follows the usual rules: whole-number spread and total lines refund on a tie (push),
quarter lines are split into two half-stakes, "winner (push if tied)" is draw-no-bet, "2 up" pays a
side that ever leads by two even if the result changes, player markets ignore own goals.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np

from . import db

log = logging.getLogger("openpitch.markets")

LENGTH = 95.0          # match clock incl. stoppage time
HALF = 47.0            # end of the first half on that clock
K_INTENSITY = 0.35     # scoring rate rises ~35% from kick-off to the 90th minute (predict.remaining_fraction)
SPREAD_LINES = np.arange(-3.5, 3.51, 0.25)
TOTAL_LINES = np.arange(0.5, 6.51, 0.25)
TEAM_TOTAL_LINES = (0.5, 1.5, 2.5, 3.5)
CORNER_LINES = np.arange(6.5, 14.51, 0.5)
TEAM_CORNER_LINES = np.arange(1.5, 8.51, 1.0)
CS_MAX = 5


# ====================================================================== helpers
def _line_txt(x: float) -> str:
    return f"{x:+g}"


def row(market: str, selection: str, p: float, side: str | None = None, line: float | None = None, push: float = 0.0,
        half_win: float = 0.0, half_loss: float = 0.0, player_id: int | None = None, team_id: int | None = None) -> dict:
    """One market selection. p = chance the bet wins in full; push = stake returned; half_win / half_loss for
    quarter lines. The chance the bet loses is 1 - p - push - half_win - half_loss."""
    p, push, half_win, half_loss = (float(max(x, 0.0)) for x in (p, push, half_win, half_loss))
    return {"market": market, "selection": selection, "side": side, "line": None if line is None else float(line),
            "player_id": player_id, "team_id": team_id, "p": round(p, 5), "push": round(push, 5),
            "half_win": round(half_win, 5), "half_loss": round(half_loss, 5)}


def asian(values: np.ndarray, probs: np.ndarray, line: float) -> tuple[float, float, float, float]:
    """Settle `value + line > 0` over a discrete distribution. Returns (win, half_win, push, half_loss)."""
    q = round(line * 4)
    halves = (line - 0.25, line + 0.25) if q % 2 else (line, line)
    s = np.sign(values + halves[0]) + np.sign(values + halves[1])
    return (float(probs[s == 2].sum()), float(probs[s == 1].sum()), float(probs[s == 0].sum()), float(probs[s == -1].sum()))


def _dist(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = int(x.min())
    cnt = np.bincount(x - lo)
    vals = np.arange(lo, lo + len(cnt))
    return vals.astype(float), cnt / cnt.sum()


def goal_times(rng, lo: np.ndarray) -> np.ndarray:
    """A time on [lo, 95] for each goal, intensity proportional to 1 + k t / 90 (inverse CDF)."""
    a = K_INTENSITY / 180.0
    c = lambda t: t + a * t * t
    target = c(lo) + rng.random(len(lo)) * (c(LENGTH) - c(lo))
    return (-1 + np.sqrt(1 + 4 * a * target)) / (2 * a)


def clock_time(minute: float, period: int | None) -> float:
    """Map a broadcast clock (period, minutes) onto the 95-minute model clock."""
    if (period or 1) <= 1:
        return min(max(minute, 0.0), HALF - 0.1)
    return min(max(minute + 2.0, HALF), LENGTH)


# ====================================================================== constants from data
_rates: dict | None = None


def goal_rates() -> dict:
    """Own-goal share and the assisted share of other goals, from our play-by-play."""
    global _rates
    if _rates is None:
        r = db.query("SELECT COUNT(*) n, SUM(own_goal) og, SUM(player2_id IS NOT NULL AND COALESCE(own_goal,0)=0) ast "
                     "FROM shots WHERE scoring_play=1 AND COALESCE(shootout,0)=0")
        n, og, ast = ((r[0]["n"] or 0), (r[0]["og"] or 0), (r[0]["ast"] or 0)) if r else (0, 0, 0)
        _rates = {"own_goal": og / n if n > 200 else 0.03,
                  "assisted": ast / (n - og) if n - og > 200 else 0.6, "goals_seen": n}
    return _rates


# ====================================================================== players
_share_cache: dict = {}


def _shares(team: int, days: int) -> dict:
    """A team's recent finished matches with play-by-play: xG and key passes (incl. assists) by player,
    each player's appearances (starts + a third per substitute appearance) and the match count. Cached 10 min."""
    hit = _share_cache.get((team, days))
    if hit and time.time() - hit[0] < 600:
        return hit[1]
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    keys = [r["match_key"] for r in db.query(
        "SELECT match_key FROM matches WHERE status_state='post' AND date_start>=? AND (home_team_id=? OR away_team_id=?)",
        (since, team, team))]
    out = {"g": {}, "a": {}, "e": {}, "n": 0}
    if keys:
        q = ",".join("?" * len(keys))
        shot_rows = db.query(
            f"SELECT player_id, SUM(xg) xg, COUNT(DISTINCT match_key) apps FROM shots WHERE match_key IN ({q}) AND team_id=? "
            "AND xg IS NOT NULL AND COALESCE(own_goal,0)=0 AND COALESCE(shootout,0)=0 AND player_id IS NOT NULL GROUP BY player_id",
            (*keys, team))
        out["g"] = {r["player_id"]: r["xg"] for r in shot_rows}
        out["a"] = {r["player_id"]: float(r["n"]) for r in db.query(
            f"SELECT player_id, COUNT(*) n FROM plays WHERE match_key IN ({q}) AND team_id=? "
            "AND type IN ('Assists Shot','Assist') AND player_id IS NOT NULL GROUP BY player_id", (*keys, team))}
        out["n"] = int(db.scalar(f"SELECT COUNT(DISTINCT match_key) FROM shots WHERE match_key IN ({q}) AND team_id=?",
                                 (*keys, team)) or 0)
        e = {r["player_id"]: float(r["starts"] or 0) + 0.33 * float(r["subs"] or 0) for r in db.query(
            f"SELECT player_id, SUM(starter=1) starts, SUM(starter=0 AND subbed_in=1) subs FROM lineups "
            f"WHERE match_key IN ({q}) AND team_id=? GROUP BY player_id", (*keys, team))}
        for r in shot_rows:                         # line-ups missing for some matches: at least the matches he shot in
            e[r["player_id"]] = max(e.get(r["player_id"], 0.0), float(r["apps"]))
        out["e"] = {p: v for p, v in e.items() if v > 0}
    _share_cache[(team, days)] = (time.time(), out)
    return out


PRIOR_APPS = 3.0        # a player's scoring and creating rates start from his position's average, worth 3 appearances
_pos_prior: dict | None = None


def position_priors() -> dict:
    """Average share of a team's xG and key passes taken by a starter in each position, from every
    line-up we have with play-by-play. {position: (xg_share, key_pass_share)}."""
    global _pos_prior
    if _pos_prior is None:
        rows = db.query(
            "WITH st AS (SELECT match_key, team_id, player_id, position_abbr pos FROM lineups WHERE starter=1 "
            "  AND position_abbr IS NOT NULL AND position_abbr!='SUB'), "
            "x AS (SELECT match_key, team_id, player_id, SUM(xg) xg FROM shots WHERE xg IS NOT NULL AND COALESCE(own_goal,0)=0 "
            "  AND COALESCE(shootout,0)=0 GROUP BY 1,2,3), tx AS (SELECT match_key, team_id, SUM(xg) xg FROM x GROUP BY 1,2), "
            "kp AS (SELECT match_key, team_id, player_id, COUNT(*) n FROM plays WHERE type IN ('Assists Shot','Assist') GROUP BY 1,2,3), "
            "tk AS (SELECT match_key, team_id, SUM(n) n FROM kp GROUP BY 1,2) "
            "SELECT st.pos, COUNT(*) starts, SUM(COALESCE(x.xg,0))/SUM(tx.xg) xg_share, SUM(COALESCE(kp.n,0))*1.0/SUM(tk.n) kp_share "
            "FROM st JOIN tx ON tx.match_key=st.match_key AND tx.team_id=st.team_id "
            "JOIN tk ON tk.match_key=st.match_key AND tk.team_id=st.team_id "
            "LEFT JOIN x ON x.match_key=st.match_key AND x.player_id=st.player_id "
            "LEFT JOIN kp ON kp.match_key=st.match_key AND kp.player_id=st.player_id GROUP BY st.pos")
        _pos_prior = {r["pos"]: (float(r["xg_share"] or 0), float(r["kp_share"] or 0)) for r in rows if r["starts"] >= 30}
    return _pos_prior


def player_positions(ids: list) -> dict:
    """Each player's most common starting position in our line-ups."""
    if not ids:
        return {}
    rows = db.query("SELECT player_id, position_abbr pos, COUNT(*) n FROM lineups WHERE player_id IN (%s) AND starter=1 "
                    "AND position_abbr IS NOT NULL AND position_abbr!='SUB' GROUP BY 1,2" % ",".join("?" * len(ids)), list(ids))
    best: dict = {}
    for r in rows:
        if r["n"] > best.get(r["player_id"], (None, 0))[1]:
            best[r["player_id"]] = (r["pos"], r["n"])
    return {p: v[0] for p, v in best.items()}


def player_pool(team: int, match_key: int | None = None, days: int = 150) -> dict:
    """Players who may score or assist for `team`, with their share of its goals and assists.
    Goal share = share of the team's non-own-goal xG, assist share = share of its key passes and assists,
    each shrunk toward the average for the player's position (outside the EPL we only see a club's
    Champions League matches, so a centre-back's two headers must not make him a striker).
    With a line-up published, only the named squad counts (starters full weight, substitutes a third),
    and a named player with no history still gets his position's share."""
    S = _shares(team, days)
    g, a, e, n = S["g"], S["a"], S["e"], S["n"]
    names: dict = {}
    lineup = db.query("SELECT player_id, player_name, starter, position_abbr FROM lineups WHERE match_key=? AND team_id=?",
                      (match_key, team)) if match_key else []
    has_data = n > 0 and sum(g.values()) > 0
    if not has_data and not lineup:
        return {"team_id": team, "ids": [], "names": [], "goal": np.zeros(0), "assist": np.zeros(0),
                "lineup": False, "has_goal": False, "has_assist": False, "basis": None}
    ids = sorted(set(g) | set(a) | set(e) | {r["player_id"] for r in lineup})
    pos = player_positions(ids)
    for r in lineup:
        if r["position_abbr"] and r["position_abbr"] != "SUB":
            pos[r["player_id"]] = r["position_abbr"]
    pri = position_priors()
    outfield = (float(np.mean([v[0] for k, v in pri.items() if k != "G"])) if pri else 0.07,
                float(np.mean([v[1] for k, v in pri.items() if k != "G"])) if pri else 0.08)
    tg = sum(g.values()) / n if has_data else 1.0           # team xG per match
    ta = sum(a.values()) / n if n and sum(a.values()) > 0 else 10.0
    K = PRIOR_APPS
    # per-appearance rates, each shrunk toward the player's position average
    rg = np.array([(g.get(p, 0.0) + K * pri.get(pos.get(p), outfield)[0] * tg) / (e.get(p, 0.0) + K) for p in ids])
    ra = np.array([(a.get(p, 0.0) + K * pri.get(pos.get(p), outfield)[1] * ta) / (e.get(p, 0.0) + K) for p in ids])
    if lineup:                                              # who plays today
        avail = {r["player_id"]: (1.0 if r["starter"] else 0.33) for r in lineup}
        names = {r["player_id"]: r["player_name"] for r in lineup}
        w = np.array([avail.get(p, 0.0) for p in ids])
    else:                                                   # how often each has featured
        w = np.array([e.get(p, 0.0) / max(n, 1) for p in ids])
    keep = w > 0
    ids = [p for p, k in zip(ids, keep) if k]
    gs, as_ = (rg * w)[keep], (ra * w)[keep]
    if ids:
        for r in db.query("SELECT player_id, display_name FROM players WHERE player_id IN (%s)" % ",".join("?" * len(ids)), ids):
            names.setdefault(r["player_id"], r["display_name"])
    return {"team_id": team, "ids": ids, "names": [names.get(p) or str(p) for p in ids],
            "goal": gs / gs.sum() if gs.sum() > 0 else gs, "assist": as_ / as_.sum() if as_.sum() > 0 else as_,
            "lineup": bool(lineup), "has_goal": bool(gs.sum() > 0), "has_assist": bool(as_.sum() > 0),
            "basis": "recent play-by-play, shrunk to position averages" if has_data else "position averages (no play-by-play for this club)"}


def _add_player(pool: dict, pid: int, name: str | None):
    if pid in pool["ids"]:
        return pool["ids"].index(pid)
    pool["ids"].append(pid)
    pool["names"].append(name or str(pid))
    pool["goal"] = np.append(pool["goal"], 0.0)
    pool["assist"] = np.append(pool["assist"], 0.0)
    return len(pool["ids"]) - 1


def scored_so_far(match_key: int, h: int, a: int) -> list[dict]:
    """Regulation goals already scored in a live match, oldest first (team credited, scorer, assister)."""
    rows = db.query("SELECT team_id, player_id, player_name, player2_id, player2_name, type, period, clock_seconds "
                    "FROM key_events WHERE match_key=? AND scoring_play=1 AND COALESCE(shootout,0)=0 "
                    "AND COALESCE(period,1)<=2 ORDER BY period, clock_seconds", (match_key,))
    out = []
    for r in rows:
        if r["team_id"] not in (h, a):
            continue
        og = "own" in (r["type"] or "").lower()
        out.append({"side": 0 if r["team_id"] == h else 1, "t": clock_time((r["clock_seconds"] or 0) / 60, r["period"]),
                    "scorer": None if og else r["player_id"], "scorer_name": r["player_name"],
                    "assister": None if og else r["player2_id"], "assister_name": r["player2_name"], "own_goal": og})
    return out


# ====================================================================== corners model
_c_lock = threading.Lock()
_c_fit = None
_c_key = None


def corner_data():
    """Completed matches with corners won, shaped like predict.Data (corners in place of goals).
    A 0-0 corner count is treated as missing: several feeds report 0 when they have no data."""
    from . import predict as P
    rows = db.query(
        "SELECT match_key, league, kind, date, season, neutral, home_team_id, away_team_id, home_corners, away_corners "
        "FROM results WHERE completed=1 AND status='STATUS_FULL_TIME' AND home_corners IS NOT NULL AND away_corners IS NOT NULL "
        "AND home_corners + away_corners > 0 AND home_team_id IS NOT NULL AND away_team_id IS NOT NULL ORDER BY date")
    n = len(rows)
    nan = np.full(n, np.nan)
    return P.Data(mk=np.array([r["match_key"] for r in rows], dtype=np.int64),
                  day=np.array([P._day(r["date"]) for r in rows], dtype=np.int64),
                  league=np.array([r["league"] for r in rows], dtype=object),
                  kind=np.array([r["kind"] or "league" for r in rows], dtype=object),
                  season=np.array([r["season"] or 0 for r in rows], dtype=np.int64),
                  neutral=np.array([r["neutral"] or 0 for r in rows], dtype=float),
                  h=np.array([r["home_team_id"] for r in rows], dtype=np.int64),
                  a=np.array([r["away_team_id"] for r in rows], dtype=np.int64),
                  hg=np.array([r["home_corners"] for r in rows], dtype=float),
                  ag=np.array([r["away_corners"] for r in rows], dtype=float),
                  xh=nan.copy(), xa=nan.copy(), et=np.zeros(n), mkt=np.full((n, 3), np.nan), mkt_open=np.full((n, 3), np.nan),
                  sot=np.full((n, 2), np.nan), off_target=np.full((n, 2), np.nan), loaded_at=time.time())


def corner_settings():
    """Corner model settings: the goals model's, overridden by any tuned values (model_params 'corner_settings')."""
    import json
    from . import predict as P
    s = P.load_settings()
    raw = db.scalar("SELECT value FROM model_params WHERE name='corner_settings'")
    for k, v in (json.loads(raw) if raw else {}).items():
        if hasattr(s, k):
            setattr(s, k, type(getattr(s, k))(v))
    return s


def corner_fit(force: bool = False):
    """Rating model for corners won (same structure as the goals model) plus its over-dispersion."""
    global _c_fit, _c_key
    from . import predict as P
    with _c_lock:
        key = (db.scalar("SELECT COUNT(*) FROM results WHERE completed=1 AND home_corners IS NOT NULL"), P.today())
        if _c_fit is not None and not force and key == _c_key:
            return _c_fit
        d = corner_data()
        s = corner_settings()
        t0 = time.time()
        f = P.Fit(d, s, P.today() + 1, warm=_c_fit)
        # over-dispersion from the last year's residuals: Var = mu + mu^2 / k
        recent = np.nonzero(d.day >= f.t - 365)[0]
        recent = recent[[f.has(d.h[i]) and f.has(d.a[i]) for i in recent]]
        means, _ = f.eta_batch(d, recent, cov=False)
        mu = np.exp(means)
        y = np.column_stack([d.hg[recent], d.ag[recent]])
        phi = float(((y - mu) ** 2 - mu).sum() / (mu ** 2).sum())
        z = (y - mu) / np.sqrt(mu + max(phi, 0) * mu ** 2)
        f.corner_k = 1 / phi if phi > 1e-4 else None
        f.corner_corr = float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])
        # a match's corners are partly a split of one total (the side on top wins more, the other fewer):
        # the two sides' frailties are negatively correlated. Moment estimate of their covariance.
        f.corner_cov = float(((y[:, 0] - mu[:, 0]) * (y[:, 1] - mu[:, 1])).sum() / (mu[:, 0] * mu[:, 1]).sum())
        f.corner_phi = max(phi, 0.0)
        f.corner_mean = float(y.sum(1).mean())
        f.corner_matches = len(recent)
        log.info("corners fitted: %d matches, k=%s, residual corr %.3f, %.1fs", f.n_matches,
                 f"{f.corner_k:.1f}" if f.corner_k else "poisson", f.corner_corr, time.time() - t0)
        _c_fit, _c_key = f, key
        return f


def corner_backtest(start: str = "2025-08-01", end: str | None = None, step: int = 28, sims: int = 4000,
                    leagues: tuple = ("eng.1", "uefa.champions", "esp.1", "ger.1", "ita.1", "fra.1"), seed: int = 7,
                    settings=None) -> dict:
    """Walk-forward test of the corners model: refit every `step` days on earlier matches only, then score each
    match's total-corners distribution (RPS over totals, calibration of over 9.5 / 10.5) against a baseline that
    knows only the league's average total and spread."""
    from . import predict as P
    d = corner_data()
    s = settings or corner_settings()
    t0, t1 = P._day(start), P._day(end) if end else P.today()
    rng = np.random.default_rng(seed)
    out = {"model": [], "base": [], "y": [], "over95": [], "over105": [], "base95": [], "base105": [], "league": []}
    grid = np.arange(0, 31)
    warm = None
    for t in range(t0, t1, step):
        f = P.Fit(d, s, t, warm=warm)
        warm = f
        past = np.nonzero((d.day < t) & (d.day >= t - 365))[0]
        past = past[[f.has(d.h[i]) and f.has(d.a[i]) for i in past]]
        means, _ = f.eta_batch(d, past, cov=False)
        mu = np.exp(means)
        y = np.column_stack([d.hg[past], d.ag[past]])
        phi = max(float(((y - mu) ** 2 - mu).sum() / (mu ** 2).sum()), 0.0)
        cv = float(((y[:, 0] - mu[:, 0]) * (y[:, 1] - mu[:, 1])).sum() / (mu[:, 0] * mu[:, 1]).sum())
        s2 = math.log1p(phi)
        c = max(math.log1p(max(cv, -0.99)), -0.98 * s2)
        frail = np.array([[s2, c], [c, s2]])
        test = np.nonzero((d.day >= t) & (d.day < min(t + step, t1)) & np.isin(d.league, leagues))[0]
        test = test[[f.has(d.h[i]) and f.has(d.a[i]) for i in test]]
        if not len(test):
            continue
        tm, tc = f.eta_batch(d, test, cov=True)
        for k, i in enumerate(test):
            e = rng.multivariate_normal(tm[k] - s2 / 2, tc[k] + frail + np.eye(2) * 1e-12, size=sims)
            tot = rng.poisson(np.exp(e)).sum(1)
            pm = np.bincount(np.minimum(tot, 30), minlength=31) / sims
            lg = d.league[i]
            hist = d.hg[past][d.league[past] == lg] + d.ag[past][d.league[past] == lg]
            pb = np.bincount(np.minimum(hist.astype(int), 30), minlength=31) / max(len(hist), 1)
            out["model"].append(pm)
            out["base"].append(pb)
            out["y"].append(int(d.hg[i] + d.ag[i]))
            out["league"].append(lg)
    pm, pb, yy = np.array(out["model"]), np.array(out["base"]), np.array(out["y"])
    oh = (grid[None, :] >= np.minimum(yy, 30)[:, None]).astype(float)
    rps = lambda p: float(np.mean(((np.cumsum(p, 1) - oh) ** 2).sum(1) / 30))
    ll = lambda p: float(-np.mean(np.log(np.clip(p[np.arange(len(yy)), np.minimum(yy, 30)], 1e-6, 1))))
    res = {"matches": len(yy), "from": start, "to": P.day_iso(t1), "refit_every_days": step,
           "rps": {"model": round(rps(pm), 5), "league_average": round(rps(pb), 5)},
           "log_loss": {"model": round(ll(pm), 4), "league_average": round(ll(pb), 4)},
           "mean_total": {"predicted": round(float((pm * grid).sum(1).mean()), 3), "actual": round(float(yy.mean()), 3)},
           "lines": {}}
    for L in (8.5, 9.5, 10.5, 11.5):
        p_over = pm[:, grid > L].sum(1)
        bins = np.clip((p_over * 10).astype(int), 0, 9)
        cal = [{"predicted": round(float(p_over[bins == b].mean()), 3), "actual": round(float((yy[bins == b] > L).mean()), 3),
                "n": int((bins == b).sum())} for b in range(10) if (bins == b).sum() >= 30]
        brier = lambda p: float(np.mean((p - (yy > L)) ** 2))
        res["lines"][f"over_{L:g}"] = {"brier": {"model": round(brier(p_over), 5), "league_average": round(brier(pb[:, grid > L].sum(1)), 5)},
                                       "calibration": cal}
    return res


def live_corners(match_key: int, h: int, a: int) -> tuple[int, int] | None:
    rows = db.query("SELECT team_id, value_num FROM team_stats WHERE match_key=? AND source='espn' AND stat='wonCorners'",
                    (match_key,))
    m = {r["team_id"]: r["value_num"] for r in rows if r["value_num"] is not None}
    if h in m and a in m:
        return int(m[h]), int(m[a])
    return None


def simulate_corners(rng, n: int, h: int, a: int, neutral: bool, group: str | None, state: dict | None,
                     match_key: int | None) -> dict | None:
    try:
        cf = corner_fit()
    except Exception as e:  # noqa: BLE001
        log.warning("corner model unavailable: %s", e)
        return None
    if not (cf.has(h) and cf.has(a)):
        return None
    mean, cov = cf.eta(h, a, neutral, group, cov=True)
    # match-level frailty, log-normal with the measured variance and (negative) cross-correlation
    s2 = math.log1p(cf.corner_phi)
    c = max(math.log1p(max(cf.corner_cov, -0.99)), -0.98 * s2)
    frail = np.array([[s2, c], [c, s2]])
    eta = rng.multivariate_normal(mean - s2 / 2, cov + frail + np.eye(2) * 1e-12, size=n)
    rate = np.exp(eta)
    base = (0, 0)
    if state:
        t = clock_time(float(state.get("minute") or 0), state.get("period"))
        now = live_corners(match_key, h, a) if match_key else None
        if now is None:
            return None            # no live corner count: an in-play corner market would be guesswork
        base = now
        rate = rate * max(LENGTH - t, 0.0) / LENGTH
    c = rng.poisson(rate)
    return {"home": c[:, 0] + base[0], "away": c[:, 1] + base[1], "expected": [round(float(np.exp(mean[0])), 2), round(float(np.exp(mean[1])), 2)],
            "dispersion_k": None if not cf.corner_k else round(cf.corner_k, 2), "so_far": list(base) if state else None,
            "fitted_matches": cf.n_matches}


# ====================================================================== the match stories
def build(f, h: int, a: int, hg: np.ndarray, ag: np.ndarray, rng, *, state: dict | None = None,
          match_key: int | None = None, neutral: bool = False, group: str | None = None,
          advance: np.ndarray | None = None) -> dict:
    """All markets for one fixture from the simulated full-time scores (hg, ag). `advance` = per-run
    'home team goes through' for a knockout tie (extra time and penalties already simulated)."""
    n = len(hg)
    hg, ag = hg.astype(np.int64), ag.astype(np.int64)
    rates = goal_rates()
    pools = [player_pool(h, match_key), player_pool(a, match_key)]
    teams = (h, a)

    # ---------------------------------------------------------------- goals already in (in play)
    done = scored_so_far(match_key, h, a) if (state and match_key) else []
    h0, a0 = (int(state.get("home_score") or 0), int(state.get("away_score") or 0)) if state else (0, 0)
    t_now = clock_time(float(state.get("minute") or 0), state.get("period")) if state else 0.0
    if sum(g["side"] == 0 for g in done) != h0 or sum(g["side"] == 1 for g in done) != a0:
        # the event feed disagrees with the score: keep the score, forget who scored and when
        done = [{"side": 0, "t": t_now * (i + 1) / (h0 + a0 + 1), "scorer": None, "assister": None, "own_goal": False, "unknown": True}
                for i in range(h0)] + [{"side": 1, "t": t_now * (h0 + i + 1) / (h0 + a0 + 1), "scorer": None, "assister": None,
                                        "own_goal": False, "unknown": True} for i in range(a0)]
    for g in done:
        pool = pools[g["side"]]
        g["s_idx"] = _add_player(pool, g["scorer"], g.get("scorer_name")) if g.get("scorer") else -1
        g["a_idx"] = _add_player(pool, g["assister"], g.get("assister_name")) if g.get("assister") else -1

    # ---------------------------------------------------------------- new goals: who, when
    new_h, new_a = hg - h0, ag - a0
    run = np.concatenate([np.repeat(np.arange(n), new_h), np.repeat(np.arange(n), new_a)])
    side = np.concatenate([np.zeros(new_h.sum(), np.int64), np.ones(new_a.sum(), np.int64)])
    t = goal_times(rng, np.full(len(run), t_now))
    m = len(run)
    scorer = np.full(m, -1, np.int64)
    assister = np.full(m, -1, np.int64)
    own = rng.random(m) < rates["own_goal"]
    for sd in (0, 1):
        pool = pools[sd]
        k = (side == sd) & ~own
        if pool["has_goal"]:
            cdf = np.cumsum(pool["goal"])
            scorer[k] = np.minimum(np.searchsorted(cdf, rng.random(k.sum()) * cdf[-1]), len(cdf) - 1)
        if pool["has_assist"]:
            ka = k & (rng.random(m) < rates["assisted"])
            cdf = np.cumsum(pool["assist"])
            pick = np.minimum(np.searchsorted(cdf, rng.random(ka.sum()) * cdf[-1]), len(cdf) - 1)
            clash = pick == scorer[ka]
            pick[clash] = np.minimum(np.searchsorted(cdf, rng.random(clash.sum()) * cdf[-1]), len(cdf) - 1)
            pick[pick == scorer[ka]] = -1
            assister[ka] = pick
    if done:
        kd = len(done)
        run = np.concatenate([np.repeat(np.arange(n), kd), run])
        side = np.concatenate([np.tile([g["side"] for g in done], n), side])
        t = np.concatenate([np.tile([g["t"] for g in done], n), t])
        scorer = np.concatenate([np.tile([g["s_idx"] for g in done], n), scorer])
        assister = np.concatenate([np.tile([g["a_idx"] for g in done], n), assister])
        own = np.concatenate([np.tile([g["own_goal"] for g in done], n), own])
    order = np.lexsort((t, run))
    run, side, t, scorer, assister, own = run[order], side[order], t[order], scorer[order], assister[order], own[order]

    # ---------------------------------------------------------------- per-run summaries
    first_side = np.full(n, -1)
    two_up = np.zeros((n, 2), bool)
    if len(run):
        starts = np.r_[0, np.flatnonzero(np.diff(run)) + 1]
        first_side[run[starts]] = side[starts]
        delta = np.where(side == 0, 1, -1)
        csum = np.cumsum(delta)
        offset = np.repeat(csum[starts] - delta[starts], np.diff(np.r_[starts, len(run)]))
        lead = csum - offset
        two_up[run[starts], 0] = np.maximum.reduceat(lead, starts) >= 2
        two_up[run[starts], 1] = np.minimum.reduceat(lead, starts) <= -2
    first_half = t < HALF
    hth = np.bincount(run[first_half & (side == 0)], minlength=n)
    hta = np.bincount(run[first_half & (side == 1)], minlength=n)

    rows: list[dict] = []
    H, D, A = (hg > ag).mean(), (hg == ag).mean(), (hg < ag).mean()
    hn, an = pools[0], pools[1]
    from . import predict as P
    hname, aname = P.team_name(h), P.team_name(a)

    # game result (90 minutes + stoppage), winner, double chance, draw no bet
    for sel, sd, p in (("home", "home", H), ("draw", "draw", D), ("away", "away", A)):
        rows.append(row("game_result", sel, p, side=sd))
    if advance is not None:
        adv = float(advance.mean())
        rows += [row("winner", "home", adv, side="home"), row("winner", "away", 1 - adv, side="away")]
    else:
        rows += [row("winner", s, p, side=s) for s, p in (("home", H), ("draw", D), ("away", A))]
    rows += [row("double_chance", "home_or_draw", H + D, side="home_or_draw"), row("double_chance", "draw_or_away", D + A, side="draw_or_away"),
             row("double_chance", "home_or_away", H + A, side="home_or_away")]
    rows += [row("winner_push_if_tied", "home", H, side="home", push=D), row("winner_push_if_tied", "away", A, side="away", push=D)]

    # 2 up: a side that leads by two at any point is paid as a win
    rows += [row("result_2_up", "home", float((two_up[:, 0] | (hg > ag)).mean()), side="home"),
             row("result_2_up", "draw", D, side="draw"),
             row("result_2_up", "away", float((two_up[:, 1] | (hg < ag)).mean()), side="away")]

    # spread (Asian handicap on goals)
    vals, probs = _dist(hg - ag)
    for L in SPREAD_LINES:
        w, hw, pu, hl = asian(vals, probs, L)
        rows.append(row("spread", f"home {_line_txt(L)}", w, side="home", line=L, push=pu, half_win=hw, half_loss=hl))
        w, hw, pu, hl = asian(-vals, probs, L)
        rows.append(row("spread", f"away {_line_txt(L)}", w, side="away", line=L, push=pu, half_win=hw, half_loss=hl))

    # totals (over/under, Asian lines) and exact total goals
    tot = hg + ag
    vals, probs = _dist(tot)
    for L in TOTAL_LINES:
        w, hw, pu, hl = asian(vals, probs, -L)
        rows.append(row("total", f"over {L:g}", w, side="over", line=L, push=pu, half_win=hw, half_loss=hl))
        w, hw, pu, hl = asian(-vals, probs, L)
        rows.append(row("total", f"under {L:g}", w, side="under", line=L, push=pu, half_win=hw, half_loss=hl))
    for g in range(7):
        rows.append(row("total_goals", str(g), float((tot == g).mean()), line=g))
    rows.append(row("total_goals", "7+", float((tot >= 7).mean()), line=7))
    for lab, lo, hi in (("0-1", 0, 1), ("2-3", 2, 3), ("4-6", 4, 6), ("7+", 7, 99)):
        rows.append(row("total_goals_band", lab, float(((tot >= lo) & (tot <= hi)).mean())))

    # each team's total goals
    for sd, goals in (("home", hg), ("away", ag)):
        for L in TEAM_TOTAL_LINES:
            rows.append(row(f"{sd}_total_goals", f"over {L:g}", float((goals > L).mean()), side="over", line=L))
            rows.append(row(f"{sd}_total_goals", f"under {L:g}", float((goals < L).mean()), side="under", line=L))
        for g in range(3):
            rows.append(row(f"{sd}_exact_goals", str(g), float((goals == g).mean()), line=g))
        rows.append(row(f"{sd}_exact_goals", "3+", float((goals >= 3).mean()), line=3))

    # both teams to score
    btts = float(((hg > 0) & (ag > 0)).mean())
    rows += [row("btts", "yes", btts, side="yes"), row("btts", "no", 1 - btts, side="no")]

    # first team to score
    rows += [row("first_team_to_score", "home", float((first_side == 0).mean()), side="home"),
             row("first_team_to_score", "no_goal", float((first_side == -1).mean()), side="no_goal"),
             row("first_team_to_score", "away", float((first_side == 1).mean()), side="away")]

    # half time and half time / full time
    ht = np.where(hth > hta, 0, np.where(hth == hta, 1, 2))
    ft = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    lab = ("home", "draw", "away")
    for i in range(3):
        rows.append(row("half_time_result", lab[i], float((ht == i).mean()), side=lab[i]))
    for i in range(3):
        for j in range(3):
            rows.append(row("half_time_full_time", f"{lab[i]}/{lab[j]}", float(((ht == i) & (ft == j)).mean())))

    # correct score
    for i in range(CS_MAX + 1):
        for j in range(CS_MAX + 1):
            rows.append(row("correct_score", f"{i}-{j}", float(((hg == i) & (ag == j)).mean())))
    other = (hg > CS_MAX) | (ag > CS_MAX)
    rows += [row("correct_score", "other home win", float((other & (hg > ag)).mean())),
             row("correct_score", "other draw", float((other & (hg == ag)).mean())),
             row("correct_score", "other away win", float((other & (hg < ag)).mean()))]

    # corners
    corners = simulate_corners(rng, n, h, a, neutral, group, state, match_key)
    if corners is not None:
        ch, ca = corners["home"], corners["away"]
        ct = ch + ca
        for L in CORNER_LINES:
            pu = float((ct == L).mean())
            rows.append(row("total_corners", f"over {L:g}", float((ct > L).mean()), side="over", line=L, push=pu))
            rows.append(row("total_corners", f"under {L:g}", float((ct < L).mean()), side="under", line=L, push=pu))
        for sd, c in (("home", ch), ("away", ca)):
            for L in TEAM_CORNER_LINES:
                rows.append(row(f"{sd}_corners", f"over {L:g}", float((c > L).mean()), side="over", line=L))
                rows.append(row(f"{sd}_corners", f"under {L:g}", float((c < L).mean()), side="under", line=L))
        rows += [row("most_corners", "home", float((ch > ca).mean()), side="home"),
                 row("most_corners", "tie", float((ch == ca).mean()), side="tie"),
                 row("most_corners", "away", float((ch < ca).mean()), side="away")]

    # players
    players = []
    for sd, pool in enumerate(pools):
        P_ = len(pool["ids"])
        if not P_:
            continue
        mine = side == sd
        sc = scorer[mine & (scorer >= 0)]
        rr = run[mine & (scorer >= 0)]
        pair, cnt = np.unique(rr * P_ + sc, return_counts=True)
        who = pair % P_
        anytime = np.bincount(who, minlength=P_) / n
        brace = np.bincount(who[cnt >= 2], minlength=P_) / n
        hat = np.bincount(who[cnt >= 3], minlength=P_) / n
        firsts = np.zeros(P_)
        lasts = np.zeros(P_)
        if len(run):
            starts = np.r_[0, np.flatnonzero(np.diff(run)) + 1]
            ends = np.r_[starts[1:] - 1, len(run) - 1]
            for idx, store in ((starts, "first"), (ends, "last")):
                fs, fsd = scorer[idx], side[idx]
                ok = (fsd == sd) & (fs >= 0)
                cnt_ = np.bincount(fs[ok], minlength=P_) / n
                if store == "first":
                    firsts = cnt_
                else:
                    lasts = cnt_
        am = mine & (assister >= 0)
        apair = np.unique(run[am] * P_ + assister[am])
        to_assist = np.bincount(apair % P_, minlength=P_) / n
        both = np.unique(np.concatenate([pair, apair]))
        score_or_assist = np.bincount(both % P_, minlength=P_) / n
        tid = teams[sd]
        for i in range(P_):
            if anytime[i] < 0.002 and score_or_assist[i] < 0.004:
                continue
            pid, nm = pool["ids"][i], pool["names"][i]
            players.append({"player_id": pid, "name": nm, "team": "home" if sd == 0 else "away", "team_id": tid,
                            "goal_share": round(float(pool["goal"][i]), 4), "assist_share": round(float(pool["assist"][i]), 4),
                            "anytime": round(float(anytime[i]), 4), "first": round(float(firsts[i]), 4), "last": round(float(lasts[i]), 4),
                            "two_or_more": round(float(brace[i]), 4), "hat_trick": round(float(hat[i]), 4),
                            "to_assist": round(float(to_assist[i]), 4), "score_or_assist": round(float(score_or_assist[i]), 4)})
    players.sort(key=lambda r: -r["anytime"])
    seen: set = set()
    for pl in players:
        sel = pl["name"] if pl["name"] not in seen else f"{pl['name']} ({pl['player_id']})"
        seen.add(pl["name"])
        for mkt, key in (("anytime_scorer", "anytime"), ("first_scorer", "first"), ("last_scorer", "last"),
                         ("two_or_more_goals", "two_or_more"),
                         ("hat_trick", "hat_trick"), ("to_assist", "to_assist"), ("score_or_assist", "score_or_assist")):
            rows.append(row(mkt, sel, pl[key], side=pl["team"], player_id=pl["player_id"], team_id=pl["team_id"]))
    if players:
        first_any = first_side >= 0
        fs_own = np.zeros(n, bool)
        ls_own = np.zeros(n, bool)
        if len(run):
            starts = np.r_[0, np.flatnonzero(np.diff(run)) + 1]
            ends = np.r_[starts[1:] - 1, len(run) - 1]
            fs_own[run[starts]] = own[starts]
            ls_own[run[ends]] = own[ends]
        rows += [row("first_scorer", "no goalscorer", float((~first_any).mean())),
                 row("first_scorer", "own goal", float(fs_own.mean())),
                 row("last_scorer", "no goalscorer", float((~first_any).mean())),
                 row("last_scorer", "own goal", float(ls_own.mean()))]

    info = {
        "n_sims": n, "settlement": "90 minutes + stoppage time unless the market says otherwise",
        "mc_standard_error_at_50pct": round(math.sqrt(0.25 / n), 4),
        "own_goal_share": round(rates["own_goal"], 4), "assisted_share": round(rates["assisted"], 4),
        "player_data": {"home": hn.get("basis"), "away": an.get("basis"), "lineups": hn["lineup"] and an["lineup"]},
        "corners": None if corners is None else {k: corners[k] for k in ("expected", "dispersion_k", "so_far", "fitted_matches")},
        "winner": "to advance (extra time and penalties included)" if advance is not None else "this match, 90 minutes (it can end level)",
        "notes": ["result_2_up pays a side that leads by two at any point, so its home and away chances can both win in one match",
                  "first_scorer and player markets ignore own goals; a player who does not take part would be void at a bookmaker",
                  "spread/total quarter lines split the stake: half_win and half_loss carry those outcomes"]}
    if not (hn["has_goal"] and an["has_goal"]):
        info["notes"].append("player markets need play-by-play (EPL and Champions League) or a published line-up; a side with neither has none")
    return {"markets": rows, "players": players, "info": info, "names": {"home": hname, "away": aname}}
