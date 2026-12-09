"""Team ratings, match and season forecasts, Monte Carlo simulation and the walk-forward backtest.

Ratings
-------
Every club in `results` (about 35 leagues and the European cups, 2005 on; the fit uses the last 4 years) gets an attack and a
defence rating on ONE scale. European matches pin the leagues against each other, domestic cups and
promotion pin the tiers.

    log E[home goals] = c + hfa + hfa[competition] + att[home] - def[away]     (no hfa at neutral venues)
    log E[away goals] = c + att[away] - def[home]
    att[team] = league_att[team's league] + own_att[team]       (same for def)

It is a weighted Poisson likelihood (the Dixon-Coles family):
  * weight halves every `half_life` days, so form counts and old seasons fade;
  * the target blends real goals with expected goals (ESPN xG where we have play-by-play, otherwise
    a shots / shots-on-target model fitted on the same data), because chances predict future goals
    better than goals do;
  * each team is pulled toward its league's mean (ridge), so a club with few matches borrows strength;
  * the target uses regulation goals with extra time and shootouts excluded;
  * a Dixon-Coles rho corrects the 0-0 / 1-0 / 0-1 / 1-1 cells.

Simulation
----------
Each run draws both teams' strengths from the fit's posterior (Laplace approximation), so rating
uncertainty widens the outcome distribution, then a scoreline. Knockouts add extra time and
penalties; second legs carry the first-leg score; in-play runs start from the live score, minute and
red cards. A betting-market price, when available, is pooled with the model (log-linear) using the
weight the backtest found best, and the scoring rates are re-solved to match the pooled 1X2 so every
derived market (scorelines, totals, BTTS) stays consistent with the headline probabilities.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.optimize import fsolve, least_squares, minimize_scalar, nnls
from scipy.stats import poisson

from . import db

log = logging.getLogger("openpitch.predict")

MAXG = 10
GH_X, GH_W = np.polynomial.hermite.hermgauss(5)
OUT = ("home", "draw", "away")


# ====================================================================== settings
@dataclass
class Settings:
    half_life: float = 240.0      # days for a match's weight to halve
    goal_weight: float = 0.5      # share of real goals in the target; the rest is expected goals
    ridge_team: float = 8.0       # pull of a team toward its league mean, in effective matches
    ridge_league: float = 0.5
    ridge_hfa: float = 30.0
    window: float = 1460.0        # matches older than this (days) are ignored
    alpha: float = 0.35           # model weight when pooled with the market (0 = market only)
    uncertainty: bool = True      # integrate over rating uncertainty


def load_settings() -> Settings:
    s = Settings()
    row = db.query("SELECT value FROM model_params WHERE name='settings'")
    if row:
        for k, v in json.loads(row[0]["value"]).items():
            if hasattr(s, k):
                setattr(s, k, type(getattr(s, k))(v))
    return s


def save_settings(s: Settings, note: str = ""):
    db.upsert("model_params", [{"name": "settings", "value": json.dumps(asdict(s)), "note": note,
                                "updated_at": db.now_iso()}], merge=False)


def _day(iso: str) -> int:
    return (date.fromisoformat(iso[:10]) - date(1970, 1, 1)).days


def today() -> int:
    return (datetime.now(timezone.utc).date() - date(1970, 1, 1)).days


def day_iso(d: int) -> str:
    return (date(1970, 1, 1) + timedelta(days=int(d))).isoformat()


# ====================================================================== data
@dataclass
class Data:
    mk: np.ndarray
    day: np.ndarray
    league: np.ndarray
    kind: np.ndarray
    season: np.ndarray
    neutral: np.ndarray
    h: np.ndarray
    a: np.ndarray
    hg: np.ndarray
    ag: np.ndarray
    xh: np.ndarray   # expected goals used in the target (real xG, else shot model, else NaN)
    xa: np.ndarray
    et: np.ndarray
    mkt: np.ndarray      # closing market 1X2 (n, 3), NaN when unknown
    mkt_open: np.ndarray
    sot: np.ndarray
    off_target: np.ndarray
    mkt_pin: np.ndarray | None = None   # de-vigged Pinnacle closing 1X2 (football-data.co.uk), NaN when unknown
    loaded_at: float = 0.0


_data_lock = threading.Lock()
_data: Data | None = None


def load_data(max_age: float = 120) -> Data:
    global _data
    with _data_lock:
        if _data is not None and time.time() - _data.loaded_at < max_age:
            return _data
        rows = db.query(
            "SELECT match_key, league, kind, date, season, neutral, home_team_id, away_team_id, "
            "CASE WHEN status='STATUS_FULL_TIME' THEN home_goals ELSE home_goals_90 END AS home_goals, "
            "CASE WHEN status='STATUS_FULL_TIME' THEN away_goals ELSE away_goals_90 END AS away_goals, status, "
            "home_shots, away_shots, home_sot, away_sot, extra_time, mkt_home, mkt_draw, mkt_away, "
            "mkt_open_home, mkt_open_draw, mkt_open_away, mkt_pin_home, mkt_pin_draw, mkt_pin_away FROM results "
            "WHERE completed=1 AND ((status='STATUS_FULL_TIME' AND home_goals IS NOT NULL AND away_goals IS NOT NULL) "
            "OR (home_goals_90 IS NOT NULL AND away_goals_90 IS NOT NULL)) "
            "AND home_team_id IS NOT NULL AND away_team_id IS NOT NULL ORDER BY date")
        n = len(rows)
        f = lambda k: np.array([r[k] if r[k] is not None else np.nan for r in rows], dtype=float)
        hg, ag = f("home_goals"), f("away_goals")
        hs, as_, hst, ast = f("home_shots"), f("away_shots"), f("home_sot"), f("away_sot")
        ordinary = np.array([r["status"] == "STATUS_FULL_TIME" for r in rows], dtype=bool)
        sot = np.column_stack([hst, ast])
        off_target = np.maximum(np.column_stack([hs, as_]) - sot, 0)
        sot[~ordinary] = np.nan
        off_target[~ordinary] = np.nan
        xh, xa = np.full(n, np.nan), np.full(n, np.nan)
        # real xG from play-by-play where we have it
        mk = np.array([r["match_key"] for r in rows], dtype=np.int64)
        pos = {int(m): i for i, m in enumerate(mk)}
        hid = np.array([r["home_team_id"] for r in rows], dtype=np.int64)
        aid = np.array([r["away_team_id"] for r in rows], dtype=np.int64)
        real: dict[int, dict[int, float]] = {}
        for r in db.query("SELECT match_key, team_id, SUM(xg) xg FROM shots WHERE xg IS NOT NULL "
                          "AND COALESCE(shootout, 0)=0 AND team_id IS NOT NULL GROUP BY match_key, team_id"):
            real.setdefault(int(r["match_key"]), {})[int(r["team_id"] or 0)] = float(r["xg"])
        for m, teams in real.items():
            i = pos.get(m)
            if i is not None and ordinary[i]:
                xh[i] = teams.get(int(hid[i]), np.nan)
                xa[i] = teams.get(int(aid[i]), np.nan)
        mkt = np.stack([f("mkt_home"), f("mkt_draw"), f("mkt_away")], 1) if n else np.zeros((0, 3))
        mko = np.stack([f("mkt_open_home"), f("mkt_open_draw"), f("mkt_open_away")], 1) if n else np.zeros((0, 3))
        mkp = np.stack([f("mkt_pin_home"), f("mkt_pin_draw"), f("mkt_pin_away")], 1) if n else np.zeros((0, 3))
        _data = Data(mk=mk, day=np.array([_day(r["date"]) for r in rows], dtype=np.int64),
                     league=np.array([r["league"] for r in rows], dtype=object),
                     kind=np.array([r["kind"] or "league" for r in rows], dtype=object),
                     season=np.array([r["season"] or 0 for r in rows], dtype=np.int64),
                     neutral=np.array([r["neutral"] or 0 for r in rows], dtype=float),
                     h=hid, a=aid, hg=hg, ag=ag, xh=xh, xa=xa,
                     et=np.array([r["extra_time"] or 0 for r in rows], dtype=float),
                     mkt=mkt, mkt_open=mko, sot=sot, off_target=off_target, mkt_pin=mkp, loaded_at=time.time())
        log.info("model data: %d completed matches with regulation scores", n)
        return _data


def outcomes_90(d: Data, idx) -> np.ndarray:
    """One-hot outcome from regulation goals, excluding extra time and shootouts."""
    hg, ag = d.hg[idx], d.ag[idx]
    return np.column_stack([hg > ag, hg == ag, hg < ag]).astype(float)


def shot_targets(d: Data, idx):
    """Estimate the shot conversion using only this fit's training rows."""
    sot, off = d.sot[idx], d.off_target[idx]
    goals = np.column_stack([d.hg[idx], d.ag[idx]])
    valid = np.isfinite(sot) & np.isfinite(off)
    coef = (0.3, 0.03)
    if valid.sum() > 200:
        coef = tuple(nnls(np.column_stack([sot[valid], off[valid]]), goals[valid])[0])
    proxy = coef[0] * sot + coef[1] * off
    observed = np.column_stack([d.xh[idx], d.xa[idx]])
    xg = np.where(np.isfinite(observed), observed, np.where(np.isfinite(proxy), proxy, goals))
    return coef, xg[:, 0], xg[:, 1]


# ====================================================================== fit
class Fit:
    """A fitted rating model as of day `t` (uses matches strictly before t)."""

    def __init__(self, d: Data, s: Settings, t: int, warm: "Fit | None" = None):
        self.s, self.t = s, int(t)
        sel = (d.day < t) & (d.day >= t - s.window)
        idx = np.nonzero(sel)[0]
        if len(idx) < 200:
            raise ValueError("not enough matches to fit")
        w = np.exp(-math.log(2) * (t - d.day[idx]) / s.half_life)
        # each team belongs to the league of its most recent domestic league match
        tl: dict[int, str] = {}
        last: dict[int, int] = {}
        for i in idx:
            if d.kind[i] == "league":
                tl[int(d.h[i])] = d.league[i]
                tl[int(d.a[i])] = d.league[i]
            last[int(d.h[i])] = int(d.day[i])
            last[int(d.a[i])] = int(d.day[i])
        teams = np.unique(np.concatenate([d.h[idx], d.a[idx]]))
        self.teams = teams
        self.tix = {int(x): k for k, x in enumerate(teams)}
        self.tleague = [tl.get(int(x), "intl") for x in teams]
        self.last_day = last
        self.leagues = sorted(set(self.tleague))
        self.lix = {x: k for k, x in enumerate(self.leagues)}
        self.groups = sorted(set(d.league[idx]))
        self.gix = {x: k for k, x in enumerate(self.groups)}
        T, L, G = len(teams), len(self.leagues), len(self.groups)
        self.o_g, self.o_la = 2, 2 + G
        self.o_ld, self.o_ta = self.o_la + L, self.o_la + 2 * L
        self.o_td = self.o_ta + T
        p = self.o_td + T
        self.p = p
        n = len(idx)
        hi = np.array([self.tix[int(x)] for x in d.h[idx]])
        ai = np.array([self.tix[int(x)] for x in d.a[idx]])
        tlk = np.array([self.lix[x] for x in self.tleague])
        hl, al = tlk[hi], tlk[ai]
        gi = np.array([self.gix[x] for x in d.league[idx]])
        home = 1.0 - d.neutral[idx]
        r = np.arange(n)
        one = np.ones(n)
        rows = np.concatenate([r, r, r, r, r, r, r, r + n, r + n, r + n, r + n, r + n])
        cols = np.concatenate([np.zeros(n, int), np.ones(n, int), self.o_g + gi, self.o_la + hl, self.o_ta + hi,
                               self.o_ld + al, self.o_td + ai,
                               np.zeros(n, int), self.o_la + al, self.o_ta + ai, self.o_ld + hl, self.o_td + hi])
        vals = np.concatenate([one, home, home, one, one, -one, -one, one, one, one, -one, -one])
        X = sp.csr_matrix((vals, (rows, cols)), shape=(2 * n, p))
        gw = s.goal_weight
        self.xg_coef, xh, xa = shot_targets(d, idx)
        y = np.concatenate([gw * d.hg[idx] + (1 - gw) * xh, gw * d.ag[idx] + (1 - gw) * xa])
        W = np.tile(w, 2)
        P = np.concatenate([[1e-6, 1e-6], np.full(G, s.ridge_hfa), np.full(2 * L, s.ridge_league), np.full(2 * T, s.ridge_team)])
        theta = np.zeros(p)
        theta[0] = math.log(max(np.average(y, weights=W), 0.1))
        if warm is not None:
            theta[0], theta[1] = warm.theta[0], warm.theta[1]
            for k, g in enumerate(self.groups):
                if g in warm.gix:
                    theta[self.o_g + k] = warm.theta[warm.o_g + warm.gix[g]]
            for k, lg in enumerate(self.leagues):
                if lg in warm.lix:
                    theta[self.o_la + k] = warm.theta[warm.o_la + warm.lix[lg]]
                    theta[self.o_ld + k] = warm.theta[warm.o_ld + warm.lix[lg]]
            for k, tm in enumerate(teams):
                j = warm.tix.get(int(tm))
                if j is not None and warm.tleague[j] == self.tleague[k]:
                    theta[self.o_ta + k] = warm.theta[warm.o_ta + j]
                    theta[self.o_td + k] = warm.theta[warm.o_td + j]
        XT = X.T.tocsr()
        Pd = sp.diags(P)
        self.iterations = 0
        for _ in range(40):
            lam = np.exp(X @ theta)
            g = XT @ (W * (y - lam)) - P * theta
            H = (XT @ sp.diags(W * lam) @ X + Pd).tocsc()   # sparse: teams only meet ~40 opponents
            step = splu(H).solve(g)
            big = np.abs(step).max()
            if big > 1.0:
                step *= 1.0 / big
            theta += step
            self.iterations += 1
            if big < 1e-6:
                break
        lam = np.exp(X @ theta)
        self.lu = splu((XT @ sp.diags(W * lam) @ X + Pd).tocsc())
        self.theta = theta
        self.n_matches = n
        self.eff_matches = float(w.sum())
        self.team_weight = np.bincount(hi, weights=w, minlength=T) + np.bincount(ai, weights=w, minlength=T)
        # Dixon-Coles rho on real goals (90-minute matches only)
        m90 = d.et[idx] == 0
        lh, la = lam[:n][m90], lam[n:][m90]
        hgi, agi, ww = d.hg[idx][m90], d.ag[idx][m90], w[m90]

        def nll(rho):
            tau = np.ones_like(lh)
            tau = np.where((hgi == 0) & (agi == 0), 1 - lh * la * rho, tau)
            tau = np.where((hgi == 0) & (agi == 1), 1 + lh * rho, tau)
            tau = np.where((hgi == 1) & (agi == 0), 1 + la * rho, tau)
            tau = np.where((hgi == 1) & (agi == 1), 1 - rho, tau)
            return -np.sum(ww * np.log(np.clip(tau, 1e-9, None)))
        self.rho = float(minimize_scalar(nll, bounds=(-0.25, 0.25), method="bounded").x)

    # ------------------------------------------------------------ design rows
    def has(self, team: int) -> bool:
        return int(team) in self.tix

    def _vec(self, att: int, dfd: int, home: float, group: str | None) -> np.ndarray:
        x = np.zeros(self.p)
        i, j = self.tix[int(att)], self.tix[int(dfd)]
        x[0] = 1
        x[1] = home
        if group in self.gix:
            x[self.o_g + self.gix[group]] = home
        x[self.o_la + self.lix[self.tleague[i]]] += 1
        x[self.o_ta + i] += 1
        x[self.o_ld + self.lix[self.tleague[j]]] -= 1
        x[self.o_td + j] -= 1
        return x

    def eta(self, h: int, a: int, neutral: bool = False, group: str | None = None, cov: bool = True):
        """Mean log scoring rates (home, away) and their 2x2 posterior covariance."""
        home = 0.0 if neutral else 1.0
        V = np.stack([self._vec(h, a, home, group), self._vec(a, h, 0.0, group)], 1)
        mean = V.T @ self.theta
        if not cov:
            return mean, np.zeros((2, 2))
        C = V.T @ self.lu.solve(V)
        return mean, (C + C.T) / 2

    def eta_batch(self, d: Data, idx, cov: bool = True):
        means = np.zeros((len(idx), 2))
        covs = np.zeros((len(idx), 2, 2))
        Vs = []
        for k, i in enumerate(idx):
            home = 1.0 - d.neutral[i]
            V = np.stack([self._vec(d.h[i], d.a[i], home, d.league[i]), self._vec(d.a[i], d.h[i], 0.0, d.league[i])], 1)
            means[k] = V.T @ self.theta
            Vs.append(V)
        if cov and Vs:
            Vall = np.concatenate(Vs, 1)
            Z = self.lu.solve(Vall)
            for k in range(len(idx)):
                V, Zk = Vall[:, 2 * k:2 * k + 2], Z[:, 2 * k:2 * k + 2]
                C = V.T @ Zk
                covs[k] = (C + C.T) / 2
        return means, covs

    # ------------------------------------------------------------ ratings table
    def ratings(self) -> list[dict]:
        th = self.theta
        names = {r["team_id"]: r["name"] for r in db.query("SELECT team_id, name FROM teams")}
        out = []
        for k, tm in enumerate(self.teams):
            lg = self.lix[self.tleague[k]]
            att = th[self.o_la + lg] + th[self.o_ta + k]
            dfn = th[self.o_ld + lg] + th[self.o_td + k]
            out.append({"team_id": int(tm), "name": names.get(int(tm)), "league": self.tleague[k],
                        "attack": round(float(att), 4), "defence": round(float(dfn), 4),
                        "strength": round(float(att + dfn), 4),
                        "xg_for_vs_avg": round(math.exp(th[0] + att), 3),
                        "xg_against_vs_avg": round(math.exp(th[0] - dfn), 3),
                        "effective_matches": round(float(self.team_weight[k]), 2),
                        "last_match": day_iso(self.last_day.get(int(tm), self.t))})
        out.sort(key=lambda r: -r["strength"])
        for i, r in enumerate(out, 1):
            r["rank"] = i
        return out

    def summary(self) -> dict:
        return {"as_of": day_iso(self.t - 1), "matches": self.n_matches, "effective_matches": round(self.eff_matches, 1),
                "teams": len(self.teams), "leagues": len(self.leagues), "home_advantage_goals_ratio": round(math.exp(self.theta[1]), 3),
                "base_rate": round(math.exp(self.theta[0]), 3), "rho": round(self.rho, 4),
                "shot_model": {"on_target": round(self.xg_coef[0], 4), "off_target": round(self.xg_coef[1], 4)},
                "settings": asdict(self.s)}


# ====================================================================== probabilities
def dc_matrix(lam, mu, rho: float):
    """Dixon-Coles score matrices, shape (..., MAXG+1, MAXG+1)."""
    lam, mu = np.asarray(lam, float), np.asarray(mu, float)
    g = np.arange(MAXG + 1)
    ph = poisson.pmf(g, lam[..., None])
    pa = poisson.pmf(g, mu[..., None])
    M = ph[..., :, None] * pa[..., None, :]
    M[..., 0, 0] *= 1 - lam * mu * rho
    M[..., 0, 1] *= 1 + lam * rho
    M[..., 1, 0] *= 1 + mu * rho
    M[..., 1, 1] *= 1 - rho
    M = np.clip(M, 0, None)
    return M / M.sum(axis=(-1, -2), keepdims=True)


def m1x2(M):
    return np.stack([np.tril(M, -1).sum(axis=(-1, -2)), np.trace(M, axis1=-2, axis2=-1), np.triu(M, 1).sum(axis=(-1, -2))], -1)


def integrated_matrix(mean, cov, rho, uncertainty=True, shift=(0.0, 0.0)):
    """Score matrix averaged over the posterior of (log home rate, log away rate): 5x5 Gauss-Hermite."""
    mean = np.asarray(mean, float) + np.asarray(shift, float)
    if not uncertainty or not np.any(cov):
        return dc_matrix(np.exp(mean[..., 0]), np.exp(mean[..., 1]), rho)
    Lc = np.linalg.cholesky(cov + np.eye(2) * 1e-12)
    zi, zj = np.meshgrid(GH_X * math.sqrt(2), GH_X * math.sqrt(2), indexing="ij")
    wt = np.outer(GH_W, GH_W) / math.pi
    Z = np.stack([zi.ravel(), zj.ravel()], 0)                       # (2, 25)
    E = mean[..., :, None] + Lc @ Z                                  # (..., 2, 25)
    M = dc_matrix(np.exp(E[..., 0, :]), np.exp(E[..., 1, :]), rho)   # (..., 25, 11, 11)
    return np.tensordot(M, wt.ravel(), axes=([-3], [0])) if M.ndim == 3 else np.einsum("...kij,k->...ij", M, wt.ravel())


def pool(pm, pk, alpha: float):
    """Log-linear pool of model and market probabilities (rows sum to 1)."""
    pm, pk = np.clip(np.asarray(pm, float), 1e-9, 1), np.clip(np.asarray(pk, float), 1e-9, 1)
    z = alpha * np.log(pm) + (1 - alpha) * np.log(pk)
    z -= z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def solve_shift(mean, cov, rho, target, uncertainty=True):
    """(d_home, d_away) added to the log rates so the 90-minute 1X2 matches `target`."""
    def f(x):
        p = m1x2(integrated_matrix(mean, cov, rho, uncertainty, shift=x))
        return [p[0] - target[0], p[2] - target[2]]
    x, info, ok, _ = fsolve(f, [0.0, 0.0], full_output=True)
    if ok != 1 or not np.all(np.isfinite(x)) or np.max(np.abs(f(x))) > 1e-5:
        raise ValueError("Scoring rates could not reproduce this market price.")
    return float(x[0]), float(x[1])


def p_over(M, line: float) -> float:
    """P(total goals > line) from score matrices (..., G, G)."""
    g = np.arange(M.shape[-1])
    return (M * ((g[:, None] + g[None, :]) > line)).sum(axis=(-1, -2))


def solve_shift_total(mean, cov, rho, target, line: float, over: float, uncertainty=True):
    """(d_home, d_away, rho) so the 90-minute 1X2 matches `target` and P(total > line) matches `over`.
    Two rates fix the goal supremacy and level; the Dixon-Coles rho takes up the draw. Least squares, so a
    market whose three prices cannot all be met lands at the nearest fit."""
    def f(x):
        M = integrated_matrix(mean, cov, x[2], uncertainty, shift=x[:2])
        p = m1x2(M)
        return [p[0] - target[0], p[2] - target[2], p_over(M, line) - over, 0.01 * (x[2] - rho)]
    r = least_squares(f, [0.0, 0.0, rho], bounds=([-2, -2, -0.35], [2, 2, 0.35]), xtol=1e-10, ftol=1e-10)
    if not r.success or not np.all(np.isfinite(r.x)):
        raise ValueError("Scoring rates could not reproduce this market price.")
    return float(r.x[0]), float(r.x[1]), float(r.x[2])


def totals_backtest(start: str = "2025-08-01", end: str | None = None, step: int = 7, log_fn=print) -> dict:
    """Walk-forward test of P(over the main goal line) on every finished match with a closing total:
    the model alone, the model shifted to the closing 1X2 (what the forecasts used before totals were anchored),
    and the closing totals market itself."""
    d = load_data(0)
    s = load_settings()
    rows = db.query("SELECT match_key, mkt_total_line, mkt_over FROM results WHERE mkt_over IS NOT NULL AND date>=?", (start,))
    line_of = {int(r["match_key"]): (r["mkt_total_line"], r["mkt_over"]) for r in rows}
    t0, t1 = _day(start), _day(end) if end else today() + 1
    out = {"model": [], "model_on_1x2": [], "market": [], "y": [], "line": [], "goals": [], "xg_1x2": []}
    # markets the totals line does not price directly: does anchoring the goal level help them too?
    DERIVED = {"btts": lambda M: M[..., 1:, 1:].sum(axis=(-1, -2)),
               "over_1_5": lambda M: p_over(M, 1.5), "over_3_5": lambda M: p_over(M, 3.5),
               "home_over_1_5": lambda M: M[..., 2:, :].sum(axis=(-1, -2)), "away_over_1_5": lambda M: M[..., :, 2:].sum(axis=(-1, -2)),
               "draw": lambda M: m1x2(M)[..., 1], "nil_nil": lambda M: M[..., 0, 0]}
    der = {k: {"y": [], "on_1x2": [], "anchored": []} for k in DERIVED}
    outcome = {"btts": lambda h, a: h > 0 and a > 0, "over_1_5": lambda h, a: h + a > 1.5, "over_3_5": lambda h, a: h + a > 3.5,
               "home_over_1_5": lambda h, a: h > 1.5, "away_over_1_5": lambda h, a: a > 1.5, "draw": lambda h, a: h == a,
               "nil_nil": lambda h, a: h == 0 and a == 0}
    f = None
    t = t0
    while t < t1:
        try:
            f = Fit(d, s, t, warm=f)
        except ValueError:
            t += step
            continue
        sel = np.nonzero((d.day >= t) & (d.day < min(t + step, t1)))[0]
        for i in sel:
            lt = line_of.get(int(d.mk[i]))
            if not lt or not f.has(d.h[i]) or not f.has(d.a[i]) or np.isnan(d.mkt[i]).any():
                continue
            L, po = lt
            mean, cov = f.eta(int(d.h[i]), int(d.a[i]), bool(d.neutral[i]), d.league[i], cov=s.uncertainty)
            M0 = integrated_matrix(mean, cov, f.rho, s.uncertainty)
            try:
                sh = solve_shift(mean, cov, f.rho, d.mkt[i], s.uncertainty)
            except ValueError:
                continue
            M1 = integrated_matrix(mean, cov, f.rho, s.uncertainty, shift=sh)
            g = np.arange(M1.shape[-1])
            out["model"].append(float(p_over(M0, L)))
            out["model_on_1x2"].append(float(p_over(M1, L)))
            out["market"].append(float(po))
            out["y"].append(float(d.hg[i] + d.ag[i] > L))
            out["line"].append(L)
            out["goals"].append(float(d.hg[i] + d.ag[i]))
            out["xg_1x2"].append(float((M1 * (g[:, None] + g[None, :])).sum()))
            try:
                *sh2, r2 = solve_shift_total(mean, cov, f.rho, d.mkt[i], L, po, s.uncertainty)
                M2 = integrated_matrix(mean, cov, r2, s.uncertainty, shift=sh2)
            except ValueError:
                M2 = None
            if M2 is not None:
                for k, fn in DERIVED.items():
                    der[k]["y"].append(float(outcome[k](d.hg[i], d.ag[i])))
                    der[k]["on_1x2"].append(float(fn(M1)))
                    der[k]["anchored"].append(float(fn(M2)))
        t += step
    y = np.array(out["y"])
    res = {"matches": int(len(y)), "period": [start, end or day_iso(today())],
           "over_rate": round(float(y.mean()), 4) if len(y) else None,
           "mean_goals": round(float(np.mean(out["goals"])), 3) if len(y) else None,
           "mean_goals_implied_by_1x2_shift": round(float(np.mean(out["xg_1x2"])), 3) if len(y) else None}
    for k in ("model", "model_on_1x2", "market"):
        p = np.clip(np.array(out[k]), 1e-6, 1 - 1e-6)
        res[k] = {"log_loss": round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 5),
                  "brier": round(float(np.mean((p - y) ** 2)), 5), "mean_p_over": round(float(p.mean()), 4)}
    if len(y):
        pm, pk = np.clip(np.array(out["model_on_1x2"]), 1e-6, 1 - 1e-6), np.clip(np.array(out["market"]), 1e-6, 1 - 1e-6)
        best = None
        for w in np.linspace(0, 1, 21):
            z = w * np.log(pm / (1 - pm)) + (1 - w) * np.log(pk / (1 - pk))
            p = 1 / (1 + np.exp(-z))
            ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
            if best is None or ll < best[1]:
                best = (float(w), ll)
        res["best_model_weight"] = {"weight": round(best[0], 2), "log_loss": round(best[1], 5)}
    def ll(p, y):
        p = np.clip(np.array(p), 1e-6, 1 - 1e-6)
        return round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 5)
    res["derived"] = {}
    for k, v in der.items():
        yy = np.array(v["y"])
        if len(yy):
            res["derived"][k] = {"matches": int(len(yy)), "rate": round(float(yy.mean()), 4),
                                 "log_loss_1x2_only": ll(v["on_1x2"], yy), "log_loss_anchored": ll(v["anchored"], yy),
                                 "mean_p_1x2_only": round(float(np.mean(v["on_1x2"])), 4), "mean_p_anchored": round(float(np.mean(v["anchored"])), 4)}
    db.upsert("model_params", [{"name": "totals_backtest", "value": json.dumps(res), "note": "walk-forward, closing totals",
                                "updated_at": db.now_iso()}], merge=False)
    log_fn(json.dumps(res, indent=1))
    return res


# ====================================================================== metrics
def scores(p: np.ndarray, o: np.ndarray) -> dict:
    p = np.clip(p, 1e-12, 1)
    cp, co = np.cumsum(p, 1)[:, :2], np.cumsum(o, 1)[:, :2]
    rps = 0.5 * ((cp - co) ** 2).sum(1)
    ll = -np.log((p * o).sum(1))
    br = ((p - o) ** 2).sum(1)
    acc = (p.argmax(1) == o.argmax(1))
    return {"n": int(len(p)), "rps": round(float(rps.mean()), 5), "log_loss": round(float(ll.mean()), 5),
            "brier": round(float(br.mean()), 5), "accuracy": round(float(acc.mean()), 4)}


def calibration(p: np.ndarray, o: np.ndarray, bins: int = 10) -> list[dict]:
    pf, of = p.ravel(), o.ravel()
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (pf >= lo) & (pf < hi if b < bins - 1 else pf <= hi)
        if m.sum():
            out.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "predicted": round(float(pf[m].mean()), 4),
                        "observed": round(float(of[m].mean()), 4)})
    return out


# ====================================================================== walk-forward backtest
def walk_forward(d: Data, s: Settings, start: int, end: int, step: int = 7, uncertainty: bool | None = None,
                 leagues: set | None = None):
    """Predict rated fixtures in [start, end) using a model fitted before each fold."""
    if step < 1 or end <= start:
        raise ValueError("Backtest requires a positive step and an end after the start.")
    uncertainty = s.uncertainty if uncertainty is None else uncertainty
    preds = np.full((len(d.mk), 3), np.nan)
    f = None
    t = start
    while t < end:
        try:
            f = Fit(d, s, t, warm=f)
        except ValueError:
            t += step
            continue
        sel = (d.day >= t) & (d.day < min(t + step, end))
        if leagues is not None:
            sel &= np.isin(d.league, list(leagues))
        idx = [i for i in np.nonzero(sel)[0] if f.has(d.h[i]) and f.has(d.a[i])]
        if idx:
            means, covs = f.eta_batch(d, idx, cov=uncertainty)
            M = integrated_matrix(means, covs, f.rho, uncertainty)
            preds[idx] = m1x2(M)
        t += step
    return preds


def _scope_masks(d: Data) -> dict[str, np.ndarray]:
    big4 = np.isin(d.league, ["esp.1", "ger.1", "ita.1", "fra.1"])
    return {"epl": d.league == "eng.1", "ucl": np.isin(d.league, ["uefa.champions", "uefa.champions_qual"]),
            "uel": d.league == "uefa.europa", "laliga_bundesliga_seriea_ligue1": big4,
            "all_leagues": np.ones(len(d.mk), bool)}


def evaluate(d: Data, preds: np.ndarray, s: Settings, sel: np.ndarray) -> dict:
    out = {}
    for scope, m in _scope_masks(d).items():
        idx = np.nonzero(m & sel & ~np.isnan(preds[:, 0]))[0]
        if len(idx) < 20:
            continue
        o = outcomes_90(d, idx)
        res = {"model_all": scores(preds[idx], o)}
        mk = idx[~np.isnan(d.mkt[idx, 0])]
        if len(mk) >= 20:
            om = outcomes_90(d, mk)
            res["model"] = scores(preds[mk], om)
            res["market_close"] = scores(d.mkt[mk], om)
            res["blend_close"] = scores(pool(preds[mk], d.mkt[mk], s.alpha), om)
            mo = mk[~np.isnan(d.mkt_open[mk, 0])]
            if len(mo) >= 20:
                oo = outcomes_90(d, mo)
                res["model_vs_open"] = scores(preds[mo], oo)
                res["market_open"] = scores(d.mkt_open[mo], oo)
                res["blend_open"] = scores(pool(preds[mo], d.mkt_open[mo], s.alpha), oo)
        if d.mkt_pin is not None:
            mp = idx[~np.isnan(d.mkt_pin[idx, 0])]
            if len(mp) >= 20:
                op = outcomes_90(d, mp)
                res["model_vs_pinnacle"] = scores(preds[mp], op)
                res["pinnacle_close"] = scores(d.mkt_pin[mp], op)
        no_odds = idx[np.isnan(d.mkt[idx, 0])]
        if len(no_odds):
            res["model_no_odds"] = scores(preds[no_odds], outcomes_90(d, no_odds))
            res["calibration_no_odds"] = calibration(preds[no_odds], outcomes_90(d, no_odds))
        res["calibration"] = calibration(preds[idx], o)
        out[scope] = res
    return out


def tune(d: Data, s: Settings | None = None, val_start: str = "2022-08-01", val_end: str = "2023-07-01",
         step: int = 14, log_fn=print) -> Settings:
    """Coordinate search of the settings on a validation season, then the market-pool weight."""
    s = s or Settings()
    a, b = _day(val_start), _day(val_end)
    sel = (d.day >= a) & (d.day < b)

    def rps(st: Settings) -> float:
        p = walk_forward(d, st, a, b, step=step, uncertainty=False)
        idx = np.nonzero(sel & ~np.isnan(p[:, 0]))[0]
        return scores(p[idx], outcomes_90(d, idx))["rps"]

    best = rps(s)
    log_fn(f"tune start rps={best:.5f} {asdict(s)}")
    grid = {"goal_weight": [0.2, 0.35, 0.5, 0.7, 1.0], "half_life": [120, 180, 240, 360, 540],
            "ridge_team": [3, 5, 8, 12, 20], "ridge_hfa": [10, 30, 100]}
    for _round in range(2):
        changed = False
        for k, vals in grid.items():
            for v in vals:
                if getattr(s, k) == v:
                    continue
                st = Settings(**{**asdict(s), k: v})
                r = rps(st)
                log_fn(f"  {k}={v}: rps={r:.5f}")
                if r < best - 1e-5:
                    best, s, changed = r, st, True
        if not changed:
            break
    s = tune_alpha(d, s, val_start, val_end, step, log_fn)
    log_fn(f"tuned rps={best:.5f} {asdict(s)}")
    return s


def tune_alpha(d: Data, s: Settings, val_start: str = "2021-08-01", val_end: str = "2023-07-01", step: int = 14,
               log_fn=print) -> Settings:
    """Model weight in the model/market pool, chosen on validation matches that have closing odds."""
    a, b = _day(val_start), _day(val_end)
    sel = (d.day >= a) & (d.day < b)
    p = walk_forward(d, s, a, b, step=step, uncertainty=s.uncertainty)
    idx = np.nonzero(sel & ~np.isnan(p[:, 0]) & ~np.isnan(d.mkt[:, 0]))[0]
    if len(idx) > 200:
        o = outcomes_90(d, idx)
        alphas = np.linspace(0, 1, 21)
        lls = [scores(pool(p[idx], d.mkt[idx], al), o)["log_loss"] for al in alphas]
        s.alpha = float(alphas[int(np.argmin(lls))])
        log_fn(f"  market pool weight alpha={s.alpha:.2f} (log loss {min(lls):.5f} vs market {scores(d.mkt[idx], o)['log_loss']:.5f}, "
               f"model {scores(p[idx], o)['log_loss']:.5f}, n={len(idx)})")
    return s


def backtest(d: Data | None = None, s: Settings | None = None, start: str = "2023-08-01", end: str | None = None,
             step: int = 7, store: bool = True) -> dict:
    d = d or load_data(0)
    s = s or load_settings()
    a, b = _day(start), (_day(end) if end else today())
    t0 = time.time()
    preds = walk_forward(d, s, a, b, step=step)
    sel = (d.day >= a) & (d.day < b)
    res = evaluate(d, preds, s, sel)
    # per-season view for the EPL and UCL
    per = {}
    for name, m in (("epl", d.league == "eng.1"), ("ucl", np.isin(d.league, ["uefa.champions", "uefa.champions_qual"]))):
        for season in sorted(set(d.season[m & sel])):
            idx = np.nonzero(m & sel & (d.season == season) & ~np.isnan(preds[:, 0]) & ~np.isnan(d.mkt[:, 0]))[0]
            if len(idx) >= 20:
                o = outcomes_90(d, idx)
                per[f"{name}_{season}"] = {"model": scores(preds[idx], o), "market_close": scores(d.mkt[idx], o),
                                           "blend_close": scores(pool(preds[idx], d.mkt[idx], s.alpha), o)}
    run = {"run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "period": f"[{start},{day_iso(b)})",
           "refit_every_days": step, "seconds": round(time.time() - t0, 1), "settings": asdict(s),
           "scopes": res, "per_season": per}
    if store:
        rows = []
        for scope, r in {**res, **per}.items():
            flat = {"run_id": run["run_id"], "scope": scope, "period": run["period"], "settings": json.dumps(asdict(s)),
                    "created_at": db.now_iso()}
            for who, sc in r.items():
                if isinstance(sc, dict):
                    for k, v in sc.items():
                        flat[f"{who}_{k}"] = v
                else:
                    flat[who] = json.dumps(sc)
            rows.append(flat)
        db.upsert("backtest", rows, merge=False)
    return run


# ====================================================================== current fit (shared)
_fit_lock = threading.Lock()
_fit: Fit | None = None
_fit_key = None


def current_fit(force: bool = False) -> Fit:
    """Model fitted on everything up to today; refitted when new results land (or forced)."""
    global _fit, _fit_key
    with _fit_lock:
        key = (db.scalar("SELECT COUNT(*) FROM results WHERE completed=1"), today(),
               db.scalar("SELECT COUNT(home_goals_90) FROM results"),
               db.scalar("SELECT value FROM model_params WHERE name='settings'"),
               db.scalar("SELECT COUNT(*) FROM matches WHERE finalized_at IS NOT NULL"))
        if _fit is not None and not force and key == _fit_key:
            return _fit
        d = load_data(0)
        s = load_settings()
        t0 = time.time()
        f = Fit(d, s, today() + 1, warm=_fit)
        log.info("ratings fitted: %d matches, %d teams, %.1fs", f.n_matches, len(f.teams), time.time() - t0)
        _fit, _fit_key = f, key
        return f


def store_ratings(f: Fit):
    rows = f.ratings()
    for r in rows:
        r["as_of"] = day_iso(f.t - 1)
    db.upsert("team_ratings", rows, merge=False)
    active = [r for r in rows if r["last_match"] >= day_iso(f.t - 400)]
    db.upsert("team_ratings_history", active, merge=False)
    db.upsert("model_params", [{"name": "fit", "value": json.dumps(f.summary()), "updated_at": db.now_iso()}], merge=False)


# ====================================================================== lookup
def team_id(q, f: Fit | None = None) -> int:
    """ESPN team id from an id or a name ('Arsenal', 'man city', 'Bayern')."""
    if isinstance(q, int) or str(q).isdigit():
        return int(q)
    from .linker import norm
    want = norm(str(q))
    rows = db.query("SELECT team_id, name, short_name, abbreviation FROM teams")
    cands = []
    for r in rows:
        names = [norm(x) for x in (r["name"], r["short_name"], r["abbreviation"]) if x]
        if not names:
            continue
        if want in names:
            score = 0
        elif any(n.startswith(want) for n in names):
            score = 1
        elif any(want in n for n in names):
            score = 2
        else:
            continue
        recent = f.last_day.get(int(r["team_id"]), 0) if f else 0
        weight = float(f.team_weight[f.tix[int(r["team_id"])]]) if f and f.has(r["team_id"]) else 0
        cands.append((score, -recent, -weight, r["team_id"]))
    if not cands:
        raise KeyError(f"no team matches {q!r}")
    return int(sorted(cands)[0][3])


def team_name(tid: int) -> str:
    return db.scalar("SELECT name FROM teams WHERE team_id=?", (tid,)) or str(tid)


# ====================================================================== match simulation
def first_leg(h: int, a: int, league: str | None, season: int | None, before=None, stage=None):
    """Score of the first leg (as home_goals_of_h, goals_of_a) if (h vs a) is a second leg."""
    rows = db.query("SELECT home_goals, away_goals FROM results WHERE home_team_id=? AND away_team_id=? AND leg=1 "
                    "AND completed=1 AND league=? AND season=? AND (? IS NULL OR date<?) "
                    "AND (? IS NULL OR season_slug=?)", (a,h,league,season,before,before,stage,stage))
    if len(rows) == 1 and None not in rows[0].values():
        return rows[0]["away_goals"], rows[0]["home_goals"]
    return None


def red_cards(match_key: int, h: int, a: int) -> tuple[int, int]:
    rows = db.query("SELECT team_id, COUNT(*) n FROM key_events WHERE match_key=? AND type LIKE '%Red Card%' GROUP BY team_id",
                    (match_key,))
    m = {r["team_id"]: r["n"] for r in rows}
    return int(m.get(h, 0)), int(m.get(a, 0))


def remaining_fraction(minute: float, length: float = 95.0, k: float = 0.35) -> float:
    """Share of a match's goal expectation left after `minute` (scoring rises through a match)."""
    t = min(max(minute, 0.0), length)
    total = length + k * length ** 2 / (2 * 90)
    done = t + k * t ** 2 / (2 * 90)
    return max((total - done) / total, 0.004)


def simulate(f: Fit, h: int, a: int, n: int = 20000, neutral: bool = False, group: str | None = None,
             knockout: bool = False, leg1: tuple | None = None, market: dict | None = None,
             alpha: float | None = None, state: dict | None = None, seed: int | None = None,
             match_key: int | None = None, with_markets: bool = True) -> dict:
    """Monte Carlo forecast for one match. `state` = {'minute', 'home_score', 'away_score', 'home_red', 'away_red'}
    for in-play runs. `leg1` = (goals of h, goals of a) in the first leg when this is a second leg."""
    if h == a:
        raise ValueError("Choose two different teams")
    s = f.s
    alpha = s.alpha if alpha is None else alpha
    n = int(min(max(n, 100), 1_000_000))
    rng = np.random.default_rng(seed)
    mean, cov = f.eta(h, a, neutral, group, cov=s.uncertainty)
    M_model = integrated_matrix(mean, cov, f.rho, s.uncertainty)
    p_model = m1x2(M_model)
    mk_p = None
    if market and market.get("mkt_home"):
        mk_p = np.array([market["mkt_home"], market["mkt_draw"], market["mkt_away"]])
    shift = (0.0, 0.0)
    p_target = p_model
    rho = f.rho
    anchored = []
    if mk_p is not None and alpha < 1:
        p_target = pool(p_model, mk_p, alpha)
        anchored = ["1x2"]
        tl, tov = market.get("mkt_total_line"), market.get("mkt_over")
        if tl is not None and tov:
            # the market's main goal line sets the goal level; the 1X2 alone leaves it to the model,
            # which mis-prices totals (see totals_backtest)
            try:
                *shift, rho = solve_shift_total(mean, cov, f.rho, p_target, float(tl), float(tov), s.uncertainty)
                anchored.append("total")
            except ValueError:
                shift = solve_shift(mean, cov, f.rho, p_target, s.uncertainty)
        else:
            shift = solve_shift(mean, cov, f.rho, p_target, s.uncertainty)
    m_adj = mean + np.array(shift)
    eta = rng.multivariate_normal(m_adj, cov + np.eye(2) * 1e-12, size=n) if s.uncertainty else np.tile(m_adj, (n, 1))
    lam, mu = np.exp(eta[:, 0]), np.exp(eta[:, 1])
    out: dict = {}
    if state:
        minute = float(state.get("minute") or 0)
        frac = remaining_fraction(minute)
        rh, ra = int(state.get("home_red") or 0), int(state.get("away_red") or 0)
        lam_r = lam * frac * (0.72 ** rh) * (1.25 ** ra)
        mu_r = mu * frac * (0.72 ** ra) * (1.25 ** rh)
        hg = int(state.get("home_score") or 0) + rng.poisson(lam_r)
        ag = int(state.get("away_score") or 0) + rng.poisson(mu_r)
        out["in_play"] = {"minute": minute, "score": f"{state.get('home_score') or 0}-{state.get('away_score') or 0}",
                          "red_cards": [rh, ra], "goal_expectation_left": round(frac, 3),
                          "expected_remaining_goals": {"home": round(float(lam_r.mean()), 3), "away": round(float(mu_r.mean()), 3)}}
    else:
        # Draw conditionally in batches to keep high-run simulations within memory.
        hg, ag = np.empty(n, dtype=int), np.empty(n, dtype=int)
        for start in range(0, n, 4096):
            part = slice(start, min(start + 4096, n))
            matrix = dc_matrix(lam[part], mu[part], rho).reshape(len(lam[part]), -1)
            cdf = np.cumsum(matrix, axis=1)
            cell = np.minimum((cdf < rng.random(len(matrix))[:, None]).sum(1), cdf.shape[1] - 1)
            hg[part], ag[part] = np.divmod(cell, MAXG + 1)
    hw, dr, aw = (hg > ag).mean(), (hg == ag).mean(), (hg < ag).mean()
    sampled = dict(zip(("home_win", "draw", "away_win"), map(float, (hw, dr, aw))))
    headline = sampled if state else dict(zip(sampled, map(float, p_target)))
    out.update({
        "home": {"team_id": int(h), "name": team_name(h)}, "away": {"team_id": int(a), "name": team_name(a)},
        "venue": "neutral" if neutral else "home", "competition_group": group, "n_sims": n,
        "probabilities": {k: round(v, 5) for k, v in headline.items()},
        "sampled_probabilities": sampled,
        "probability_basis": "live simulation" if state else "pooled pre-match estimate" if mk_p is not None else "pre-match model",
        "model_and_market_basis": "pre-match",
        "mc_standard_error": round(float(math.sqrt(0.25 / n)), 4),
        "model": dict(zip(("home_win", "draw", "away_win"), (round(float(x), 4) for x in p_model))),
        "market": (dict(zip(("home_win", "draw", "away_win"), (round(float(x), 4) for x in mk_p))) | {"books": market.get("mkt_books")}
                   | ({"total_line": market["mkt_total_line"], "over": market["mkt_over"], "total_books": market.get("mkt_total_books")}
                      if market.get("mkt_over") else {}))
        if mk_p is not None else None,
        "anchored_to": anchored,
        "pooled": dict(zip(("home_win", "draw", "away_win"), (round(float(x), 4) for x in p_target))),
        "model_weight": round(float(alpha), 2) if mk_p is not None else 1.0,
        "expected_goals": {"home": round(float(hg.mean()), 3), "away": round(float(ag.mean()), 3)},
        "rating_uncertainty_sd": {"home": round(float(math.sqrt(max(cov[0, 0], 0))), 3), "away": round(float(math.sqrt(max(cov[1, 1], 0))), 3)},
    })
    tot = hg + ag
    out["totals"] = {f"over_{x}_5": round(float((tot > x).mean()), 4) for x in range(0, 6)}
    out["btts"] = round(float(((hg > 0) & (ag > 0)).mean()), 4)
    out["clean_sheet"] = {"home": round(float((ag == 0).mean()), 4), "away": round(float((hg == 0).mean()), 4)}
    diff = hg - ag
    out["margin"] = {"home_by_3+": round(float((diff >= 3).mean()), 4), "home_by_2": round(float((diff == 2).mean()), 4),
                     "home_by_1": round(float((diff == 1).mean()), 4), "draw": round(float((diff == 0).mean()), 4),
                     "away_by_1": round(float((diff == -1).mean()), 4), "away_by_2": round(float((diff == -2).mean()), 4),
                     "away_by_3+": round(float((diff <= -3).mean()), 4)}
    key = hg.astype(np.int64) * 100 + ag
    vals, cnt = np.unique(key, return_counts=True)
    order = np.argsort(-cnt, kind="stable")
    out["scorelines"] = [{"score": f"{int(vals[i]) // 100}-{int(vals[i]) % 100}", "count": int(cnt[i]), "p": float(cnt[i] / n)} for i in order]
    out["goals_distribution"] = {
        side: (np.bincount(goals, minlength=7) / n).tolist() for side, goals in (("home", hg), ("away", ag))}
    out["total_goals_distribution"] = (np.bincount(tot) / n).tolist()
    if knockout or leg1:
        # extra time (a third of a match, slightly slower) then a coin-flip shootout
        th, ta = hg + (leg1[0] if leg1 else 0), ag + (leg1[1] if leg1 else 0)
        level = th == ta
        eh = rng.poisson(lam * 0.3) * level
        ea = rng.poisson(mu * 0.3) * level
        th2, ta2 = th + eh, ta + ea
        pens = level & (th2 == ta2)
        pen_home = rng.random(n) < 0.5
        adv = (th2 > ta2) | (pens & pen_home)
        out["knockout"] = {"home_advance": round(float(adv.mean()), 4), "away_advance": round(float(1 - adv.mean()), 4),
                           "extra_time": round(float(level.mean()), 4), "penalties": round(float(pens.mean()), 4),
                           "first_leg": f"{leg1[0]}-{leg1[1]}" if leg1 else None}
    else:
        adv = None
    if with_markets:
        from . import markets
        mk = markets.build(f, h, a, hg, ag, rng, state=state, match_key=match_key, neutral=neutral, group=group, advance=adv)
        out["markets"] = mk["markets"]
        out["markets_info"] = mk["info"]
        out["players"] = mk["players"]
        out["anytime_scorer"] = {side: [{"player_id": p["player_id"], "name": p["name"], "xg_share": p["goal_share"],
                                         "p_score": p["anytime"]} for p in mk["players"] if p["team"] == side][:12]
                                 for side in ("home", "away")}
    elif not state:
        out["anytime_scorer"] = {"home": scorer_probs(h, out["expected_goals"]["home"], match_key),
                                 "away": scorer_probs(a, out["expected_goals"]["away"], match_key)}
    out["model_info"] = {"fitted_through": day_iso(f.t - 1), "matches": f.n_matches, "rho": round(f.rho, 4),
                         "shift_to_pooled": [round(shift[0], 4), round(shift[1], 4)]}
    return out


# ====================================================================== season simulation
def simulate_table(f: Fit, league: str = "eng.1", season: int | None = None, n: int = 20000, seed: int | None = None) -> dict:
    """Simulate the rest of a league season (or the UCL league phase) n times."""
    season = season or db.scalar("SELECT MAX(season) FROM results WHERE league=?", (league,))
    rows = db.query("SELECT * FROM results WHERE league=? AND season=? ORDER BY date", (league, season))
    ucl = league == "uefa.champions"
    if ucl:
        if season and season < 2024:
            raise ValueError("The 36-team Champions League phase began in 2024-25.")
        rows = [r for r in rows if r.get("season_slug") == "league-phase"]
    rows = [r for r in rows if r.get("status") not in ("STATUS_CANCELED", "STATUS_ABANDONED")]
    if not rows:
        raise ValueError("No fixtures for this competition and season.")
    teams = sorted({r["home_team_id"] for r in rows} | {r["away_team_id"] for r in rows})
    if league in ("eng.1", "uefa.champions"):
        games = 8 if ucl else 38
        expected_teams = 36 if ucl else 20
        appearances = [t for r in rows for t in (r["home_team_id"], r["away_team_id"])]
        pairs = [(r["home_team_id"], r["away_team_id"]) for r in rows]
        if ucl:
            pairs = [tuple(sorted(pair)) for pair in pairs]
        if (len(teams) != expected_teams or len(set(pairs)) != len(rows)
                or any(appearances.count(t) != games for t in teams)):
            raise ValueError("Season schedule is incomplete or contains duplicate fixtures.")
    latest = {r["match_key"]: r for r in db.query(
        "SELECT match_key,status_state,home_score,away_score,clock_seconds FROM matches WHERE season=? "
        "AND status_state IN ('in','post')", (season,))}
    for r in rows:
        m = latest.get(r["match_key"])
        if m and m["home_score"] is not None and m["away_score"] is not None:
            if m["status_state"] == "post" and not r["completed"]:
                r.update(completed=1, home_goals=m["home_score"], away_goals=m["away_score"])
            elif m["status_state"] == "in" and not r["completed"]:
                r.update(live_home=m["home_score"], live_away=m["away_score"], minute=(m["clock_seconds"] or 0)/60)
    ti = {t: k for k, t in enumerate(teams)}
    T = len(teams)
    pts, gf, ga, played = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    away_goals, wins, away_wins = np.zeros(T), np.zeros(T), np.zeros(T)
    opposition = np.zeros((T,T), dtype=int)
    todo = []
    for r in rows:
        h, a = ti[r["home_team_id"]], ti[r["away_team_id"]]
        opposition[h,a] += 1
        opposition[a,h] += 1
        if r["completed"] and r["home_goals"] is not None:
            hg, ag = r["home_goals"], r["away_goals"]
            gf[h] += hg; ga[h] += ag; gf[a] += ag; ga[a] += hg
            away_goals[a] += ag
            wins[h] += hg > ag
            wins[a] += ag > hg
            away_wins[a] += ag > hg
            played[h] += 1; played[a] += 1
            pts[h] += 3 if hg > ag else 1 if hg == ag else 0
            pts[a] += 3 if ag > hg else 1 if hg == ag else 0
        elif r["state"] in ("pre", "in") or not r["completed"]:
            if r["status"] in ("STATUS_CANCELED", "STATUS_ABANDONED"):
                continue
            todo.append(r)
    missing = [t for t in teams if not f.has(t)]
    if any(not f.has(r["home_team_id"]) or not f.has(r["away_team_id"]) for r in todo):
        raise ValueError("A remaining fixture has an unrated team.")
    standing_rows = db.query("SELECT * FROM standings WHERE competition=? AND season=?",
                             ({"eng.1":"epl", "uefa.champions":"ucl"}.get(league, league), season))
    official = {r["team_id"]:r for r in standing_rows if r["team_id"] in ti}
    if len(official) == T:
        for t, k in ti.items():
            row = official[t]
            if row.get("gamesPlayed") == played[k] and row.get("points") is not None:
                pts[k] = row["points"]
    rng = np.random.default_rng(seed)
    m = len(todo)
    sim_away, sim_wins, sim_awins = [np.tile(v, (n if m else 1,1)) for v in (away_goals, wins, away_wins)]
    if m:
        V = np.stack([np.stack([f._vec(r["home_team_id"], r["away_team_id"], 1.0 - (r["neutral"] or 0), league),
                                f._vec(r["away_team_id"], r["home_team_id"], 0.0, league)], 0) for r in todo], 0)  # (m, 2, p)
        used = np.nonzero(np.abs(V).sum((0, 1)))[0]
        Vu = V[:, :, used]
        mean = Vu @ f.theta[used]                                    # (m, 2)
        if f.s.uncertainty:
            E = np.zeros((f.p, len(used)))
            E[used, np.arange(len(used))] = 1
            S = f.lu.solve(E)[used]
            S = (S + S.T) / 2 + np.eye(len(used)) * 1e-10
            Lc = np.linalg.cholesky(S)
        sim_pts = np.tile(pts, (n, 1))
        sim_gf, sim_ga = np.tile(gf, (n, 1)), np.tile(ga, (n, 1))
        hi = np.array([ti[r["home_team_id"]] for r in todo])
        ai = np.array([ti[r["away_team_id"]] for r in todo])
        fractions = np.array([remaining_fraction(r["minute"]) if "minute" in r else 1.0 for r in todo])
        initial = np.array([(r.get("live_home", 0), r.get("live_away", 0)) for r in todo])
        all_goals = np.empty((n, m, 2), dtype=np.int16) if league == "eng.1" else None
        chunk = 2000
        for c0 in range(0, n, chunk):
            k = min(chunk, n - c0)
            if f.s.uncertainty:
                dth = rng.standard_normal((k, len(used))) @ Lc.T     # (k, u) parameter draws
                eta = mean[None] + np.einsum("mju,ku->kmj", Vu, dth)  # (k, m, 2)
            else:
                eta = np.broadcast_to(mean[None], (k, m, 2))
            g = initial + rng.poisson(np.exp(eta) * fractions[None,:,None])                             # (k, m, 2)
            hg, ag = g[..., 0], g[..., 1]
            hp = np.where(hg > ag, 3, np.where(hg == ag, 1, 0))
            ap = np.where(ag > hg, 3, np.where(hg == ag, 1, 0))
            rows_ = np.arange(c0, c0 + k)[:, None]
            if all_goals is not None:
                all_goals[c0:c0+k] = g
            if ucl:
                np.add.at(sim_away, (rows_, ai[None]), ag)
                np.add.at(sim_wins, (rows_, hi[None]), hg > ag)
                np.add.at(sim_wins, (rows_, ai[None]), ag > hg)
                np.add.at(sim_awins, (rows_, ai[None]), ag > hg)
            np.add.at(sim_pts, (rows_, hi[None]), hp)
            np.add.at(sim_pts, (rows_, ai[None]), ap)
            np.add.at(sim_gf, (rows_, hi[None]), hg)
            np.add.at(sim_ga, (rows_, hi[None]), ag)
            np.add.at(sim_gf, (rows_, ai[None]), ag)
            np.add.at(sim_ga, (rows_, ai[None]), hg)
    else:
        sim_pts, sim_gf, sim_ga = pts[None], gf[None], ga[None]
        n = 1
    gd = sim_gf - sim_ga
    criteria = [sim_pts, gd, sim_gf]
    if ucl:
        criteria.extend([sim_away, sim_wins, sim_awins, sim_pts @ opposition, gd @ opposition, sim_gf @ opposition])
    # Randomness resolves ties after the available sporting criteria.
    order = np.lexsort([rng.random(sim_pts.shape)] + [-x for x in reversed(criteria)], axis=1)
    if league == "eng.1":
        sorted_stats = [np.take_along_axis(x, order, axis=1) for x in criteria]
        ties = np.logical_and.reduce([np.diff(x,axis=1)==0 for x in sorted_stats])
        future_index = {r["match_key"]:j for j,r in enumerate(todo)}
        meetings = {(ti[r["home_team_id"]],ti[r["away_team_id"]]):r for r in rows}
        for trial in np.flatnonzero(ties.any(axis=1)):
            for group in np.split(np.arange(T), np.flatnonzero(~ties[trial])+1):
                if len(group) < 2:
                    continue
                tied = order[trial,group]
                head_points, head_away = np.zeros(len(tied)), np.zeros(len(tied))
                for ih,h in enumerate(tied):
                    for ia,a in enumerate(tied):
                        if ih == ia:
                            continue
                        match = meetings[h,a]
                        if match["completed"]:
                            gh,ga_ = match["home_goals"],match["away_goals"]
                        else:
                            gh,ga_ = all_goals[trial,future_index[match["match_key"]]]
                        head_points[ih] += 3 if gh>ga_ else int(gh==ga_)
                        head_points[ia] += 3 if ga_>gh else int(gh==ga_)
                        head_away[ia] += ga_
                order[trial,group] = tied[np.lexsort((-head_away,-head_points))]
    if not m and len(official) == T and sorted(r.get("rank") or 0 for r in official.values()) == list(range(1,T+1)) and all(
            official[t].get("gamesPlayed") == played[k] for t,k in ti.items()):
        order[0] = sorted(range(T), key=lambda k: official[teams[k]]["rank"])
    pos = np.empty_like(order)
    pos[np.arange(order.shape[0])[:, None], order] = np.arange(T)[None] + 1
    names = {r["team_id"]: r["name"] for r in db.query("SELECT team_id, name FROM teams")}
    cut = {"eng.1": [("champion", 1, 1), ("top_4", 1, 4), ("top_5", 1, 5), ("top_7", 1, 7), ("relegated", T - 2, T)],
           "uefa.champions": [("top_8_round_of_16", 1, 8), ("playoff_9_24", 9, 24), ("eliminated_25_36", 25, T)]}
    cut = cut.get(league, [("champion", 1, 1), ("top_4", 1, 4), ("bottom_3", T - 2, T)])
    table = []
    for k, t in enumerate(teams):
        row = {"team_id": int(t), "name": names.get(t), "played": int(played[k]), "points": int(pts[k]),
               "goal_difference": int(gf[k] - ga[k]), "expected_points": round(float(sim_pts[:, k].mean()), 2),
               "points_p10_p90": [int(np.percentile(sim_pts[:, k], 10)), int(np.percentile(sim_pts[:, k], 90))],
               "expected_position": round(float(pos[:, k].mean()), 2)}
        for label, lo, hi_ in cut:
            row[label] = round(float(((pos[:, k] >= lo) & (pos[:, k] <= hi_)).mean()), 4)
        row["position_distribution"] = [round(float((pos[:, k] == i).mean()), 4) for i in range(1, T + 1)]
        table.append(row)
    table.sort(key=lambda r: r["expected_position"])
    return {"league": league, "season": season, "n_sims": n, "teams": T, "remaining_matches": len(todo),
            "unrated_teams": missing, "tie_fallback": "random when available sporting criteria are exhausted", "fitted_through": day_iso(f.t - 1), "table": table}


# ====================================================================== live predictions (engine hook)
def match_context(mk: int) -> dict:
    """League slug, season, leg, neutral flag for a match from results/matches."""
    r = db.query("SELECT league, season, leg, neutral, season_slug FROM results WHERE match_key=?", (mk,))
    if r:
        return r[0]
    m = db.query("SELECT espn_league league, season, leg, neutral FROM matches WHERE match_key=?", (mk,))
    return m[0] if m else {}


async def match_market(m: dict, slug: str | None):
    """Only a quote captured before kickoff may anchor a match forecast."""
    from . import history
    kickoff = m.get("date_start")
    if not kickoff or not slug:
        return None
    if m.get("status_state") == "pre" and datetime.now(timezone.utc) < datetime.fromisoformat(kickoff):
        quote = await history.fetch_odds(m["match_key"], slug)
        if datetime.now(timezone.utc) < datetime.fromisoformat(kickoff) and quote and quote.get("mkt_books"):
            return quote
    rows = db.query("SELECT market_home,market_draw,market_away,market_books,market_total_line,market_over FROM predictions_history "
                    "WHERE match_key=? AND phase='pre' AND julianday(captured_at)<julianday(?) "
                    "AND market_home IS NOT NULL ORDER BY captured_at DESC LIMIT 1", (m["match_key"], kickoff))
    if rows:
        return {f"mkt_{k}": rows[0][f"market_{k}"] for k in ("home", "draw", "away", "books", "total_line", "over")}
    return None


def forecast_match(m: dict, market: dict | None, n: int = 20000, f: Fit | None = None, seed: int | None = None) -> dict | None:
    f = f or current_fit()
    h, a = m.get("home_team_id"), m.get("away_team_id")
    if not (h and a and f.has(h) and f.has(a)):
        return None
    if m.get("status_state") == "pre" and m.get("date_start") and datetime.fromisoformat(m["date_start"]) <= datetime.now(timezone.utc):
        raise ValueError("Kickoff has passed and live state is unavailable.")
    if m.get("status_state") == "post":
        raise ValueError("Match has finished. Historical forecasts are available in predictions_history.")
    if m.get("status_state") == "in" and ((m.get("period") or 0) > 2 or m.get("clock_seconds") is None):
        raise ValueError("A regulation-time live clock is required for this forecast.")
    ctx = match_context(m["match_key"])
    league = ctx.get("league") or m.get("espn_league")
    neutral = bool(ctx.get("neutral") or m.get("neutral"))
    leg = ctx.get("leg")
    leg1 = first_leg(h, a, league, ctx.get("season"), m.get("date_start"), ctx.get("season_slug")) if leg == 2 else None
    knockout = leg1 is not None or (ctx.get("season_slug") == "final")
    state = None
    if m.get("status_state") == "in":
        rh, ra = red_cards(m["match_key"], h, a)
        state = {"minute": (m.get("clock_seconds") or 0) / 60, "home_score": m.get("home_score") or 0,
                 "away_score": m.get("away_score") or 0, "home_red": rh, "away_red": ra, "period": m.get("period")}
    res = simulate(f, h, a, n=n, neutral=neutral, group=league, knockout=knockout, leg1=leg1, market=market, state=state,
                   seed=seed, match_key=m["match_key"])
    if leg == 1:
        res["knockout_note"] = "First leg only. Advancement requires a return-leg forecast."
    elif leg == 2 and leg1 is None:
        res["knockout_note"] = "A unique completed first-leg score was unavailable."
    res["match_key"] = m["match_key"]
    return res


def scorer_probs(team: int, team_rate: float, match_key: int | None = None, days: int = 150, top: int | None = None) -> list[dict]:
    """Anytime-goalscorer chances: each player's share of the team's expected goals in recent matches
    with play-by-play (EPL + UCL), times the simulated team scoring rate. If the line-up is out, only
    the named squad counts (starters full share, substitutes a third)."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    rows = db.query(
        "SELECT s.player_id, SUM(s.xg) xg, COUNT(DISTINCT s.match_key) apps FROM shots s JOIN matches m ON m.match_key=s.match_key "
        "WHERE s.team_id=? AND s.xg IS NOT NULL AND COALESCE(s.own_goal,0)=0 AND COALESCE(s.shootout,0)=0 "
        "AND m.status_state='post' AND m.date_start>=? AND s.player_id IS NOT NULL GROUP BY s.player_id", (team, since))
    total = sum(r["xg"] for r in rows)
    if total <= 0:
        return []
    share = {r["player_id"]: r["xg"] / total for r in rows}
    lineup = db.query("SELECT player_id, player_name, starter FROM lineups WHERE match_key=? AND team_id=?",
                      (match_key, team)) if match_key else []
    names = {}
    if lineup:
        avail = {r["player_id"]: (1.0 if r["starter"] else 0.33) for r in lineup}
        names = {r["player_id"]: r["player_name"] for r in lineup}
        share = {p: v * avail[p] for p, v in share.items() if p in avail}
        z = sum(share.values())
        share = {p: v / z for p, v in share.items()} if z else {}
    ids = list(share)
    if ids:
        for r in db.query("SELECT player_id, display_name FROM players WHERE player_id IN (%s)" % ",".join("?" * len(ids)), ids):
            names.setdefault(r["player_id"], r["display_name"])
    out = [{"player_id": p, "name": names.get(p), "xg_share": round(v, 4),
            "p_score": round(1 - math.exp(-team_rate * v), 4)} for p, v in share.items()]
    out.sort(key=lambda r: -r["p_score"])
    return out[:top]


def market_rows(m: dict, res: dict) -> list[dict]:
    """The simulation's markets as market_probs rows (one per selection)."""
    ip = res.get("in_play") or {}
    ctx = {"match_key": m["match_key"], "phase": "live" if ip else "pre", "issued_at": db.now_iso(),
           "competition": m.get("competition"), "date_start": m.get("date_start"), "home_team": res["home"]["name"],
           "away_team": res["away"]["name"], "n_sims": res["n_sims"], "minute": ip.get("minute"), "score": ip.get("score")}
    return [{**ctx, **r, "ord": i} for i, r in enumerate(res.get("markets") or [])]


def prediction_row(m: dict, res: dict) -> dict:
    p = res["probabilities"]
    row = {"match_key": m["match_key"], "competition": m.get("competition"), "date_start": m.get("date_start"),
           "name": m.get("name"), "phase": "live" if res.get("in_play") else "pre", "issued_at": db.now_iso(),
           "home_team_id": res["home"]["team_id"], "away_team_id": res["away"]["team_id"],
           "home_team": res["home"]["name"], "away_team": res["away"]["name"],
           "p_home": p["home_win"], "p_draw": p["draw"], "p_away": p["away_win"],
           "model_home": res["model"]["home_win"], "model_draw": res["model"]["draw"], "model_away": res["model"]["away_win"],
           "xg_home": res["expected_goals"]["home"], "xg_away": res["expected_goals"]["away"],
           "over_2_5": res["totals"]["over_2_5"], "btts": res["btts"], "n_sims": res["n_sims"],
           "top_score": res["scorelines"][0]["score"], "scorelines": res["scorelines"], "detail": res}
    row.update(market_home=None, market_draw=None, market_away=None, market_books=None, market_total_line=None, market_over=None,
               p_home_advance=None, p_away_advance=None, minute=None, score=None)
    if res.get("market"):
        row.update(market_home=res["market"]["home_win"], market_draw=res["market"]["draw"], market_away=res["market"]["away_win"],
                   market_books=res["market"].get("books"), market_total_line=res["market"].get("total_line"),
                   market_over=res["market"].get("over"))
    if res.get("knockout"):
        row.update(p_home_advance=res["knockout"]["home_advance"], p_away_advance=res["knockout"]["away_advance"])
    if res.get("in_play"):
        row.update(minute=res["in_play"]["minute"], score=res["in_play"]["score"])
    return row


# ====================================================================== CLI
def cli(a):
    import asyncio
    logging.getLogger("openpitch").setLevel(logging.INFO)
    if a.command == "fit":
        f = current_fit(force=True)
        store_ratings(f)
        print(json.dumps(f.summary(), indent=2))
        for r in f.ratings()[:25]:
            print(f"{r['rank']:>3}  {r['name']!s:28} {r['league']:16} att {r['attack']:+.3f}  def {r['defence']:+.3f}  "
                  f"xGF {r['xg_for_vs_avg']:.2f}  xGA {r['xg_against_vs_avg']:.2f}")
    elif a.command == "backtest" and getattr(a, "corners", False):
        from . import markets
        print(json.dumps(markets.corner_backtest(), indent=1))
    elif a.command == "backtest" and getattr(a, "totals", False):
        totals_backtest()
    elif a.command == "backtest":
        d = load_data(0)
        s = load_settings()
        if a.tune:
            s = tune(d, s)
            save_settings(s, note="tuned on 2022-23 walk-forward")
        elif a.tune_alpha:
            s = tune_alpha(d, s)
            save_settings(s, note="market weight tuned on 2021-23 walk-forward")
        run = backtest(d, s, start=(a.from_month + "-01") if getattr(a, "from_month", None) else "2023-08-01",
                       step=getattr(a, "step", None) or 7)
        print(json.dumps({k: v for k, v in run.items() if k != "settings"} | {"settings": run["settings"]}, indent=1, default=str))
    elif a.command == "simulate":
        f = current_fit()
        if a.match_key:
            m = db.query("SELECT * FROM matches WHERE match_key=?", (a.match_key,)) or \
                db.query("SELECT match_key, league espn_league, date date_start, home_team_id, away_team_id, neutral, state status_state, "
                         "home_goals home_score, away_goals away_score FROM results WHERE match_key=?", (a.match_key,))
            if not m:
                raise SystemExit("unknown match key")
            m = m[0]
            from . import history, net
            slug = match_context(a.match_key).get("league") or m.get("espn_league")

            async def odds():
                try:
                    return await match_market(m, slug)
                finally:
                    await net.close()
            market = asyncio.run(odds()) if slug else None
            try:
                res = forecast_match(m, market, n=a.n, f=f)
            except ValueError as exc:
                raise SystemExit(str(exc)) from None
        else:
            if not (a.action and a.target):
                raise SystemExit('simulate needs two teams ("Arsenal" "Chelsea") or --match-key')
            try:
                h, aw = team_id(a.action, f), team_id(a.target, f)
            except KeyError as exc:
                raise SystemExit(exc.args[0]) from None
            if not (f.has(h) and f.has(aw)):
                raise SystemExit("one of the teams has no rating yet")
            grp = f.tleague[f.tix[h]] if f.has(h) and f.has(aw) and f.tleague[f.tix[h]] == f.tleague[f.tix[aw]] else "uefa.champions"
            try:
                res = simulate(f, h, aw, n=a.n, neutral=a.neutral, group=grp, knockout=a.knockout)
            except ValueError as exc:
                raise SystemExit(str(exc)) from None
        if res is None:
            raise SystemExit("one of the teams has no rating yet")
        print(json.dumps(res, indent=1) if a.json else render(res, full=getattr(a, "markets", False)))
    elif a.command == "table":
        f = current_fit()
        league = {"epl": "eng.1", "ucl": "uefa.champions"}.get(a.action or "epl", a.action or "eng.1")
        try:
            res = simulate_table(f, league, a.season, n=a.n)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        if a.json:
            print(json.dumps(res, indent=1))
        else:
            cols = [k for k in res["table"][0] if k not in ("team_id", "name", "played", "points", "goal_difference",
                                                             "expected_points", "points_p10_p90", "expected_position", "position_distribution")]
            print(f"{res['league']} {res['season']}: {res['n_sims']} simulations of {res['remaining_matches']} remaining matches")
            print(f"{'team':26} {'P':>3} {'Pts':>4} {'xPts':>6} {'xPos':>5} " + " ".join(f"{c[:12]:>12}" for c in cols))
            for r in res["table"]:
                print(f"{r['name']!s:26} {r['played']:>3} {r['points']:>4} {r['expected_points']:>6.1f} {r['expected_position']:>5.1f} "
                      + " ".join(f"{100 * r[c]:>11.1f}%" for c in cols))


def render_markets(r: dict, full: bool = False) -> list[str]:
    """Headline line per market (or every selection with full=True)."""
    rows = r.get("markets") or []
    if not rows:
        return []
    by: dict[str, list] = {}
    for x in rows:
        by.setdefault(x["market"], []).append(x)
    pc = lambda x: f"{100 * x:.1f}%"

    def sel(x):
        extra = []
        if x["push"]:
            extra.append(f"push {pc(x['push'])}")
        if x["half_win"]:
            extra.append(f"half-win {pc(x['half_win'])}")
        if x["half_loss"]:
            extra.append(f"half-loss {pc(x['half_loss'])}")
        return f"{x['selection']} {pc(x['p'])}" + (f" ({', '.join(extra)})" if extra else "")
    out = ["", f"  markets ({len(rows)} selections settled on the same {r['n_sims']:,} simulations, probabilities)"]
    if full:
        for k, xs in by.items():
            if k == "winner" and len(xs) != 2:
                continue
            out.append(f"  {k}")
            out += [f"      {sel(x)}" for x in xs]
        return out
    pick = lambda k, f=lambda x: True, top=None: [sel(x) for x in by.get(k, []) if f(x)][:top]
    near = lambda line: lambda x: x["line"] is not None and abs(x["line"] - line) < 1e-9
    xg = r["expected_goals"]
    main_spread = -0.5 if xg["home"] >= xg["away"] else 0.5
    ko = len(by.get("winner", [])) == 2              # league matches: "winner" is the 3-way result again
    lines = [("game result (90')", pick("game_result")), ("to advance", pick("winner") if ko else []),
             ("double chance", pick("double_chance")), ("winner, push if tied", pick("winner_push_if_tied")),
             ("result, 2 up", pick("result_2_up")),
             ("spread", pick("spread", lambda x: x["line"] in (main_spread, -main_spread, 0.0) and
                             ((x["side"] == "home" and x["line"] in (main_spread, 0.0)) or (x["side"] == "away" and x["line"] in (-main_spread, 0.0))))),
             ("total", pick("total", lambda x: x["line"] in (2.25, 2.5, 2.75))),
             ("total goals", pick("total_goals")),
             (f"{r['home']['name'][:14]} goals", pick("home_total_goals", lambda x: x["line"] in (0.5, 1.5, 2.5) and x["side"] == "over")),
             (f"{r['away']['name'][:14]} goals", pick("away_total_goals", lambda x: x["line"] in (0.5, 1.5, 2.5) and x["side"] == "over")),
             ("both teams score", pick("btts")), ("first team to score", pick("first_team_to_score")),
             ("half time", pick("half_time_result")),
             ("half time / full time", [sel(x) for x in sorted(by.get("half_time_full_time", []), key=lambda x: -x["p"])][:5]),
             ("correct score", [sel(x) for x in sorted(by.get("correct_score", []), key=lambda x: -x["p"])][:6]),
             ("total corners", pick("total_corners", lambda x: x["line"] in (8.5, 9.5, 10.5, 11.5) and x["side"] == "over")),
             ("most corners", pick("most_corners")),
             ("anytime scorer", pick("anytime_scorer", top=6)), ("first scorer", pick("first_scorer", top=5)),
             ("score or assist", [sel(x) for x in sorted(by.get("score_or_assist", []), key=lambda x: -x["p"])][:6])]
    for label, items in lines:
        if items:
            out.append(f"  {label:22}" + "   ".join(items))
    return out


def render(r: dict, full: bool = False) -> str:
    p, mo = r["probabilities"], r["model"]
    lines = [f"{r['home']['name']} v {r['away']['name']}  ({r['venue']}, {r['n_sims']:,} simulations)"]
    if r.get("in_play"):
        ip = r["in_play"]
        lines.append(f"  in play: {ip['score']} at {ip['minute']:.0f}'  red cards {ip['red_cards']}")
    lines.append(f"  win/draw/win      {100 * p['home_win']:5.1f}%  {100 * p['draw']:5.1f}%  {100 * p['away_win']:5.1f}%   "
                 f"(+/- {100 * 1.96 * r['mc_standard_error']:.1f} pts simulation error)")
    lines.append(f"  model only        {100 * mo['home_win']:5.1f}%  {100 * mo['draw']:5.1f}%  {100 * mo['away_win']:5.1f}%")
    if r.get("market"):
        mk = r["market"]
        lines.append(f"  market (de-vig)   {100 * mk['home_win']:5.1f}%  {100 * mk['draw']:5.1f}%  {100 * mk['away_win']:5.1f}%   "
                     f"{mk.get('books')} books, model weight {r['model_weight']:.2f}")
    xg = r["expected_goals"]
    lines.append(f"  expected goals    {xg['home']:.2f} - {xg['away']:.2f}   over 2.5 {100 * r['totals']['over_2_5']:.1f}%   "
                 f"BTTS {100 * r['btts']:.1f}%")
    lines.append("  likely scores     " + "  ".join(f"{s['score']} {100 * s['p']:.1f}%" for s in r["scorelines"][:8]))
    if r.get("knockout"):
        k = r["knockout"]
        lines.append(f"  to advance        {100 * k['home_advance']:.1f}% / {100 * k['away_advance']:.1f}%   extra time "
                     f"{100 * k['extra_time']:.1f}%  penalties {100 * k['penalties']:.1f}%")
    for side in ("home", "away"):
        sc = (r.get("anytime_scorer") or {}).get(side) or []
        if sc:
            lines.append(f"  {r[side]['name'][:16]:16}  " + "  ".join(f"{x['name']} {100 * x['p_score']:.0f}%" for x in sc[:5]))
    lines += render_markets(r, full)
    return "\n".join(lines)
