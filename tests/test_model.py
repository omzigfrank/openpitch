import numpy as np

from openpitch import history, predict


def test_dc_matrix_is_a_distribution_and_moves_draws():
    M = predict.dc_matrix(1.4, 1.1, -0.08)
    assert abs(M.sum() - 1) < 1e-9
    p = predict.m1x2(M)
    p0 = predict.m1x2(predict.dc_matrix(1.4, 1.1, 0.0))
    assert abs(p.sum() - 1) < 1e-9
    assert p[1] > p0[1]  # negative rho inflates low-score draws


def test_integrated_matrix_widens_with_uncertainty():
    mean = np.log([2.2, 0.8])
    sure = predict.m1x2(predict.integrated_matrix(mean, np.zeros((2, 2)), 0.0))
    unsure = predict.m1x2(predict.integrated_matrix(mean, np.diag([0.09, 0.09]), 0.0))
    assert unsure[0] < sure[0]  # uncertainty pulls a favourite toward 50/50


def test_pool_endpoints():
    pm, pk = np.array([0.6, 0.25, 0.15]), np.array([0.4, 0.3, 0.3])
    assert np.allclose(predict.pool(pm, pk, 1.0), pm)
    assert np.allclose(predict.pool(pm, pk, 0.0), pk)
    mid = predict.pool(pm, pk, 0.5)
    assert pk[0] < mid[0] < pm[0]


def test_solve_shift_hits_target():
    mean, cov = np.log([1.5, 1.1]), np.diag([0.02, 0.02])
    target = np.array([0.40, 0.28, 0.32])
    sh = predict.solve_shift(mean, cov, -0.05, target)
    p = predict.m1x2(predict.integrated_matrix(mean, cov, -0.05, shift=sh))
    assert abs(p[0] - target[0]) < 1e-4 and abs(p[2] - target[2]) < 1e-4


def test_scores_rps_perfect_and_uniform():
    o = np.array([[1, 0, 0], [0, 0, 1]], float)
    assert predict.scores(o.copy(), o)["rps"] == 0
    u = np.full((2, 3), 1 / 3)
    assert predict.scores(u, o)["rps"] > 0.2


def test_remaining_fraction_monotone():
    xs = [predict.remaining_fraction(m) for m in (0, 30, 60, 90, 120)]
    assert xs[0] == 1.0 and all(a > b for a, b in zip(xs, xs[1:4])) and xs[-1] > 0


def test_parse_odds_devigs_and_skips_live_feed():
    items = [
        {"provider": {"id": "2000"}, "homeTeamOdds": {"odds": {"value": 401}}},  # settled / in-play feed
        {"provider": {"id": "1001"}, "homeTeamOdds": {"close": {"moneyLine": {"value": 2.9}}, "open": {"moneyLine": {"value": 3.9}}},
         "awayTeamOdds": {"close": {"moneyLine": {"value": 2.5}}, "open": {"moneyLine": {"value": 1.9}}},
         "drawOdds": {"moneyLine": 230}},
    ]
    o = history.parse_odds(items)
    assert o["mkt_books"] == 1
    assert abs(o["mkt_home"] + o["mkt_draw"] + o["mkt_away"] - 1) < 1e-4
    assert o["mkt_overround"] > 1


def test_result_row_blanks_missing_box_score():
    e = {"id": "1", "season": {"year": 2022}, "competitions": [{"date": "2023-03-01T19:45Z", "status": {"type": {
        "completed": True, "name": "STATUS_FULL_TIME", "state": "post"}}, "competitors": [
        {"homeAway": "home", "score": "4", "winner": True, "team": {"id": "359", "displayName": "Arsenal"},
         "statistics": [{"name": "totalShots", "displayValue": "0"}, {"name": "shotsOnTarget", "displayValue": "0"}]},
        {"homeAway": "away", "score": "0", "team": {"id": "368", "displayName": "Everton"},
         "statistics": [{"name": "totalShots", "displayValue": "0"}]}]}]}
    r = history.result_row("eng.1", e)
    assert r["home_goals"] == 4 and r["winner"] == "home"
    assert r["home_shots"] is None and r["away_sot"] is None


def test_regulation_score_is_not_the_aggregate_or_the_after_extra_time_score():
    comp = {"competitors": [
        {"homeAway": "home", "score": "5", "linescores": [{"displayValue": x} for x in ("1","2","1","1")]},
        {"homeAway": "away", "score": "0", "linescores": [{"displayValue": "0"}] * 4},
    ]}
    assert history.regulation_score(comp) == (3, 0)
    comp["competitors"][0]["linescores"].pop()
    assert history.regulation_score(comp) is None


def test_shot_model_uses_only_training_rows():
    from types import SimpleNamespace

    n = 102
    d = SimpleNamespace(sot=np.full((n, 2), 2.0), off_target=np.zeros((n, 2)),
                        hg=np.ones(n), ag=np.ones(n), xh=np.full(n, np.nan), xa=np.full(n, np.nan))
    idx = np.arange(n - 1)
    coefs, xh, xa = predict.shot_targets(d, idx)
    d.hg[-1] = 60
    altered, _, _ = predict.shot_targets(d, idx)
    assert np.allclose(coefs, (0.5, 0.0))
    assert np.allclose(xh, xa) and np.allclose(xh, 1)
    assert np.array_equal(coefs, altered)
