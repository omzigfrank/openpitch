"""Every market is settled on the same simulated matches, so the markets must agree with each other."""
import numpy as np
import pytest

from openpitch import markets, predict


def by(rows, market):
    return {r["selection"]: r for r in rows if r["market"] == market}


def test_asian_settlement():
    vals, probs = np.array([-1.0, 0.0, 1.0, 2.0]), np.array([0.2, 0.3, 0.3, 0.2])
    assert markets.asian(vals, probs, -0.5) == (0.5, 0.0, 0.0, 0.0)          # half line: win if ahead
    w, hw, pu, hl = markets.asian(vals, probs, 0.0)                          # whole line: draw pushes
    assert (w, hw, pu, hl) == (0.5, 0.0, 0.3, 0.0)
    w, hw, pu, hl = markets.asian(vals, probs, -0.25)                        # quarter: draw loses half
    assert (w, hw, pu, hl) == (0.5, 0.0, 0.0, 0.3)
    w, hw, pu, hl = markets.asian(vals, probs, -1.25)                        # win by 1 = half loss, by 2 = win
    assert (w, hw, pu, hl) == (0.2, 0.0, 0.0, 0.3)
    w, hw, pu, hl = markets.asian(vals, probs, -0.75)                        # win by 1 = half win
    assert (w, hw, pu, hl) == (0.2, 0.3, 0.0, 0.0)


def test_rows_carry_probabilities_not_odds():
    r = markets.row("x", "y", 0.5, push=0.25)
    assert "fair_odds" not in r and (r["p"], r["push"]) == (0.5, 0.25)


def test_goal_times_follow_the_in_play_curve():
    rng = np.random.default_rng(3)
    t = markets.goal_times(rng, np.zeros(200_000))
    assert t.min() >= 0 and t.max() <= markets.LENGTH
    first_half = (t < markets.HALF).mean()
    assert abs(first_half - (1 - predict.remaining_fraction(markets.HALF))) < 0.005
    late = markets.goal_times(rng, np.full(1000, 80.0))
    assert late.min() >= 80


POOL = {"ids": [1, 2, 3], "names": ["Striker", "Winger", "Playmaker"], "goal": np.array([0.6, 0.3, 0.1]),
        "assist": np.array([0.1, 0.3, 0.6]), "lineup": False, "has_goal": True, "has_assist": True}


@pytest.fixture
def stub(monkeypatch):
    def pool(team, match_key=None, days=150):
        p = {k: (v.copy() if isinstance(v, np.ndarray) else list(v) if isinstance(v, list) else v) for k, v in POOL.items()}
        p["team_id"] = team
        p["ids"] = [team * 100 + i for i in POOL["ids"]]
        return p
    monkeypatch.setattr(markets, "player_pool", pool)
    monkeypatch.setattr(markets, "goal_rates", lambda: {"own_goal": 0.03, "assisted": 0.6, "goals_seen": 1000})
    monkeypatch.setattr(markets, "simulate_corners", lambda rng, n, *a, **k: {
        "home": rng.poisson(5.2, n), "away": rng.poisson(4.4, n), "expected": [5.2, 4.4], "dispersion_k": None,
        "so_far": None, "fitted_matches": 0})
    monkeypatch.setattr(predict, "team_name", lambda t: f"T{t}")


def sim(n=40_000, lam=1.6, mu=1.1, seed=11):
    rng = np.random.default_rng(seed)
    return rng.poisson(lam, n), rng.poisson(mu, n), rng


def test_markets_are_mutually_consistent(stub):
    hg, ag, rng = sim()
    out = markets.build(None, 1, 2, hg, ag, rng)
    rows = out["markets"]
    gr = by(rows, "game_result")
    H, D, A = gr["home"]["p"], gr["draw"]["p"], gr["away"]["p"]
    assert abs(H + D + A - 1) < 1e-4
    dc = by(rows, "double_chance")
    assert abs(dc["home_or_draw"]["p"] - (H + D)) < 1e-4 and abs(dc["home_or_away"]["p"] - (H + A)) < 1e-4
    dnb = by(rows, "winner_push_if_tied")
    assert dnb["home"]["p"] == H and dnb["home"]["push"] == D
    sp = by(rows, "spread")
    assert sp["home -0.5"]["p"] == H
    assert sp["away +0.5"]["p"] == pytest.approx(D + A, abs=1e-4)
    assert sp["home +0"]["push"] == pytest.approx(D, abs=1e-4)
    cs = by(rows, "correct_score")
    assert abs(sum(r["p"] for r in cs.values()) - 1) < 1e-3
    home_cs = sum(r["p"] for k, r in cs.items() if k == "other home win" or ("-" in k and k[0].isdigit() and int(k.split("-")[0]) > int(k.split("-")[1])))
    assert home_cs == pytest.approx(H, abs=1e-3)
    tg = by(rows, "total_goals")
    assert abs(sum(r["p"] for r in tg.values()) - 1) < 1e-3
    tot = by(rows, "total")
    assert tot["over 2.5"]["p"] + tot["under 2.5"]["p"] == pytest.approx(1, abs=1e-4)
    assert tot["over 2.5"]["p"] == pytest.approx(1 - tg["0"]["p"] - tg["1"]["p"] - tg["2"]["p"], abs=1e-3)
    assert tot["over 3"]["push"] == pytest.approx(tg["3"]["p"], abs=1e-4)
    htft = by(rows, "half_time_full_time")
    assert abs(sum(r["p"] for r in htft.values()) - 1) < 1e-3
    assert sum(htft[f"{x}/home"]["p"] for x in ("home", "draw", "away")) == pytest.approx(H, abs=1e-3)
    ht = by(rows, "half_time_result")
    assert sum(r["p"] for r in ht.values()) == pytest.approx(1, abs=1e-4)
    assert ht["draw"]["p"] > D                      # fewer goals by half time, more level scores
    ft = by(rows, "first_team_to_score")
    assert sum(r["p"] for r in ft.values()) == pytest.approx(1, abs=1e-4)
    assert ft["no_goal"]["p"] == pytest.approx(cs["0-0"]["p"], abs=1e-4)
    two = by(rows, "result_2_up")
    assert two["home"]["p"] >= H and two["away"]["p"] >= A and two["draw"]["p"] == D
    btts = by(rows, "btts")
    assert btts["yes"]["p"] == pytest.approx(1 - by(rows, "home_exact_goals")["0"]["p"] - by(rows, "away_exact_goals")["0"]["p"]
                                             + cs["0-0"]["p"], abs=1e-3)
    fs = by(rows, "first_scorer")
    assert sum(r["p"] for r in fs.values()) == pytest.approx(1, abs=1e-3)   # every player + no goal + own goal
    for p in out["players"]:
        assert p["first"] <= p["anytime"] <= p["score_or_assist"]
        assert p["hat_trick"] <= p["two_or_more"] <= p["anytime"]
    # player goals add up to team goals, less own goals
    exp_player_goals = sum(p["anytime"] for p in out["players"] if p["team"] == "home")
    assert exp_player_goals < hg.mean()
    co = by(rows, "total_corners")
    assert co["over 10"]["p"] + co["under 10"]["p"] + co["over 10"]["push"] == pytest.approx(1, abs=1e-4)
    mc = by(rows, "most_corners")
    assert sum(r["p"] for r in mc.values()) == pytest.approx(1, abs=1e-4)


def test_knockout_winner_uses_advancement(stub):
    hg, ag, rng = sim(n=5000)
    adv = rng.random(5000) < 0.62
    rows = markets.build(None, 1, 2, hg, ag, rng, advance=adv)["markets"]
    w = by(rows, "winner")
    assert set(w) == {"home", "away"} and w["home"]["p"] == pytest.approx(adv.mean(), abs=1e-9)


def test_in_play_keeps_goals_already_scored(stub, monkeypatch):
    # home led 2-0 by the 30th minute; the striker (id 101) scored the first
    monkeypatch.setattr(markets, "scored_so_far", lambda mk, h, a: [
        {"side": 0, "t": 12.0, "scorer": 101, "scorer_name": "Striker", "assister": 103, "assister_name": "Playmaker", "own_goal": False},
        {"side": 0, "t": 29.0, "scorer": 102, "scorer_name": "Winger", "assister": None, "assister_name": None, "own_goal": False}])
    n = 5000
    rng = np.random.default_rng(5)
    hg = 2 + rng.poisson(0.9, n)
    ag = rng.poisson(0.6, n)
    out = markets.build(None, 1, 2, hg, ag, rng, state={"minute": 30, "period": 1, "home_score": 2, "away_score": 0}, match_key=99)
    rows = out["markets"]
    assert by(rows, "first_team_to_score")["home"]["p"] == 1.0
    assert by(rows, "result_2_up")["home"]["p"] == 1.0          # already two up: paid whatever happens
    pl = {p["player_id"]: p for p in out["players"]}
    assert pl[101]["anytime"] == 1.0 and pl[101]["first"] == 1.0
    assert pl[103]["to_assist"] == 1.0 and pl[103]["score_or_assist"] == 1.0
    assert by(rows, "btts")["yes"]["p"] == pytest.approx((ag > 0).mean(), abs=1e-9)


def test_picks_settle_on_the_90_minute_score():
    from openpitch import picks
    assert picks.won("game_result", "home", 2, 1) is True and picks.won("game_result", "draw", 2, 1) is False
    assert picks.won("double_chance", "draw_or_away", 1, 1) is True
    assert picks.won("btts", "no", 2, 0) is True and picks.won("btts", "yes", 2, 0) is False
    assert picks.won("total", "under 2.5", 1, 1) is True and picks.won("total", "over 2.5", 2, 1) is True
    assert picks.won("spread", "away +0.5", 1, 1) is True and picks.won("spread", "home -1.5", 2, 1) is False
    assert picks.won("home_total_goals", "over 1.5", 2, 0) is True
    assert not picks.eligible("spread", "home -1", -1.0) and not picks.eligible("winner_push_if_tied", "home", None)
    assert not picks.eligible("anytime_scorer", "Someone", None) and picks.eligible("total", "over 2.5", 2.5)


def test_best_pick_is_the_call_that_stands_out_not_the_likeliest():
    from openpitch import db, picks
    db.init()
    games = [(2, 1)] * 45 + [(1, 1)] * 27 + [(0, 1)] * 28          # home 45%, draw 27%, away 28%
    db.upsert("results", [{"match_key": 700000 + i, "league": "tst.1", "season": 2025, "date": "2026-01-01T15:00Z",
                           "completed": 1, "home_goals": h, "away_goals": a} for i, (h, a) in enumerate(games)])
    picks._base_cache.clear()
    n, base = picks.base_rates("tst.1")
    assert n == 100 and abs(base[("game_result", "home")] - 0.45) < 1e-9 and base[("total", "over 0.5")] == 1.0
    res = [markets.row("game_result", "home", 0.74), markets.row("game_result", "draw", 0.16),
           markets.row("total", "over 0.5", 0.97, side="over", line=0.5),          # likeliest, but every game has a goal
           markets.row("btts", "yes", 0.80)]                                        # 80% where 72% is normal: small lift
    got = picks.best_pick(res, "tst.1")
    assert (got["market"], got["selection"]) == ("game_result", "home") and abs(got["lift"] - 0.29) < 1e-9
    assert picks.best_pick([markets.row("game_result", "home", 0.4)], "tst.1") is None   # nothing more likely than not



def test_score_corrections_file_is_well_formed():
    import csv
    from openpitch import audit
    rows = list(csv.DictReader(audit.CORRECTIONS.open(encoding="utf-8")))
    assert len(rows) > 100
    assert len({r["match_key"] for r in rows}) == len(rows)
    for r in rows:
        assert r["note"] in {"corrected", "awarded", "disputed", "duplicate"}
        assert r["evidence"]
        int(r["match_key"])
        if r["note"] in {"corrected", "awarded"}:
            assert int(r["home_goals"]) >= 0 and int(r["away_goals"]) >= 0


def test_book_prices_map_to_our_markets():
    from openpitch import history
    items = [
        {"provider": {"id": "100", "name": "DraftKings"},
         "homeTeamOdds": {"current": {"moneyLine": {"decimal": 5.0}, "pointSpread": {"american": "+0.5"}, "spread": {"decimal": 2.2}}},
         "awayTeamOdds": {"current": {"moneyLine": {"decimal": 1.64}, "pointSpread": {"american": "-0.5"}, "spread": {"decimal": 1.58}}},
         "current": {"draw": {"decimal": 4.2}, "total": {"american": "2.5"}, "over": {"decimal": 1.66}, "under": {"decimal": 2.2}}},
        {"provider": {"id": "2000", "name": "Bet 365"},
         "bettingOdds": {"teamOdds": {"preMatchFullTimeResultHome": {"value": "4/1"}, "preMatchDoubleChanceDrawOrAway": {"value": "1/6"},
                                      "preMatchOverUnderHandicap": {"value": "2.75"}, "preMatchGoalLineOver": {"value": "7/8"}}}},
        {"provider": {"id": "59", "name": "ESPN BET - Live Odds"}, "current": {"draw": {"decimal": 9.0}}},
    ]
    got = {(q["book"], q["market"], q["selection"]): q["price"] for q in history.parse_prices(items)}
    assert got[("DraftKings", "game_result", "home")] == 5.0
    assert got[("DraftKings", "spread", "away -0.5")] == 1.58
    assert got[("DraftKings", "total", "under 2.5")] == 2.2
    assert got[("Bet 365", "game_result", "home")] == 5.0
    assert abs(got[("Bet 365", "double_chance", "draw_or_away")] - 1.167) < 1e-3
    assert not any(k[2].startswith("over 2.75") for k in got)        # quarter lines split stakes: skipped
    assert not any(k[0].startswith("ESPN BET") for k in got)          # in-play feed: skipped


def test_profit_to_risk_prefers_return_per_unit_of_risk():
    import math
    from openpitch import picks
    markets = [{"market": "game_result", "selection": "home", "p": 0.5},
               {"market": "game_result", "selection": "away", "p": 0.1},
               {"market": "double_chance", "selection": "home_or_draw", "p": 0.9}]
    prices = [{"market": "game_result", "selection": "home", "line": None, "price": 2.1, "book": "A"},
              {"market": "game_result", "selection": "home", "line": None, "price": 2.04, "book": "B"},
              {"market": "game_result", "selection": "away", "line": None, "price": 11.0, "book": "A"},
              {"market": "double_chance", "selection": "home_or_draw", "line": None, "price": 1.1, "book": "A"}]
    v = picks.best_value(markets, prices)
    # home: ev +5% over sd 1.05; away: ev +10% but sd 3.3; double chance: ev -1%
    assert (v["value_market"], v["value_selection"]) == ("game_result", "home")
    assert abs(v["value_ev"] - 0.05) < 1e-9
    assert abs(v["value_ratio"] - 0.05 / (2.1 * math.sqrt(0.25))) < 1e-4
