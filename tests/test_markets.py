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


def test_expected_return():
    from openpitch import books
    assert abs(books.expected_return(markets.row("x", "y", 0.25), 4.0)) < 1e-12           # fair price, zero edge
    dnb = markets.row("x", "y", 0.5, push=0.25)                                            # 0.5 win, 0.25 back, 0.25 lose
    assert abs(books.expected_return(dnb, 2.0) - 0.25) < 1e-12
    q = markets.row("x", "y", 0.4, half_win=0.2)                                           # -0.25 line, 0.4 lose
    assert abs(books.expected_return(q, 2.0) - (0.4 + 0.1 - 0.4)) < 1e-12


def test_price_parsing():
    from openpitch import books
    assert books._frac("11/4") == 3.75 and books._frac("EVS") == 2.0 and books._frac("1/2") == 1.5
    assert books._frac(None) is None and books._frac("x") is None
    from datetime import datetime, timezone
    now = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
    fresh, stale = "2026-12-08T09:00Z", "2026-12-03T07:50Z"
    items = [{"type": {"name": "Total Corners"}, "lastUpdated": fresh, "current": {"over": {"decimal": 2.9}, "target": {"value": 8.5}}},
             {"type": {"name": "Team Total Goals"}, "team": {"$ref": ".../teams/10?x"}, "current": {"over": {"decimal": 2.1}, "target": {"value": 1.5}}},
             {"type": {"name": "First Goal (Team)"}, "lastUpdated": fresh, "current": {"over": {"decimal": 12.0}}},
             {"type": {"name": "First Goal (Team)"}, "team": {"$ref": ".../teams/10"}, "lastUpdated": fresh, "current": {"over": {"decimal": 1.8}}},
             {"type": {"name": "Double Chance"}, "team": {"$ref": ".../teams/20"}, "lastUpdated": stale, "current": {"over": {"decimal": 1.4}}},
             {"type": {"name": "Double Chance"}, "lastUpdated": fresh, "current": {"over": {"decimal": 1.3}}}]
    got = {(r["market"], r["selection"]): r["odds"] for r in books.parse_props(1, items, "DK", 10, 20, now=now)}
    # unlabelled over/under props (corners, team totals) and stale prices are left out
    assert got == {("first_team_to_score", "no_goal"): 12.0, ("first_team_to_score", "home"): 1.8,
                   ("double_chance", "home_or_away"): 1.3}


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


def test_settle_flagged_bets():
    from openpitch import books
    b = lambda m, s, o=2.0: {"market": m, "selection": s, "odds": o}
    assert books.settle_one(b("game_result", "home", 3.0), 2, 1) == 2.0
    assert books.settle_one(b("game_result", "draw"), 2, 1) == -1.0
    assert books.settle_one(b("double_chance", "draw_or_away"), 1, 1) == 1.0
    assert books.settle_one(b("winner_push_if_tied", "home"), 0, 0) == 0.0
    assert books.settle_one(b("total", "under 2.5"), 1, 1) == 1.0
    assert books.settle_one(b("total", "over 2.25"), 1, 1) == -0.5          # 2 goals: half lost, half pushed
    assert books.settle_one(b("total", "over 2.75"), 2, 1) == 0.5           # 3 goals: half won, half pushed
    assert books.settle_one(b("spread", "away +0.5"), 1, 1) == 1.0
    assert books.settle_one(b("spread", "home -1"), 2, 1) == 0.0            # wins by one: push
    assert books.settle_one(b("home_total_goals", "over 1.5"), 2, 0) == 1.0
    assert books.settle_one(b("anytime_scorer", "Someone"), 1, 0) is None


def test_every_game_gets_its_most_profitable_bet():
    from openpitch import books
    res = {"markets": [markets.row("game_result", "home", 0.5), markets.row("game_result", "draw", 0.25),
                       markets.row("total", "over 2.5", 0.55, side="over", line=2.5)]}
    prices = [{"book": "A", "market": "game_result", "selection": "home", "odds": 1.9},     # -5%
              {"book": "B", "market": "game_result", "selection": "draw", "odds": 3.9},     # -2.5%
              {"book": "A", "market": "total", "selection": "over 2.5", "odds": 1.8}]       # -1%
    got = books.best_bets(res, prices)
    assert len(got) == 1 and got[0]["selection"] == "over 2.5" and got[0]["value"] == 0      # least bad, not value
    prices.append({"book": "B", "market": "game_result", "selection": "home", "odds": 2.2})  # +10%
    prices.append({"book": "B", "market": "total", "selection": "over 2.5", "odds": 1.9})    # +4.5%
    got = books.best_bets(res, prices)
    assert [(b["selection"], b["value"]) for b in got] == [("home", 1), ("over 2.5", 1)]
    assert got[0]["book"] == "B" and abs(got[0]["expected_return"] - 0.1) < 1e-9
