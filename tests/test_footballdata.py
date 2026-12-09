"""football-data.co.uk prices: parsing, linking onto ESPN results, and filling only what ESPN lacks."""
from openpitch import db, footballdata as fd

CSV = """﻿Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HS,AS,HST,AST,HC,AC,PSCH,PSCD,PSCA,AvgCH,AvgCD,AvgCA,PC>2.5,PC<2.5,AHCh
E0,16/08/2024,20:00,Man United,Fulham,1,0,H,14,10,5,2,7,8,1.65,4.20,5.50,1.66,4.10,5.30,1.63,2.40,-0.75
E0,17/08/2024,12:30,Ipswich,Liverpool,0,2,A,7,18,2,5,2,10,7.50,5.20,1.42,7.10,5.00,1.43,1.55,2.55,1.5
E0,17/08/2024,15:00,Wolves,Spurs,1,1,D,9,15,3,6,4,6,3.90,3.80,1.95,3.80,3.70,1.95,1.70,2.20,0.5
E0,24/08/2024,15:00,Wolves,Man United,2,2,D,,,,,,,3.10,3.50,2.30,,,,,,
"""


def _espn(mk, d, hid, aid, hn, an, hg, ag, **kw):
    return {"match_key": mk, "league": "eng.1", "season": 2024, "date": f"{d}T19:00Z", "completed": 1,
            "status": "STATUS_FULL_TIME", "home_team_id": hid, "away_team_id": aid, "home_team_name": hn,
            "away_team_name": an, "home_goals": hg, "away_goals": ag, **kw}


def test_parse_reads_prices_dates_and_bom():
    rows = fd.parse_csv(CSV, "E0", 2024, "t")
    assert len(rows) == 4 and rows[0]["date"] == "2024-08-16" and rows[0]["home"] == "Man United"
    assert rows[0]["pin_close_h"] == 1.65 and rows[0]["pin_close_over25"] == 1.63 and rows[0]["ah_close_line"] == -0.75
    assert rows[3]["home_shots"] is None if "home_shots" in rows[3] else True


def test_link_learns_nicknames_and_fills_only_gaps():
    db.init()
    db.upsert("results", [
        _espn(9001, "2024-08-16", 360, 370, "Manchester United", "Fulham", 1, 0, mkt_home=0.6, mkt_draw=0.23,
              mkt_away=0.17, home_shots=14, away_shots=10),
        _espn(9002, "2024-08-17", 373, 364, "Ipswich Town", "Liverpool", 0, 2),
        _espn(9003, "2024-08-17", 380, 367, "Wolverhampton Wanderers", "Tottenham Hotspur", 1, 1),
        _espn(9004, "2024-08-24", 380, 360, "Wolverhampton Wanderers", "Manchester United", 2, 2),
        # same day, same score, other teams: must not be confused with Wolves v Spurs
        _espn(9005, "2024-08-17", 349, 359, "AFC Bournemouth", "Arsenal", 1, 1),
    ])
    db.upsert("fd_odds", [{**r, "fetched_at": "x"} for r in fd.parse_csv(CSV, "E0", 2024, "t")])
    rep = fd.link("eng.1", log_fn=lambda *_: None)
    got = {(r["home"], r["away"]): r["match_key"] for r in db.query("SELECT home, away, match_key FROM fd_odds")}
    assert got == {("Man United", "Fulham"): 9001, ("Ipswich", "Liverpool"): 9002, ("Wolves", "Spurs"): 9003,
                   ("Wolves", "Man United"): 9004}
    assert rep["eng.1"]["score_mismatch"] == 0
    fd.apply()
    r = {x["match_key"]: x for x in db.query("SELECT * FROM results WHERE match_key BETWEEN 9001 AND 9004")}
    assert r[9001]["mkt_source"] == "espn" and abs(r[9001]["mkt_home"] - 0.6) < 1e-9      # ESPN price kept
    assert r[9001]["mkt_pin_home"] > 0.55                                                # Pinnacle stored beside it
    assert r[9002]["mkt_source"] == "pinnacle_close" and abs(sum(r[9002][f"mkt_{k}"] for k in ("home", "draw", "away")) - 1) < 1e-6
    assert r[9002]["mkt_total_line"] == 2.5 and 0.55 < r[9002]["mkt_over"] < 0.65
    assert r[9002]["home_corners"] == 2 and r[9002]["away_shots"] == 18                   # box score filled
    assert r[9004]["mkt_over"] is None                                                    # no O/U price, none invented


def test_new_espn_id_and_games_espn_lacks():
    """A club ESPN re-numbered still links; a game only football-data has becomes a results row, and a later
    ESPN copy of it replaces that row instead of duplicating it."""
    db.init()
    csv_text = "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,PSCH,PSCD,PSCA\n" + "\n".join([
        "T1,10/08/2015,Kasimpasa,Besiktas,1,2,4.0,3.5,1.9",
        "T1,17/08/2015,Besiktas,Kasimpasa,3,0,1.5,4.0,6.0",
        "T1,10/08/2016,Kasimpasa,Besiktas,2,2,4.0,3.5,1.9",
        "T1,17/08/2016,Besiktas,Kasimpasa,1,0,1.5,4.0,6.0",
        "T1,24/08/2016,Kasimpasa,Fenerbahce,0,1,4.5,3.6,1.8",   # ESPN has no copy of this game
        "T1,31/08/2016,Fenerbahce,Besiktas,1,1,2.5,3.2,2.8",
        "T1,05/09/2016,Besiktas,Fenerbahce,2,0,2.0,3.4,3.6",
    ])
    t = lambda mk, d, h, a, hn, an, hg, ag: {**_espn(mk, d, h, a, hn, an, hg, ag), "league": "tur.1"}
    db.upsert("results", [
        t(7001, "2015-08-10", 7912, 100, "Kasimpasa", "Besiktas", 1, 2),
        t(7002, "2015-08-17", 100, 7912, "Besiktas", "Kasimpasa", 3, 0),
        t(7003, "2016-08-10", 6870, 100, "Kasimpasa", "Besiktas", 2, 2),   # new ESPN id for the same club
        t(7004, "2016-08-17", 100, 6870, "Besiktas", "Kasimpasa", 1, 0),
        t(7006, "2016-08-31", 200, 100, "Fenerbahce", "Besiktas", 1, 1),
        t(7007, "2016-09-05", 100, 200, "Besiktas", "Fenerbahce", 2, 0),
    ])
    db.upsert("fd_odds", [{**r, "fetched_at": "x"} for r in fd.parse_csv(csv_text, "T1", None, "t")])
    rep = fd.link("tur.1", log_fn=lambda *_: None)
    assert rep["tur.1"]["linked"] == 6 and rep["tur.1"]["added_from_fd"] == 1
    gap = db.query("SELECT * FROM results WHERE league='tur.1' AND match_key<0")
    assert len(gap) == 1 and gap[0]["home_team_id"] == 6870 and gap[0]["away_team_id"] == 200   # the 2016 id
    assert gap[0]["result_source"] == "football_data" and gap[0]["home_goals"] == 0
    # ESPN later publishes the game: it links, and the stand-in row goes away
    db.upsert("results", [t(7005, "2016-08-24", 6870, 200, "Kasimpasa", "Fenerbahce", 0, 1)])
    rep = fd.link("tur.1", log_fn=lambda *_: None)
    assert rep["tur.1"]["linked"] == 7 and rep["tur.1"]["added_from_fd"] == 0
    assert not db.query("SELECT 1 FROM results WHERE league='tur.1' AND match_key<0")


def test_espn_zero_pairs_are_unknown_not_zero():
    """ESPN writes 0-0 corners / fouls / possession when it has no figure; 0-0 shots on target can be real."""
    from openpitch import history
    st = lambda **k: [{"name": n, "displayValue": str(v)} for n, v in k.items()]
    e = {"id": "1", "season": {"year": 2010}, "competitions": [{"date": "2010-09-01T19:00Z", "status": {"type": {
        "completed": True, "state": "post", "name": "STATUS_FULL_TIME"}}, "competitors": [
        {"homeAway": "home", "score": "1", "team": {"id": "1", "displayName": "A"},
         "statistics": st(totalShots=9, shotsOnTarget=0, wonCorners=0, foulsCommitted=0, possessionPct=0)},
        {"homeAway": "away", "score": "0", "team": {"id": "2", "displayName": "B"},
         "statistics": st(totalShots=7, shotsOnTarget=0, wonCorners=0, foulsCommitted=0, possessionPct=0)}]}]}
    r = history.result_row("eng.1", e)
    assert r["home_shots"] == 9 and r["home_sot"] == 0 and r["away_sot"] == 0
    assert r["home_corners"] is None and r["away_fouls"] is None and r["home_possession"] is None


def test_dedupe_keeps_the_copy_football_data_agrees_with():
    from openpitch import audit
    db.init()
    db.upsert("results", [
        _espn(9101, "2009-09-20", 368, 365, "Everton", "Blackburn Rovers", 3, 0),
        _espn(9102, "2009-09-20", 368, 365, "Everton", "Blackburn Rovers", 1, 2, home_shots=14, away_shots=6),
    ])
    db.upsert("fd_odds", [{"div": "E0", "date": "2009-09-20", "home": "Everton", "away": "Blackburn", "league": "eng.1",
                           "home_goals": 3, "away_goals": 0, "match_key": 9101, "fetched_at": "x"},
                          {"div": "E0", "date": "2009-09-20", "home": "Other", "away": "Fixture", "league": "eng.1",
                           "home_goals": 1, "away_goals": 2, "fetched_at": "x"}])
    out = audit.dedupe_results(log_fn=lambda *_: None)
    assert out["rejected"] == 1
    keys = {r["match_key"] for r in db.query("SELECT match_key FROM results WHERE match_key IN (9101, 9102)")}
    assert keys == {9101}
    assert db.query("SELECT kept_key FROM results_rejected WHERE match_key=9102")[0]["kept_key"] == 9101


def test_empty_espn_record_beside_a_played_football_data_game_is_retired():
    from openpitch import audit
    db.init()
    db.upsert("results", [
        {**_espn(9201, "2013-07-28", 2722, 3024, "Thun", "Basel", None, None), "completed": 0,
         "status": "STATUS_SCHEDULED"},
        {**_espn(-9201, "2013-07-28", 2722, 3024, "Thun", "Basel", 3, 2), "result_source": "football_data"},
        {**_espn(9202, "2013-08-04", 2722, 3025, "Thun", "Sion", None, None), "completed": 0,
         "status": "STATUS_POSTPONED"},   # no football-data game: left alone
    ])
    out = audit.retire_unplayed_records(log_fn=lambda *_: None)
    assert out["retired"] == 1
    keys = {r["match_key"] for r in db.query("SELECT match_key FROM results WHERE match_key IN (9201, -9201, 9202)")}
    assert keys == {-9201, 9202}
