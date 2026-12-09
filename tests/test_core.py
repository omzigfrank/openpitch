"""Offline tests: filter parsing, timestamps, cross-source name matching, self-extending tables."""
from openpitch import db, linker  # noqa: E402
from openpitch.api import parse_query  # noqa: E402


def test_parse_query_operators():
    q = parse_query("match_key=latest&xg%3E=0.3&x>=66&type=Pass&player_id!=null&csv=true")
    assert ("match_key", "=", "latest") in q
    assert ("xg", ">=", "0.3") in q
    assert ("x", ">=", "66") in q
    assert ("player_id", "!=", "null") in q
    assert ("csv", "=", "true") in q


def test_parse_ts_variants():
    a = linker.parse_ts("2026-12-08T17:45Z")
    assert a == linker.parse_ts("2026-12-08T17:45:00Z") == linker.parse_ts("2026-12-08T17:45:00+0000")
    assert linker.parse_ts(1796574600000).isoformat().startswith("2026-12-06T16:30")
    assert linker.iso(a) == "2026-12-08T17:45Z"


def test_team_names_across_sources():
    assert linker.name_score(["Man Utd"], ["Manchester United"]) == 1.0
    assert linker.name_score(["Spurs"], ["Tottenham Hotspur"]) == 1.0
    assert linker.name_score(["Bayern München"], ["Bayern Munich"]) == 1.0
    assert linker.name_score(["Paris"], ["Paris Saint-Germain"]) == 1.0
    assert linker.name_score(["Brighton"], ["Brighton & Hove Albion"]) == 1.0
    assert linker.name_score(["Arsenal"], ["Chelsea"]) < 0.6


def test_upsert_extends_schema_and_merges():
    db.init()
    db.upsert("teams", [{"team_id": 1, "name": "A"}])
    db.upsert("teams", [{"team_id": 1, "brand_new_field": 3.5}])  # new column appears
    db.upsert("teams", [{"team_id": 1, "name": None}])            # null never erases
    row = db.query("SELECT * FROM teams WHERE team_id=1")[0]
    assert row["name"] == "A" and row["brand_new_field"] == 3.5


def test_required_columns_exist_before_data():
    db.init()
    cols = db.table_columns(db.writer(), "fpl_players")
    assert {"player_id", "team_id", "fpl_team_id"} <= cols
    assert db.query("SELECT element_id, player_id FROM fpl_players WHERE player_id IS NOT NULL") == []


def test_pl_fast_path_protects_live_score_from_slower_espn(monkeypatch):
    import asyncio

    from openpitch import net
    from openpitch.sources import espn, pl

    async def sample_fixture(*args, **kwargs):
        return {"status": "L", "phase": "2", "clock": {"secs": 4102, "label": "68:22"},
                "teams": [{"score": 2}, {"score": 1}]}

    db.init()
    match_key = 9999999
    db.upsert("matches", [{"match_key": match_key, "competition": "epl",
                           "status_state": "in", "home_score": 1, "away_score": 1}])
    monkeypatch.setattr(net, "get_json", sample_fixture)
    row = asyncio.run(pl.live_fixture(match_key, "fixture"))
    assert (row["home_score"], row["away_score"], row["clock_seconds"]) == (2, 1, 4102)
    stale = {"match_key": match_key, "status_state": "in", "home_score": 1, "clock_seconds": 4080}
    protected = espn._respect_fast([stale])[0]
    assert "home_score" not in protected and "clock_seconds" not in protected
