"""API-key mode end to end through FastAPI's test client (no network)."""
from fastapi.testclient import TestClient  # noqa: E402

from openpitch import auth, db  # noqa: E402
from openpitch.api import app  # noqa: E402


def setup_module(_):
    db.init()
    auth.init()
    db.upsert("teams", [{"team_id": 1, "name": "A"}])


def test_keys_mode(monkeypatch):
    monkeypatch.setattr(auth, "MODE", "keys")
    c = TestClient(app)
    assert c.get("/v1/teams").status_code == 401
    assert c.get("/v1/teams", headers={"X-API-Key": "op_bad"}).status_code == 401
    key = auth.create_key("t", rpm=600, daily=3)
    r = c.get("/v1/teams", headers={"X-API-Key": key})
    assert r.status_code == 200 and r.json()[0]["name"] == "A"
    assert r.headers["x-quota-remaining-today"] == "2"
    assert c.get(f"/v1/teams?api_key={key}&team_id=1").json()[0]["team_id"] == 1  # api_key is not a filter
    assert c.get("/v1/teams", headers={"Authorization": f"Bearer {key}"}).status_code == 200
    assert c.get("/v1/teams", headers={"X-API-Key": key}).status_code == 429  # daily quota
    assert c.get("/health").status_code == 200


def test_revoke(monkeypatch):
    monkeypatch.setattr(auth, "MODE", "keys")
    monkeypatch.setattr(auth, "_KEY_TTL", 0.0)
    c = TestClient(app)
    key = auth.create_key("r")
    assert c.get("/v1/teams", headers={"X-API-Key": key}).status_code == 200
    assert auth.revoke_key(key[:11])
    assert c.get("/v1/teams", headers={"X-API-Key": key}).status_code == 401


def test_open_mode_limits_by_ip(monkeypatch):
    monkeypatch.setattr(auth, "MODE", "open")
    monkeypatch.setattr(auth, "OPEN_DAILY", 2)
    auth._buckets.clear()
    c = TestClient(app)
    assert [c.get("/v1/teams").status_code for _ in range(3)] == [200, 200, 429]
