"""API keys, rate limits and usage accounting for a shared deployment.

OPENPITCH_AUTH
  off   (default) no key, no limits: local / personal use
  open  no key needed; limits applied per client IP
  keys  every /v1 call needs a key: header `X-API-Key: op_...`, `Authorization: Bearer op_...`,
        or `?api_key=op_...` (browsers' EventSource cannot send headers)

Keys are stored as SHA-256 hashes; the plain key is shown once, when it is created.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader, APIKeyQuery

from . import db

MODE = os.environ.get("OPENPITCH_AUTH", "off").lower()
DEFAULT_RPM = int(os.environ.get("OPENPITCH_DEFAULT_RPM", "120"))
DEFAULT_DAILY = int(os.environ.get("OPENPITCH_DEFAULT_DAILY", "50000"))
DEFAULT_STREAMS = int(os.environ.get("OPENPITCH_DEFAULT_STREAMS", "3"))
OPEN_RPM = int(os.environ.get("OPENPITCH_OPEN_RPM", "60"))
OPEN_DAILY = int(os.environ.get("OPENPITCH_OPEN_DAILY", "10000"))
TRUST_PROXY = os.environ.get("OPENPITCH_TRUST_PROXY", "0") == "1"  # set 1 only behind a proxy that overwrites X-Forwarded-For

header_scheme = APIKeyHeader(name="X-API-Key", auto_error=False, description="Your OpenPitch key (op_...)")
query_scheme = APIKeyQuery(name="api_key", auto_error=False, description="Alternative to the header, e.g. for EventSource")

SCHEMA = """
CREATE TABLE IF NOT EXISTS api_keys (
  key_hash TEXT PRIMARY KEY, prefix TEXT UNIQUE, name TEXT, contact TEXT, created_at TEXT,
  revoked_at TEXT, rpm INTEGER, daily_quota INTEGER, max_streams INTEGER, note TEXT);
CREATE TABLE IF NOT EXISTS api_usage (
  prefix TEXT, day TEXT, path TEXT, requests INTEGER, rows INTEGER, last_at TEXT,
  PRIMARY KEY (prefix, day, path));
"""


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def init():
    conn = db.writer()
    conn.executescript(SCHEMA)
    conn.commit()


# ------------------------------------------------------------------ key admin (CLI)
def create_key(name: str, contact: str | None = None, rpm: int | None = None, daily: int | None = None,
               streams: int | None = None, note: str | None = None) -> str:
    init()
    key = "op_" + secrets.token_urlsafe(24)
    prefix = key[:11]
    with db.writer() as c:
        c.execute("INSERT INTO api_keys VALUES (?,?,?,?,?,?,?,?,?,?)",
                  (_hash(key), prefix, name, contact, db.now_iso(), None, rpm or DEFAULT_RPM,
                   daily or DEFAULT_DAILY, streams or DEFAULT_STREAMS, note))
    return key


def list_keys() -> list[dict]:
    init()
    return db.query("""SELECT k.prefix, k.name, k.contact, k.created_at, k.revoked_at, k.rpm, k.daily_quota, k.max_streams,
                       COALESCE(SUM(u.requests),0) AS requests_total, MAX(u.last_at) AS last_used
                       FROM api_keys k LEFT JOIN api_usage u ON u.prefix=k.prefix GROUP BY k.prefix ORDER BY k.created_at""")


def revoke_key(prefix: str) -> bool:
    init()
    with db.writer() as c:
        n = c.execute("UPDATE api_keys SET revoked_at=? WHERE prefix=? AND revoked_at IS NULL", (db.now_iso(), prefix)).rowcount
    return n > 0


# ------------------------------------------------------------------ request-time checks
@dataclass
class Client:
    ident: str            # key prefix, or "ip:1.2.3.4"
    name: str | None
    rpm: int
    daily: int
    max_streams: int


@dataclass
class _Bucket:
    tokens: float
    updated: float
    day: str = ""
    day_count: int = 0
    streams: int = 0


_buckets: dict[str, _Bucket] = {}
_usage: dict[tuple, list] = {}  # (ident, day, path) -> [requests, rows, last_at]
_lock = threading.Lock()
_key_cache: dict[str, tuple[float, Client | None]] = {}
_KEY_TTL = 10.0  # revocations take effect within this many seconds


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _lookup(key: str) -> Client | None:
    now = time.monotonic()
    hit = _key_cache.get(key)
    if hit and now - hit[0] < _KEY_TTL:
        return hit[1]
    conn = db.connect(readonly=True)
    try:
        r = conn.execute("SELECT prefix, name, rpm, daily_quota, max_streams FROM api_keys WHERE key_hash=? AND revoked_at IS NULL",
                         (_hash(key),)).fetchone()
    except Exception:
        r = None
    finally:
        conn.close()
    client = Client(r["prefix"], r["name"], r["rpm"], r["daily_quota"], r["max_streams"]) if r else None
    _key_cache[key] = (now, client)
    return client


def _ip(request: Request) -> str:
    if TRUST_PROXY:
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _take(c: Client) -> tuple[int, int]:
    """Token bucket (rpm, burst = rpm/4 min 10) + daily quota. Returns (remaining_minute, remaining_day)."""
    now = time.monotonic()
    day = _today()
    with _lock:
        b = _buckets.get(c.ident)
        cap = max(10.0, c.rpm / 4)
        if b is None:
            b = _buckets[c.ident] = _Bucket(tokens=cap, updated=now, day=day)
        b.tokens = min(cap, b.tokens + (now - b.updated) * c.rpm / 60.0)
        b.updated = now
        if b.day != day:
            b.day, b.day_count = day, 0
        if b.day_count >= c.daily:
            raise HTTPException(429, f"daily quota of {c.daily} requests reached; resets 00:00 UTC",
                                headers={"Retry-After": "3600"})
        if b.tokens < 1:
            wait = int((1 - b.tokens) * 60 / c.rpm) + 1
            raise HTTPException(429, f"rate limit {c.rpm}/min exceeded", headers={"Retry-After": str(wait)})
        b.tokens -= 1
        b.day_count += 1
        return int(b.tokens), c.daily - b.day_count


async def guard(request: Request, header_key: str | None = Security(header_scheme),
                query_key: str | None = Security(query_scheme)) -> Client | None:
    """FastAPI dependency on every /v1 route."""
    if MODE == "off":
        return None
    key = header_key or query_key
    auth = request.headers.get("authorization", "")
    if not key and auth.lower().startswith("bearer "):
        key = auth[7:].strip()
    if key:
        client = _lookup(key)
        if client is None:
            raise HTTPException(401, "invalid or revoked API key")
    elif MODE == "keys":
        raise HTTPException(401, "API key required: send header X-API-Key: op_... (or ?api_key=)",
                            headers={"WWW-Authenticate": "ApiKey"})
    else:
        client = Client("ip:" + _ip(request), None, OPEN_RPM, OPEN_DAILY, DEFAULT_STREAMS)
    rem_min, rem_day = _take(client)
    request.state.client = client
    request.state.rate = {"X-RateLimit-Limit": str(client.rpm), "X-RateLimit-Remaining": str(rem_min),
                          "X-Quota-Remaining-Today": str(rem_day)}
    return client


def record(request: Request, rows: int = 0):
    c: Client | None = getattr(request.state, "client", None)
    if c is None:
        return
    path = request.url.path
    k = (c.ident, _today(), path)
    with _lock:
        u = _usage.setdefault(k, [0, 0, None])
        u[0] += 1
        u[1] += rows
        u[2] = db.now_iso()


def open_stream(c: Client | None):
    if c is None:
        return
    with _lock:
        b = _buckets.get(c.ident)
        if b and b.streams >= c.max_streams:
            raise HTTPException(429, f"at most {c.max_streams} concurrent streams per key")
        if b:
            b.streams += 1


def close_stream(c: Client | None):
    if c is None:
        return
    with _lock:
        b = _buckets.get(c.ident)
        if b and b.streams > 0:
            b.streams -= 1


async def flush_loop(every: float = 30.0):
    """Persist usage counters from the event-loop thread (the single SQLite writer)."""
    init()
    while True:
        await asyncio.sleep(every)
        flush()


def flush():
    with _lock:
        items = list(_usage.items())
        _usage.clear()
    if not items:
        return
    with db.writer() as c:
        c.executemany(
            "INSERT INTO api_usage VALUES (?,?,?,?,?,?) ON CONFLICT(prefix,day,path) DO UPDATE SET "
            "requests=requests+excluded.requests, rows=rows+excluded.rows, last_at=excluded.last_at",
            [(k[0], k[1], k[2], v[0], v[1], v[2]) for k, v in items])
