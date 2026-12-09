"""Shared HTTP client with retries, logging to source_log, and a per-host concurrency cap."""
from __future__ import annotations

import asyncio
import logging
import time
from urllib.parse import urlparse

import httpx

from . import db
from .config import USER_AGENT

log = logging.getLogger("openpitch.net")

_client: httpx.AsyncClient | None = None
_host_sems: dict[str, asyncio.Semaphore] = {}
HOST_LIMIT = 6


def client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT, "Accept": "application/json, text/plain, */*"},
            timeout=httpx.Timeout(30.0, connect=10.0),
            follow_redirects=True,
            http2=False,
            limits=httpx.Limits(max_connections=40, max_keepalive_connections=20),
        )
    return _client


async def close():
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


async def get_json(url: str, source: str, headers: dict | None = None, params: dict | None = None, retries: int = 2):
    host = urlparse(url).netloc
    sem = _host_sems.setdefault(host, asyncio.Semaphore(HOST_LIMIT))
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        try:
            async with sem:
                r = await client().get(url, headers=headers, params=params)
            ms = int((time.perf_counter() - t0) * 1000)
            _log(source, str(r.url), r.status_code, len(r.content), ms)
            if r.status_code == 404 or (400 <= r.status_code < 500 and r.status_code != 429):
                log.debug("GET %s -> %s", r.url, r.status_code)  # client errors don't heal on retry
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError(f"{r.status_code}", request=r.request, response=r)
            r.raise_for_status()
            if not r.content:
                return None
            return r.json()
        except (httpx.HTTPError, ValueError) as e:
            last_exc = e
            if attempt < retries:
                await asyncio.sleep(1.5 * (attempt + 1))
    log.warning("GET failed %s: %s", url, last_exc)
    return None


def _log(source: str, url: str, status: int, size: int, ms: int):
    try:
        db.upsert("source_log", [{"source": source, "url": url[:500], "status": status, "bytes": size,
                                  "latency_ms": ms, "fetched_at": db.now_iso()}], merge=False)
    except Exception:  # logging must never break ingestion
        pass
