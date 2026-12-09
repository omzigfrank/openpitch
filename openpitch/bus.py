"""In-process pub/sub that feeds the /v1/stream Server-Sent Events endpoint."""
from __future__ import annotations

import asyncio
from collections import deque

_subscribers: set[asyncio.Queue] = set()
recent: deque = deque(maxlen=2000)  # replay buffer for late joiners


def publish(topic: str, rows: list[dict]):
    if not rows:
        return
    for row in rows:
        msg = {"topic": topic, "data": row}
        recent.append(msg)
        for q in list(_subscribers):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass


def subscribe() -> asyncio.Queue:
    q: asyncio.Queue = asyncio.Queue(maxsize=10000)
    _subscribers.add(q)
    return q


def unsubscribe(q: asyncio.Queue):
    _subscribers.discard(q)
