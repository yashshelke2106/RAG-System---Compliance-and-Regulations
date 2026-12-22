"""Answer cache and per-user rate limiter, backed by Redis with in-process fallbacks.

Cache key = sha256(normalised question | sorted roles | index version | model |
top_k | answer config). The answer config covers the prompt, thresholds and guardrail
settings, so tightening a check never serves answers approved under the old one.
Roles are part of the key, so an answer built from documents one role can see is
never served to another role. The index version changes whenever a document's
content or ACL changes, which invalidates stale answers without a flush.

Redis failures fail OPEN for both (log a warning, skip cache, allow the request):
an outage of the cache should not take the Q&A service down. Flip
RATE_LIMIT_FAIL_CLOSED=true if abuse protection matters more than availability.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict

from .config import settings

log = logging.getLogger(__name__)
_redis = None


def get_redis():
    global _redis
    if _redis is None and settings.redis_url:
        import redis

        _redis = redis.Redis.from_url(settings.redis_url, socket_timeout=0.5, socket_connect_timeout=0.5)
    return _redis


def normalise(question: str) -> str:
    return re.sub(r"\s+", " ", question.strip().lower()).rstrip("?.! ")


def cache_key(question: str, roles, index_version: str, model: str, top_k: int | None,
              config: str = "") -> str:
    raw = json.dumps([normalise(question), sorted(roles), index_version, model, top_k, config])
    return "crag:ans:" + hashlib.sha256(raw.encode()).hexdigest()


class AnswerCache:
    def __init__(self, client=None, ttl_s: int | None = None, max_local: int = 512) -> None:
        self.client = client if client is not None else get_redis()
        self.ttl = ttl_s or settings.cache_ttl_s
        self._local: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._max = max_local
        self._lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        if self.ttl <= 0:
            return None
        if self.client is not None:
            try:
                v = self.client.get(key)
                return json.loads(v) if v else None
            except Exception as e:  # noqa: BLE001
                log.warning("cache get failed, skipping cache: %s", e)
                return None
        with self._lock:
            item = self._local.get(key)
            if not item or item[0] < time.time():
                self._local.pop(key, None)
                return None
            self._local.move_to_end(key)
            return json.loads(item[1])

    def set(self, key: str, value: dict) -> None:
        if self.ttl <= 0:
            return
        payload = json.dumps(value, default=str)
        if self.client is not None:
            try:
                self.client.set(key, payload, ex=self.ttl)
            except Exception as e:  # noqa: BLE001
                log.warning("cache set failed: %s", e)
            return
        with self._lock:
            self._local[key] = (time.time() + self.ttl, payload)
            self._local.move_to_end(key)
            while len(self._local) > self._max:
                self._local.popitem(last=False)


class RateLimiter:
    """Fixed one-minute window per user. Returns (allowed, retry_after_seconds)."""

    def __init__(self, client=None, per_minute: int | None = None) -> None:
        self.client = client if client is not None else get_redis()
        self.limit = settings.rate_limit_per_min if per_minute is None else per_minute
        self.fail_closed = os.environ.get("RATE_LIMIT_FAIL_CLOSED", "false").lower() == "true"
        self._local: dict[str, int] = {}
        self._lock = threading.Lock()

    def hit(self, user_id: str, times: int = 1) -> tuple[bool, int]:
        """`times`: allow that many times the limit, for requests cheaper than a question."""
        if self.limit <= 0:
            return True, 0
        limit = self.limit * times
        window = int(time.time() // 60)
        retry = 60 - int(time.time() % 60)
        key = f"crag:rl:{user_id}:{window}"
        if self.client is not None:
            try:
                pipe = self.client.pipeline()
                pipe.incr(key)
                pipe.expire(key, 61)
                count = int(pipe.execute()[0])
                return count <= limit, retry
            except Exception as e:  # noqa: BLE001
                log.warning("rate limiter unavailable (fail-%s): %s", "closed" if self.fail_closed else "open", e)
                return (not self.fail_closed), retry
        with self._lock:
            self._local = {k: v for k, v in self._local.items() if k.endswith(f":{window}")}
            self._local[key] = self._local.get(key, 0) + 1
            return self._local[key] <= limit, retry
