import hashlib
import json
from dataclasses import dataclass
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

CACHE_TTL_SECONDS = 3600  # 1 hour


@dataclass(frozen=True, slots=True)
class CachedChatResponse:
    """Cached final /chat response payload stored in Redis."""

    answer: str
    citations: list[str]
    steps_used: int


def build_cache_key(query: str, mode: str, top_k: int) -> str:
    """Build a deterministic Redis key for a normalized chat query."""
    normalized = json.dumps(
        {"query": " ".join(query.strip().split()), "mode": mode, "top_k": top_k},
        sort_keys=True,
    )
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"repomind:chat:v1:{digest}"


class QueryCache:
    """Redis-backed query cache with a fixed 1-hour TTL."""

    def __init__(self, redis: Redis, ttl_seconds: int = CACHE_TTL_SECONDS) -> None:
        self._redis = redis
        self._ttl_seconds = ttl_seconds

    async def get(self, query: str, mode: str, top_k: int) -> CachedChatResponse | None:
        key = build_cache_key(query, mode, top_k)
        try:
            raw = await self._redis.get(key)
        except RedisError:
            return None

        if not raw:
            return None

        try:
            payload: dict[str, Any] = json.loads(raw)
            return CachedChatResponse(
                answer=str(payload["answer"]),
                citations=[str(c) for c in payload.get("citations", [])],
                steps_used=int(payload.get("steps_used", 0)),
            )
        except (KeyError, TypeError, ValueError):
            return None

    async def set(
        self,
        query: str,
        mode: str,
        top_k: int,
        response: CachedChatResponse,
    ) -> None:
        key = build_cache_key(query, mode, top_k)
        payload = json.dumps(
            {
                "answer": response.answer,
                "citations": response.citations,
                "steps_used": response.steps_used,
            }
        )
        try:
            await self._redis.setex(key, self._ttl_seconds, payload)
        except RedisError:
            return
