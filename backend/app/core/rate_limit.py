from fastapi import HTTPException, Request, status
from pydantic_settings import BaseSettings, SettingsConfigDict
from redis.asyncio import Redis
from redis.exceptions import RedisError


class RateLimitSettings(BaseSettings):
    """Per-IP sliding/fixed-window rate limit settings."""

    rate_limit_requests: int = 20
    rate_limit_window_seconds: int = 60

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


def extract_client_ip(request: Request) -> str:
    """Extract client IP address, honoring the first X-Forwarded-For hop when present."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first_hop = forwarded.split(",", 1)[0].strip()
        if first_hop:
            return first_hop
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class RateLimiter:
    """Redis-backed fixed-window per-IP rate limiter."""

    def __init__(
        self,
        redis: Redis,
        *,
        max_requests: int = 20,
        window_seconds: int = 60,
    ) -> None:
        self._redis = redis
        self._max_requests = max_requests
        self._window_seconds = window_seconds

    async def check(self, client_ip: str) -> None:
        """Increment request counter for client_ip and raise HTTP 429 when exceeded."""
        key = f"repomind:rl:{client_ip}"
        try:
            count = int(await self._redis.incr(key))
            if count == 1:
                await self._redis.expire(key, self._window_seconds)
            if count > self._max_requests:
                ttl = int(await self._redis.ttl(key))
                retry_after = max(1, ttl if ttl > 0 else self._window_seconds)
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Try again later.",
                    headers={"Retry-After": str(retry_after)},
                )
        except RedisError:
            # Fail open if Redis is temporarily unavailable.
            return
