import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.loop import (
    MAX_AGENT_STEPS,
    AgentSettings,
    LLMClient,
    LocalGroundedLLMClient,
    OpenAICompatibleLLMClient,
    _chunk_text_for_sse,
    run_agent_stream,
)
from app.core.db import get_db, get_redis_client
from app.core.rate_limit import RateLimiter, RateLimitSettings, extract_client_ip
from app.services.cache import CACHE_TTL_SECONDS, CachedChatResponse, QueryCache
from app.services.embedder import Embedder, get_embedder
from app.services.retriever import RetrievalMode

router = APIRouter()


class ChatRequest(BaseModel):
    """Request payload for the /chat SSE streaming endpoint."""

    query: str = Field(..., min_length=1, max_length=4000)
    mode: RetrievalMode = "hybrid_rrf"
    top_k: int = Field(default=5, ge=1, le=20)


async def get_redis() -> AsyncIterator[Redis | None]:
    """Yield an async Redis client (or None if unconfigured) and close it when done."""
    client = get_redis_client()
    try:
        yield client
    finally:
        if client is not None:
            await client.aclose()


def get_llm_client() -> LLMClient:
    """Provide the configured LLM client."""
    cfg = AgentSettings()
    if cfg.llm_provider == "local_grounded":
        return LocalGroundedLLMClient()
    return OpenAICompatibleLLMClient(cfg)


def get_embedder_dep() -> Embedder:
    """Provide the configured text embedder."""
    return get_embedder()


def get_rate_limit_settings() -> RateLimitSettings:
    """Provide per-IP rate limit settings."""
    return RateLimitSettings()


def get_agent_settings() -> AgentSettings:
    """Provide agent runtime settings."""
    return AgentSettings()


async def enforce_rate_limit(
    request: Request,
    redis: Annotated[Redis | None, Depends(get_redis)],
    rl_settings: Annotated[RateLimitSettings, Depends(get_rate_limit_settings)],
) -> None:
    """FastAPI dependency enforcing per-IP Redis rate limits."""
    if redis is None:
        return
    limiter = RateLimiter(
        redis,
        max_requests=rl_settings.rate_limit_requests,
        window_seconds=rl_settings.rate_limit_window_seconds,
    )
    await limiter.check(extract_client_ip(request))


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/chat")
async def chat_endpoint(
    payload: ChatRequest,
    _: Annotated[None, Depends(enforce_rate_limit)],
    session: Annotated[AsyncSession, Depends(get_db)],
    redis: Annotated[Redis | None, Depends(get_redis)],
    llm: Annotated[LLMClient, Depends(get_llm_client)],
    embedder: Annotated[Embedder, Depends(get_embedder_dep)],
    agent_settings: Annotated[AgentSettings, Depends(get_agent_settings)],
) -> StreamingResponse:
    """Stream grounded repository answers over SSE with bounded tools and Redis caching."""
    cache = QueryCache(redis, ttl_seconds=CACHE_TTL_SECONDS) if redis is not None else None
    cached = await cache.get(payload.query, payload.mode, payload.top_k) if cache else None

    async def event_stream() -> AsyncIterator[str]:
        if cached is not None:
            for piece in _chunk_text_for_sse(cached.answer):
                yield _format_sse("token", {"text": piece})
            yield _format_sse("citations", {"citations": cached.citations})
            yield _format_sse(
                "done",
                {
                    "answer": cached.answer,
                    "citations": cached.citations,
                    "cached": True,
                    "steps_used": cached.steps_used,
                },
            )
            return

        repo_root = Path(agent_settings.repo_root) if agent_settings.repo_root else None
        bounded_steps = max(1, min(agent_settings.max_steps, MAX_AGENT_STEPS))

        try:
            async for event in run_agent_stream(
                payload.query,
                llm=llm,
                session=session,
                embedder=embedder,
                mode=payload.mode,
                top_k=payload.top_k,
                max_steps=bounded_steps,
                repo_root=repo_root,
            ):
                event_name = str(event["event"])
                event_data: dict[str, Any] = event["data"]
                if event_name == "done" and cache is not None:
                    await cache.set(
                        payload.query,
                        payload.mode,
                        payload.top_k,
                        CachedChatResponse(
                            answer=str(event_data["answer"]),
                            citations=[str(c) for c in event_data["citations"]],
                            steps_used=int(event_data["steps_used"]),
                        ),
                    )
                yield _format_sse(event_name, event_data)
        except Exception as exc:
            yield _format_sse("error", {"detail": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
