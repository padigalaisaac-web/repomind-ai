import logging
from collections.abc import AsyncIterator
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic_settings import BaseSettings, SettingsConfigDict
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

logger = logging.getLogger(__name__)


class DatabaseSettings(BaseSettings):
    """Database and cache connection settings loaded from environment variables."""

    database_url: str = "postgresql+asyncpg://repomind:repomind@localhost:5432/repomind"
    redis_url: str = "redis://localhost:6379/0"
    db_echo: bool = False
    db_pool_size: int = 10
    db_max_overflow: int = 20

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


def normalize_async_database_url(raw_url: str) -> tuple[str, dict[str, object]]:
    """Normalize Neon/Supabase Postgres URLs and sslmode params for asyncpg."""
    url = raw_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+asyncpg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+asyncpg://" + url[len("postgresql://") :]

    parts = urlsplit(url)
    query_items = parse_qsl(parts.query, keep_blank_values=True)
    filtered_query: list[tuple[str, str]] = []
    connect_args: dict[str, object] = {}

    for key, value in query_items:
        low = key.lower()
        if low == "sslmode":
            if value and value.lower() != "disable":
                connect_args["ssl"] = value.lower()
            continue
        if low == "channel_binding":
            continue
        filtered_query.append((key, value))

    normalized = urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(filtered_query), parts.fragment)
    )
    return normalized, connect_args


settings = DatabaseSettings()
_db_url, _db_connect_args = normalize_async_database_url(settings.database_url)


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy ORM models."""


engine: AsyncEngine = create_async_engine(
    _db_url,
    echo=settings.db_echo,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
    pool_pre_ping=True,
    connect_args=_db_connect_args,
)

async_session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db() -> AsyncIterator[AsyncSession]:
    """Yield an async SQLAlchemy session and ensure it closes after use."""
    async with async_session_factory() as session:
        yield session


def normalize_redis_url(raw_url: str) -> str | None:
    """Extract and validate a redis://, rediss://, or unix:// URL (handles Upstash CLI snippets)."""
    cleaned = raw_url.strip()
    if not cleaned:
        return None
    for token in cleaned.split():
        if token.startswith(("redis://", "rediss://", "unix://")):
            return token
    logger.warning(
        "Ignoring invalid REDIS_URL scheme (expected redis://, rediss://, or unix://)."
    )
    return None


def get_redis_client() -> Redis | None:
    """Create an async Redis client when REDIS_URL is valid, or None to degrade gracefully."""
    url = normalize_redis_url(settings.redis_url)
    if url is None:
        return None
    return Redis.from_url(url, decode_responses=True)


async def init_db() -> None:
    """Enable pgvector and create registered database tables if they do not exist."""
    import app.models.chunk  # noqa: F401

    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)


async def dispose_db() -> None:
    """Dispose the SQLAlchemy async engine connection pool."""
    await engine.dispose()
