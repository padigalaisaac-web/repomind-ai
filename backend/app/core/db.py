from collections.abc import AsyncIterator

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


settings = DatabaseSettings()


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy ORM models."""


engine: AsyncEngine = create_async_engine(
    settings.database_url,
    echo=settings.db_echo,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
    pool_pre_ping=True,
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


def get_redis_client() -> Redis:
    """Create an async Redis client using the configured Redis URL."""
    return Redis.from_url(settings.redis_url, decode_responses=True)


async def init_db() -> None:
    """Enable pgvector and create registered database tables if they do not exist."""
    import app.models.chunk  # noqa: F401

    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)


async def dispose_db() -> None:
    """Dispose the SQLAlchemy async engine connection pool."""
    await engine.dispose()
