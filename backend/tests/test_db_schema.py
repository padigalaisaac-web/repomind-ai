from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex, CreateTable

from app.core.db import DatabaseSettings, normalize_async_database_url, normalize_redis_url
from app.models.chunk import EMBEDDING_DIMENSION, Chunk


def test_database_settings_defaults() -> None:
    """Verify default Postgres and Redis connection strings match docker-compose."""
    cfg = DatabaseSettings(_env_file=None)
    assert cfg.database_url == "postgresql+asyncpg://repomind:repomind@localhost:5432/repomind"
    assert cfg.redis_url == "redis://localhost:6379/0"


def test_normalize_async_database_url_handles_neon_sslmode() -> None:
    """Verify Neon/Supabase postgres:// URLs with sslmode=require normalize for asyncpg."""
    url, connect_args = normalize_async_database_url(
        "postgresql://user:pass@ep-demo.neon.tech/neondb?sslmode=require&channel_binding=require"
    )
    assert url == "postgresql+asyncpg://user:pass@ep-demo.neon.tech/neondb"
    assert connect_args == {"ssl": "require"}


def test_normalize_redis_url_handles_upstash_cli_and_invalid_urls() -> None:
    assert (
        normalize_redis_url("redis-cli --tls -u rediss://default:tok@foo.upstash.io:6379")
        == "rediss://default:tok@foo.upstash.io:6379"
    )
    assert normalize_redis_url("https://foo.upstash.io") is None


def test_chunk_table_ddl_includes_pgvector_tsvector_and_indexes() -> None:
    """Verify compiled PostgreSQL DDL includes required columns and HNSW/GIN indexes."""
    dialect = postgresql.dialect()
    table_ddl = str(CreateTable(Chunk.__table__).compile(dialect=dialect))

    for column_name in (
        "file_path",
        "start_line",
        "end_line",
        "symbol_name",
        "content",
        "embedding",
        "tsv",
    ):
        assert column_name in table_ddl

    assert f"vector({EMBEDDING_DIMENSION})" in table_ddl.lower()
    assert "tsvector" in table_ddl.lower()
    assert "generated always as" in table_ddl.lower()

    index_ddls = {
        idx.name: str(CreateIndex(idx).compile(dialect=dialect)).lower()
        for idx in Chunk.__table__.indexes
    }
    assert "using hnsw" in index_ddls["ix_chunks_embedding_hnsw"]
    assert "vector_cosine_ops" in index_ddls["ix_chunks_embedding_hnsw"]
    assert "using gin" in index_ddls["ix_chunks_tsv_gin"]
    assert "ix_chunks_file_path" in index_ddls
