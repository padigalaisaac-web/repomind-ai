from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex, CreateTable

from app.core.db import DatabaseSettings
from app.models.chunk import EMBEDDING_DIMENSION, Chunk


def test_database_settings_defaults() -> None:
    """Verify default Postgres and Redis connection strings match docker-compose."""
    cfg = DatabaseSettings(_env_file=None)
    assert cfg.database_url == "postgresql+asyncpg://repomind:repomind@localhost:5432/repomind"
    assert cfg.redis_url == "redis://localhost:6379/0"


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
