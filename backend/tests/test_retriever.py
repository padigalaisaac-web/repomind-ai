from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.dialects import postgresql

from app.services.embedder import DeterministicEmbedder
from app.services.retriever import (
    RetrievedChunk,
    build_lexical_search_stmt,
    build_vector_search_stmt,
    compute_rrf_score,
    reciprocal_rank_fusion,
    retrieve_chunks,
)


def _make_hit(
    chunk_id: int,
    *,
    file_path: str = "app/main.py",
    symbol_name: str | None = None,
    score: float = 0.0,
    vector_rank: int | None = None,
    lexical_rank: int | None = None,
    cosine_distance: float | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        id=chunk_id,
        file_path=file_path,
        start_line=1,
        end_line=10,
        symbol_name=symbol_name or f"sym_{chunk_id}",
        content=f"content for {chunk_id}",
        score=score,
        vector_rank=vector_rank,
        lexical_rank=lexical_rank,
        cosine_distance=cosine_distance,
    )


def test_compute_rrf_score_formula_and_validation() -> None:
    assert compute_rrf_score([1], k=60) == pytest.approx(1.0 / 61.0)
    assert compute_rrf_score([1, 2], k=60) == pytest.approx((1.0 / 61.0) + (1.0 / 62.0))
    assert compute_rrf_score([None, 3, None], k=60) == pytest.approx(1.0 / 63.0)
    assert compute_rrf_score([None, None], k=60) == 0.0

    with pytest.raises(ValueError, match="rrf_k"):
        compute_rrf_score([1], k=0)
    with pytest.raises(ValueError, match="Rank"):
        compute_rrf_score([0], k=60)


def test_reciprocal_rank_fusion_merges_and_boosts_overlap() -> None:
    # Chunk 2 appears in both vector (rank 2) and lexical (rank 1),
    # so it should outrank chunk 1 (vector rank 1 only) and chunk 3 (lexical rank 2 only).
    vector_hits = [
        _make_hit(1, vector_rank=1, cosine_distance=0.10),
        _make_hit(2, vector_rank=2, cosine_distance=0.20),
        _make_hit(4, vector_rank=3, cosine_distance=0.35),
    ]
    lexical_hits = [
        _make_hit(2, lexical_rank=1),
        _make_hit(3, lexical_rank=2),
        _make_hit(1, lexical_rank=4),
    ]

    fused = reciprocal_rank_fusion(vector_hits, lexical_hits, top_k=3, rrf_k=60)
    assert [c.id for c in fused] == [2, 1, 3]

    # Exact RRF scores:
    # id=2: 1/(60+2) + 1/(60+1)
    # id=1: 1/(60+1) + 1/(60+4)
    # id=3: 1/(60+2)
    assert fused[0].score == pytest.approx((1 / 62) + (1 / 61))
    assert fused[0].vector_rank == 2
    assert fused[0].lexical_rank == 1
    assert fused[0].cosine_distance == pytest.approx(0.20)

    assert fused[1].score == pytest.approx((1 / 61) + (1 / 64))
    assert fused[1].vector_rank == 1
    assert fused[1].lexical_rank == 4

    assert fused[2].score == pytest.approx(1 / 62)
    assert fused[2].vector_rank is None
    assert fused[2].lexical_rank == 2


def test_reciprocal_rank_fusion_deterministic_tie_break_and_top_k() -> None:
    vector_hits = [_make_hit(10), _make_hit(20)]
    lexical_hits = [_make_hit(30), _make_hit(40)]

    fused = reciprocal_rank_fusion(vector_hits, lexical_hits, top_k=2, rrf_k=60)
    # Rank 1 in either list ties at 1/61; vector_rank=1 breaks tie ahead of lexical_rank=1.
    assert [c.id for c in fused] == [10, 30]
    assert fused[0].score == pytest.approx(1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)


def test_postgres_sql_statements_compile_pgvector_and_tsvector() -> None:
    dialect = postgresql.dialect()
    vec_sql = str(build_vector_search_stmt([0.0] * 768, limit=5).compile(dialect=dialect))
    lex_sql = str(build_lexical_search_stmt("ingest repository", limit=5).compile(dialect=dialect))

    assert "<=>" in vec_sql
    assert "chunks.embedding IS NOT NULL" in vec_sql

    assert "websearch_to_tsquery" in lex_sql
    assert "ts_rank_cd" in lex_sql
    assert "@@" in lex_sql


@pytest.mark.asyncio
async def test_retrieve_chunks_vector_only_mode() -> None:
    vector_rows = [
        SimpleNamespace(
            id=11,
            file_path="app/services/chunker.py",
            start_line=10,
            end_line=25,
            symbol_name="chunk_python",
            content="def chunk_python(...): ...",
            cosine_distance=0.12,
        ),
        SimpleNamespace(
            id=12,
            file_path="app/services/ingest.py",
            start_line=40,
            end_line=60,
            symbol_name="ingest_file",
            content="async def ingest_file(...): ...",
            cosine_distance=0.25,
        ),
    ]
    exec_result = MagicMock()
    exec_result.all.return_value = vector_rows

    session = MagicMock()
    session.execute = AsyncMock(return_value=exec_result)

    hits = await retrieve_chunks(
        "python ast chunking",
        mode="vector_only",
        top_k=2,
        session=session,
        embedder=DeterministicEmbedder(),
    )

    session.execute.assert_awaited_once()
    assert [h.id for h in hits] == [11, 12]
    assert hits[0].vector_rank == 1
    assert hits[0].lexical_rank is None
    assert hits[0].cosine_distance == pytest.approx(0.12)
    assert hits[0].score == pytest.approx(0.88)


@pytest.mark.asyncio
async def test_retrieve_chunks_hybrid_rrf_mode_and_edge_cases() -> None:
    vector_rows = [
        SimpleNamespace(
            id=1,
            file_path="a.py",
            start_line=1,
            end_line=5,
            symbol_name="a",
            content="alpha",
            cosine_distance=0.15,
        ),
        SimpleNamespace(
            id=2,
            file_path="b.py",
            start_line=1,
            end_line=5,
            symbol_name="b",
            content="beta",
            cosine_distance=0.22,
        ),
    ]
    lexical_rows = [
        SimpleNamespace(
            id=2,
            file_path="b.py",
            start_line=1,
            end_line=5,
            symbol_name="b",
            content="beta",
            lexical_score=0.9,
        ),
        SimpleNamespace(
            id=3,
            file_path="c.py",
            start_line=1,
            end_line=5,
            symbol_name="c",
            content="gamma",
            lexical_score=0.4,
        ),
    ]

    vec_res = MagicMock()
    vec_res.all.return_value = vector_rows
    lex_res = MagicMock()
    lex_res.all.return_value = lexical_rows

    session = MagicMock()
    session.execute = AsyncMock(side_effect=[vec_res, lex_res])

    hits = await retrieve_chunks(
        "beta function",
        mode="hybrid_rrf",
        top_k=3,
        rrf_k=60,
        session=session,
        embedder=DeterministicEmbedder(),
    )

    assert session.execute.await_count == 2
    assert [h.id for h in hits] == [2, 1, 3]
    assert hits[0].score == pytest.approx((1 / 62) + (1 / 61))
    assert hits[0].vector_rank == 2
    assert hits[0].lexical_rank == 1

    # Blank query short-circuits without DB/embedder calls
    assert await retrieve_chunks("   ", session=session, embedder=DeterministicEmbedder()) == []

    with pytest.raises(ValueError, match="Unsupported retrieval mode"):
        await retrieve_chunks(
            "query",
            mode="invalid",  # type: ignore[arg-type]
            session=session,
            embedder=DeterministicEmbedder(),
        )
