import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import async_session_factory
from app.models.chunk import Chunk
from app.services.embedder import Embedder, get_embedder

RetrievalMode = Literal["vector_only", "hybrid_rrf"]
DEFAULT_RRF_K = 60

_LEXICAL_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")
_LEXICAL_STOPWORDS = frozenset(
    {
        "where",
        "what",
        "when",
        "which",
        "who",
        "how",
        "why",
        "does",
        "do",
        "did",
        "are",
        "is",
        "was",
        "were",
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "that",
        "this",
        "using",
        "used",
        "implemented",
        "defined",
        "configured",
        "rendered",
        "render",
        "split",
        "switch",
        "between",
        "against",
        "remove",
        "highlighting",
        "highlighted",
        "answers",
        "files",
        "lines",
        "buttons",
    }
)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A retrieved repository chunk with ranking and similarity metadata."""

    id: int
    file_path: str
    start_line: int
    end_line: int
    symbol_name: str | None
    content: str
    score: float
    vector_rank: int | None = None
    lexical_rank: int | None = None
    cosine_distance: float | None = None


def compute_rrf_score(ranks: Sequence[int | None], k: int = DEFAULT_RRF_K) -> float:
    """Compute Reciprocal Rank Fusion score: sum(1 / (k + r)) for each present rank r."""
    if k <= 0:
        raise ValueError("rrf_k must be positive")

    total = 0.0
    for rank in ranks:
        if rank is None:
            continue
        if rank < 1:
            raise ValueError(f"Rank must be >= 1, got {rank}")
        total += 1.0 / (k + rank)
    return total


def reciprocal_rank_fusion(
    vector_hits: Sequence[RetrievedChunk],
    lexical_hits: Sequence[RetrievedChunk],
    *,
    top_k: int = 10,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[RetrievedChunk]:
    """Merge ranked vector and lexical hits using Reciprocal Rank Fusion (RRF)."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")

    merged: dict[int, dict[str, object]] = {}

    for fallback_rank, hit in enumerate(vector_hits, start=1):
        rank = hit.vector_rank if hit.vector_rank is not None else fallback_rank
        merged[hit.id] = {
            "chunk": hit,
            "vector_rank": rank,
            "lexical_rank": hit.lexical_rank,
            "cosine_distance": hit.cosine_distance,
        }

    for fallback_rank, hit in enumerate(lexical_hits, start=1):
        rank = hit.lexical_rank if hit.lexical_rank is not None else fallback_rank
        entry = merged.get(hit.id)
        if entry is None:
            merged[hit.id] = {
                "chunk": hit,
                "vector_rank": hit.vector_rank,
                "lexical_rank": rank,
                "cosine_distance": hit.cosine_distance,
            }
        else:
            entry["lexical_rank"] = rank
            if entry["cosine_distance"] is None and hit.cosine_distance is not None:
                entry["cosine_distance"] = hit.cosine_distance

    fused: list[RetrievedChunk] = []
    for entry in merged.values():
        chunk = entry["chunk"]
        assert isinstance(chunk, RetrievedChunk)
        v_rank = entry["vector_rank"]
        l_rank = entry["lexical_rank"]
        dist = entry["cosine_distance"]
        assert v_rank is None or isinstance(v_rank, int)
        assert l_rank is None or isinstance(l_rank, int)
        assert dist is None or isinstance(dist, float)

        score = compute_rrf_score((v_rank, l_rank), k=rrf_k)
        fused.append(
            RetrievedChunk(
                id=chunk.id,
                file_path=chunk.file_path,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                symbol_name=chunk.symbol_name,
                content=chunk.content,
                score=score,
                vector_rank=v_rank,
                lexical_rank=l_rank,
                cosine_distance=dist,
            )
        )

    fused.sort(
        key=lambda item: (
            -item.score,
            item.vector_rank if item.vector_rank is not None else math.inf,
            item.lexical_rank if item.lexical_rank is not None else math.inf,
            item.id,
        )
    )
    return fused[:top_k]


def build_vector_search_stmt(query_embedding: Sequence[float], limit: int):
    """Build SQLAlchemy select statement for pgvector cosine distance search."""
    distance = Chunk.embedding.cosine_distance(list(query_embedding)).label("cosine_distance")
    return (
        select(
            Chunk.id,
            Chunk.file_path,
            Chunk.start_line,
            Chunk.end_line,
            Chunk.symbol_name,
            Chunk.content,
            distance,
        )
        .where(Chunk.embedding.is_not(None))
        .order_by(distance.asc(), Chunk.id.asc())
        .limit(limit)
    )


def _to_or_websearch_query(query_text: str) -> str:
    """Convert multi-word natural language into an OR-joined websearch query."""
    tokens: list[str] = []
    seen: set[str] = set()
    for tok in _LEXICAL_TOKEN_RE.findall(query_text):
        low = tok.lower()
        if low in _LEXICAL_STOPWORDS or low in seen:
            continue
        seen.add(low)
        tokens.append(tok)
    if len(tokens) >= 2:
        return " OR ".join(tokens[:12])
    if len(tokens) == 1:
        return tokens[0]
    return query_text.strip()


def build_lexical_search_stmt(query_text: str, limit: int):
    """Build SQLAlchemy select statement for PostgreSQL tsvector full-text search."""
    expanded = _to_or_websearch_query(query_text)
    ts_query = func.websearch_to_tsquery("english", expanded)
    lexical_score = func.ts_rank_cd(Chunk.tsv, ts_query).label("lexical_score")
    return (
        select(
            Chunk.id,
            Chunk.file_path,
            Chunk.start_line,
            Chunk.end_line,
            Chunk.symbol_name,
            Chunk.content,
            lexical_score,
        )
        .where(Chunk.tsv.op("@@")(ts_query))
        .order_by(lexical_score.desc(), Chunk.id.asc())
        .limit(limit)
    )


async def _vector_search(
    session: AsyncSession,
    query_embedding: Sequence[float],
    limit: int,
) -> list[RetrievedChunk]:
    """Execute pgvector cosine distance search and return ranked hits."""
    stmt = build_vector_search_stmt(query_embedding, limit)
    rows = (await session.execute(stmt)).all()
    results: list[RetrievedChunk] = []
    for rank, row in enumerate(rows, start=1):
        distance = float(row.cosine_distance)
        results.append(
            RetrievedChunk(
                id=int(row.id),
                file_path=str(row.file_path),
                start_line=int(row.start_line),
                end_line=int(row.end_line),
                symbol_name=row.symbol_name,
                content=str(row.content),
                score=1.0 - distance,
                vector_rank=rank,
                cosine_distance=distance,
            )
        )
    return results


async def _lexical_search(
    session: AsyncSession,
    query_text: str,
    limit: int,
) -> list[RetrievedChunk]:
    """Execute PostgreSQL tsvector search and return ranked hits."""
    stmt = build_lexical_search_stmt(query_text, limit)
    rows = (await session.execute(stmt)).all()
    return [
        RetrievedChunk(
            id=int(row.id),
            file_path=str(row.file_path),
            start_line=int(row.start_line),
            end_line=int(row.end_line),
            symbol_name=row.symbol_name,
            content=str(row.content),
            score=float(row.lexical_score),
            lexical_rank=rank,
        )
        for rank, row in enumerate(rows, start=1)
    ]


async def _retrieve_with_session(
    session: AsyncSession,
    query: str,
    *,
    mode: RetrievalMode,
    top_k: int,
    candidate_k: int | None,
    rrf_k: int,
    embedder: Embedder,
) -> list[RetrievedChunk]:
    query_embedding = await embedder.embed_query(query)
    if mode == "vector_only":
        return await _vector_search(session, query_embedding, limit=top_k)

    fetch_limit = candidate_k if candidate_k is not None else max(top_k * 10, 50)
    vector_hits = await _vector_search(session, query_embedding, limit=fetch_limit)
    lexical_hits = await _lexical_search(session, query, limit=fetch_limit)
    return reciprocal_rank_fusion(
        vector_hits,
        lexical_hits,
        top_k=top_k,
        rrf_k=rrf_k,
    )


async def retrieve_chunks(
    query: str,
    *,
    mode: RetrievalMode = "hybrid_rrf",
    top_k: int = 10,
    candidate_k: int | None = None,
    rrf_k: int = DEFAULT_RRF_K,
    session: AsyncSession | None = None,
    embedder: Embedder | None = None,
) -> list[RetrievedChunk]:
    """Retrieve matching chunks using vector_only or hybrid_rrf (pgvector + tsvector)."""
    if mode not in ("vector_only", "hybrid_rrf"):
        raise ValueError(f"Unsupported retrieval mode: {mode}")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if candidate_k is not None and candidate_k <= 0:
        raise ValueError("candidate_k must be positive")
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")

    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    active_embedder = embedder or get_embedder()

    if session is not None:
        return await _retrieve_with_session(
            session,
            cleaned_query,
            mode=mode,
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            embedder=active_embedder,
        )

    async with async_session_factory() as owned_session:
        return await _retrieve_with_session(
            owned_session,
            cleaned_query,
            mode=mode,
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            embedder=active_embedder,
        )
