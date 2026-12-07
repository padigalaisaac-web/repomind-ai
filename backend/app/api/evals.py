import re
import time
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.chat import get_embedder_dep
from app.core.db import get_db
from app.models.chunk import Chunk
from app.services.embedder import Embedder
from app.services.retriever import RetrievalMode, RetrievedChunk, retrieve_chunks

router = APIRouter()

_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_QUERY_STOPWORDS = frozenset(
    {
        "def",
        "async",
        "class",
        "return",
        "self",
        "cls",
        "none",
        "true",
        "false",
        "import",
        "from",
        "str",
        "int",
        "bool",
        "float",
        "list",
        "dict",
        "tuple",
        "any",
        "the",
        "and",
        "for",
        "with",
        "not",
    }
)


class ModeMetrics(BaseModel):
    """Aggregate retrieval quality and latency metrics for one retrieval mode."""

    mode: RetrievalMode
    hit_at_1: float
    hit_at_k: float
    mrr: float
    avg_latency_ms: float


class EvalQueryResult(BaseModel):
    """Per-query comparison between vector_only and hybrid_rrf retrieval."""

    query: str
    expected_citation: str
    expected_symbol: str | None
    vector_rank: int | None
    vector_latency_ms: float
    hybrid_rank: int | None
    hybrid_latency_ms: float


class EvalsResponse(BaseModel):
    """Evaluation report payload rendered by the /evals frontend page."""

    status: str
    total_queries: int
    top_k: int
    vector_only: ModeMetrics
    hybrid_rrf: ModeMetrics
    results: list[EvalQueryResult]


def _derive_query(chunk: Chunk) -> str:
    tokens: list[str] = []
    seen: set[str] = set()
    if chunk.symbol_name:
        for part in chunk.symbol_name.replace(".", " ").split():
            low = part.lower()
            if part and low not in seen:
                seen.add(low)
                tokens.append(part)

    for tok in _IDENTIFIER_RE.findall(chunk.content):
        low = tok.lower()
        if low in _QUERY_STOPWORDS or low in seen:
            continue
        seen.add(low)
        tokens.append(tok)
        if len(tokens) >= 5:
            break

    return " ".join(tokens) if tokens else chunk.file_path


def _find_rank(hits: list[RetrievedChunk], target_id: int) -> int | None:
    for idx, hit in enumerate(hits, start=1):
        if hit.id == target_id:
            return idx
    return None


def _summarize(
    mode: RetrievalMode,
    ranks: list[int | None],
    latencies: list[float],
) -> ModeMetrics:
    total = len(ranks)
    if total == 0:
        return ModeMetrics(
            mode=mode,
            hit_at_1=0.0,
            hit_at_k=0.0,
            mrr=0.0,
            avg_latency_ms=0.0,
        )

    hit_1 = sum(1 for r in ranks if r == 1) / total
    hit_k = sum(1 for r in ranks if r is not None) / total
    mrr = sum((1.0 / r) for r in ranks if r is not None) / total
    avg_ms = sum(latencies) / total
    return ModeMetrics(
        mode=mode,
        hit_at_1=round(hit_1, 4),
        hit_at_k=round(hit_k, 4),
        mrr=round(mrr, 4),
        avg_latency_ms=round(avg_ms, 2),
    )


@router.get("/evals", response_model=EvalsResponse)
async def evals_endpoint(
    session: Annotated[AsyncSession, Depends(get_db)],
    embedder: Annotated[Embedder, Depends(get_embedder_dep)],
    top_k: Annotated[int, Query(ge=1, le=20)] = 5,
    max_queries: Annotated[int, Query(ge=1, le=25)] = 8,
) -> EvalsResponse:
    """Evaluate vector_only vs hybrid_rrf retrieval over indexed repository chunks."""
    stmt = (
        select(Chunk)
        .where(Chunk.embedding.is_not(None))
        .order_by(Chunk.symbol_name.is_(None).asc(), Chunk.id.asc())
        .limit(max_queries)
    )
    sample_chunks = list((await session.execute(stmt)).scalars().all())

    if not sample_chunks:
        return EvalsResponse(
            status="empty",
            total_queries=0,
            top_k=top_k,
            vector_only=_summarize("vector_only", [], []),
            hybrid_rrf=_summarize("hybrid_rrf", [], []),
            results=[],
        )

    vector_ranks: list[int | None] = []
    hybrid_ranks: list[int | None] = []
    vector_latencies: list[float] = []
    hybrid_latencies: list[float] = []
    rows: list[EvalQueryResult] = []

    for chunk in sample_chunks:
        query = _derive_query(chunk)

        t0 = time.perf_counter()
        v_hits = await retrieve_chunks(
            query,
            mode="vector_only",
            top_k=top_k,
            session=session,
            embedder=embedder,
        )
        v_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        h_hits = await retrieve_chunks(
            query,
            mode="hybrid_rrf",
            top_k=top_k,
            session=session,
            embedder=embedder,
        )
        h_ms = (time.perf_counter() - t1) * 1000.0

        v_rank = _find_rank(v_hits, chunk.id)
        h_rank = _find_rank(h_hits, chunk.id)

        vector_ranks.append(v_rank)
        hybrid_ranks.append(h_rank)
        vector_latencies.append(v_ms)
        hybrid_latencies.append(h_ms)

        rows.append(
            EvalQueryResult(
                query=query,
                expected_citation=f"[{chunk.file_path}:{chunk.start_line}-{chunk.end_line}]",
                expected_symbol=chunk.symbol_name,
                vector_rank=v_rank,
                vector_latency_ms=round(v_ms, 2),
                hybrid_rank=h_rank,
                hybrid_latency_ms=round(h_ms, 2),
            )
        )

    return EvalsResponse(
        status="ok",
        total_queries=len(rows),
        top_k=top_k,
        vector_only=_summarize("vector_only", vector_ranks, vector_latencies),
        hybrid_rrf=_summarize("hybrid_rrf", hybrid_ranks, hybrid_latencies),
        results=rows,
    )
