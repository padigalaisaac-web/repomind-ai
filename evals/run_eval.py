"""Offline evaluation runner comparing vector_only vs hybrid_rrf on evals/dataset.json."""

import argparse
import asyncio
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from app.core.db import async_session_factory, dispose_db
from app.services.embedder import get_embedder
from app.services.ingest import ingest_repository
from app.services.retriever import RetrievalMode, retrieve_chunks


@dataclass(slots=True)
class QueryEvalResult:
    query_id: int
    question: str
    expected_file: str
    rank: int | None
    latency_ms: float
    top_files: list[str]


@dataclass(slots=True)
class ModeSummary:
    mode: RetrievalMode
    total: int
    recall_at_k: float
    recall_at_1: float
    mrr: float
    avg_latency_ms: float
    p95_latency_ms: float
    failures: list[QueryEvalResult]


def compute_p95(values: list[float]) -> float:
    """Return the 95th percentile (nearest-rank) of a non-empty list of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
    return ordered[idx]


async def evaluate_mode(
    dataset: list[dict[str, object]],
    *,
    mode: RetrievalMode,
    top_k: int,
    rrf_k: int,
) -> ModeSummary:
    embedder = get_embedder()
    results: list[QueryEvalResult] = []

    async with async_session_factory() as session:
        for item in dataset:
            qid = int(item["id"])  # type: ignore[arg-type]
            question = str(item["question"])
            expected_file = str(item["expected_file"])

            t0 = time.perf_counter()
            hits = await retrieve_chunks(
                question,
                mode=mode,
                top_k=top_k,
                rrf_k=rrf_k,
                session=session,
                embedder=embedder,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            rank: int | None = None
            top_files: list[str] = []
            for idx, hit in enumerate(hits, start=1):
                top_files.append(hit.file_path)
                if rank is None and hit.file_path == expected_file:
                    rank = idx

            results.append(
                QueryEvalResult(
                    query_id=qid,
                    question=question,
                    expected_file=expected_file,
                    rank=rank,
                    latency_ms=elapsed_ms,
                    top_files=top_files,
                )
            )

    total = len(results)
    latencies = [r.latency_ms for r in results]
    recall_k = sum(1 for r in results if r.rank is not None) / total if total else 0.0
    recall_1 = sum(1 for r in results if r.rank == 1) / total if total else 0.0
    mrr = sum((1.0 / r.rank) for r in results if r.rank is not None) / total if total else 0.0
    failures = [r for r in results if r.rank is None]

    return ModeSummary(
        mode=mode,
        total=total,
        recall_at_k=recall_k,
        recall_at_1=recall_1,
        mrr=mrr,
        avg_latency_ms=sum(latencies) / total if total else 0.0,
        p95_latency_ms=compute_p95(latencies),
        failures=failures,
    )


def _print_summary(summaries: list[ModeSummary], top_k: int) -> None:
    print(f"\n=== RepoMind-AI Retrieval Eval (N={summaries[0].total}, top_k={top_k}) ===")
    print(
        f"{'Mode':<14} {'Recall@1':>10} {f'Recall@{top_k}':>10} "
        f"{'MRR':>10} {'Avg (ms)':>10} {'p95 (ms)':>10}"
    )
    print("-" * 68)
    for s in summaries:
        print(
            f"{s.mode:<14} {s.recall_at_1 * 100:>9.1f}% {s.recall_at_k * 100:>9.1f}% "
            f"{s.mrr:>10.4f} {s.avg_latency_ms:>10.2f} {s.p95_latency_ms:>10.2f}"
        )

    for s in summaries:
        print(f"\nFailed queries for {s.mode} ({len(s.failures)}/{s.total}):")
        if not s.failures:
            print("  (none)")
            continue
        for fail in s.failures:
            got = ", ".join(fail.top_files[:3]) if fail.top_files else "no results"
            print(
                f"  - [#{fail.query_id}] {fail.question}\n"
                f"      expected: {fail.expected_file}\n"
                f"      got top3: {got}"
            )


async def main_async(
    dataset_path: Path,
    top_k: int,
    rrf_k: int,
    ingest_path: Path | None = None,
) -> int:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(dataset, list) or not dataset:
        print(f"Dataset is empty: {dataset_path}", file=sys.stderr)
        return 1

    try:
        if ingest_path is not None:
            stats = await ingest_repository(ingest_path)
            print(
                f"Ingested {stats.files_indexed} files ({stats.chunks_created} chunks) "
                f"from {ingest_path}"
            )
        vec_summary = await evaluate_mode(dataset, mode="vector_only", top_k=top_k, rrf_k=rrf_k)
        hyb_summary = await evaluate_mode(dataset, mode="hybrid_rrf", top_k=top_k, rrf_k=rrf_k)
    finally:
        await dispose_db()

    _print_summary([vec_summary, hyb_summary], top_k=top_k)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare vector_only vs hybrid_rrf retrieval.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).with_name("dataset.json"),
        help="Path to evaluation dataset JSON.",
    )
    parser.add_argument(
        "--ingest",
        type=Path,
        default=None,
        help="Optional repository path to ingest before evaluating.",
    )
    parser.add_argument("--k", type=int, default=5, help="Top-K cutoff for Recall@K.")
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF smoothing constant k.")
    args = parser.parse_args()
    return asyncio.run(
        main_async(
            args.dataset,
            top_k=args.k,
            rrf_k=args.rrf_k,
            ingest_path=args.ingest,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
