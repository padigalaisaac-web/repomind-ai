"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  Database,
  Loader2,
  RefreshCw,
} from "lucide-react";

import { ApiError, fetchEvals, type EvalsResponse } from "@/lib/api";

function formatPct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export default function EvalsPage() {
  const [topK, setTopK] = useState(5);
  const [data, setData] = useState<EvalsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadEvals = useCallback(async (k: number) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchEvals(k);
      setData(res);
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError("Failed to fetch /evals from backend.");
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadEvals(topK);
  }, [loadEvals, topK]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="flex items-center gap-2 text-lg font-semibold text-zinc-100">
            <BarChart3 className="h-5 w-5 text-emerald-400" />
            Retrieval Evaluation: Vector-Only vs Hybrid RRF
          </h1>
          <p className="mt-1 text-xs text-zinc-400">
            Live benchmark comparing pgvector cosine distance against pgvector + tsvector Reciprocal Rank Fusion.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <select
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
            aria-label="Evaluation top_k"
            className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-200 focus:border-emerald-500 focus:outline-none"
          >
            <option value={3}>top_k = 3</option>
            <option value={5}>top_k = 5</option>
            <option value={10}>top_k = 10</option>
          </select>

          <button
            type="button"
            onClick={() => void loadEvals(topK)}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3.5 py-1.5 text-xs font-semibold text-zinc-950 transition hover:bg-emerald-400 disabled:opacity-60"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Re-run Evals
          </button>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-center gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-xs text-rose-200"
        >
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
          <span>{error}</span>
        </div>
      )}

      {loading && !data ? (
        <div className="flex h-56 items-center justify-center gap-2 rounded-xl border border-zinc-800 bg-zinc-900/50 text-xs text-zinc-400">
          <Loader2 className="h-4 w-4 animate-spin text-emerald-400" />
          Running retrieval evaluation...
        </div>
      ) : data && data.status === "empty" ? (
        <div className="flex flex-col items-center justify-center rounded-xl border border-zinc-800 bg-zinc-900/50 px-6 py-14 text-center">
          <Database className="h-9 w-9 text-zinc-600" />
          <h2 className="mt-3 text-sm font-semibold text-zinc-200">No indexed chunks yet</h2>
          <p className="mt-1 max-w-md text-xs text-zinc-400">
            Ingest a repository on the Workspace page first so /evals can benchmark Vector-Only vs Hybrid RRF against real chunks.
          </p>
          <Link
            href="/"
            className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-4 py-2 text-xs font-semibold text-zinc-950 hover:bg-emerald-400"
          >
            Go to Workspace
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      ) : data ? (
        <>
          {/* Summary Comparison Table */}
          <div className="overflow-hidden rounded-xl border border-zinc-800 bg-zinc-900/60">
            <div className="border-b border-zinc-800 px-4 py-3">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
                Aggregate Metrics ({data.total_queries} benchmark queries, top_k={data.top_k})
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-zinc-800 bg-zinc-950/70 text-zinc-400">
                  <tr>
                    <th className="px-4 py-3 font-medium">Mode</th>
                    <th className="px-4 py-3 font-medium">Hit@1</th>
                    <th className="px-4 py-3 font-medium">Hit@{data.top_k}</th>
                    <th className="px-4 py-3 font-medium">MRR</th>
                    <th className="px-4 py-3 font-medium">Avg Latency (ms)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-800/80">
                  <tr className="hover:bg-zinc-900/80">
                    <td className="px-4 py-3 font-mono font-medium text-cyan-300">
                      vector_only
                    </td>
                    <td className="px-4 py-3 font-mono text-zinc-200">
                      {formatPct(data.vector_only.hit_at_1)}
                    </td>
                    <td className="px-4 py-3 font-mono text-zinc-200">
                      {formatPct(data.vector_only.hit_at_k)}
                    </td>
                    <td className="px-4 py-3 font-mono text-zinc-200">
                      {data.vector_only.mrr.toFixed(4)}
                    </td>
                    <td className="px-4 py-3 font-mono text-zinc-300">
                      {data.vector_only.avg_latency_ms.toFixed(2)} ms
                    </td>
                  </tr>
                  <tr className="bg-emerald-500/5 hover:bg-emerald-500/10">
                    <td className="px-4 py-3 font-mono font-semibold text-emerald-300">
                      hybrid_rrf
                    </td>
                    <td className="px-4 py-3 font-mono font-semibold text-emerald-200">
                      {formatPct(data.hybrid_rrf.hit_at_1)}
                    </td>
                    <td className="px-4 py-3 font-mono font-semibold text-emerald-200">
                      {formatPct(data.hybrid_rrf.hit_at_k)}
                    </td>
                    <td className="px-4 py-3 font-mono font-semibold text-emerald-200">
                      {data.hybrid_rrf.mrr.toFixed(4)}
                    </td>
                    <td className="px-4 py-3 font-mono text-zinc-200">
                      {data.hybrid_rrf.avg_latency_ms.toFixed(2)} ms
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          {/* Per-Query Breakdown Table */}
          <div className="overflow-hidden rounded-xl border border-zinc-800 bg-zinc-900/60">
            <div className="border-b border-zinc-800 px-4 py-3">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
                Per-Query Comparison
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-zinc-800 bg-zinc-950/70 text-zinc-400">
                  <tr>
                    <th className="px-4 py-3 font-medium">Query</th>
                    <th className="px-4 py-3 font-medium">Expected Citation</th>
                    <th className="px-4 py-3 font-medium">Vector-Only Rank</th>
                    <th className="px-4 py-3 font-medium">Hybrid RRF Rank</th>
                    <th className="px-4 py-3 font-medium">Latency (V / H)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-800/80">
                  {data.results.map((row, idx) => (
                    <tr key={`${row.expected_citation}-${idx}`} className="hover:bg-zinc-900/80">
                      <td className="max-w-xs truncate px-4 py-3 font-mono text-zinc-200">
                        {row.query}
                      </td>
                      <td className="px-4 py-3 font-mono whitespace-nowrap">
                        <span className="inline-block rounded bg-zinc-950 px-2 py-0.5 text-zinc-300 ring-1 ring-zinc-800">
                          {row.expected_citation}
                        </span>
                      </td>
                      <td className="px-4 py-3 font-mono">
                        {row.vector_rank !== null ? (
                          <span className="rounded bg-zinc-800 px-2 py-0.5 text-zinc-200">
                            #{row.vector_rank}
                          </span>
                        ) : (
                          <span className="rounded bg-rose-500/15 px-2 py-0.5 text-rose-300">
                            miss
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-3 font-mono">
                        {row.hybrid_rank !== null ? (
                          <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-emerald-300">
                            #{row.hybrid_rank}
                          </span>
                        ) : (
                          <span className="rounded bg-rose-500/15 px-2 py-0.5 text-rose-300">
                            miss
                          </span>
                        )}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 font-mono text-zinc-400">
                        {row.vector_latency_ms.toFixed(1)} / {row.hybrid_latency_ms.toFixed(1)} ms
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      ) : null}
    </div>
  );
}
