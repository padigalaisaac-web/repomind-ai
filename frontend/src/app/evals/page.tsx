"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  CheckCircle2,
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
        setError("Could not load search quality results from the backend server.");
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
            Search Quality: Vector-Only vs Hybrid RRF
          </h1>
          <p className="mt-1 text-xs text-zinc-400">
            Compares <strong className="text-cyan-300">Vector-Only</strong> (meaning search alone)
            against <strong className="text-emerald-300">Hybrid RRF</strong> (meaning + exact
            keyword matching) to see which finds the right code faster and more accurately.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <select
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
            aria-label="Evaluation top_k"
            className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-200 focus:border-emerald-500 focus:outline-none"
          >
            <option value={3}>Top 3 results</option>
            <option value={5}>Top 5 results</option>
            <option value={10}>Top 10 results</option>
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

      {/* Plain-English Metric Glossary */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="rounded-xl border border-zinc-800/80 bg-zinc-900/40 p-3">
          <p className="text-xs font-semibold text-zinc-100">Top Match Accuracy (Hit@1)</p>
          <p className="mt-1 text-[11px] text-zinc-400">
            How often the very first (#1) search result was the exact right code section.
          </p>
        </div>
        <div className="rounded-xl border border-zinc-800/80 bg-zinc-900/40 p-3">
          <p className="text-xs font-semibold text-zinc-100">Found in Top {topK} (Hit@{topK})</p>
          <p className="mt-1 text-[11px] text-zinc-400">
            How often the right code appeared anywhere in the top {topK} search results.
          </p>
        </div>
        <div className="rounded-xl border border-zinc-800/80 bg-zinc-900/40 p-3">
          <p className="text-xs font-semibold text-zinc-100">Ranking Score (MRR)</p>
          <p className="mt-1 text-[11px] text-zinc-400">
            Measures how high up the right code ranked on average (1.00 = always #1).
          </p>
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
          Running search quality checks...
        </div>
      ) : data && data.status === "empty" ? (
        <div className="flex flex-col items-center justify-center rounded-xl border border-zinc-800 bg-zinc-900/50 px-6 py-14 text-center">
          <Database className="h-9 w-9 text-zinc-600" />
          <h2 className="mt-3 text-sm font-semibold text-zinc-200">No code loaded yet</h2>
          <p className="mt-1 max-w-md text-xs text-zinc-400">
            Load a repository on the Ask &amp; Explore page first so we can test how accurately
            Vector-Only and Hybrid RRF find your code.
          </p>
          <Link
            href="/"
            className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-4 py-2 text-xs font-semibold text-zinc-950 hover:bg-emerald-400"
          >
            Go to Ask &amp; Explore
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      ) : data ? (
        <>
          {/* Plain-English Takeaway Banner */}
          <div className="flex items-center gap-2.5 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
            <span>
              Across <strong>{data.total_queries}</strong> real code queries,{" "}
              <strong>Hybrid RRF</strong> put the exact code at <strong>#1</strong>{" "}
              <strong>{formatPct(data.hybrid_rrf.hit_at_1)}</strong> of the time (vs{" "}
              <strong>{formatPct(data.vector_only.hit_at_1)}</strong> for Vector-Only).
            </span>
          </div>

          {/* Summary Comparison Table */}
          <div className="overflow-hidden rounded-xl border border-zinc-800 bg-zinc-900/60">
            <div className="border-b border-zinc-800 px-4 py-3">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
                Overall Comparison ({data.total_queries} queries, top {data.top_k} results)
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-zinc-800 bg-zinc-950/70 text-zinc-400">
                  <tr>
                    <th className="px-4 py-3 font-medium">Search Method</th>
                    <th className="px-4 py-3 font-medium">Top Match (Hit@1)</th>
                    <th className="px-4 py-3 font-medium">In Top {data.top_k} (Hit@{data.top_k})</th>
                    <th className="px-4 py-3 font-medium">Ranking Score (MRR)</th>
                    <th className="px-4 py-3 font-medium">Avg Speed</th>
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
                Individual Test Queries
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-zinc-800 bg-zinc-950/70 text-zinc-400">
                  <tr>
                    <th className="px-4 py-3 font-medium">Test Query</th>
                    <th className="px-4 py-3 font-medium">Target Code Location</th>
                    <th className="px-4 py-3 font-medium">Vector-Only Rank</th>
                    <th className="px-4 py-3 font-medium">Hybrid RRF Rank</th>
                    <th className="px-4 py-3 font-medium">Speed (V / H)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-800/80">
                  {data.results.map((row, idx) => (
                    <tr key={`${row.expected_citation}-${idx}`} className="hover:bg-zinc-900/80">
                      <td className="max-w-xs truncate px-4 py-3 font-mono text-zinc-200">
                        {row.query}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3 font-mono">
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
