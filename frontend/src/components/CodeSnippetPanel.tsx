"use client";

import { useState } from "react";
import { AlertCircle, Check, Copy, FileCode2, Loader2, WrapText, X } from "lucide-react";

import type { FileSnippet } from "@/lib/api";

interface CodeSnippetPanelProps {
  snippet: FileSnippet | null;
  loading: boolean;
  error: string | null;
  highlightStart?: number;
  highlightEnd?: number;
  onClose?: () => void;
}

export function CodeSnippetPanel({
  snippet,
  loading,
  error,
  highlightStart,
  highlightEnd,
  onClose,
}: CodeSnippetPanelProps) {
  const [copied, setCopied] = useState(false);
  const [wrapLines, setWrapLines] = useState(true);

  const handleCopy = async () => {
    if (!snippet?.content) return;
    await navigator.clipboard.writeText(snippet.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <aside className="flex h-full flex-col rounded-xl border border-zinc-800 bg-zinc-900/60">
      <div className="flex items-center justify-between gap-2 border-b border-zinc-800 px-4 py-3">
        <div className="flex min-w-0 items-center gap-2">
          <FileCode2 className="h-4 w-4 shrink-0 text-cyan-400" />
          <span className="truncate font-mono text-xs font-medium text-zinc-100">
            {snippet ? snippet.file_path : "Step 3: Code Viewer"}
          </span>
          {snippet && (
            <span className="shrink-0 rounded bg-zinc-800 px-2 py-0.5 font-mono text-[11px] text-zinc-300">
              Lines {snippet.start_line}–{snippet.end_line}
            </span>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          {snippet && (
            <>
              <button
                type="button"
                onClick={() => setWrapLines((prev) => !prev)}
                className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-xs transition ${
                  wrapLines
                    ? "border-cyan-500/40 bg-cyan-500/15 text-cyan-200"
                    : "border-zinc-700 bg-zinc-800 text-zinc-300 hover:bg-zinc-700 hover:text-zinc-100"
                }`}
              >
                <WrapText className="h-3 w-3" />
                Wrap
              </button>
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1 rounded-md border border-zinc-700 bg-zinc-800 px-2 py-1 text-xs text-zinc-300 hover:bg-zinc-700 hover:text-zinc-100"
              >
                {copied ? (
                  <>
                    <Check className="h-3 w-3 text-emerald-400" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="h-3 w-3" />
                    Copy
                  </>
                )}
              </button>
            </>
          )}
          {onClose && snippet && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Close snippet"
              className="rounded-md p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>

      {snippet && (
        <div className="border-b border-zinc-800/80 bg-emerald-500/5 px-4 py-1.5 text-[11px] text-emerald-300/90">
          Green lines highlight the exact section referenced in the answer.
        </div>
      )}

      <div className="flex-1 overflow-y-auto p-3">
        {loading ? (
          <div className="flex h-48 items-center justify-center gap-2 text-xs text-zinc-400">
            <Loader2 className="h-4 w-4 animate-spin text-cyan-400" />
            Opening code snippet...
          </div>
        ) : error ? (
          <div className="flex items-start gap-2.5 rounded-lg border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
            <div>
              <p className="font-medium">Could not open that code snippet</p>
              <p className="mt-1 text-rose-300/90">{error}</p>
            </div>
          </div>
        ) : !snippet ? (
          <div className="flex h-60 flex-col items-center justify-center px-6 text-center">
            <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-zinc-800/80 text-cyan-400">
              <FileCode2 className="h-5 w-5" />
            </div>
            <p className="mt-3 text-sm font-medium text-zinc-200">
              See the exact source code here
            </p>
            <p className="mt-1.5 max-w-xs text-xs leading-relaxed text-zinc-400">
              Whenever an answer includes a blue{" "}
              <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 font-mono text-cyan-300">
                [file:lines]
              </span>{" "}
              link, click it to read the real code with line numbers.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto rounded-lg border border-zinc-800 bg-zinc-950 font-mono text-xs leading-6">
            <div className={wrapLines ? "w-full py-2" : "min-w-max py-2"}>
              {snippet.lines.map((line) => {
                const isHighlighted =
                  highlightStart !== undefined &&
                  highlightEnd !== undefined &&
                  line.line_number >= highlightStart &&
                  line.line_number <= highlightEnd;
                return (
                  <div
                    key={line.line_number}
                    className={`flex px-3 ${
                      isHighlighted
                        ? "border-l-2 border-emerald-400 bg-emerald-500/10"
                        : "hover:bg-zinc-900/70"
                    }`}
                  >
                    <span className="w-11 shrink-0 select-none pr-3 text-right text-zinc-500">
                      {line.line_number}
                    </span>
                    <pre
                      className={
                        wrapLines
                          ? "min-w-0 flex-1 whitespace-pre-wrap break-words text-zinc-200"
                          : "whitespace-pre text-zinc-200"
                      }
                    >
                      {line.text || " "}
                    </pre>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
