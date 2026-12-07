"use client";

import type { ReactNode } from "react";
import { FileCode2 } from "lucide-react";

export interface ParsedCitation {
  raw: string;
  filePath: string;
  startLine: number;
  endLine: number;
}

const INLINE_TOKEN_RE =
  /(\[[^\[\]:\s]+:\d+(?:-\d+)?\]|\*\*[^*]+\*\*|`[^`]+`)/g;

export function parseCitationToken(token: string): ParsedCitation | null {
  const match = /^\[([^\[\]:\s]+):(\d+)(?:-(\d+))?\]$/.exec(token.trim());
  if (!match) return null;
  const startLine = Number.parseInt(match[2], 10);
  const endLine = match[3] ? Number.parseInt(match[3], 10) : startLine;
  return {
    raw: token,
    filePath: match[1],
    startLine,
    endLine: Math.max(startLine, endLine),
  };
}

function renderInline(
  text: string,
  activeCitation: string | null | undefined,
  onSelectCitation: (citation: ParsedCitation) => void
): ReactNode[] {
  const nodes: ReactNode[] = [];
  let lastIndex = 0;

  for (const match of text.matchAll(INLINE_TOKEN_RE)) {
    const idx = match.index ?? 0;
    if (idx > lastIndex) {
      nodes.push(text.slice(lastIndex, idx));
    }

    const token = match[0];
    const citation = parseCitationToken(token);
    if (citation) {
      const isActive = activeCitation === citation.raw;
      nodes.push(
        <button
          key={`cite-${idx}-${citation.raw}`}
          type="button"
          onClick={() => onSelectCitation(citation)}
          title={`Inspect ${citation.filePath} lines ${citation.startLine}-${citation.endLine}`}
          className={`mx-0.5 inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-xs transition ${
            isActive
              ? "bg-emerald-500/25 text-emerald-200 ring-1 ring-emerald-400"
              : "bg-cyan-500/15 text-cyan-300 ring-1 ring-cyan-500/30 hover:bg-cyan-500/25 hover:text-cyan-100"
          }`}
        >
          <FileCode2 className="h-3 w-3 shrink-0" />
          <span>{citation.raw}</span>
        </button>
      );
    } else if (token.startsWith("**") && token.endsWith("**")) {
      nodes.push(
        <strong key={`bold-${idx}`} className="font-semibold text-zinc-100">
          {token.slice(2, -2)}
        </strong>
      );
    } else if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(
        <code
          key={`code-${idx}`}
          className="rounded bg-zinc-800/90 px-1.5 py-0.5 font-mono text-xs text-emerald-300"
        >
          {token.slice(1, -1)}
        </code>
      );
    }

    lastIndex = idx + token.length;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }

  return nodes;
}

interface CitationTextProps {
  text: string;
  activeCitation?: string | null;
  onSelectCitation: (citation: ParsedCitation) => void;
}

export function CitationText({
  text,
  activeCitation,
  onSelectCitation,
}: CitationTextProps) {
  const lines = text.split(/\r?\n/);
  const blocks: ReactNode[] = [];
  let listItems: string[] = [];
  let i = 0;

  const flushList = () => {
    if (listItems.length === 0) return;
    blocks.push(
      <ul key={`list-${blocks.length}`} className="my-1.5 list-disc space-y-1 pl-5">
        {listItems.map((item, idx) => (
          <li key={idx} className="leading-relaxed text-zinc-200">
            {renderInline(item, activeCitation, onSelectCitation)}
          </li>
        ))}
      </ul>
    );
    listItems = [];
  };

  while (i < lines.length) {
    const line = lines[i];

    if (line.trim().startsWith("```")) {
      flushList();
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      blocks.push(
        <pre
          key={`pre-${blocks.length}`}
          className="my-2 overflow-x-auto rounded-lg border border-zinc-800 bg-zinc-950 p-3 font-mono text-xs text-zinc-200"
        >
          <code>{codeLines.join("\n")}</code>
        </pre>
      );
      i += 1;
      continue;
    }

    const bulletMatch = /^\s*[-*]\s+(.+)$/.exec(line);
    if (bulletMatch) {
      listItems.push(bulletMatch[1]);
      i += 1;
      continue;
    }

    flushList();

    if (!line.trim()) {
      blocks.push(<div key={`sp-${blocks.length}`} className="h-2" />);
    } else if (line.startsWith("### ")) {
      blocks.push(
        <h4 key={`h4-${blocks.length}`} className="mt-2 font-semibold text-zinc-100">
          {renderInline(line.slice(4), activeCitation, onSelectCitation)}
        </h4>
      );
    } else if (line.startsWith("## ")) {
      blocks.push(
        <h3 key={`h3-${blocks.length}`} className="mt-2 text-sm font-semibold text-zinc-100">
          {renderInline(line.slice(3), activeCitation, onSelectCitation)}
        </h3>
      );
    } else {
      blocks.push(
        <p key={`p-${blocks.length}`} className="leading-relaxed text-zinc-200">
          {renderInline(line, activeCitation, onSelectCitation)}
        </p>
      );
    }
    i += 1;
  }

  flushList();

  return <div className="break-words text-sm">{blocks}</div>;
}
