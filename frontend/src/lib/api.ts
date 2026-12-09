export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

export type RetrievalMode = "hybrid_rrf" | "vector_only";

export interface IngestResult {
  repo_url: string;
  files_scanned: number;
  files_indexed: number;
  files_skipped: number;
  chunks_created: number;
  chunks_deleted: number;
}

export interface CodeLine {
  line_number: number;
  text: string;
}

export interface FileSnippet {
  file_path: string;
  start_line: number;
  end_line: number;
  content: string;
  lines: CodeLine[];
  citation: string;
}

export interface ModeMetrics {
  mode: RetrievalMode;
  hit_at_1: number;
  hit_at_k: number;
  mrr: number;
  avg_latency_ms: number;
}

export interface EvalQueryResult {
  query: string;
  expected_citation: string;
  expected_symbol: string | null;
  vector_rank: number | null;
  vector_latency_ms: number;
  hybrid_rank: number | null;
  hybrid_latency_ms: number;
}

export interface EvalsResponse {
  status: "ok" | "empty";
  total_queries: number;
  top_k: number;
  vector_only: ModeMetrics;
  hybrid_rrf: ModeMetrics;
  results: EvalQueryResult[];
}

export interface ChatToolEvent {
  step: number;
  tool: string;
  arguments?: Record<string, unknown>;
  count?: number;
}

export interface ChatStreamCallbacks {
  onStep?: (step: number, maxSteps: number) => void;
  onToolCall?: (event: ChatToolEvent) => void;
  onToolResult?: (event: ChatToolEvent) => void;
  onToken?: (text: string) => void;
  onCitations?: (citations: string[]) => void;
  onDone?: (payload: {
    answer: string;
    citations: string[];
    cached: boolean;
    steps_used: number;
  }) => void;
}

export class ApiError extends Error {
  status: number;
  retryAfter?: number;

  constructor(message: string, status: number, retryAfter?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

async function parseErrorResponse(response: Response): Promise<ApiError> {
  const retryHeader = response.headers.get("retry-after");
  const retryAfter = retryHeader ? Number.parseInt(retryHeader, 10) : undefined;
  let detail = `Request failed with status ${response.status}`;

  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string" && body.detail.trim()) {
      detail = body.detail;
    }
  } catch {
    const text = await response.text().catch(() => "");
    if (text.trim()) {
      detail = text.trim();
    }
  }

  return new ApiError(
    detail,
    response.status,
    Number.isFinite(retryAfter) ? retryAfter : undefined
  );
}

export async function checkBackendHealth(): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE_URL}/health`, { cache: "no-store" });
    return res.ok;
  } catch {
    return false;
  }
}

export async function ingestRepository(repoUrl: string): Promise<IngestResult> {
  const res = await fetch(`${API_BASE_URL}/ingest`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ repo_url: repoUrl }),
  });

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }
  return (await res.json()) as IngestResult;
}

export async function fetchFileSnippet(
  filePath: string,
  startLine: number,
  endLine: number
): Promise<FileSnippet> {
  const params = new URLSearchParams({
    file_path: filePath,
    start_line: String(startLine),
    end_line: String(endLine),
  });
  const res = await fetch(`${API_BASE_URL}/files/range?${params.toString()}`, {
    cache: "no-store",
  });

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }
  return (await res.json()) as FileSnippet;
}

export async function fetchEvals(topK = 5): Promise<EvalsResponse> {
  const params = new URLSearchParams({ top_k: String(topK) });
  const res = await fetch(`${API_BASE_URL}/evals?${params.toString()}`, {
    cache: "no-store",
  });

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }
  return (await res.json()) as EvalsResponse;
}

export async function streamChat(
  params: { query: string; mode: RetrievalMode; top_k: number },
  callbacks: ChatStreamCallbacks,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  if (!res.body) {
    throw new ApiError("Streaming response body missing from server.", 500);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const processBlock = (block: string) => {
    const trimmed = block.trim();
    if (!trimmed) return;

    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of trimmed.split(/\r?\n/)) {
      if (line.startsWith("event:")) {
        eventName = line.slice("event:".length).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice("data:".length).trim());
      }
    }

    if (dataLines.length === 0) return;
    const payload = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;

    switch (eventName) {
      case "step":
        callbacks.onStep?.(Number(payload.step ?? 1), Number(payload.max_steps ?? 4));
        break;
      case "tool_call":
        callbacks.onToolCall?.({
          step: Number(payload.step ?? 1),
          tool: String(payload.tool ?? ""),
          arguments: (payload.arguments as Record<string, unknown>) ?? {},
        });
        break;
      case "tool_result":
        callbacks.onToolResult?.({
          step: Number(payload.step ?? 1),
          tool: String(payload.tool ?? ""),
          count: Number(payload.count ?? 0),
        });
        break;
      case "token":
        callbacks.onToken?.(String(payload.text ?? ""));
        break;
      case "citations":
        callbacks.onCitations?.(
          Array.isArray(payload.citations) ? payload.citations.map(String) : []
        );
        break;
      case "done":
        callbacks.onDone?.({
          answer: String(payload.answer ?? ""),
          citations: Array.isArray(payload.citations) ? payload.citations.map(String) : [],
          cached: Boolean(payload.cached),
          steps_used: Number(payload.steps_used ?? 0),
        });
        break;
      case "error":
        throw new ApiError(String(payload.detail ?? "Streaming chat error."), 500);
      default:
        break;
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop() ?? "";
    for (const block of blocks) {
      processBlock(block);
    }
  }

  if (buffer.trim()) {
    processBlock(buffer);
  }
}
