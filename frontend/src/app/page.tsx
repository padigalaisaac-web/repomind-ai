"use client";

import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  Database,
  GitBranch,
  HelpCircle,
  Loader2,
  Send,
  Sparkles,
  Timer,
  Trash2,
  User,
  Wrench,
  X,
} from "lucide-react";

import {
  CitationText,
  parseCitationToken,
  type ParsedCitation,
} from "@/components/CitationText";
import { CodeSnippetPanel } from "@/components/CodeSnippetPanel";
import {
  API_BASE_URL,
  ApiError,
  fetchFileSnippet,
  ingestRepository,
  streamChat,
  type ChatToolEvent,
  type FileSnippet,
  type IngestResult,
  type RetrievalMode,
} from "@/lib/api";

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations: string[];
  tools: ChatToolEvent[];
  cached?: boolean;
  stepsUsed?: number;
  streaming?: boolean;
}

const SAMPLE_REPO_URL = "https://github.com/padigalaisaac-web/repomind-ai";

const STARTER_QUESTIONS = [
  "How does chunk_python split Python files?",
  "How does retrieve_chunks combine search results?",
  "How does QueryCache store answers in Redis?",
  "What does ingest_repository do?",
];

const TOOL_LABELS: Record<string, string> = {
  semantic_search: "Searched codebase",
  exact_symbol_grep: "Looked up exact symbol",
  fetch_file_range: "Read source lines",
};

export default function WorkspacePage() {
  const [repoUrl, setRepoUrl] = useState("");
  const [ingesting, setIngesting] = useState(false);
  const [ingestResult, setIngestResult] = useState<IngestResult | null>(null);
  const [ingestError, setIngestError] = useState<string | null>(null);

  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid_rrf");
  const [topK, setTopK] = useState(5);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [currentStep, setCurrentStep] = useState<{ step: number; maxSteps: number } | null>(null);
  const [chatError, setChatError] = useState<string | null>(null);
  const [rateLimitSeconds, setRateLimitSeconds] = useState<number>(0);

  const [activeCitation, setActiveCitation] = useState<ParsedCitation | null>(null);
  const [snippet, setSnippet] = useState<FileSnippet | null>(null);
  const [snippetLoading, setSnippetLoading] = useState(false);
  const [snippetError, setSnippetError] = useState<string | null>(null);

  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streaming]);

  useEffect(() => {
    if (rateLimitSeconds <= 0) return;
    const timer = setInterval(() => {
      setRateLimitSeconds((prev) => (prev <= 1 ? 0 : prev - 1));
    }, 1000);
    return () => clearInterval(timer);
  }, [rateLimitSeconds]);

  const runIngest = async (targetInput: string) => {
    const target = targetInput.trim();
    if (!target) {
      setIngestError("Please paste a public GitHub URL or folder path first.");
      return;
    }

    setIngesting(true);
    setIngestError(null);
    setIngestResult(null);

    try {
      const result = await ingestRepository(target);
      setIngestResult(result);
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.status === 404) {
          setIngestError(
            `We couldn't find that repository (${err.message}). Check that the URL is public and spelled correctly, or try "Load Sample Project".`
          );
        } else {
          setIngestError(err.message);
        }
      } else {
        setIngestError(
          `Could not reach the backend API (${API_BASE_URL}). Verify the backend service is awake and CORS_ORIGINS allows this origin.`
        );
      }
    } finally {
      setIngesting(false);
    }
  };

  const handleIngest = async (event: FormEvent) => {
    event.preventDefault();
    await runIngest(repoUrl);
  };

  const handleSelectCitation = async (citation: ParsedCitation) => {
    setActiveCitation(citation);
    setSnippetLoading(true);
    setSnippetError(null);

    try {
      const data = await fetchFileSnippet(
        citation.filePath,
        citation.startLine,
        citation.endLine
      );
      setSnippet(data);
    } catch (err) {
      setSnippet(null);
      if (err instanceof ApiError) {
        setSnippetError(err.message);
      } else {
        setSnippetError("Failed to load code snippet from backend.");
      }
    } finally {
      setSnippetLoading(false);
    }
  };

  const submitQuery = async (overrideQuery?: string) => {
    const trimmed = (overrideQuery ?? query).trim();
    if (!trimmed || streaming || rateLimitSeconds > 0) return;

    setChatError(null);
    setQuery("");

    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: "user",
      content: trimmed,
      citations: [],
      tools: [],
    };
    const assistantId = `assistant-${Date.now()}`;
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      citations: [],
      tools: [],
      streaming: true,
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setStreaming(true);
    setCurrentStep(null);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamChat(
        { query: trimmed, mode, top_k: topK },
        {
          onStep: (step, maxSteps) => setCurrentStep({ step, maxSteps }),
          onToolCall: (toolEvt) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, tools: [...m.tools, toolEvt] } : m
              )
            );
          },
          onToolResult: (resEvt) => {
            setMessages((prev) =>
              prev.map((m) => {
                if (m.id !== assistantId) return m;
                const updated = [...m.tools];
                const idx = updated.findLastIndex(
                  (t) => t.tool === resEvt.tool && t.step === resEvt.step
                );
                if (idx >= 0) {
                  updated[idx] = { ...updated[idx], count: resEvt.count };
                }
                return { ...m, tools: updated };
              })
            );
          },
          onToken: (text) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, content: m.content + text } : m
              )
            );
          },
          onCitations: (citations) => {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, citations } : m))
            );
          },
          onDone: (payload) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      content: payload.answer || m.content,
                      citations: payload.citations,
                      cached: payload.cached,
                      stepsUsed: payload.steps_used,
                      streaming: false,
                    }
                  : m
              )
            );
          },
        },
        controller.signal
      );
    } catch (err) {
      setMessages((prev) => {
        const currentAssistant = prev.find((m) => m.id === assistantId);
        const hadAssistantContent = Boolean(currentAssistant && currentAssistant.content.length > 0);
        if (hadAssistantContent) {
          return prev.map((m) =>
            m.id === assistantId ? { ...m, streaming: false } : m
          );
        }
        return prev.filter((m) => m.id !== assistantId && m.id !== userMsg.id);
      });
      setQuery(trimmed);

      if (err instanceof ApiError && err.status === 429) {
        const wait = err.retryAfter ?? 60;
        setRateLimitSeconds(wait);
        setChatError(
          `You're asking questions quickly! Please wait ${wait}s before sending your next question.`
        );
      } else if (err instanceof ApiError) {
        setChatError(err.message);
      } else {
        setChatError(
          `Could not connect to the backend API (${API_BASE_URL}). Verify the backend service is awake and CORS_ORIGINS allows this origin.`
        );
      }
    } finally {
      setStreaming(false);
      setCurrentStep(null);
      abortRef.current = null;
    }
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void submitQuery();
    }
  };

  return (
    <div className="flex flex-col gap-5">
      {/* Beginner 3-Step Guide */}
      <section className="grid grid-cols-1 gap-3 rounded-xl border border-zinc-800/80 bg-zinc-900/40 p-3 sm:grid-cols-3">
        <div className="flex items-center gap-3 rounded-lg bg-zinc-950/60 px-3 py-2">
          <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-emerald-500/20 text-xs font-bold text-emerald-300">
            1
          </span>
          <div className="min-w-0">
            <p className="text-xs font-semibold text-zinc-100">Load a Repository</p>
            <p className="truncate text-[11px] text-zinc-400">
              Paste a GitHub link or load the sample project
            </p>
          </div>
        </div>
        <div className="flex items-center gap-3 rounded-lg bg-zinc-950/60 px-3 py-2">
          <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-emerald-500/20 text-xs font-bold text-emerald-300">
            2
          </span>
          <div className="min-w-0">
            <p className="text-xs font-semibold text-zinc-100">Ask in Plain English</p>
            <p className="truncate text-[11px] text-zinc-400">
              Get simple explanations instead of guesswork
            </p>
          </div>
        </div>
        <div className="flex items-center gap-3 rounded-lg bg-zinc-950/60 px-3 py-2">
          <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-cyan-500/20 text-xs font-bold text-cyan-300">
            3
          </span>
          <div className="min-w-0">
            <p className="text-xs font-semibold text-zinc-100">Verify the Real Code</p>
            <p className="truncate text-[11px] text-zinc-400">
              Click any blue [file:lines] tag to inspect lines
            </p>
          </div>
        </div>
      </section>

      {/* Repository Ingestion Panel */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-4">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <h1 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
              <GitBranch className="h-4 w-4 text-emerald-400" />
              Step 1: Load a Code Repository
            </h1>
            <p className="mt-0.5 text-xs text-zinc-400">
              Paste any public GitHub URL (e.g.{" "}
              <code className="font-mono text-zinc-300">https://github.com/octocat/Hello-World</code>)
              or try our sample project.
            </p>
          </div>

          <form onSubmit={handleIngest} className="flex flex-1 flex-col gap-2 sm:flex-row lg:max-w-2xl">
            <input
              type="text"
              value={repoUrl}
              onChange={(e) => setRepoUrl(e.target.value)}
              placeholder="Paste GitHub URL or folder path..."
              aria-label="Repository URL or local path"
              className="flex-1 rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-emerald-500 focus:outline-none focus:ring-1 focus:ring-emerald-500"
            />
            <button
              type="submit"
              disabled={ingesting}
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-emerald-500 px-4 py-2 text-xs font-semibold text-zinc-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {ingesting ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Indexing...
                </>
              ) : (
                <>
                  <Database className="h-3.5 w-3.5" />
                  Ingest Repo
                </>
              )}
            </button>
            <button
              type="button"
              disabled={ingesting}
              onClick={() => {
                setRepoUrl(SAMPLE_REPO_URL);
                void runIngest(SAMPLE_REPO_URL);
              }}
              className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800 px-3 py-2 text-xs font-medium text-zinc-200 transition hover:bg-zinc-700 disabled:opacity-50"
            >
              Load Sample Project
            </button>
          </form>
        </div>

        {ingestResult && (
          <div className="mt-3 flex items-center justify-between gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
              <span>
                Ready! Indexed <strong>{ingestResult.files_indexed}</strong> files into{" "}
                <strong>{ingestResult.chunks_created}</strong> searchable sections from{" "}
                <code className="font-mono text-emerald-100">{ingestResult.repo_url}</code>.
              </span>
            </div>
            <button
              type="button"
              onClick={() => setIngestResult(null)}
              aria-label="Dismiss ingest success"
              className="rounded p-0.5 text-emerald-300 hover:bg-emerald-500/20"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {ingestError && (
          <div
            role="alert"
            className="mt-3 flex items-center justify-between gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200"
          >
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
              <span>{ingestError}</span>
            </div>
            <button
              type="button"
              onClick={() => setIngestError(null)}
              aria-label="Dismiss ingest error"
              className="rounded p-0.5 text-rose-300 hover:bg-rose-500/20"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
      </section>

      {/* Main Split Workspace: Streaming Chat + Code Snippet Viewer */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Chat Column */}
        <section className="flex h-[640px] flex-col rounded-xl border border-zinc-800 bg-zinc-900/60 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 px-4 py-3">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-emerald-400" />
              <h2 className="text-xs font-semibold text-zinc-100">
                Step 2: Ask About the Code
              </h2>
              {currentStep && (
                <span className="rounded-full bg-cyan-500/15 px-2 py-0.5 text-[11px] font-medium text-cyan-300 ring-1 ring-cyan-500/30">
                  Step {currentStep.step} of {currentStep.maxSteps}
                </span>
              )}
            </div>

            <div className="flex items-center gap-2">
              <select
                value={mode}
                onChange={(e) => setMode(e.target.value as RetrievalMode)}
                aria-label="Search mode"
                title="Smart Search combines keyword and meaning search for best accuracy"
                className="rounded-md border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-xs text-zinc-200 focus:border-emerald-500 focus:outline-none"
              >
                <option value="hybrid_rrf">Smart Search (Recommended)</option>
                <option value="vector_only">Meaning Search (Vector-Only)</option>
              </select>

              <select
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                aria-label="Results per search"
                className="rounded-md border border-zinc-700 bg-zinc-950 px-2 py-1 text-xs text-zinc-200 focus:border-emerald-500 focus:outline-none"
              >
                <option value={3}>3 matches</option>
                <option value={5}>5 matches</option>
                <option value={10}>10 matches</option>
              </select>

              {messages.length > 0 && (
                <button
                  type="button"
                  onClick={() => setMessages([])}
                  disabled={streaming}
                  title="Clear conversation"
                  className="inline-flex items-center gap-1 rounded-md border border-zinc-700 bg-zinc-900 px-2 py-1 text-xs text-zinc-400 hover:text-zinc-200 disabled:opacity-50"
                >
                  <Trash2 className="h-3 w-3" />
                  Clear
                </button>
              )}
            </div>
          </div>

          <div className="flex-1 space-y-4 overflow-y-auto p-4">
            {messages.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center px-4 text-center">
                <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-emerald-500/15 text-emerald-400 ring-1 ring-emerald-500/30">
                  <HelpCircle className="h-5 w-5" />
                </div>
                <p className="mt-3 text-sm font-medium text-zinc-100">
                  Ask any question in plain English
                </p>
                <p className="mt-1 max-w-md text-xs leading-relaxed text-zinc-400">
                  Answers include a simple summary, step-by-step details, and clickable file links
                  so you can inspect the exact source lines.
                </p>

                <div className="mt-5 flex max-w-lg flex-wrap justify-center gap-2">
                  {STARTER_QUESTIONS.map((sample) => (
                    <button
                      key={sample}
                      type="button"
                      disabled={streaming || rateLimitSeconds > 0}
                      onClick={() => void submitQuery(sample)}
                      className="rounded-lg border border-zinc-700/80 bg-zinc-950/80 px-3 py-1.5 text-left text-xs text-zinc-300 transition hover:border-emerald-500/40 hover:bg-zinc-900 hover:text-emerald-200 disabled:opacity-50"
                    >
                      {sample}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg) => (
                <div
                  key={msg.id}
                  className={`flex gap-3 ${msg.role === "user" ? "justify-end" : "justify-start"}`}
                >
                  {msg.role === "assistant" && (
                    <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-400 ring-1 ring-emerald-500/30">
                      <Bot className="h-4 w-4" />
                    </div>
                  )}

                  <div
                    className={`max-w-[88%] rounded-xl px-3.5 py-2.5 ${
                      msg.role === "user"
                        ? "bg-emerald-500/15 text-zinc-100 ring-1 ring-emerald-500/30"
                        : "border border-zinc-800 bg-zinc-950/80 text-zinc-200"
                    }`}
                  >
                    {msg.tools.length > 0 && (
                      <div className="mb-2 flex flex-wrap gap-1.5">
                        {msg.tools.map((tool, i) => (
                          <span
                            key={`${tool.tool}-${tool.step}-${i}`}
                            className="inline-flex items-center gap-1 rounded-md bg-zinc-900 px-2 py-0.5 text-[11px] text-zinc-400 ring-1 ring-zinc-800"
                          >
                            <Wrench className="h-2.5 w-2.5 text-cyan-400" />
                            <span>{TOOL_LABELS[tool.tool] ?? tool.tool}</span>
                            {tool.count !== undefined && (
                              <span className="text-zinc-500">· {tool.count}</span>
                            )}
                          </span>
                        ))}
                      </div>
                    )}

                    {msg.role === "user" ? (
                      <p className="whitespace-pre-wrap text-sm">{msg.content}</p>
                    ) : msg.content ? (
                      <CitationText
                        text={msg.content}
                        activeCitation={activeCitation?.raw}
                        onSelectCitation={handleSelectCitation}
                      />
                    ) : (
                      <span className="inline-flex items-center gap-2 text-xs text-zinc-400">
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-emerald-400" />
                        Reading the codebase to prepare a clear answer...
                      </span>
                    )}

                    {msg.role === "assistant" && !msg.streaming && (
                      <div className="mt-2.5 flex flex-wrap items-center gap-2 border-t border-zinc-800/80 pt-2">
                        {msg.citations.length > 0 && (
                          <span className="text-[11px] text-zinc-500">Sources:</span>
                        )}
                        {msg.citations.map((raw) => {
                          const parsed = parseCitationToken(raw);
                          if (!parsed) return null;
                          return (
                            <button
                              key={raw}
                              type="button"
                              onClick={() => handleSelectCitation(parsed)}
                              className={`rounded px-2 py-0.5 font-mono text-[11px] transition ${
                                activeCitation?.raw === raw
                                  ? "bg-emerald-500/25 text-emerald-200 ring-1 ring-emerald-400"
                                  : "bg-zinc-900 text-cyan-300 ring-1 ring-zinc-700 hover:bg-zinc-800"
                              }`}
                            >
                              {raw}
                            </button>
                          );
                        })}
                        {msg.cached && (
                          <span
                            title="Served instantly from Redis cache"
                            className="ml-auto rounded bg-amber-500/15 px-2 py-0.5 text-[10px] font-medium text-amber-300 ring-1 ring-amber-500/30"
                          >
                            Instant Answer (Cached)
                          </span>
                        )}
                      </div>
                    )}
                  </div>

                  {msg.role === "user" && (
                    <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-zinc-800 text-zinc-300">
                      <User className="h-4 w-4" />
                    </div>
                  )}
                </div>
              ))
            )}
            <div ref={chatEndRef} />
          </div>

          {chatError && (
            <div
              role="alert"
              className="mx-4 mb-2 flex items-center justify-between gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200"
            >
              <div className="flex items-center gap-2">
                {rateLimitSeconds > 0 ? (
                  <Timer className="h-4 w-4 shrink-0 text-amber-400" />
                ) : (
                  <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
                )}
                <span>
                  {rateLimitSeconds > 0
                    ? `Rate limit reached. You can send your next question in ${rateLimitSeconds}s.`
                    : chatError}
                </span>
              </div>
              <button
                type="button"
                onClick={() => setChatError(null)}
                aria-label="Dismiss chat error"
                className="rounded p-0.5 text-amber-300 hover:bg-amber-500/20"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          <div className="border-t border-zinc-800 p-3">
            <div className="flex items-end gap-2">
              <textarea
                rows={2}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={handleKeyDown}
                disabled={streaming || rateLimitSeconds > 0}
                placeholder={
                  rateLimitSeconds > 0
                    ? `Please wait ${rateLimitSeconds}s before asking again...`
                    : "Ask a question (e.g., How does chunk_python split Python files?)..."
                }
                className="flex-1 resize-none rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm text-zinc-100 placeholder:text-zinc-500 focus:border-emerald-500 focus:outline-none focus:ring-1 focus:ring-emerald-500 disabled:opacity-60"
              />
              <button
                type="button"
                onClick={() => void submitQuery()}
                disabled={streaming || !query.trim() || rateLimitSeconds > 0}
                aria-label="Send message"
                className="inline-flex h-10 items-center justify-center gap-1.5 rounded-lg bg-emerald-500 px-4 text-xs font-semibold text-zinc-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {streaming ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <>
                    <Send className="h-3.5 w-3.5" />
                    Ask
                  </>
                )}
              </button>
            </div>
          </div>
        </section>

        {/* Snippet Viewer Column */}
        <div className="h-[640px] lg:col-span-5">
          <CodeSnippetPanel
            snippet={snippet}
            loading={snippetLoading}
            error={snippetError}
            highlightStart={activeCitation?.startLine}
            highlightEnd={activeCitation?.endLine}
            onClose={() => {
              setSnippet(null);
              setActiveCitation(null);
              setSnippetError(null);
            }}
          />
        </div>
      </div>
    </div>
  );
}
