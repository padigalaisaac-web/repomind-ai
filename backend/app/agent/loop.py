import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools import TOOL_DEFINITIONS, execute_tool_call, format_citation
from app.services.embedder import Embedder
from app.services.retriever import RetrievalMode

MAX_AGENT_STEPS = 4
CITATION_RE = re.compile(r"\[([^\[\]:\s]+):(\d+)-(\d+)\]")
_MULTI_CITATION_GROUP_RE = re.compile(
    r"\[([^\[\]:\s]+:\d+(?:-\d+)?(?:\s*,\s*[^\[\]:\s]+:\d+(?:-\d+)?)+)\]"
)

SYSTEM_PROMPT = (
    "You are RepoMind-AI, a friendly code repository assistant. "
    "Use the available tools (semantic_search, exact_symbol_grep, fetch_file_range) to inspect "
    "the codebase before answering. Write clear, beginner-friendly explanations in plain English: "
    "start with a short simple summary, then explain how it works step by step with bullet points, "
    "and avoid unexplained jargon. Cite observed code using the strict format "
    "[file_path:start-end] (for example, [app/services/chunker.py:10-25]). "
    "Never invent file paths, line numbers, or symbols."
)


class AgentSettings(BaseSettings):
    """LLM and bounded tool-loop configuration."""

    llm_provider: Literal["openai", "local_grounded"] = "openai"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str | None = None
    openai_api_key: str | None = None
    llm_model: str = "qwen2.5-coder:7b"
    llm_timeout: float = 60.0
    max_steps: int = MAX_AGENT_STEPS
    repo_root: str | None = None

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@dataclass(frozen=True, slots=True)
class LLMToolCall:
    """Normalized tool invocation emitted by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any]
    extra_content: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized assistant turn returned by an LLM client."""

    content: str | None = None
    tool_calls: list[LLMToolCall] = field(default_factory=list)


class LLMClient(Protocol):
    """Async chat-completion client interface supporting tool calling."""

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Execute a single chat completion step."""
        ...


class OpenAICompatibleLLMClient:
    """Async OpenAI-compatible /chat/completions client via httpx."""

    def __init__(self, settings: AgentSettings) -> None:
        self._base_url = settings.llm_base_url.rstrip("/")
        self._api_key = settings.llm_api_key or settings.openai_api_key
        self._model = settings.llm_model
        self._timeout = settings.llm_timeout

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": 0.0,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                f"{self._base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()

        message = data["choices"][0]["message"]
        raw_calls = message.get("tool_calls") or []
        parsed_calls: list[LLMToolCall] = []
        for idx, call in enumerate(raw_calls):
            fn = call.get("function", {})
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except (json.JSONDecodeError, TypeError):
                args = {}
            parsed_calls.append(
                LLMToolCall(
                    id=str(call.get("id") or f"call_{idx}"),
                    name=str(fn.get("name", "")),
                    arguments=args,
                    extra_content=call.get("extra_content"),
                )
            )
        return LLMResponse(content=message.get("content"), tool_calls=parsed_calls)


_DOCSTRING_RE = re.compile(r'^[ \t]*(?:"""|\'\'\')([\s\S]*?)(?:"""|\'\'\')', re.MULTILINE)
_SYMBOL_CANDIDATE_RE = re.compile(
    r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*)\b"
)
_QUERY_FILLER_WORDS = frozenset(
    {
        "where",
        "what",
        "which",
        "when",
        "how",
        "why",
        "does",
        "did",
        "are",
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
        "code",
        "file",
        "files",
        "function",
        "class",
        "method",
        "implemented",
        "defined",
        "work",
        "works",
        "repo",
        "repository",
        "explain",
        "show",
        "tell",
    }
)


def _has_relevant_evidence(raw_query: str, hits: list[dict[str, Any]]) -> bool:
    """Return True only if retrieved hits contain concrete evidence matching query terms."""
    if not hits:
        return False

    symbol_match = _SYMBOL_CANDIDATE_RE.search(raw_query)
    if symbol_match:
        sym = symbol_match.group(1).lower()
        return any(
            sym in str(h.get("symbol_name") or "").lower()
            or sym in str(h.get("file_path") or "").lower()
            or sym in str(h.get("content") or "").lower()
            for h in hits
        )

    keywords = [
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9_]{3,}", raw_query)
        if tok.lower() not in _QUERY_FILLER_WORDS
    ]
    if not keywords:
        return True

    combined_corpus = "\n".join(
        f"{h.get('file_path', '')} {h.get('symbol_name', '')} {h.get('content', '')}".lower()
        for h in hits[:3]
    )
    matched = sum(1 for kw in set(keywords) if kw in combined_corpus)
    required = 1 if len(set(keywords)) == 1 else max(2, (len(set(keywords)) + 1) // 2)
    return matched >= required


def _describe_file_role(file_path: str) -> str:
    low = file_path.lower()
    if "/tests/" in low or low.startswith("tests/") or "test_" in low:
        return "automated tests"
    if "/api/" in low:
        return "web API route handler"
    if "/agent/" in low:
        return "AI assistant & tool logic"
    if "/services/" in low:
        return "core backend service logic"
    if "/models/" in low or "/db/" in low:
        return "database schema & models"
    if "/core/" in low:
        return "configuration & infrastructure"
    if "/components/" in low or "/app/" in low and low.endswith((".tsx", ".ts")):
        return "frontend UI component"
    if low.endswith((".md", ".markdown")):
        return "documentation"
    return "source file"


def _extract_plain_summary(content: str, file_path: str, symbol_name: str | None) -> str:
    """Extract a readable plain-English summary from docstrings, comments, or Markdown."""
    doc_match = _DOCSTRING_RE.search(content)
    if doc_match:
        cleaned = " ".join(doc_match.group(1).strip().split())
        if cleaned:
            return cleaned.rstrip(".") + "."

    if file_path.lower().endswith((".md", ".markdown")):
        for line in content.splitlines():
            stripped = line.strip().lstrip("#").strip()
            if stripped and not stripped.startswith(("```", "---", "|")):
                return stripped.rstrip(".") + "."

    comments = [
        line.strip().lstrip("#/").strip()
        for line in content.splitlines()
        if line.strip().startswith(("#", "//")) and not line.strip().startswith("#!")
    ]
    if comments:
        return comments[0].rstrip(".") + "."

    role = _describe_file_role(file_path)
    if symbol_name:
        if "def " in content or "async def " in content or "function " in content:
            return f"Defines `{symbol_name}` in {role}."
        if "class " in content:
            return f"Defines the `{symbol_name}` class in {role}."
        return f"Implements `{symbol_name}` in {role}."
    return f"Part of the {role} module."


class LocalGroundedLLMClient:
    """Offline tool-calling client producing beginner-friendly grounded explanations."""

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        tool_messages = [m for m in messages if m.get("role") == "tool"]
        user_msg = next(
            (str(m.get("content", "")) for m in messages if m.get("role") == "user"),
            "",
        )
        raw_query = user_msg.split("\n\nRetrieval preference:", 1)[0].strip()

        if not tool_messages and tools:
            symbol_match = _SYMBOL_CANDIDATE_RE.search(raw_query)
            if symbol_match:
                return LLMResponse(
                    tool_calls=[
                        LLMToolCall(
                            id="local_1",
                            name="exact_symbol_grep",
                            arguments={"symbol": symbol_match.group(1), "limit": 5},
                        ),
                        LLMToolCall(
                            id="local_2",
                            name="semantic_search",
                            arguments={"query": raw_query, "top_k": 5},
                        ),
                    ]
                )
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="local_1",
                        name="semantic_search",
                        arguments={"query": raw_query, "top_k": 5},
                    )
                ]
            )

        if len(tool_messages) <= 2 and tools:
            has_fetched = any(m.get("name") == "fetch_file_range" for m in tool_messages)
            if not has_fetched:
                for m in tool_messages:
                    try:
                        hits = json.loads(str(m.get("content", "[]")))
                    except json.JSONDecodeError:
                        hits = []
                    if isinstance(hits, list) and hits:
                        top = hits[0]
                        return LLMResponse(
                            tool_calls=[
                                LLMToolCall(
                                    id="local_fetch",
                                    name="fetch_file_range",
                                    arguments={
                                        "file_path": str(top["file_path"]),
                                        "start_line": int(top["start_line"]),
                                        "end_line": int(top["end_line"]),
                                    },
                                )
                            ]
                        )

        collected_hits: list[dict[str, Any]] = []
        for msg in tool_messages:
            try:
                parsed = json.loads(str(msg.get("content", "null")))
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, list):
                collected_hits.extend(item for item in parsed if isinstance(item, dict))
            elif isinstance(parsed, dict) and "file_path" in parsed and "error" not in parsed:
                collected_hits.append(parsed)

        if not collected_hits or not _has_relevant_evidence(raw_query, collected_hits):
            return LLMResponse(
                content=(
                    f"I couldn't find anything matching **{raw_query}** in the indexed repository.\n\n"
                    "- No files, symbols, or functions in the codebase matched those terms.\n"
                    "- Make sure the right repository is ingested, or try a symbol or file name that exists in this project."
                )
            )

        unique: list[dict[str, Any]] = []
        seen_cites: set[str] = set()
        for item in collected_hits:
            cite = format_citation(
                str(item["file_path"]),
                int(item["start_line"]),
                int(item["end_line"]),
            )
            if cite not in seen_cites:
                seen_cites.add(cite)
                unique.append(item)

        # Prefer primary source files with a named symbol ahead of incidental/test files.
        unique.sort(
            key=lambda item: (
                1 if "test" in str(item.get("file_path", "")).lower() else 0,
                0 if item.get("symbol_name") else 1,
            )
        )

        primary = unique[0]
        primary_cite = format_citation(
            str(primary["file_path"]),
            int(primary["start_line"]),
            int(primary["end_line"]),
        )
        primary_symbol = primary.get("symbol_name")
        primary_summary = _extract_plain_summary(
            str(primary.get("content", "")),
            str(primary["file_path"]),
            str(primary_symbol) if primary_symbol else None,
        )

        intro_subject = (
            f"**`{primary_symbol}`** in {primary_cite}"
            if primary_symbol
            else f"the code in {primary_cite}"
        )

        lines = [
            "## Simple Summary",
            f"For **{raw_query}**, the main implementation is {intro_subject}: {primary_summary}",
            "",
            "## Key Parts in the Code",
        ]

        for item in unique[:4]:
            cite = format_citation(
                str(item["file_path"]),
                int(item["start_line"]),
                int(item["end_line"]),
            )
            symbol = item.get("symbol_name")
            summary = _extract_plain_summary(
                str(item.get("content", "")),
                str(item["file_path"]),
                str(symbol) if symbol else None,
            )
            if symbol:
                lines.append(f"- **`{symbol}`** in {cite}: {summary}")
            else:
                lines.append(f"- **File section** in {cite}: {summary}")

        lines.extend(
            [
                "",
                "Click any blue file link above to open and highlight the exact source code on the right.",
            ]
        )
        return LLMResponse(content="\n".join(lines))


def _is_observed_citation(
    file_path: str,
    start_line: int,
    end_line: int,
    observed_sources: list[dict[str, Any]],
) -> bool:
    if start_line < 1 or end_line < start_line:
        return False
    return any(
        src.get("file_path") == file_path
        and int(src["start_line"]) <= start_line
        and end_line <= int(src["end_line"])
        for src in observed_sources
    )


_REFUSAL_PHRASES = (
    "i couldn't find",
    "could not find",
    "not found in the indexed repository",
    "no indexed code chunks matched",
)


def _is_refusal(answer: str) -> bool:
    low = answer.lower()
    return any(phrase in low for phrase in _REFUSAL_PHRASES)


def enforce_strict_citations(
    answer: str,
    observed_sources: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    """Validate [file_path:start-end] citations against observed tool outputs."""
    valid_citations: list[str] = []
    seen: set[str] = set()

    def _replace_match(match: re.Match[str]) -> str:
        file_path = match.group(1)
        start_line = int(match.group(2))
        end_line = int(match.group(3))
        if not _is_observed_citation(file_path, start_line, end_line, observed_sources):
            return ""
        canonical = format_citation(file_path, start_line, end_line)
        if canonical not in seen:
            seen.add(canonical)
            valid_citations.append(canonical)
        return canonical

    def _split_multi_group(match: re.Match[str]) -> str:
        items = [part.strip() for part in match.group(1).split(",") if part.strip()]
        return ", ".join(f"[{item}]" for item in items)

    expanded = _MULTI_CITATION_GROUP_RE.sub(_split_multi_group, answer)
    cleaned = CITATION_RE.sub(_replace_match, expanded)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned).strip()

    if not valid_citations and observed_sources and not _is_refusal(cleaned):
        for src in observed_sources:
            canonical = format_citation(
                str(src["file_path"]),
                int(src["start_line"]),
                int(src["end_line"]),
            )
            if canonical not in seen:
                seen.add(canonical)
                valid_citations.append(canonical)
            if len(valid_citations) >= 5:
                break

        if valid_citations:
            sources_line = f"Sources: {', '.join(valid_citations)}"
            cleaned = f"{cleaned}\n\n{sources_line}" if cleaned else sources_line

    return cleaned, valid_citations


def _chunk_text_for_sse(text: str, chunk_size: int = 48) -> list[str]:
    if not text:
        return []
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


async def run_agent_stream(
    query: str,
    *,
    llm: LLMClient,
    session: AsyncSession,
    embedder: Embedder,
    mode: RetrievalMode = "hybrid_rrf",
    top_k: int = 5,
    max_steps: int = MAX_AGENT_STEPS,
    repo_root: Path | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Execute bounded tool-calling loop (<= max_steps) and yield SSE event dicts."""
    bounded_steps = max(1, min(int(max_steps), MAX_AGENT_STEPS))
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{query}\n\nRetrieval preference: mode={mode}, top_k={top_k}"},
    ]

    observed_sources: list[dict[str, Any]] = []
    final_raw_answer: str | None = None
    steps_used = 0

    for step in range(1, bounded_steps + 1):
        steps_used = step
        yield {"event": "step", "data": {"step": step, "max_steps": bounded_steps}}

        response = await llm.complete(messages, TOOL_DEFINITIONS)
        if not response.tool_calls:
            final_raw_answer = response.content or ""
            break

        messages.append(
            {
                "role": "assistant",
                "content": response.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                        **(
                            {"extra_content": tc.extra_content}
                            if tc.extra_content is not None
                            else {}
                        ),
                    }
                    for tc in response.tool_calls
                ],
            }
        )

        for tc in response.tool_calls:
            yield {
                "event": "tool_call",
                "data": {"step": step, "tool": tc.name, "arguments": tc.arguments},
            }
            payload, new_sources = await execute_tool_call(
                tc.name,
                tc.arguments,
                session=session,
                embedder=embedder,
                default_mode=mode,
                repo_root=repo_root,
            )
            observed_sources.extend(new_sources)
            yield {
                "event": "tool_result",
                "data": {
                    "step": step,
                    "tool": tc.name,
                    "count": len(new_sources),
                },
            }
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": json.dumps(payload),
                }
            )

    if final_raw_answer is None:
        synthesis = await llm.complete(messages, [])
        final_raw_answer = synthesis.content or (
            "Reached maximum tool steps without a complete answer."
        )

    final_answer, citations = enforce_strict_citations(final_raw_answer, observed_sources)

    for piece in _chunk_text_for_sse(final_answer):
        yield {"event": "token", "data": {"text": piece}}

    yield {"event": "citations", "data": {"citations": citations}}
    yield {
        "event": "done",
        "data": {
            "answer": final_answer,
            "citations": citations,
            "cached": False,
            "steps_used": steps_used,
        },
    }
