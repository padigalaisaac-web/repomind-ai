from pathlib import Path
from typing import Any

from sqlalchemy import case, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.chunk import Chunk
from app.services.embedder import Embedder
from app.services.retriever import RetrievalMode, retrieve_chunks

MAX_FETCH_LINES = 200

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "semantic_search",
            "description": (
                "Search indexed repository chunks using hybrid vector + keyword retrieval."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural language or code query."},
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "default": 5,
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["hybrid_rrf", "vector_only"],
                        "default": "hybrid_rrf",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exact_symbol_grep",
            "description": "Find chunks matching an exact or substring symbol name or identifier.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Function, class, or symbol name."},
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 25,
                        "default": 10,
                    },
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_file_range",
            "description": "Fetch lines [start_line, end_line] from an indexed repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "Repository-relative file path."},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["file_path", "start_line", "end_line"],
            },
        },
    },
]


def format_citation(file_path: str, start_line: int, end_line: int) -> str:
    """Format a canonical [file_path:start-end] citation string."""
    return f"[{file_path}:{start_line}-{end_line}]"


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


async def semantic_search(
    query: str,
    *,
    top_k: int = 5,
    mode: RetrievalMode = "hybrid_rrf",
    session: AsyncSession,
    embedder: Embedder,
) -> list[dict[str, Any]]:
    """Run hybrid or vector semantic search over indexed chunks."""
    clamped_k = max(1, min(int(top_k), 20))
    hits = await retrieve_chunks(
        query,
        mode=mode,
        top_k=clamped_k,
        session=session,
        embedder=embedder,
    )
    return [
        {
            "file_path": hit.file_path,
            "start_line": hit.start_line,
            "end_line": hit.end_line,
            "symbol_name": hit.symbol_name,
            "content": hit.content,
            "score": hit.score,
            "citation": format_citation(hit.file_path, hit.start_line, hit.end_line),
        }
        for hit in hits
    ]


async def exact_symbol_grep(
    symbol: str,
    *,
    limit: int = 10,
    session: AsyncSession,
) -> list[dict[str, Any]]:
    """Search chunks for exact symbol_name matches or literal content substring matches."""
    cleaned = symbol.strip()
    if not cleaned:
        return []

    clamped_limit = max(1, min(int(limit), 25))
    escaped = _escape_like(cleaned)
    pattern = f"%{escaped}%"

    priority = case(
        (Chunk.symbol_name == cleaned, 0),
        (Chunk.symbol_name.ilike(pattern, escape="\\"), 1),
        else_=2,
    )
    stmt = (
        select(
            Chunk.file_path,
            Chunk.start_line,
            Chunk.end_line,
            Chunk.symbol_name,
            Chunk.content,
        )
        .where(
            or_(
                Chunk.symbol_name.ilike(pattern, escape="\\"),
                Chunk.content.ilike(pattern, escape="\\"),
            )
        )
        .order_by(priority.asc(), Chunk.file_path.asc(), Chunk.start_line.asc())
        .limit(clamped_limit)
    )
    rows = (await session.execute(stmt)).all()
    return [
        {
            "file_path": str(row.file_path),
            "start_line": int(row.start_line),
            "end_line": int(row.end_line),
            "symbol_name": row.symbol_name,
            "content": str(row.content),
            "citation": format_citation(
                str(row.file_path),
                int(row.start_line),
                int(row.end_line),
            ),
        }
        for row in rows
    ]


async def fetch_file_range(
    file_path: str,
    start_line: int,
    end_line: int,
    *,
    session: AsyncSession,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Fetch a bounded line range from disk (if safely inside repo_root) or indexed chunks."""
    normalized_path = Path(file_path.strip()).as_posix().lstrip("./")
    if not normalized_path:
        return {"error": "file_path must not be empty"}

    req_start = max(1, int(start_line))
    req_end = max(req_start, min(int(end_line), req_start + MAX_FETCH_LINES - 1))

    if repo_root is not None:
        resolved_root = repo_root.resolve()
        candidate = (resolved_root / normalized_path).resolve()
        if candidate.is_relative_to(resolved_root) and candidate.is_file():
            try:
                lines = candidate.read_text(encoding="utf-8").splitlines()
                actual_end = min(len(lines), req_end)
                if actual_end >= req_start:
                    content = "\n".join(lines[req_start - 1 : actual_end])
                    return {
                        "file_path": normalized_path,
                        "start_line": req_start,
                        "end_line": actual_end,
                        "content": content,
                        "citation": format_citation(normalized_path, req_start, actual_end),
                    }
            except (OSError, UnicodeDecodeError):
                pass

    stmt = (
        select(
            Chunk.file_path,
            Chunk.start_line,
            Chunk.end_line,
            Chunk.symbol_name,
            Chunk.content,
        )
        .where(
            Chunk.file_path == normalized_path,
            Chunk.end_line >= req_start,
            Chunk.start_line <= req_end,
        )
        .order_by(Chunk.start_line.asc())
    )
    rows = (await session.execute(stmt)).all()
    if not rows:
        return {
            "file_path": normalized_path,
            "start_line": req_start,
            "end_line": req_end,
            "content": "",
            "error": f"No content found for {normalized_path}:{req_start}-{req_end}",
        }

    actual_start = int(rows[0].start_line)
    actual_end = int(rows[-1].end_line)
    merged_content = "\n".join(str(row.content) for row in rows)
    return {
        "file_path": normalized_path,
        "start_line": actual_start,
        "end_line": actual_end,
        "content": merged_content,
        "citation": format_citation(normalized_path, actual_start, actual_end),
    }


async def execute_tool_call(
    name: str,
    arguments: dict[str, Any],
    *,
    session: AsyncSession,
    embedder: Embedder,
    default_mode: RetrievalMode = "hybrid_rrf",
    repo_root: Path | None = None,
) -> tuple[Any, list[dict[str, Any]]]:
    """Execute one agent tool call and return (payload, observed_sources)."""
    if name == "semantic_search":
        query = str(arguments.get("query", ""))
        top_k = int(arguments.get("top_k", 5))
        raw_mode = arguments.get("mode", default_mode)
        mode: RetrievalMode = raw_mode if raw_mode in ("vector_only", "hybrid_rrf") else default_mode
        hits = await semantic_search(
            query,
            top_k=top_k,
            mode=mode,
            session=session,
            embedder=embedder,
        )
        return hits, hits

    if name == "exact_symbol_grep":
        symbol = str(arguments.get("symbol", ""))
        limit = int(arguments.get("limit", 10))
        hits = await exact_symbol_grep(symbol, limit=limit, session=session)
        return hits, hits

    if name == "fetch_file_range":
        file_path = str(arguments.get("file_path", ""))
        start_line = int(arguments.get("start_line", 1))
        end_line = int(arguments.get("end_line", start_line + 40))
        result = await fetch_file_range(
            file_path,
            start_line,
            end_line,
            session=session,
            repo_root=repo_root,
        )
        sources = [result] if "error" not in result and result.get("content") else []
        return result, sources

    return {"error": f"Unknown tool: {name}"}, []
