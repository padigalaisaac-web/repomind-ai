import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import async_session_factory
from app.models.chunk import Chunk
from app.services.chunker import CodeChunk, chunk_file
from app.services.embedder import Embedder, get_embedder

DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".next",
    }
)

DEFAULT_IGNORED_FILES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "dataset.json",
    }
)

DEFAULT_ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".md",
        ".markdown",
        ".txt",
        ".rst",
        ".sql",
        ".toml",
        ".yaml",
        ".yml",
        ".json",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
    }
)

DEFAULT_MAX_FILE_BYTES = 1_000_000


@dataclass(slots=True)
class IngestStats:
    """Summary counters returned by repository ingestion."""

    files_scanned: int = 0
    files_indexed: int = 0
    files_skipped: int = 0
    chunks_created: int = 0
    chunks_deleted: int = 0


def iter_repo_files(
    repo_root: Path,
    allowed_extensions: Iterable[str] = DEFAULT_ALLOWED_EXTENSIONS,
    ignored_dirs: Iterable[str] = DEFAULT_IGNORED_DIRS,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> list[Path]:
    """Return sorted indexable files under repo_root, pruning ignored directories."""
    allowed = {ext.lower() for ext in allowed_extensions}
    ignored = set(ignored_dirs)
    files: list[Path] = []

    for root, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(d for d in dirnames if d not in ignored)
        root_path = Path(root)
        for filename in sorted(filenames):
            if filename in DEFAULT_IGNORED_FILES:
                continue
            candidate = root_path / filename
            if candidate.suffix.lower() not in allowed:
                continue
            try:
                if candidate.stat().st_size > max_file_bytes:
                    continue
            except OSError:
                continue
            files.append(candidate)

    return files


def _build_orm_chunks(
    chunks: list[CodeChunk],
    embeddings: list[list[float]],
) -> list[Chunk]:
    """Convert CodeChunk records and aligned embeddings into Chunk ORM objects."""
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Chunk/embedding count mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings"
        )
    return [
        Chunk(
            file_path=chunk.file_path,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            symbol_name=chunk.symbol_name,
            content=chunk.content,
            embedding=embedding,
        )
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]


def _embedding_input(chunk: CodeChunk) -> str:
    """Format chunk metadata + content so file paths and symbols inform embeddings."""
    if chunk.symbol_name:
        return f"{chunk.file_path}\n{chunk.symbol_name}\n{chunk.content}"
    return f"{chunk.file_path}\n{chunk.content}"


async def ingest_file(
    session: AsyncSession,
    repo_root: Path,
    file_path: Path,
    embedder: Embedder,
) -> tuple[int, int]:
    """Chunk, embed, and upsert all chunks for a single file. Returns (created, deleted)."""
    rel_path = file_path.relative_to(repo_root).as_posix()
    try:
        text = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return 0, 0

    if "\x00" in text:
        return 0, 0

    raw_chunks = chunk_file(rel_path, content=text)
    delete_result = await session.execute(delete(Chunk).where(Chunk.file_path == rel_path))
    deleted = int(delete_result.rowcount or 0)

    if not raw_chunks:
        return 0, deleted

    embeddings = await embedder.embed_texts([_embedding_input(c) for c in raw_chunks])
    orm_chunks = _build_orm_chunks(raw_chunks, embeddings)
    session.add_all(orm_chunks)
    return len(orm_chunks), deleted


async def _ingest_with_session(
    session: AsyncSession,
    repo_root: Path,
    embedder: Embedder,
    prune_deleted: bool,
) -> IngestStats:
    """Run ingestion across all matching repository files inside an open AsyncSession."""
    files = iter_repo_files(repo_root)
    stats = IngestStats(files_scanned=len(files))
    active_rel_paths: set[str] = set()

    for file_path in files:
        rel_path = file_path.relative_to(repo_root).as_posix()
        active_rel_paths.add(rel_path)
        created, deleted = await ingest_file(session, repo_root, file_path, embedder)
        stats.chunks_deleted += deleted
        if created > 0:
            stats.files_indexed += 1
            stats.chunks_created += created
        else:
            stats.files_skipped += 1

    if prune_deleted:
        stmt = (
            delete(Chunk).where(Chunk.file_path.notin_(active_rel_paths))
            if active_rel_paths
            else delete(Chunk)
        )
        prune_result = await session.execute(stmt)
        stats.chunks_deleted += int(prune_result.rowcount or 0)

    return stats


async def ingest_repository(
    repo_path: str | Path,
    session: AsyncSession | None = None,
    embedder: Embedder | None = None,
    prune_deleted: bool = True,
) -> IngestStats:
    """Ingest a local repository directory into the chunks table."""
    repo_root = Path(repo_path).resolve()
    if not repo_root.is_dir():
        raise FileNotFoundError(f"Repository directory does not exist: {repo_root}")

    active_embedder = embedder or get_embedder()

    if session is not None:
        stats = await _ingest_with_session(session, repo_root, active_embedder, prune_deleted)
        await session.flush()
        return stats

    async with async_session_factory() as owned_session:
        stats = await _ingest_with_session(owned_session, repo_root, active_embedder, prune_deleted)
        await owned_session.commit()
        return stats
