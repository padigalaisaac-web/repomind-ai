import asyncio
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.chat import get_embedder_dep, get_redis
from app.core.db import get_db
from app.services.embedder import Embedder
from app.services.ingest import ingest_repository

router = APIRouter()

_URL_PREFIX_RE = re.compile(r"^(https?://|ssh://|git@)", re.IGNORECASE)
_CLONE_TIMEOUT_SECONDS = 60


class IngestRequest(BaseModel):
    """Request payload for indexing a Git repository URL or local directory."""

    repo_url: str = Field(..., min_length=1, max_length=2048)


class IngestResponse(BaseModel):
    """Summary returned after repository ingestion completes."""

    repo_url: str
    files_scanned: int
    files_indexed: int
    files_skipped: int
    chunks_created: int
    chunks_deleted: int


def _is_remote_url(target: str) -> bool:
    return bool(_URL_PREFIX_RE.match(target.strip()))


async def _clone_repo(repo_url: str, dest_dir: Path) -> None:
    if any(ch.isspace() for ch in repo_url):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Repository URL must not contain whitespace.",
        )

    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        proc = await asyncio.create_subprocess_exec(
            "git",
            "clone",
            "--depth",
            "1",
            repo_url,
            str(dest_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="git binary is not installed in the backend environment.",
        ) from exc

    try:
        _, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=_CLONE_TIMEOUT_SECONDS)
    except TimeoutError as exc:
        proc.kill()
        await proc.wait()
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Timed out while cloning repository.",
        ) from exc

    if proc.returncode != 0:
        err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
        last_line = err_msg.splitlines()[-1] if err_msg else "Repository could not be cloned."
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository not found or inaccessible: {last_line}",
        )


async def _invalidate_chat_cache(redis: Redis | None) -> None:
    if redis is None:
        return
    try:
        cursor = 0
        while True:
            cursor, keys = await redis.scan(cursor=cursor, match="repomind:chat:v1:*", count=100)
            if keys:
                await redis.delete(*keys)
            if cursor == 0:
                break
    except (RedisError, AttributeError):
        return


@router.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(
    payload: IngestRequest,
    session: Annotated[AsyncSession, Depends(get_db)],
    redis: Annotated[Redis | None, Depends(get_redis)],
    embedder: Annotated[Embedder, Depends(get_embedder_dep)],
) -> IngestResponse:
    """Clone (if remote URL) and index a repository into Postgres."""
    target = payload.repo_url.strip()
    if not target:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Repository URL or path must not be empty.",
        )

    temp_root: Path | None = None
    try:
        if _is_remote_url(target):
            temp_root = Path(tempfile.mkdtemp(prefix="repomind_repo_"))
            clone_dir = temp_root / "repo"
            await _clone_repo(target, clone_dir)
            repo_dir = clone_dir
        else:
            repo_dir = Path(target)
            if not repo_dir.is_dir():
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Repository not found at path: {target}",
                )

        stats = await ingest_repository(
            repo_dir,
            session=session,
            embedder=embedder,
            prune_deleted=True,
        )
        await session.commit()
        await _invalidate_chat_cache(redis)

        return IngestResponse(
            repo_url=target,
            files_scanned=stats.files_scanned,
            files_indexed=stats.files_indexed,
            files_skipped=stats.files_skipped,
            chunks_created=stats.chunks_created,
            chunks_deleted=stats.chunks_deleted,
        )
    finally:
        if temp_root is not None:
            shutil.rmtree(temp_root, ignore_errors=True)
