from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.loop import AgentSettings
from app.agent.tools import fetch_file_range
from app.api.chat import get_agent_settings
from app.core.db import get_db

router = APIRouter()


class CodeLine(BaseModel):
    """Single numbered line returned for snippet inspection."""

    line_number: int
    text: str


class FileRangeResponse(BaseModel):
    """Code snippet payload returned when clicking a [file_path:start-end] citation."""

    file_path: str
    start_line: int
    end_line: int
    content: str
    lines: list[CodeLine]
    citation: str


@router.get("/files/range", response_model=FileRangeResponse)
async def file_range_endpoint(
    file_path: Annotated[str, Query(min_length=1)],
    session: Annotated[AsyncSession, Depends(get_db)],
    agent_settings: Annotated[AgentSettings, Depends(get_agent_settings)],
    start_line: Annotated[int, Query(ge=1)] = 1,
    end_line: Annotated[int | None, Query(ge=1)] = None,
) -> FileRangeResponse:
    """Fetch exact lines for a cited repository file."""
    target_end = end_line if end_line is not None else start_line + 40
    target_end = max(target_end, start_line)

    repo_root = Path(agent_settings.repo_root) if agent_settings.repo_root else None
    result = await fetch_file_range(
        file_path,
        start_line,
        target_end,
        session=session,
        repo_root=repo_root,
    )
    if "error" in result or not result.get("content"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(result.get("error") or f"Snippet not found for {file_path}"),
        )

    actual_start = int(result["start_line"])
    content = str(result["content"])
    numbered_lines = [
        CodeLine(line_number=actual_start + idx, text=line)
        for idx, line in enumerate(content.splitlines())
    ]

    return FileRangeResponse(
        file_path=str(result["file_path"]),
        start_line=actual_start,
        end_line=int(result["end_line"]),
        content=content,
        lines=numbered_lines,
        citation=str(result["citation"]),
    )
