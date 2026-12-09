import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.api import chat_router, evals_router, files_router, ingest_router
from app.core.db import dispose_db, init_db

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Initialize schema if needed and dispose database pools on shutdown."""
    try:
        await init_db()
    except (OSError, SQLAlchemyError) as exc:
        logger.warning("Skipping DB initialization during startup: %s", exc)
    yield
    await dispose_db()


def _cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ORIGINS", "")
    configured = [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]
    defaults = ["http://localhost:3000", "http://127.0.0.1:3000"]
    return list(dict.fromkeys([*defaults, *configured]))


def create_app() -> FastAPI:
    """Create and configure the RepoMind-AI FastAPI application."""
    application = FastAPI(
        title="RepoMind-AI",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_origin_regex=os.environ.get(
            "CORS_ORIGIN_REGEX",
            r"^https://[a-zA-Z0-9-]+\.vercel\.app$",
        ),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(chat_router)
    application.include_router(ingest_router)
    application.include_router(files_router)
    application.include_router(evals_router)

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error during request: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": f"{type(exc).__name__}: {exc}"},
        )

    @application.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return application


app = create_app()
