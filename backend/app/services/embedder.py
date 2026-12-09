import hashlib
import math
import re
from collections.abc import Sequence
from typing import Literal, Protocol

import httpx
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.models.chunk import EMBEDDING_DIMENSION

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


class EmbeddingSettings(BaseSettings):
    """Configuration for text embedding generation."""

    embedding_provider: Literal["ollama", "openai", "deterministic"] = "deterministic"
    embedding_model: str = "nomic-embed-text"
    embedding_base_url: str = "http://localhost:11434"
    embedding_api_key: str | None = None
    openai_api_key: str | None = None
    llm_api_key: str | None = None
    embedding_dimension: int = EMBEDDING_DIMENSION
    embedding_batch_size: int = 32
    embedding_timeout: float = 30.0

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


class Embedder(Protocol):
    """Async interface for generating fixed-dimension text embeddings."""

    @property
    def dimension(self) -> int:
        """Expected embedding vector length."""
        ...

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts in input order."""
        ...

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        ...


class DeterministicEmbedder:
    """Offline feature-hashing embedder producing unit-normalized vectors for dev/tests."""

    def __init__(self, dimension: int = EMBEDDING_DIMENSION) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        tokens = _TOKEN_RE.findall(text.lower()) or [text]
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "little")
            idx = raw % self._dimension
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class HttpEmbedder:
    """Async HTTP embedder supporting Ollama (/api/embed) and OpenAI-compatible APIs."""

    def __init__(self, settings: EmbeddingSettings) -> None:
        self._provider = settings.embedding_provider
        self._model = settings.embedding_model
        self._base_url = settings.embedding_base_url.rstrip("/")
        self._api_key = (
            settings.embedding_api_key or settings.openai_api_key or settings.llm_api_key
        )
        self._dimension = settings.embedding_dimension
        self._batch_size = max(1, settings.embedding_batch_size)
        self._timeout = settings.embedding_timeout

    @property
    def dimension(self) -> int:
        return self._dimension

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _validate_vectors(self, vectors: list[list[float]], expected_count: int) -> list[list[float]]:
        if len(vectors) != expected_count:
            raise ValueError(
                f"Expected {expected_count} embeddings from provider, got {len(vectors)}"
            )
        for vec in vectors:
            if len(vec) != self._dimension:
                raise ValueError(
                    f"Expected embedding dimension {self._dimension}, got {len(vec)}"
                )
        return vectors

    async def _embed_batch(self, client: httpx.AsyncClient, batch: list[str]) -> list[list[float]]:
        if self._provider == "ollama":
            url = f"{self._base_url}/api/embed"
            payload: dict[str, object] = {"model": self._model, "input": batch}
            response = await client.post(url, json=payload, headers=self._headers())
            response.raise_for_status()
            data = response.json()
            vectors = data.get("embeddings")
            if not isinstance(vectors, list):
                raise ValueError("Ollama /api/embed response missing 'embeddings' list")
            return self._validate_vectors(vectors, len(batch))

        base = self._base_url.rstrip("/")
        url = (
            f"{base}/embeddings"
            if base.endswith(("/v1", "/openai"))
            else f"{base}/v1/embeddings"
        )
        payload = {"model": self._model, "input": batch}
        if "text-embedding-3" in self._model or "gemini-embedding" in self._model:
            payload["dimensions"] = self._dimension
        response = await client.post(url, json=payload, headers=self._headers())
        response.raise_for_status()
        data = response.json()
        items = sorted(data.get("data", []), key=lambda item: item["index"])
        vectors = [item["embedding"] for item in items]
        return self._validate_vectors(vectors, len(batch))

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []

        results: list[list[float]] = []
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            for start in range(0, len(items), self._batch_size):
                batch = items[start : start + self._batch_size]
                results.extend(await self._embed_batch(client, batch))
        return results

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self.embed_texts([text])
        return vectors[0]


def get_embedder(settings: EmbeddingSettings | None = None) -> Embedder:
    """Build an Embedder instance from settings."""
    cfg = settings or EmbeddingSettings()
    if cfg.embedding_provider == "deterministic":
        return DeterministicEmbedder(dimension=cfg.embedding_dimension)
    return HttpEmbedder(cfg)
