import math
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from app.models.chunk import EMBEDDING_DIMENSION
from app.services.chunker import (
    CodeChunk,
    chunk_file,
    chunk_markdown,
    chunk_python,
    chunk_text,
)
from app.services.embedder import DeterministicEmbedder, EmbeddingSettings, HttpEmbedder
from app.services.ingest import ingest_repository, iter_repo_files


def _assert_lines_match_content(source: str, chunk: CodeChunk) -> None:
    lines = source.splitlines()
    assert 1 <= chunk.start_line <= chunk.end_line <= len(lines)
    expected = "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
    assert chunk.content == expected


def test_chunk_python_splits_functions_classes_and_module_code() -> None:
    source = (
        "import os\n"
        "TIMEOUT = 30\n"
        "\n"
        "@staticmethod\n"
        "def helper(x: int) -> int:\n"
        "    return x + 1\n"
        "\n"
        "async def fetch_data() -> str:\n"
        "    return 'ok'\n"
        "\n"
        "class Calculator:\n"
        "    \"\"\"Simple calculator.\"\"\"\n"
        "\n"
        "    def add(self, a: int, b: int) -> int:\n"
        "        return a + b\n"
        "\n"
        "    async def sub(self, a: int, b: int) -> int:\n"
        "        return a - b\n"
        "\n"
        "class EmptyConfig:\n"
        "    debug = True\n"
    )

    chunks = chunk_python(source, "src/calc.py")
    symbols = [c.symbol_name for c in chunks]

    assert symbols == [
        None,
        "helper",
        "fetch_data",
        "Calculator",
        "Calculator.add",
        "Calculator.sub",
        "EmptyConfig",
    ]

    by_symbol = {c.symbol_name: c for c in chunks}
    assert by_symbol[None].start_line == 1
    assert by_symbol[None].end_line == 2
    assert by_symbol["helper"].start_line == 4  # includes @staticmethod decorator
    assert by_symbol["helper"].end_line == 6
    assert by_symbol["fetch_data"].start_line == 8
    assert by_symbol["fetch_data"].end_line == 9
    assert by_symbol["Calculator.add"].start_line == 14
    assert by_symbol["Calculator.add"].end_line == 15
    assert by_symbol["Calculator.sub"].start_line == 17
    assert by_symbol["Calculator.sub"].end_line == 18
    assert by_symbol["EmptyConfig"].start_line == 20
    assert by_symbol["EmptyConfig"].end_line == 21

    for chunk in chunks:
        assert chunk.file_path == "src/calc.py"
        _assert_lines_match_content(source, chunk)


def test_chunk_python_syntax_error_falls_back_gracefully() -> None:
    broken = "def broken(:\n    pass\n"
    chunks = chunk_python(broken, "broken.py")
    assert len(chunks) == 1
    assert chunks[0].symbol_name is None
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 2
    _assert_lines_match_content(broken, chunks[0])


def test_chunk_markdown_splits_by_headings_and_ignores_fenced_comments() -> None:
    doc = (
        "Intro paragraph before any heading.\n"
        "\n"
        "# Overview\n"
        "RepoMind indexes repositories.\n"
        "\n"
        "```python\n"
        "# This is a python comment, not a markdown heading\n"
        "x = 1\n"
        "```\n"
        "\n"
        "## Setup\n"
        "Run docker compose.\n"
        "\n"
        "~~~\n"
        "## Fake heading inside tilde fence\n"
        "~~~\n"
        "\n"
        "### Usage ##\n"
        "Call ingest_repository.\n"
    )

    chunks = chunk_markdown(doc, "README.md")
    assert [c.symbol_name for c in chunks] == [None, "Overview", "Setup", "Usage"]

    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 1
    assert chunks[1].start_line == 3
    assert chunks[1].end_line == 9
    assert chunks[2].start_line == 11
    assert chunks[2].end_line == 16
    assert chunks[3].start_line == 18
    assert chunks[3].end_line == 19

    for chunk in chunks:
        _assert_lines_match_content(doc, chunk)


def test_chunk_file_dispatches_and_ignores_blank_files(tmp_path: Path) -> None:
    empty_py = tmp_path / "empty.py"
    empty_py.write_text("   \n\n", encoding="utf-8")
    assert chunk_file(empty_py) == []

    plain = "\n".join(f"line {i}" for i in range(1, 16))
    chunks = chunk_text(plain, "notes.txt", max_lines=6, overlap_lines=2)
    assert [(c.start_line, c.end_line) for c in chunks] == [
        (1, 6),
        (5, 10),
        (9, 14),
        (13, 15),
    ]
    for chunk in chunks:
        assert chunk.symbol_name is None
        _assert_lines_match_content(plain, chunk)


@pytest.mark.asyncio
async def test_deterministic_embedder_returns_normalized_768d_vectors() -> None:
    embedder = DeterministicEmbedder()
    vectors = await embedder.embed_texts(["def hello(): return 1", "def hello(): return 1"])
    assert len(vectors) == 2
    assert len(vectors[0]) == EMBEDDING_DIMENSION
    assert vectors[0] == vectors[1]
    norm = math.sqrt(sum(v * v for v in vectors[0]))
    assert math.isclose(norm, 1.0, rel_tol=1e-6)


@pytest.mark.asyncio
async def test_http_embedder_openai_passes_768_dimensions_and_avoids_double_v1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = str(url)
        captured["json"] = json
        captured["headers"] = headers
        req = httpx.Request("POST", str(url))
        return httpx.Response(
            200,
            request=req,
            json={"data": [{"index": 0, "embedding": [0.1] * EMBEDDING_DIMENSION}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    embedder = HttpEmbedder(
        EmbeddingSettings(
            embedding_provider="openai",
            embedding_model="text-embedding-3-small",
            embedding_base_url="https://api.openai.com/v1",
            openai_api_key="sk-shared-test",
        )
    )
    vec = await embedder.embed_query("hello world")
    assert len(vec) == EMBEDDING_DIMENSION
    assert captured["url"] == "https://api.openai.com/v1/embeddings"
    assert captured["headers"]["Authorization"] == "Bearer sk-shared-test"
    assert captured["json"] == {
        "model": "text-embedding-3-small",
        "input": ["hello world"],
        "dimensions": 768,
    }


@pytest.mark.asyncio
async def test_http_embedder_gemini_openai_compat_avoids_extra_v1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    async def fake_post(self, url, json=None, headers=None):
        captured["url"] = str(url)
        captured["json"] = json
        req = httpx.Request("POST", str(url))
        return httpx.Response(
            200,
            request=req,
            json={"data": [{"index": 0, "embedding": [0.2] * EMBEDDING_DIMENSION}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    embedder = HttpEmbedder(
        EmbeddingSettings(
            embedding_provider="openai",
            embedding_model="gemini-embedding-001",
            embedding_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            llm_api_key="AIza-test",
        )
    )
    vec = await embedder.embed_query("hello gemini")
    assert len(vec) == EMBEDDING_DIMENSION
    assert (
        captured["url"]
        == "https://generativelanguage.googleapis.com/v1beta/openai/embeddings"
    )
    assert captured["json"] == {
        "model": "gemini-embedding-001",
        "input": ["hello gemini"],
        "dimensions": 768,
    }


@pytest.mark.asyncio
async def test_ingest_repository_filters_ignored_dirs_and_creates_chunks(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "pkg.js").write_text("console.log(1);\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Title\nBody text\n", encoding="utf-8")
    (tmp_path / "binary.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00")

    discovered = iter_repo_files(tmp_path)
    rel_paths = [p.relative_to(tmp_path).as_posix() for p in discovered]
    assert rel_paths == ["README.md", "app.py"]

    session = MagicMock()
    delete_result = MagicMock()
    delete_result.rowcount = 0
    session.execute = AsyncMock(return_value=delete_result)
    session.add_all = MagicMock()
    session.flush = AsyncMock()

    stats = await ingest_repository(
        tmp_path,
        session=session,
        embedder=DeterministicEmbedder(),
        prune_deleted=True,
    )

    assert stats.files_scanned == 2
    assert stats.files_indexed == 2
    assert stats.files_skipped == 0
    assert stats.chunks_created == 2
    assert session.add_all.call_count == 2
    session.flush.assert_awaited_once()
