import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from app.agent.loop import (
    AgentSettings,
    LLMResponse,
    LLMToolCall,
    LocalGroundedLLMClient,
    enforce_strict_citations,
)
from app.api.chat import (
    get_agent_settings,
    get_embedder_dep,
    get_llm_client,
    get_rate_limit_settings,
    get_redis,
)
from app.core.db import get_db
from app.core.rate_limit import RateLimitSettings
from app.main import create_app
from app.services.cache import CACHE_TTL_SECONDS
from app.services.embedder import DeterministicEmbedder


class FakeRedis:
    """In-memory async Redis double supporting string TTLs and integer counters."""

    def __init__(self) -> None:
        self.store: dict[str, Any] = {}
        self.ttls: dict[str, int] = {}

    async def get(self, key: str) -> Any:
        return self.store.get(key)

    async def setex(self, key: str, ttl: int, value: str) -> None:
        self.store[key] = value
        self.ttls[key] = ttl

    async def incr(self, key: str) -> int:
        val = int(self.store.get(key, 0)) + 1
        self.store[key] = val
        return val

    async def expire(self, key: str, ttl: int) -> None:
        self.ttls[key] = ttl

    async def ttl(self, key: str) -> int:
        return self.ttls.get(key, -1)

    async def scan(self, cursor: int = 0, match: str | None = None, count: int = 100):
        prefix = match[:-1] if match and match.endswith("*") else match
        keys = [k for k in self.store if not prefix or k.startswith(prefix)]
        return 0, keys

    async def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            if key in self.store:
                del self.store[key]
                removed += 1
        return removed

    async def aclose(self) -> None:
        return None


class ScriptedLLMClient:
    """Deterministic mocked LLM client replaying scripted responses."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        self.calls.append((list(messages), list(tools)))
        if self._responses:
            return self._responses.pop(0)
        return LLMResponse(content="Synthesized answer.")


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_json = "{}"
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :].strip()
            elif line.startswith("data: "):
                data_json = line[len("data: ") :].strip()
        events.append((event_name, json.loads(data_json)))
    return events


def _make_mock_session(rows_sequence: list[list[Any]]) -> MagicMock:
    results = []
    for rows in rows_sequence:
        res = MagicMock()
        res.all.return_value = rows
        res.scalars.return_value = res
        results.append(res)
    session = MagicMock()
    session.execute = AsyncMock(side_effect=results)
    session.commit = AsyncMock()
    session.flush = AsyncMock()
    return session


def _build_test_app(
    *,
    llm: ScriptedLLMClient,
    session: MagicMock,
    redis: FakeRedis,
    rate_limit_requests: int = 20,
):
    app = create_app()

    async def _override_db():
        yield session

    async def _override_redis():
        yield redis

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_redis] = _override_redis
    app.dependency_overrides[get_llm_client] = lambda: llm
    app.dependency_overrides[get_embedder_dep] = lambda: DeterministicEmbedder()
    app.dependency_overrides[get_rate_limit_settings] = lambda: RateLimitSettings(
        rate_limit_requests=rate_limit_requests,
        rate_limit_window_seconds=60,
    )
    app.dependency_overrides[get_agent_settings] = lambda: AgentSettings(max_steps=4)
    return app


@pytest.mark.asyncio
async def test_health_endpoint() -> None:
    app = create_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_chat_sse_tool_calling_loop_and_citations() -> None:
    vec_rows = [
        SimpleNamespace(
            id=1,
            file_path="app/services/chunker.py",
            start_line=10,
            end_line=25,
            symbol_name="chunk_python",
            content="def chunk_python(content: str, file_path: str):",
            cosine_distance=0.11,
        )
    ]
    lex_rows = [
        SimpleNamespace(
            id=1,
            file_path="app/services/chunker.py",
            start_line=10,
            end_line=25,
            symbol_name="chunk_python",
            content="def chunk_python(content: str, file_path: str):",
            lexical_score=0.95,
        )
    ]
    grep_rows = [
        SimpleNamespace(
            file_path="app/services/chunker.py",
            start_line=10,
            end_line=25,
            symbol_name="chunk_python",
            content="def chunk_python(content: str, file_path: str):",
        )
    ]
    range_rows = [
        SimpleNamespace(
            file_path="app/services/chunker.py",
            start_line=10,
            end_line=25,
            symbol_name="chunk_python",
            content="def chunk_python(content: str, file_path: str):",
        )
    ]
    session = _make_mock_session([vec_rows, lex_rows, grep_rows, range_rows])
    redis = FakeRedis()
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="semantic_search",
                        arguments={"query": "chunk_python", "top_k": 3},
                    )
                ]
            ),
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c2",
                        name="exact_symbol_grep",
                        arguments={"symbol": "chunk_python"},
                    )
                ]
            ),
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c3",
                        name="fetch_file_range",
                        arguments={
                            "file_path": "app/services/chunker.py",
                            "start_line": 10,
                            "end_line": 25,
                        },
                    )
                ]
            ),
            LLMResponse(
                content=(
                    "Python files are split using ast in [app/services/chunker.py:10-25]."
                )
            ),
        ]
    )
    app = _build_test_app(llm=llm, session=session, redis=redis)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        resp = await client.post("/chat", json={"query": "How are Python files chunked?"})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(resp.text)
    tool_calls = [data["tool"] for name, data in events if name == "tool_call"]
    assert tool_calls == ["semantic_search", "exact_symbol_grep", "fetch_file_range"]

    done_event = next(data for name, data in events if name == "done")
    assert done_event["cached"] is False
    assert done_event["steps_used"] == 4
    assert done_event["citations"] == ["[app/services/chunker.py:10-25]"]
    assert "[app/services/chunker.py:10-25]" in done_event["answer"]


@pytest.mark.asyncio
async def test_chat_enforces_max_steps_4_bound() -> None:
    empty_rows = [[] for _ in range(10)]
    session = _make_mock_session(empty_rows)
    redis = FakeRedis()
    # Emit tool calls on all 4 bounded steps, then synthesis text on the 5th (tools=[]) turn.
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id=f"c{i}",
                        name="exact_symbol_grep",
                        arguments={"symbol": f"sym_{i}"},
                    )
                ]
            )
            for i in range(1, 5)
        ]
        + [LLMResponse(content="Bounded synthesis complete.")]
    )
    app = _build_test_app(llm=llm, session=session, redis=redis)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        resp = await client.post("/chat", json={"query": "loop forever?"})

    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    step_events = [data["step"] for name, data in events if name == "step"]
    tool_events = [data for name, data in events if name == "tool_call"]
    done_event = next(data for name, data in events if name == "done")

    assert step_events == [1, 2, 3, 4]
    assert len(tool_events) == 4
    assert done_event["steps_used"] == 4
    assert done_event["answer"] == "Bounded synthesis complete."
    # 4 bounded tool turns + 1 final synthesis call with tools=[]
    assert len(llm.calls) == 5
    assert llm.calls[-1][1] == []


@pytest.mark.asyncio
async def test_chat_strict_citations_strips_fabricated_and_appends_observed() -> None:
    grep_rows = [
        SimpleNamespace(
            file_path="app/services/retriever.py",
            start_line=42,
            end_line=60,
            symbol_name="reciprocal_rank_fusion",
            content="def reciprocal_rank_fusion(...): ...",
        )
    ]
    session = _make_mock_session([grep_rows])
    redis = FakeRedis()
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="exact_symbol_grep",
                        arguments={"symbol": "reciprocal_rank_fusion"},
                    )
                ]
            ),
            LLMResponse(
                content="RRF merges rankings [fabricated/file.py:999-1000]."
            ),
        ]
    )
    app = _build_test_app(llm=llm, session=session, redis=redis)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        resp = await client.post("/chat", json={"query": "Where is RRF implemented?"})

    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    done_event = next(data for name, data in events if name == "done")

    assert "[fabricated/file.py:999-1000]" not in done_event["answer"]
    assert done_event["citations"] == ["[app/services/retriever.py:42-60]"]
    assert "[app/services/retriever.py:42-60]" in done_event["answer"]


@pytest.mark.asyncio
async def test_chat_redis_query_caching_ttl_3600() -> None:
    grep_rows = [
        SimpleNamespace(
            file_path="app/core/db.py",
            start_line=53,
            end_line=56,
            symbol_name="get_db",
            content="async def get_db(): ...",
        )
    ]
    session = _make_mock_session([grep_rows])
    redis = FakeRedis()
    llm = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="exact_symbol_grep",
                        arguments={"symbol": "get_db"},
                    )
                ]
            ),
            LLMResponse(content="DB sessions come from [app/core/db.py:53-56]."),
        ]
    )
    app = _build_test_app(llm=llm, session=session, redis=redis)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        first = await client.post("/chat", json={"query": "How is get_db defined?"})
        second = await client.post("/chat", json={"query": "How is get_db defined?"})

    assert first.status_code == 200
    assert second.status_code == 200
    assert len(llm.calls) == 2  # Not called on second request

    cache_keys = [k for k in redis.store if k.startswith("repomind:chat:v1:")]
    assert len(cache_keys) == 1
    assert redis.ttls[cache_keys[0]] == CACHE_TTL_SECONDS == 3600

    first_done = next(d for n, d in _parse_sse(first.text) if n == "done")
    second_done = next(d for n, d in _parse_sse(second.text) if n == "done")
    assert first_done["cached"] is False
    assert second_done["cached"] is True
    assert second_done["answer"] == first_done["answer"]
    assert second_done["citations"] == first_done["citations"]


@pytest.mark.asyncio
async def test_chat_per_ip_rate_limiting() -> None:
    session = _make_mock_session([])
    redis = FakeRedis()
    llm = ScriptedLLMClient(
        [
            LLMResponse(content="ok 1"),
            LLMResponse(content="ok 2"),
            LLMResponse(content="ok other ip"),
        ]
    )
    app = _build_test_app(llm=llm, session=session, redis=redis, rate_limit_requests=2)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        r1 = await client.post(
            "/chat",
            json={"query": "q1"},
            headers={"X-Forwarded-For": "1.2.3.4"},
        )
        r2 = await client.post(
            "/chat",
            json={"query": "q2"},
            headers={"X-Forwarded-For": "1.2.3.4"},
        )
        r3 = await client.post(
            "/chat",
            json={"query": "q3"},
            headers={"X-Forwarded-For": "1.2.3.4"},
        )
        r_other = await client.post(
            "/chat",
            json={"query": "q4"},
            headers={"X-Forwarded-For": "5.6.7.8"},
        )

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert int(r3.headers["retry-after"]) >= 1
    assert r_other.status_code == 200


@pytest.mark.asyncio
async def test_ingest_endpoint_success_and_not_found(tmp_path: Path) -> None:
    (tmp_path / "sample.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
    del_res = MagicMock()
    del_res.rowcount = 0
    prune_res = MagicMock()
    prune_res.rowcount = 0

    session = MagicMock()
    session.execute = AsyncMock(side_effect=[del_res, prune_res])
    session.add_all = MagicMock()
    session.flush = AsyncMock()
    session.commit = AsyncMock()

    redis = FakeRedis()
    app = _build_test_app(llm=ScriptedLLMClient([]), session=session, redis=redis)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        ok = await client.post("/ingest", json={"repo_url": str(tmp_path)})
        missing = await client.post("/ingest", json={"repo_url": str(tmp_path / "does_not_exist")})

    assert ok.status_code == 200
    body = ok.json()
    assert body["files_indexed"] == 1
    assert body["chunks_created"] == 1

    assert missing.status_code == 404
    assert "Repository not found" in missing.json()["detail"]


@pytest.mark.asyncio
async def test_file_range_and_evals_endpoints() -> None:
    range_rows = [
        SimpleNamespace(
            file_path="app/main.py",
            start_line=10,
            end_line=12,
            symbol_name="health",
            content="async def health():\n    return {'status': 'ok'}\n",
        )
    ]
    sample_chunk = SimpleNamespace(
        id=1,
        file_path="app/main.py",
        start_line=10,
        end_line=12,
        symbol_name="health",
        content="async def health(): return {'status': 'ok'}",
    )
    vec_rows = [
        SimpleNamespace(
            id=1,
            file_path="app/main.py",
            start_line=10,
            end_line=12,
            symbol_name="health",
            content=sample_chunk.content,
            cosine_distance=0.05,
        )
    ]
    lex_rows = [
        SimpleNamespace(
            id=1,
            file_path="app/main.py",
            start_line=10,
            end_line=12,
            symbol_name="health",
            content=sample_chunk.content,
            lexical_score=0.9,
        )
    ]
    session = _make_mock_session([range_rows, [], [sample_chunk], vec_rows, vec_rows, lex_rows])
    redis = FakeRedis()
    app = _build_test_app(llm=ScriptedLLMClient([]), session=session, redis=redis)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        snippet = await client.get(
            "/files/range",
            params={"file_path": "app/main.py", "start_line": 10, "end_line": 12},
        )
        missing_snippet = await client.get(
            "/files/range",
            params={"file_path": "missing.py", "start_line": 1, "end_line": 5},
        )
        evals = await client.get("/evals")

    assert snippet.status_code == 200
    assert snippet.json()["citation"] == "[app/main.py:10-12]"
    assert snippet.json()["lines"][0]["line_number"] == 10
    assert missing_snippet.status_code == 404

    assert evals.status_code == 200
    eval_data = evals.json()
    assert eval_data["status"] == "ok"
    assert eval_data["total_queries"] == 1
    assert eval_data["vector_only"]["hit_at_1"] == 1.0
    assert eval_data["hybrid_rrf"]["hit_at_1"] == 1.0


@pytest.mark.asyncio
async def test_local_grounded_llm_produces_beginner_friendly_summary() -> None:
    grep_rows = [
        SimpleNamespace(
            file_path="app/services/chunker.py",
            start_line=150,
            end_line=186,
            symbol_name="chunk_python",
            content=(
                'def chunk_python(content: str, file_path: str) -> list:\n'
                '    """Split a Python file into functions and classes safely."""\n'
                "    return []\n"
            ),
        )
    ]
    vec_rows = [
        SimpleNamespace(
            id=1,
            file_path="app/services/chunker.py",
            start_line=150,
            end_line=186,
            symbol_name="chunk_python",
            content=grep_rows[0].content,
            cosine_distance=0.1,
        )
    ]
    lex_rows = [
        SimpleNamespace(
            id=1,
            file_path="app/services/chunker.py",
            start_line=150,
            end_line=186,
            symbol_name="chunk_python",
            content=grep_rows[0].content,
            lexical_score=0.9,
        )
    ]
    session = _make_mock_session([grep_rows, vec_rows, lex_rows, grep_rows])
    redis = FakeRedis()
    app = create_app()

    async def _override_db():
        yield session

    async def _override_redis():
        yield redis

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_redis] = _override_redis
    app.dependency_overrides[get_llm_client] = lambda: LocalGroundedLLMClient()
    app.dependency_overrides[get_embedder_dep] = lambda: DeterministicEmbedder()
    app.dependency_overrides[get_rate_limit_settings] = lambda: RateLimitSettings(
        rate_limit_requests=20,
        rate_limit_window_seconds=60,
    )
    app.dependency_overrides[get_agent_settings] = lambda: AgentSettings(max_steps=4)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        resp = await client.post("/chat", json={"query": "How does chunk_python split Python files?"})

    assert resp.status_code == 200
    done = next(d for n, d in _parse_sse(resp.text) if n == "done")
    assert "## Simple Summary" in done["answer"]
    assert "Split a Python file into functions and classes safely." in done["answer"]
    assert "[app/services/chunker.py:150-186]" in done["citations"]
    tool_calls = [d for n, d in _parse_sse(resp.text) if n == "tool_call"]
    grep_call = next(t for t in tool_calls if t["tool"] == "exact_symbol_grep")
    assert grep_call["arguments"]["symbol"] == "chunk_python"


@pytest.mark.asyncio
async def test_local_grounded_llm_refuses_out_of_repo_trick_question() -> None:
    unrelated_vec_rows = [
        SimpleNamespace(
            id=99,
            file_path="app/core/db.py",
            start_line=1,
            end_line=15,
            symbol_name="DatabaseSettings",
            content="class DatabaseSettings(BaseSettings): database_url: str",
            cosine_distance=0.88,
        )
    ]
    session = _make_mock_session([[], unrelated_vec_rows, [], []])
    redis = FakeRedis()
    app = create_app()

    async def _override_db():
        yield session

    async def _override_redis():
        yield redis

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_redis] = _override_redis
    app.dependency_overrides[get_llm_client] = lambda: LocalGroundedLLMClient()
    app.dependency_overrides[get_embedder_dep] = lambda: DeterministicEmbedder()
    app.dependency_overrides[get_rate_limit_settings] = lambda: RateLimitSettings(
        rate_limit_requests=20,
        rate_limit_window_seconds=60,
    )
    app.dependency_overrides[get_agent_settings] = lambda: AgentSettings(max_steps=4)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        resp = await client.post(
            "/chat",
            json={"query": "Where is nonexistent_stripe_webhook_handler implemented?"},
        )

    assert resp.status_code == 200
    done = next(d for n, d in _parse_sse(resp.text) if n == "done")
    assert "couldn't find anything matching" in done["answer"].lower()
    assert done["citations"] == []
    assert "[app/core/db.py" not in done["answer"]


def test_enforce_strict_citations_expands_comma_grouped_citations() -> None:
    observed = [
        {"file_path": "app/a.py", "start_line": 1, "end_line": 10},
        {"file_path": "app/b.py", "start_line": 20, "end_line": 30},
    ]
    cleaned, citations = enforce_strict_citations(
        "See [app/a.py:1-10, app/b.py:20-30, fake/c.py:1-5].",
        observed,
    )
    assert citations == ["[app/a.py:1-10]", "[app/b.py:20-30]"]
    assert "[fake/c.py" not in cleaned
    assert "[app/a.py:1-10]" in cleaned
    assert "[app/b.py:20-30]" in cleaned


@pytest.mark.asyncio
async def test_unhandled_error_returns_json_with_cors_headers() -> None:
    app = create_app()

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("boom detail")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        resp = await client.get("/boom", headers={"Origin": "http://localhost:3000"})

    assert resp.status_code == 500
    assert "RuntimeError: boom detail" in resp.json()["detail"]
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"
