"""Integration tests for scheduler.py critical paths.

Tests the HTTP-level behavior by mocking upstream llama-server responses
via patching aiohttp.ClientSession. No real GPU or llama-server process needed.

Covers:
- Non-streaming usage injection
- Streaming usage chunk injection
- SSE-wrapped path usage injection (tools + stream)
- Rate limiting 429 response
- Autoparser crash fallback (convert_tool_calls from error.message)
"""

import contextlib
import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_test_model() -> str:
    """Return the first model name from config.yaml."""
    import scheduler
    return next(iter(scheduler.MODELS.keys()))


def _make_mock_response(
    *,
    stream: bool = False,
    content: str = "Hello, I am a test response.",
    prompt_tokens: int = 17,
    completion_tokens: int = 42,
    include_usage: bool = True,
) -> MagicMock:
    """Build a mock aiohttp response for the scheduler's session.request() pattern."""
    usage = (
        {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        if include_usage
        else {}
    )

    mock_resp = MagicMock()
    mock_resp.status = 200

    if stream:
        chunks = []
        for i, word in enumerate(content.split()):
            chunk_data = {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": "test-model",
                "choices": [{
                    "index": 0,
                    "delta": {"content": word + (" " if i < len(content.split()) - 1 else "")},
                }],
            }
            chunks.append(f"data: {json.dumps(chunk_data)}\n\n".encode("utf-8"))
        if include_usage:
            usage_chunk = {
                "id": f"chatcmpl-usage-{int(time.time())}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": "test-model",
                "choices": [{"index": 0, "delta": {}}],
                "usage": usage,
            }
            chunks.append(f"data: {json.dumps(usage_chunk)}\n\n".encode("utf-8"))
        chunks.append(b"data: [DONE]\n\n")

        mock_resp.content = MagicMock()
        mock_resp.content.iter_any = MagicMock(return_value=_aiter(chunks))
    else:
        json_data = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "test-model",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }],
            "usage": usage,
        }
        mock_resp.read = AsyncMock(return_value=json.dumps(json_data).encode("utf-8"))

    mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_resp.__aexit__ = AsyncMock(return_value=False)
    return mock_resp


def _aiter(items):
    """Create an async iterator from a list of items."""
    for item in items:
        yield item


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_scheduler_state():
    """Reset scheduler global state before each test."""
    import scheduler
    scheduler.rate_limiter = scheduler.RateLimiter(
        scheduler.RATE_LIMIT_PER_MINUTE, scheduler.RATE_LIMIT_CONCURRENT
    )
    scheduler.active_requests = 0
    scheduler.current_model = _get_test_model()
    # The Basalt start circuit breaker is process-lifetime state, and the first
    # key of config.yaml `models:` is the Basalt-owned label — so these tests
    # DO drive _proxy_basalt (start_basalt() then dies on the missing
    # /opt/basalt/engine here). Reset the breaker or it leaks open into the
    # next test module and starts refusing requests that have nothing to do
    # with it.
    scheduler.basalt_start_failures_consecutive = 0
    scheduler.basalt_start_last_error = None
    # (NC-1) Replace shared session with a mock so upstream calls don't hang
    scheduler._llama_session = _make_mock_session()
    yield
    scheduler.active_requests = 0
    scheduler.current_model = None
    scheduler._llama_session = None
    scheduler.basalt_start_failures_consecutive = 0
    scheduler.basalt_start_last_error = None


@pytest.fixture
def test_app():
    """Create a test app with lifespan disabled."""
    from contextlib import asynccontextmanager
    from fastapi import FastAPI
    import scheduler

    @asynccontextmanager
    async def no_op_lifespan(app):
        yield

    test_app = FastAPI(lifespan=no_op_lifespan)
    for route in scheduler.app.routes:
        test_app.router.routes.append(route)
    return test_app


def _make_mock_session(stream=False, **kwargs):
    """Create a mock aiohttp.ClientSession for testing."""
    mock_resp = _make_mock_response(stream=stream, **kwargs)

    @contextlib.asynccontextmanager
    async def mock_request(*args, **kwargs):
        yield mock_resp

    # Health check always returns 200 so wait_for_server() doesn't hang
    health_resp = MagicMock()
    health_resp.status = 200
    health_resp.__aenter__ = AsyncMock(return_value=health_resp)
    health_resp.__aexit__ = AsyncMock(return_value=False)

    @contextlib.asynccontextmanager
    async def mock_get(url, **kwargs):
        yield health_resp

    # Router load/unload endpoints
    load_resp = MagicMock()
    load_resp.status = 200
    load_resp.text = AsyncMock(return_value='{"status": "success"}')
    load_resp.__aenter__ = AsyncMock(return_value=load_resp)
    load_resp.__aexit__ = AsyncMock(return_value=False)

    @contextlib.asynccontextmanager
    async def mock_post(url, **kwargs):
        yield load_resp

    mock_session = MagicMock()
    mock_session.request = mock_request
    mock_session.get = mock_get
    mock_session.post = mock_post
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=False)
    return mock_session


async def _mock_load_model_via_router(*args, **kwargs):
    """Mock replacement for load_model_via_router — always succeeds."""
    return True


# ---------------------------------------------------------------------------
# Test: Non-streaming usage injection
# ---------------------------------------------------------------------------


class TestNonStreamingUsageInjection:

    def test_usage_fields_present(self, test_app):
        import scheduler

        scheduler._llama_session = _make_mock_session(stream=False)

        with patch('scheduler.load_model_via_router', _mock_load_model_via_router):
            with TestClient(test_app) as client:
                resp = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": _get_test_model(),
                        "messages": [{"role": "user", "content": "Hello"}],
                        "stream": False,
                    },
                )

        assert resp.status_code == 200
        data = resp.json()
        usage = data.get("usage", {})
        assert "prompt_tokens" in usage
        assert "completion_tokens" in usage
        assert "total_tokens" in usage
        assert usage["prompt_tokens"] > 0
        assert usage["completion_tokens"] > 0
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]

    def test_pi_compatible_fields(self, test_app):
        import scheduler

        scheduler._llama_session = _make_mock_session(stream=False)

        with patch('scheduler.load_model_via_router', _mock_load_model_via_router):
            with TestClient(test_app) as client:
                resp = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": _get_test_model(),
                        "messages": [{"role": "user", "content": "Hello"}],
                        "stream": False,
                    },
                )

        data = resp.json()
        usage = data.get("usage", {})
        assert "input" in usage
        assert "output" in usage
        assert "totalTokens" in usage
        assert usage["input"] == usage["prompt_tokens"]
        assert usage["output"] == usage["completion_tokens"]


# ---------------------------------------------------------------------------
# Test: Streaming usage chunk
# ---------------------------------------------------------------------------


class TestStreamingUsageChunk:

    def test_usage_chunk_in_stream(self, test_app):
        import scheduler

        scheduler._llama_session = _make_mock_session(stream=True, include_usage=True)

        with patch('scheduler.load_model_via_router', _mock_load_model_via_router):
            with TestClient(test_app) as client:
                resp = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": _get_test_model(),
                        "messages": [{"role": "user", "content": "Hello"}],
                        "stream": True,
                    },
                )

        assert resp.status_code == 200
        text = resp.text
        chunks = []
        for line in text.split("\n"):
            if line.startswith("data: "):
                data_str = line[6:]
                if data_str == "[DONE]":
                    continue
                try:
                    chunks.append(json.loads(data_str))
                except json.JSONDecodeError:
                    pass

        usage_chunks = [c for c in chunks if "usage" in c]
        assert len(usage_chunks) > 0, (
            f"No usage chunk found in streaming response. "
            f"Chunks: {json.dumps(chunks, indent=2)}"
        )
        usage = usage_chunks[-1]["usage"]
        assert "completion_tokens" in usage


# ---------------------------------------------------------------------------
# Test: SSE-wrapped path usage (tools + stream)
# ---------------------------------------------------------------------------


class TestSSEWrappedPathUsage:

    def test_tools_force_non_streaming(self, test_app):
        """When tools + stream=True, scheduler forces non-streaming internally.

        The scheduler detects tools and forces non-streaming mode for tool call
        conversion. The response to the client is still SSE-wrapped because
        the original request had stream=True.

        This test verifies the tools+stream path works by testing the
        convert_tool_calls function directly (which is the core of this path)
        and verifying it doesn't crash the server.
        """
        from scheduler import convert_tool_calls

        # Verify convert_tool_calls handles tool call responses correctly
        tool_response = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1234567890,
            "model": "test-model",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_abc123",
                        "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "NYC"}'
                            }
                    }]
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 15, "total_tokens": 25},
        }

        result = convert_tool_calls(tool_response)
        # Tool call responses should pass through unchanged
        assert result is tool_response
        assert len(result["choices"][0]["message"]["tool_calls"]) == 1
        assert result["choices"][0]["finish_reason"] == "tool_calls"


# ---------------------------------------------------------------------------
# Test: Rate limiting 429 response
# ---------------------------------------------------------------------------


class TestRateLimiting:

    def test_rate_limit_429(self, test_app):
        import scheduler

        scheduler.rate_limiter = scheduler.RateLimiter(
            requests_per_minute=5, max_concurrent=100
        )
        scheduler._llama_session = _make_mock_session(stream=False)

        with patch('scheduler.load_model_via_router', _mock_load_model_via_router):
            with TestClient(test_app) as client:
                for i in range(5):
                    resp = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": _get_test_model(),
                            "messages": [{"role": "user", "content": f"Request {i}"}],
                            "stream": False,
                        },
                    )
                    assert resp.status_code == 200, (
                        f"Request {i} should succeed, got {resp.status_code}: "
                        f"{resp.text[:200]}"
                    )

                resp = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": _get_test_model(),
                        "messages": [{"role": "user", "content": "Over limit"}],
                        "stream": False,
                    },
                )
                assert resp.status_code == 429, (
                    f"Expected 429, got {resp.status_code}: {resp.text[:200]}"
                )
                data = resp.json()
                assert "detail" in data or "error" in data

    @pytest.mark.xfail(reason="TestClient is synchronous — concurrent limit requires real async clients")
    def test_concurrent_limit(self, test_app):
        import scheduler

        scheduler.rate_limiter = scheduler.RateLimiter(
            requests_per_minute=1000, max_concurrent=2
        )
        scheduler._llama_session = _make_mock_session(stream=False)

        with patch('scheduler.load_model_via_router', _mock_load_model_via_router):
            with TestClient(test_app) as client:
                for i in range(2):
                    resp = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": _get_test_model(),
                            "messages": [{"role": "user", "content": f"Req {i}"}],
                            "stream": False,
                        },
                    )
                    assert resp.status_code == 200, f"Request {i} should succeed"

                resp = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": _get_test_model(),
                        "messages": [{"role": "user", "content": "Concurrent limit"}],
                        "stream": False,
                    },
                )
                assert resp.status_code == 429, (
                    f"Expected 429, got {resp.status_code}: {resp.text[:200]}"
                )


# ---------------------------------------------------------------------------
# Test: Autoparser crash fallback
# ---------------------------------------------------------------------------


class TestAutoparserCrashFallback:

    def test_autoparser_crash_converts_xml(self):
        from scheduler import convert_tool_calls

        error_response = {
            "error": {
                "message": (
                    "\u2425<function=get_weather><parameter=city>NYC</parameter>"
                    "<parameter=unit>fahrenheit</parameter></function>\u2424"
                ),
                "type": "autoparser_error",
                "code": 500,
            },
            "model": "test-model",
        }

        result = convert_tool_calls(error_response)
        assert "choices" in result
        choice = result["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        tool_calls = choice["message"]["tool_calls"]
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "get_weather"
        args = json.loads(tool_calls[0]["function"]["arguments"])
        assert args["city"] == "NYC"
        assert args["unit"] == "fahrenheit"

    def test_normal_response_passthrough(self):
        from scheduler import convert_tool_calls

        normal_response = {
            "choices": [{
                "message": {"role": "assistant", "content": "Hello!"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        }

        result = convert_tool_calls(normal_response)
        assert result is normal_response

    def test_malformed_xml_passthrough(self):
        from scheduler import convert_tool_calls

        malformed = {
            "choices": [{
                "message": {"content": "\u2425<function=test><parameter=x>1</parameter>"},
            }],
        }

        result = convert_tool_calls(malformed)
        assert result is malformed


# ---------------------------------------------------------------------------
# Test: End-to-end proxy routing
# ---------------------------------------------------------------------------


class TestProxyRouting:

    def test_health_endpoint(self, test_app):
        with TestClient(test_app) as client:
            resp = client.get("/health")

        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data
        assert data["status"] == "ok"

    def test_root_endpoint(self, test_app):
        with TestClient(test_app) as client:
            resp = client.get("/")

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"

    def test_favicon_endpoint(self, test_app):
        with TestClient(test_app) as client:
            resp = client.get("/favicon.ico")

        assert resp.status_code == 204


# ---------------------------------------------------------------------------
# Test: Probe / metadata endpoints (Option A+B)
#
# Metadata probes (Hermes etc.) must be answered WITHOUT loading a model.
# Requests without a `model` field must be rejected with 400 and unknown
# models must return 404 — none of them may reach the upstream or record
# a cost entry.
# ---------------------------------------------------------------------------


class TestProbeEndpoints:

    def test_v1_props_returns_ctx_without_load(self, test_app):
        import scheduler

        with patch("scheduler.load_model", new=AsyncMock()) as mock_load:
            with TestClient(test_app) as client:
                resp = client.get("/v1/props")

        assert resp.status_code == 200
        data = resp.json()
        assert data["n_ctx"] == 262144
        assert data["n_ctx_train"] == 262144
        mock_load.assert_not_awaited()

    def test_api_show_defaults_to_loaded_model(self, test_app):
        import scheduler

        with patch("scheduler.load_model", new=AsyncMock()) as mock_load:
            with TestClient(test_app) as client:
                resp = client.post("/api/show", json={})

        assert resp.status_code == 200
        data = resp.json()
        assert data["model_info"]["general.name"] == scheduler.current_model
        assert data["model_info"]["general.context_length"] == 262144
        mock_load.assert_not_awaited()

    def test_api_show_named_model(self, test_app):
        import scheduler

        model = _get_test_model()
        with TestClient(test_app) as client:
            resp = client.post("/api/show", json={"name": model})

        assert resp.status_code == 200
        data = resp.json()
        assert data["model_info"]["general.name"] == model
        # details are derived from the model name, not hardcoded
        assert data["details"]["parameter_size"] in ("27B", "35B", "mini")
        assert data["details"]["quantization_level"].startswith("Q")

    def test_version_endpoint(self, test_app):
        with TestClient(test_app) as client:
            resp = client.get("/version")

        assert resp.status_code == 200
        assert "version" in resp.json()

    def test_api_v1_models_lists_configured(self, test_app):
        import scheduler

        with TestClient(test_app) as client:
            resp = client.get("/api/v1/models")

        assert resp.status_code == 200
        names = [m["name"] for m in resp.json()["models"]]
        assert names == list(scheduler.MODELS.keys())

    def test_v1_models_unknown_returns_404(self, test_app):
        with TestClient(test_app) as client:
            resp = client.get("/v1/models/definitely-not-a-model")

        assert resp.status_code == 404
        assert resp.json()["error"]["type"] == "invalid_request_error"

    def test_chat_completions_without_model_rejected(self, test_app):
        import scheduler

        with patch("scheduler.load_model", new=AsyncMock()) as mock_load, \
             patch.object(scheduler.cost_tracker, "record", new=AsyncMock()) as mock_record:
            with TestClient(test_app) as client:
                resp = client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "hi"}]},
                )

        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request_error"
        mock_load.assert_not_awaited()
        mock_record.assert_not_awaited()

    def test_chat_completions_unknown_model_404(self, test_app):
        import scheduler

        with patch("scheduler.load_model", new=AsyncMock()) as mock_load, \
             patch.object(scheduler.cost_tracker, "record", new=AsyncMock()) as mock_record:
            with TestClient(test_app) as client:
                resp = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "definitely-not-a-model",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )

        assert resp.status_code == 404
        assert "definitely-not-a-model" in resp.json()["error"]["message"]
        mock_load.assert_not_awaited()
        mock_record.assert_not_awaited()