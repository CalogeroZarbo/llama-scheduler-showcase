"""T-ROUTER-502: unit tests for the router state-divergence / resync path.

The live 502 was: scheduler's `current_model` diverged from the router's real
state, and `load_model()` raised RuntimeError -> 502. The fix (scheduler.py,
2026-09-14) makes three router functions behave correctly:

  * `load_model_via_router()` — router 400 "model is already running"
    (LOADED/LOADING/SLEEPING, is_running()) is treated as SUCCESS, not failure.
  * `wait_for_model_loaded()` — polls the native `GET /models` per-model
    `status.value`; ready only on `loaded`/`sleeping`.
  * `load_model()` — if the load request is rejected AND the router reports the
    model already loaded/sleeping, resync `current_model` instead of raising.

These tests mock the router HTTP layer and drive the real functions, so they
prove the divergence path even though a plain container restart can't trigger
it live (the router is a subprocess of the scheduler and dies with it — see
tickets/router_502_fix.md).
"""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import scheduler  # noqa: E402

pytestmark = pytest.mark.asyncio

MODEL = "Qwen3.8-27B-Q4_1-kv_q4_0_q4_0-256k"


@pytest.fixture(autouse=True)
def _clean_current_model():
    """Each test starts with no model loaded and a mock router session.

    `_llama_session` is normally created in the FastAPI lifespan, so it is
    None at import time; inject a mock so the HTTP-layer tests can patch it.
    """
    scheduler.current_model = None
    scheduler._llama_session = AsyncMock()
    yield
    scheduler.current_model = None
    scheduler._llama_session = None


class _AsyncCM:
    """Minimal async context manager wrapping a response mock.

    aiohttp's `session.post(url, ...)` returns an async context manager
    directly (not a coroutine), so `post` must be a plain Mock whose
    return value supports `async with`.
    """

    def __init__(self, resp):
        self._resp = resp

    async def __aenter__(self):
        return self._resp

    async def __aexit__(self, *exc):
        return False


def _mock_post(status: int, body: str):
    """Configure `scheduler._llama_session.post` to yield a (status, body) response.

    `resp.text` is awaited in production, so it is an AsyncMock; `resp.status`
    is a plain attribute. `post` is a plain Mock returning an `_AsyncCM`.
    """
    resp = AsyncMock()
    resp.status = status
    resp.text = AsyncMock(return_value=body)
    scheduler._llama_session.post = Mock(return_value=_AsyncCM(resp))
    return resp


class TestLoadModelViaRouterAlreadyRunning:
    """Router rejects a load for a model that is already running."""

    async def test_already_running_is_success(self):
        _mock_post(400, '{"error": "model is already running"}')
        result = await scheduler.load_model_via_router(MODEL)
        assert result is True, "already-running must be treated as success"
        scheduler._llama_session.post.assert_called_once()

    async def test_plain_200_is_success(self):
        _mock_post(200, '{"status": "loading"}')
        result = await scheduler.load_model_via_router(MODEL)
        assert result is True

    async def test_unexpected_error_is_failure(self):
        _mock_post(500, '{"error": "boom"}')
        result = await scheduler.load_model_via_router(MODEL)
        assert result is False


class TestWaitForModelLoaded:
    """Readiness is decided by the real per-model status, not the model list."""

    async def test_ready_on_loaded(self):
        with patch.object(
            scheduler, "get_router_model_status", AsyncMock(return_value="loaded")
        ):
            assert await scheduler.wait_for_model_loaded(MODEL, timeout=10) is True

    async def test_ready_on_sleeping(self):
        with patch.object(
            scheduler, "get_router_model_status", AsyncMock(return_value="sleeping")
        ):
            assert await scheduler.wait_for_model_loaded(MODEL, timeout=10) is True

    async def test_polls_until_loaded(self):
        # unloaded (loading in progress) twice, then loaded.
        statuses = iter(["unloaded", "unloaded", "loaded"])
        with patch.object(
            scheduler, "get_router_model_status", AsyncMock(side_effect=lambda *a, **k: _next(statuses))
        ), patch.object(scheduler.asyncio, "sleep", new=AsyncMock()):
            assert await scheduler.wait_for_model_loaded(MODEL, timeout=10) is True


def _next(it):
    return next(it)


class TestLoadModelResyncOnDivergence:
    """The actual 502 path: load rejected, but router already has the model."""

    async def test_resync_when_load_rejected_but_loaded(self):
        # 400 with a message that is NOT "already running" and NOT
        # "model limit reached" -> load_model_via_router returns False.
        _mock_post(400, '{"error": "some other rejection"}')
        with patch.object(
            scheduler,
            "get_router_model_status",
            AsyncMock(return_value="loaded"),
        ) as status:
            await scheduler.load_model(MODEL)  # must NOT raise
        assert scheduler.current_model == MODEL, "state must be resynced"
        status.assert_awaited_once()

    async def test_resync_when_load_rejected_but_sleeping(self):
        _mock_post(400, '{"error": "some other rejection"}')
        with patch.object(
            scheduler,
            "get_router_model_status",
            AsyncMock(return_value="sleeping"),
        ):
            await scheduler.load_model(MODEL)
        assert scheduler.current_model == MODEL

    async def test_still_raises_when_router_has_no_model(self):
        # Load rejected AND router says the model is not loaded -> genuine
        # failure, must raise (this is what the old code did for the
        # already-running case, producing the 502).
        _mock_post(400, '{"error": "some other rejection"}')
        with patch.object(
            scheduler,
            "get_router_model_status",
            AsyncMock(return_value="unloaded"),
        ):
            with pytest.raises(RuntimeError):
                await scheduler.load_model(MODEL)
        assert scheduler.current_model is None

    async def test_short_circuit_when_already_current(self):
        scheduler.current_model = MODEL
        with patch.object(scheduler, "load_model_via_router") as lmvr:
            await scheduler.load_model(MODEL)
        lmvr.assert_not_awaited(), "no load attempt when already current"

    async def test_success_path_sets_current_model(self):
        with patch.object(
            scheduler, "load_model_via_router", AsyncMock(return_value=True)
        ), patch.object(
            scheduler, "wait_for_model_loaded", AsyncMock(return_value=True)
        ):
            await scheduler.load_model(MODEL)
        assert scheduler.current_model == MODEL
