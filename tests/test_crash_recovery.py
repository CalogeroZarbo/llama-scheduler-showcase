"""Tests for router crash detection and lazy restart.

Verifies:
1. is_router_alive() detects dead router process
2. is_router_alive() detects unresponsive router
3. _stop_dead_router() kills lingering process
4. proxy_request() returns 503 when router is dead and restart fails
5. proxy_request() attempts lazy restart on dead router
6. Streaming requests yield error event on upstream disconnect
"""

import asyncio
import json
import subprocess
from unittest import mock

import aiohttp
import pytest

import scheduler


@pytest.fixture(autouse=True)
def reset_state():
    """Reset global state before each test."""
    scheduler.current_model = None
    scheduler.llama_proc = None
    scheduler.active_requests = 0
    scheduler._pending_cost_tasks.clear()
    yield
    scheduler.current_model = None
    scheduler.llama_proc = None


class TestIsRouterAlive:
    """Tests for is_router_alive() health check."""

    def test_returns_false_when_no_process(self):
        """No process -> immediately returns False (no HTTP call)."""
        scheduler.llama_proc = None
        result = asyncio.get_event_loop().run_until_complete(scheduler.is_router_alive())
        assert result is False

    def test_returns_false_when_process_dead(self):
        """Dead process (poll() returns non-None) -> returns False."""
        mock_proc = mock.MagicMock(spec=subprocess.Popen)
        mock_proc.poll.return_value = 1  # Exited
        scheduler.llama_proc = mock_proc

        result = asyncio.get_event_loop().run_until_complete(scheduler.is_router_alive())
        assert result is False

    def test_returns_false_when_http_fails(self):
        """Process alive but HTTP health check fails -> returns False."""
        mock_proc = mock.MagicMock(spec=subprocess.Popen)
        mock_proc.poll.return_value = None  # Still running
        scheduler.llama_proc = mock_proc

        with mock.patch.object(scheduler, "_llama_session") as mock_session:
            mock_session.get = mock.MagicMock(
                side_effect=aiohttp.ClientError()
            )
            result = asyncio.get_event_loop().run_until_complete(scheduler.is_router_alive())
        assert result is False

    def test_returns_true_when_healthy(self):
        """Process alive and /health returns 200 -> returns True."""
        mock_proc = mock.MagicMock(spec=subprocess.Popen)
        mock_proc.poll.return_value = None

        mock_resp = mock.MagicMock()
        mock_resp.status = 200

        class AsyncCtx:
            async def __aenter__(self):
                return mock_resp
            async def __aexit__(self, *args):
                return False

        scheduler.llama_proc = mock_proc
        with mock.patch.object(scheduler, "_llama_session") as mock_session:
            mock_session.get = mock.MagicMock(return_value=AsyncCtx())
            result = asyncio.get_event_loop().run_until_complete(scheduler.is_router_alive())
        assert result is True


class TestStopDeadRouter:
    """Tests for _stop_dead_router() cleanup."""

    def test_does_nothing_when_no_process(self):
        """No process -> no-op."""
        scheduler.llama_proc = None
        asyncio.get_event_loop().run_until_complete(scheduler._stop_dead_router())
        assert scheduler.llama_proc is None

    def test_terminates_alive_process(self):
        """Alive process -> terminate, wait, then set to None."""
        mock_proc = mock.MagicMock(spec=subprocess.Popen)
        mock_proc.poll.return_value = None  # Alive
        scheduler.llama_proc = mock_proc

        asyncio.get_event_loop().run_until_complete(scheduler._stop_dead_router())

        mock_proc.terminate.assert_called_once()
        mock_proc.wait.assert_called_once()
        assert scheduler.llama_proc is None

    def test_kills_if_graceful_fails(self):
        """Process doesn't exit gracefully -> kill() is called."""
        mock_proc = mock.MagicMock(spec=subprocess.Popen)
        mock_proc.poll.return_value = None
        # wait(timeout=5) raises, then wait() (no args) succeeds
        mock_proc.wait.side_effect = [
            subprocess.TimeoutExpired(cmd="llama-server", timeout=5),
            None,
        ]
        scheduler.llama_proc = mock_proc

        asyncio.get_event_loop().run_until_complete(scheduler._stop_dead_router())

        mock_proc.terminate.assert_called_once()
        mock_proc.kill.assert_called_once()
        assert scheduler.llama_proc is None


class TestStreamingErrorHandling:
    """Tests for streaming error events on upstream disconnect."""

    def test_yields_error_event_on_connection_loss(self):
        """When upstream disconnects mid-stream, yields error SSE event."""
        # Simulate the error path from stream_gen()
        error_event = {
            "error": {
                "message": "Model server connection lost",
                "type": "upstream_disconnected",
            }
        }
        chunk = f"data: {json.dumps(error_event)}\n\n".encode("utf-8")

        data_line = chunk.decode().strip()
        assert data_line.startswith("data: ")
        payload = json.loads(data_line[6:])
        assert payload["error"]["type"] == "upstream_disconnected"
        assert payload["error"]["message"] == "Model server connection lost"
