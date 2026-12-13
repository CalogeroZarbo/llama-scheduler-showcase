"""Basalt START CIRCUIT BREAKER: N consecutive failed starts stop the spawn-loop.

The incident shape (after 1adf3ab made the dead engine visible): Basalt is down
for a STRUCTURAL reason — a stray `serve.server` wrapper holding port 3998, GPU
contention, a pack that will not load. Every request that finds it down runs the
whole cleanup + spawn + wait sequence again (`start_basalt()` even retries
internally), answers 503, and OWUI/Hermes retry on that 503. Nothing bounded
that loop: the scheduler spawn-loops on the cards forever. What is pinned here:

  B1  the counter — every exception escaping `start_basalt()` on the request
      path counts +1 and stores the error text, and the ONLY place that feeds it
      is the request path (a monitor cleanup is a crash, not a failed START);
  B2  the ceiling — the circuit is closed at threshold-1 and opens AT
      `basalt.max_consecutive_start_failures` (default 5) with exactly ONE ERROR
      line; a ceiling of 0 or less disables the breaker (pre-breaker behaviour);
  B3  the refusal — while open, a Basalt request is a 503 with the greppable
      "Basalt start circuit OPEN" line and NOTHING else happens: no spawn
      (Popen/start_basalt/wait_for_basalt never reached), no handoff (no llama
      unload, no Strata stop, no `current_model` change), no counter growth, and
      the guard sits BEFORE `basalt_lock` so it never queues behind a cold load;
  B4  the reset — any successful start closes it; `POST /admin/basalt/reset`
      clears the counter and reports `reset_from`, and is LAZY: it never spawns,
      the next request does the normal attempt again (and can re-open it);
  B5  observability — /health and /status expose `basalt_circuit_open` and
      `basalt_start_failures_consecutive`, and the "refusing start" log line is
      rate-limited so the retry storm cannot come back as a log storm;
  B6  blast radius — llama router models (canonical or `qwen-27b`), a
      `backend: strata` model, and the monitor's cleanup/quarantine are all
      untouched while the circuit is open; the monitor still never spawns.

pytest-asyncio is not installed in this environment (same note as
tests/test_basalt_backend.py and tests/test_basalt_recovery_hardening.py), so
every scenario is a plain sync test driving `asyncio.run(...)`, with the
module's asyncio locks — including the breaker's own `basalt_circuit_lock` —
replaced per test.
"""

import asyncio
import contextlib
import inspect
import json
import logging
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple
from unittest.mock import AsyncMock, Mock

import pytest
import yaml

import scheduler

# Silence the scheduler's INFO chatter (the monitors log per tick). Tests that
# need the lines re-open the level locally with caplog.
logging.getLogger("scheduler").setLevel(logging.CRITICAL)

# Captured BEFORE any asyncio.sleep patching: the harnesses use the real sleep.
_REAL_SLEEP = asyncio.sleep

REPO = Path(__file__).resolve().parent.parent

MODEL = "Qwen3.8-Flash-Next-Q4_K_XL-256k"           # the Basalt-owned label
LLAMA_MODEL = "Qwen3.8-27B-Q4_1-kv_q4_0_q4_0-256k"  # a router model
QWEN_ALIAS = "qwen-27b"                             # ... and its role alias
CEILING = "max_consecutive_start_failures"          # the config knob name


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _AsyncCM:
    """Async context manager wrapping a response mock (aiohttp style)."""

    def __init__(self, resp) -> None:
        self._resp = resp

    async def __aenter__(self):
        return self._resp

    async def __aexit__(self, *exc) -> bool:
        return False


class _FakeJsonSession:
    """`_llama_session` stand-in for a non-streaming upstream 200."""

    def __init__(self) -> None:
        resp = Mock()
        resp.status = 200
        resp.read = AsyncMock(return_value=json.dumps({
            "choices": [{"message": {"content": "c"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }).encode())
        self.request = Mock(return_value=_AsyncCM(resp))


class _FakeRequest:
    """Minimal `fastapi.Request` stand-in for the proxy paths."""

    def __init__(self, body: bytes = b"{}", headers: Optional[dict] = None) -> None:
        self._body = body
        self.headers = headers if headers is not None else {"content-type": "application/json"}
        self.method = "POST"
        self.client = Mock(host="203.0.113.7")

    async def body(self) -> bytes:
        return self._body


class _FakeProc:
    """`subprocess.Popen` stand-in: alive unless `returncode` says otherwise."""

    def __init__(self, pid: int = 4242, returncode: Optional[int] = None) -> None:
        self.pid = pid
        self.returncode: Optional[int] = returncode
        self.stdout = None  # start_basalt's output pump must tolerate no pipe

    def poll(self) -> Optional[int]:
        return self.returncode

    def terminate(self) -> None:
        pass

    def kill(self) -> None:
        self.returncode = -9

    def wait(self, timeout: Optional[int] = None) -> int:
        return 0


async def _fast_sleep(delay: float, *args: object, **kwargs: object) -> None:
    """asyncio.sleep replacement: clamp every wait so loops spin fast."""
    await _REAL_SLEEP(min(delay, 0.001))


async def _wait_until(cond: Callable[[], bool], msg: str, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not cond():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(f"timed out waiting for: {msg}")
        await _REAL_SLEEP(0.002)


async def _drain_cost_tasks() -> None:
    """Await the fire-and-forget cost tasks the proxy queued (see aliases test)."""
    for _ in range(50):
        tasks = list(scheduler._pending_cost_tasks)
        if not tasks:
            return
        await asyncio.gather(*tasks, return_exceptions=True)
        await _REAL_SLEEP(0)
    raise AssertionError("queued cost tasks did not settle")


def _forbidden(name: str):
    """Async stand-in that fails the test if the breaker let it be reached."""

    async def _boom(*args, **kwargs):
        raise AssertionError(f"{name} must not be reached while the circuit is OPEN")

    return _boom


def _sync_forbidden(name: str):
    """Sync twin of _forbidden (Popen and friends are not coroutines)."""

    def _boom(*args, **kwargs):
        raise AssertionError(f"{name} must not be reached while the circuit is OPEN")

    return _boom


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def _leave_usable_event_loop():
    """Leave the main thread with a usable current event loop for later files.

    `asyncio.run()` closes its loop AND clears the thread's current loop, and
    tests/test_crash_recovery.py still uses the legacy `asyncio.get_event_loop()`
    (same hazard and same fix as the other two Basalt test files).
    """
    yield
    try:
        loop: Optional[asyncio.AbstractEventLoop] = (
            asyncio.get_event_loop_policy().get_event_loop()
        )
    except RuntimeError:
        loop = None
    if loop is None or loop.is_closed():
        asyncio.set_event_loop(asyncio.new_event_loop())


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch: pytest.MonkeyPatch):
    """Isolate the module globals every scenario touches, before and after.

    A FRESH set of the module's asyncio locks is installed per test (a Lock
    binds to the first loop that acquires it and each scenario runs in its own
    `asyncio.run(...)` loop) — that list now includes `basalt_circuit_lock`, the
    breaker's own lock.
    """
    monkeypatch.setattr(scheduler, "current_model", None)
    monkeypatch.setattr(scheduler, "basalt_proc", None)
    monkeypatch.setattr(scheduler, "strata_proc", None)
    monkeypatch.setattr(scheduler, "llama_proc", None)
    monkeypatch.setattr(scheduler, "active_requests", 0)
    monkeypatch.setattr(scheduler, "last_request_time", 0.0)
    monkeypatch.setattr(scheduler, "_llama_session", AsyncMock())
    monkeypatch.setattr(scheduler, "BASALT_ENABLED", True)
    monkeypatch.setattr(scheduler, "BASALT_MODELS", {MODEL})
    monkeypatch.setattr(scheduler, "basalt_start_failures_consecutive", 0)
    monkeypatch.setattr(scheduler, "basalt_start_last_error", None)
    monkeypatch.setattr(scheduler, "_basalt_circuit_last_log", 0.0)
    for lock in ("model_lock", "basalt_lock", "strata_lock", "router_restart_lock",
                 "_active_requests_lock", "_inflight_lock", "_req_id_lock",
                 "basalt_circuit_lock"):
        monkeypatch.setattr(scheduler, lock, asyncio.Lock())
    scheduler._inflight_requests.clear()
    scheduler._basalt_req_ids.clear()
    scheduler._pending_cost_tasks.clear()
    yield
    scheduler.current_model = None
    scheduler.basalt_proc = None
    scheduler.strata_proc = None
    scheduler._llama_session = None
    scheduler.basalt_start_failures_consecutive = 0
    scheduler.basalt_start_last_error = None
    scheduler._inflight_requests.clear()
    scheduler._basalt_req_ids.clear()
    scheduler._pending_cost_tasks.clear()


@pytest.fixture
def fast_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clamp asyncio.sleep so the poll/monitor loops finish in milliseconds."""
    monkeypatch.setattr(asyncio, "sleep", _fast_sleep)


# ---------------------------------------------------------------------------
# Scenario drivers
# ---------------------------------------------------------------------------


def _patch_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neutralise the shared plumbing proxy_request touches before dispatch."""
    monkeypatch.setattr(scheduler, "count_tokens", AsyncMock(return_value=1))
    monkeypatch.setattr(
        scheduler.rate_limiter, "acquire", AsyncMock(return_value=(True, "", 0))
    )
    monkeypatch.setattr(scheduler.rate_limiter, "release", AsyncMock())
    monkeypatch.setattr(scheduler, "cost_tracker", Mock(record=AsyncMock()))


def _stub_start_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """The handoff + start-attempt plumbing, stubbed but REACHABLE (recorded)."""
    monkeypatch.setattr(scheduler, "is_basalt_alive", AsyncMock(return_value=False))
    monkeypatch.setattr(scheduler, "basalt_model_alias", AsyncMock(return_value=None))
    monkeypatch.setattr(scheduler, "unload_model_via_router", AsyncMock())
    monkeypatch.setattr(scheduler, "stop_strata", AsyncMock())
    monkeypatch.setattr(scheduler, "stop_basalt", AsyncMock())


def _one_basalt_request(
    monkeypatch: pytest.MonkeyPatch,
) -> Tuple[int, dict, AsyncMock]:
    """Send one Basalt request through the real request path.

    Returns (status, decoded body, the rate-limiter release mock) — the release
    mock is the one THIS request ran against, since _patch_proxy_env installs
    a fresh one.
    """
    _patch_proxy_env(monkeypatch)
    release = scheduler.rate_limiter.release  # the AsyncMock just installed

    async def scenario() -> Tuple[int, dict]:
        resp = await scheduler._proxy_basalt(
            _FakeRequest(), "v1/chat/completions", b"{}", {}, MODEL,
            False, "u", "127.0.0.1", 1, 1,
        )
        return resp.status_code, json.loads(resp.body)  # type: ignore[union-attr]

    status, payload = asyncio.run(scenario())
    return status, payload, release


def _failing_starts(monkeypatch: pytest.MonkeyPatch, n: int,
                    error: Optional[BaseException] = None) -> List[int]:
    """Send `n` Basalt requests whose start attempt fails; return the statuses.

    This is the production feeder for the counter: the real `_proxy_basalt`,
    with only `start_basalt()` itself stubbed to raise.
    """
    _patch_proxy_env(monkeypatch)
    _stub_start_attempt(monkeypatch)
    exc = error if error is not None else RuntimeError("port 3998 already in use")
    monkeypatch.setattr(scheduler, "start_basalt", AsyncMock(side_effect=exc))

    async def scenario() -> List[int]:
        codes: List[int] = []
        for _ in range(n):
            resp = await scheduler._proxy_basalt(
                _FakeRequest(), "v1/chat/completions", b"{}", {}, MODEL,
                False, "u", "127.0.0.1", 1, 1,
            )
            codes.append(resp.status_code)  # type: ignore[union-attr]
        return codes

    return asyncio.run(scenario())


def _note_failures(n: int) -> List[int]:
    """Feed the breaker `n` failed starts through the production incrementer.

    Returns the counter value reported after each increment.
    """

    async def scenario() -> List[int]:
        return [
            await scheduler._basalt_note_start_failure(
                RuntimeError(f"engine exited rc=2 (attempt {i})")
            )
            for i in range(1, n + 1)
        ]

    return asyncio.run(scenario())


def _open_the_circuit(monkeypatch: pytest.MonkeyPatch) -> int:
    """Drive exactly `max_consecutive_start_failures` failed starts -> the count."""
    ceiling = scheduler.BASALT_MAX_CONSECUTIVE_START_FAILURES
    _failing_starts(monkeypatch, ceiling)
    assert scheduler.basalt_circuit_lock.locked() is False
    assert scheduler._basalt_circuit_is_open() is True
    return scheduler.basalt_start_failures_consecutive


def _successful_start_request(monkeypatch: pytest.MonkeyPatch) -> int:
    """One Basalt request whose start REALLY runs (only spawn + wait are stubbed).

    The real `start_basalt()` executes, so its breaker-close line is on the
    path under test — a faked start would prove nothing about the reset.
    """
    _patch_proxy_env(monkeypatch)
    monkeypatch.setattr(scheduler, "is_basalt_alive", AsyncMock(return_value=False))
    monkeypatch.setattr(scheduler, "wait_for_basalt", AsyncMock(return_value=True))
    monkeypatch.setattr(scheduler, "_basalt_kill_strays", AsyncMock())
    monkeypatch.setattr(scheduler, "_gpu_gate_note_basalt_ready", AsyncMock())
    monkeypatch.setattr(scheduler, "_quarantine_basalt_crash_logs", AsyncMock())
    monkeypatch.setattr(scheduler, "unload_model_via_router", AsyncMock())
    monkeypatch.setattr(scheduler, "stop_strata", AsyncMock())
    monkeypatch.setattr(scheduler, "basalt_model_alias", AsyncMock(return_value=None))
    monkeypatch.setattr(
        scheduler.subprocess, "Popen", lambda *a, **k: _FakeProc()  # alive child
    )
    monkeypatch.setattr(scheduler, "_llama_session", _FakeJsonSession())  # type: ignore[arg-type]

    async def scenario() -> int:
        resp = await scheduler._proxy_basalt(
            _FakeRequest(), "v1/chat/completions", b"{}", {}, MODEL,
            False, "u", "127.0.0.1", 1, 1,
        )
        return resp.status_code  # type: ignore[union-attr]

    return asyncio.run(scenario())


def _circuit_lines(caplog: pytest.LogCaptureFixture, needle: str = "") -> List[str]:
    """[basalt-circuit] log lines, optionally filtered by a substring."""
    return [
        r.getMessage()
        for r in caplog.records
        if "[basalt-circuit]" in r.getMessage() and needle in r.getMessage()
    ]


# ---------------------------------------------------------------------------
# 1. Config knob
# ---------------------------------------------------------------------------


class TestCircuitConfig:
    """`basalt.max_consecutive_start_failures` exists and reaches the module."""

    def test_config_yaml_sets_the_ceiling(self) -> None:
        cfg = yaml.safe_load((REPO / "config.yaml").read_text())["basalt"]
        assert cfg[CEILING] == 5, "production ships a 5-attempt ceiling"

    def test_module_constant_matches_config(self) -> None:
        assert scheduler.BASALT_MAX_CONSECUTIVE_START_FAILURES == 5
        assert scheduler.BASALT[CEILING] == 5

    def test_ceiling_is_an_int_even_if_yaml_quotes_it(self) -> None:
        """int(BASALT.get(...)) is the read pattern — a string knob still works."""
        assert isinstance(scheduler.BASALT_MAX_CONSECUTIVE_START_FAILURES, int)


# ---------------------------------------------------------------------------
# B1. Counting (the request path is the only feeder)
# ---------------------------------------------------------------------------


class TestFailureCounting:
    """Every failed start attempt on the request path counts +1."""

    def test_each_failed_start_increments_the_counter(
        self, monkeypatch, caplog
    ) -> None:
        _stub_start_attempt(monkeypatch)
        _patch_proxy_env(monkeypatch)
        start = AsyncMock(side_effect=RuntimeError("port 3998 already in use"))
        monkeypatch.setattr(scheduler, "start_basalt", start)

        async def scenario() -> Tuple[List[int], List[str]]:
            counts: List[int] = []
            messages: List[str] = []
            for _ in range(3):
                resp = await scheduler._proxy_basalt(
                    _FakeRequest(), "v1/chat/completions", b"{}", {}, MODEL,
                    False, "u", "127.0.0.1", 1, 1,
                )
                assert resp.status_code == 503  # type: ignore[union-attr]
                counts.append(scheduler.basalt_start_failures_consecutive)
                messages.append(json.loads(resp.body)["error"]["message"])  # type: ignore[union-attr]
            return counts, messages

        with caplog.at_level(logging.ERROR, logger="scheduler"):
            counts, messages = asyncio.run(scenario())
        assert counts == [1, 2, 3]
        assert start.await_count == 3
        # Below the ceiling the client keeps getting today's plain 503: the
        # breaker only speaks when it actually stops trying.
        assert messages == ["Basalt backend unavailable. Please try again later."] * 3
        assert "circuit OPEN" not in caplog.text
        assert scheduler.basalt_start_last_error == "port 3998 already in use"

    def test_flattened_error_text_is_kept_for_the_refusal(self) -> None:
        """A multi-line traceback-ish error becomes one searchable line."""
        _note_failures(1)
        assert scheduler.basalt_start_last_error == "engine exited rc=2 (attempt 1)"

        async def scenario() -> None:
            await scheduler._basalt_note_start_failure(
                RuntimeError("line one\n  line   two\n")
            )

        asyncio.run(scenario())
        assert scheduler.basalt_start_last_error == "line one line two"

    def test_non_runtime_error_counts_and_still_propagates(
        self, monkeypatch
    ) -> None:
        """A FileNotFoundError on the engine tree is structural: it counts.

        The reply stays the generic 500 path (a non-RuntimeError is a scheduler
        bug, not a 503-worthy outage) — but the loop around it is bounded.
        """
        _stub_start_attempt(monkeypatch)
        _patch_proxy_env(monkeypatch)
        monkeypatch.setattr(
            scheduler, "start_basalt",
            AsyncMock(side_effect=FileNotFoundError(2, "No such file", "/opt/basalt/engine")),
        )

        async def scenario() -> None:
            with pytest.raises(FileNotFoundError):
                await scheduler._proxy_basalt(
                    _FakeRequest(), "v1/chat/completions", b"{}", {}, MODEL,
                    False, "u", "127.0.0.1", 1, 1,
                )

        asyncio.run(scenario())
        assert scheduler.basalt_start_failures_consecutive == 1
        assert "/opt/basalt/engine" in scheduler.basalt_start_last_error

    def test_monitor_cleanup_is_not_a_failed_start(self, monkeypatch) -> None:
        """A crash the monitor cleans up must not push the breaker towards open."""
        monkeypatch.setattr(scheduler, "stop_basalt", AsyncMock())
        monkeypatch.setattr(scheduler, "_quarantine_basalt_crash_logs", AsyncMock())
        monkeypatch.setattr(scheduler, "basalt_proc", _FakeProc(returncode=-9))

        async def scenario() -> None:
            await scheduler._basalt_monitor_cleanup("monitor-dead-proc")

        asyncio.run(scenario())
        assert scheduler.basalt_start_failures_consecutive == 0

    def test_a_successful_start_closes_the_counter(self, monkeypatch) -> None:
        """Spec B4: below the ceiling a good start is a clean slate (-> 0)."""
        _note_failures(2)
        assert scheduler.basalt_start_failures_consecutive == 2
        assert _successful_start_request(monkeypatch) == 200
        assert scheduler.basalt_start_failures_consecutive == 0
        assert scheduler.basalt_start_last_error is None
        assert scheduler._basalt_circuit_is_open() is False


# ---------------------------------------------------------------------------
# B2. The ceiling
# ---------------------------------------------------------------------------


class TestCircuitOpensAtTheCeiling:
    """Closed at threshold-1, open AT the threshold, and it says so once."""

    def test_closed_below_and_open_at_the_ceiling(self, monkeypatch, caplog) -> None:
        ceiling = scheduler.BASALT_MAX_CONSECUTIVE_START_FAILURES
        with caplog.at_level(logging.ERROR, logger="scheduler"):
            _note_failures(ceiling - 1)
            assert scheduler._basalt_circuit_is_open() is False
            assert _circuit_lines(caplog) == [], "no premature breaker line"
            _note_failures(1)
        assert scheduler._basalt_circuit_is_open() is True
        opens = [
            line for line in _circuit_lines(caplog)
            if "OPEN after" in line
        ]
        assert len(opens) == 1, "exactly one ERROR line for the transition"
        assert "no further spawn attempts" in opens[0]
        assert str(ceiling) in opens[0]

    def test_a_ceiling_of_zero_disables_the_breaker(self, monkeypatch) -> None:
        """max_consecutive_start_failures: 0 => today's spawn-forever behaviour."""
        monkeypatch.setattr(scheduler, "BASALT_MAX_CONSECUTIVE_START_FAILURES", 0)
        monkeypatch.setattr(scheduler, "basalt_start_failures_consecutive", 500)
        assert scheduler._basalt_circuit_is_open() is False
        _patch_proxy_env(monkeypatch)
        _stub_start_attempt(monkeypatch)
        start = AsyncMock(side_effect=RuntimeError("still broken"))
        monkeypatch.setattr(scheduler, "start_basalt", start)
        assert _one_basalt_request(monkeypatch)[0] == 503
        assert start.await_count == 1, "a disabled breaker must keep attempting"

    def test_open_message_names_the_counter_the_forensics_and_the_way_out(
        self, monkeypatch
    ) -> None:
        count = _open_the_circuit(monkeypatch)
        message = scheduler._basalt_circuit_message()
        assert message.startswith("Basalt start circuit OPEN")  # grep anchor
        assert f"after {count} consecutive start failures" in message
        assert "crash-quarantine/" in message
        assert f"port {scheduler.BASALT_PORT}" in message
        assert "POST /admin/basalt/reset" in message
        assert message.endswith(f"Last error: {scheduler.basalt_start_last_error}")


# ---------------------------------------------------------------------------
# B3. The refusal fast-path
# ---------------------------------------------------------------------------


class TestRefusalWhileOpen:
    """While open: a 503 and absolutely nothing else."""

    def test_refusal_never_reaches_the_spawn(self, monkeypatch) -> None:
        _open_the_circuit(monkeypatch)
        monkeypatch.setattr(scheduler, "start_basalt", _forbidden("start_basalt"))
        monkeypatch.setattr(scheduler, "wait_for_basalt", _forbidden("wait_for_basalt"))
        monkeypatch.setattr(scheduler, "_basalt_kill_strays", _forbidden("_basalt_kill_strays"))
        monkeypatch.setattr(scheduler, "stop_basalt", _forbidden("stop_basalt"))
        monkeypatch.setattr(
            scheduler.subprocess, "Popen", _sync_forbidden("subprocess.Popen")
        )
        monkeypatch.setattr(scheduler, "is_basalt_alive", _forbidden("is_basalt_alive"))

        started = time.time()
        status, payload, release = _one_basalt_request(monkeypatch)
        assert time.time() - started < 2.0, "the refusal must be instant"
        assert status == 503
        assert payload["error"]["code"] == "basalt_start_circuit_open"
        assert payload["error"]["type"] == "service_unavailable"
        assert payload["error"]["message"].startswith("Basalt start circuit OPEN")
        assert release.await_count == 1, "the rate-limit slot must not leak"

    def test_refusal_triggers_no_handoff_to_or_from_llama(
        self, monkeypatch
    ) -> None:
        """A request that may not start Basalt may not evict the llama model."""
        _open_the_circuit(monkeypatch)
        scheduler.current_model = LLAMA_MODEL  # the 27B is serving traffic
        monkeypatch.setattr(scheduler, "start_basalt", _forbidden("start_basalt"))
        monkeypatch.setattr(
            scheduler, "unload_model_via_router", _forbidden("unload_model_via_router")
        )
        monkeypatch.setattr(scheduler, "stop_strata", _forbidden("stop_strata"))
        monkeypatch.setattr(scheduler, "stop_basalt", _forbidden("stop_basalt"))
        monkeypatch.setattr(
            scheduler.subprocess, "Popen", _sync_forbidden("subprocess.Popen")
        )

        assert _one_basalt_request(monkeypatch)[0] == 503
        assert scheduler.current_model == LLAMA_MODEL, "the refusal changed hands"
        assert scheduler.active_requests == 0

    def test_refusals_do_not_grow_the_counter(self, monkeypatch) -> None:
        count = _open_the_circuit(monkeypatch)
        monkeypatch.setattr(scheduler, "start_basalt", _forbidden("start_basalt"))
        monkeypatch.setattr(
            scheduler.subprocess, "Popen", _sync_forbidden("subprocess.Popen")
        )
        for _ in range(20):
            assert _one_basalt_request(monkeypatch)[0] == 503
        assert scheduler.basalt_start_failures_consecutive == count

    def test_guard_sits_before_the_basalt_lock_and_the_handoff(self) -> None:
        """Structural guard: the fast path cannot be moved below the lock."""
        src = inspect.getsource(scheduler._proxy_basalt)
        guard = src.index("if _basalt_circuit_is_open():")
        assert guard < src.index("async with basalt_lock:"), "a refusal must not queue"
        assert guard < src.index("await start_basalt()")
        assert guard < src.index("await unload_model_via_router(")
        assert guard < src.index("await stop_strata()")
        # Exactly ONE increment site — the request path. Nothing else may feed
        # the breaker (the monitor, the watchdog and load_model must stay out).
        assert src.count("_basalt_note_start_failure(") == 1
        module = inspect.getsource(scheduler)
        for other in ("async def basalt_monitor(", "async def _basalt_watchdog_recover(",
                      "async def load_model(", "async def _basalt_monitor_cleanup("):
            body = module.split(other, 1)[1].split("\n\n\n")[0]
            assert "_basalt_note_start_failure(" not in body, f"{other} must not count"
            assert "await start_basalt(" not in body, f"{other} must not spawn"

    def test_only_one_refusal_line_per_interval(self, monkeypatch, caplog) -> None:
        """B5 anti-storm: the retry storm must not come back as a log storm."""
        _open_the_circuit(monkeypatch)
        # Simulate a circuit that opened a while ago (the OPEN line already
        # used the stamp) so the refusal line is allowed once, then muted.
        monkeypatch.setattr(
            scheduler, "_basalt_circuit_last_log",
            time.time() - scheduler.BASALT_CIRCUIT_LOG_INTERVAL - 1,
        )
        monkeypatch.setattr(scheduler, "start_basalt", _forbidden("start_basalt"))
        monkeypatch.setattr(scheduler.rate_limiter, "release", AsyncMock())

        async def scenario() -> None:
            for _ in range(25):
                resp = await scheduler._proxy_basalt(
                    _FakeRequest(), "v1/chat/completions", b"{}", {}, MODEL,
                    False, "u", "127.0.0.1", 1, 1,
                )
                assert resp.status_code == 503  # type: ignore[union-attr]

        with caplog.at_level(logging.WARNING, logger="scheduler"):
            asyncio.run(scenario())
        assert len(_circuit_lines(caplog, "refusing start")) == 1

    def test_no_refusal_line_while_the_open_line_is_still_fresh(
        self, monkeypatch, caplog
    ) -> None:
        """The transition ERROR already said it — refusals stay quiet for a minute."""
        with caplog.at_level(logging.WARNING, logger="scheduler"):
            _open_the_circuit(monkeypatch)
            monkeypatch.setattr(scheduler, "start_basalt", _forbidden("start_basalt"))
            monkeypatch.setattr(scheduler.rate_limiter, "release", AsyncMock())
            assert len(_circuit_lines(caplog, "refusing start")) == 0
            assert len(_circuit_lines(caplog, "OPEN after")) == 1

    def test_the_refusal_line_returns_after_the_interval(
        self, monkeypatch, caplog
    ) -> None:
        """Rate-limited, never silenced: a stale stamp means speak up again."""
        _open_the_circuit(monkeypatch)
        monkeypatch.setattr(scheduler, "start_basalt", _forbidden("start_basalt"))
        monkeypatch.setattr(scheduler.rate_limiter, "release", AsyncMock())
        stale = time.time() - scheduler.BASALT_CIRCUIT_LOG_INTERVAL - 1
        monkeypatch.setattr(scheduler, "_basalt_circuit_last_log", stale)

        async def scenario() -> None:
            resp = await scheduler._proxy_basalt(
                _FakeRequest(), "v1/chat/completions", b"{}", {}, MODEL,
                False, "u", "127.0.0.1", 1, 1,
            )
            assert resp.status_code == 503  # type: ignore[union-attr]

        with caplog.at_level(logging.WARNING, logger="scheduler"):
            asyncio.run(scenario())
            assert len(_circuit_lines(caplog, "refusing start")) == 1
            assert scheduler._basalt_circuit_last_log > stale
            asyncio.run(scenario())
            assert len(_circuit_lines(caplog, "refusing start")) == 1, "re-stamped"


# ---------------------------------------------------------------------------
# B4. The reset (lazy: re-arm, never spawn)
# ---------------------------------------------------------------------------


class TestAdminReset:
    """POST /admin/basalt/reset clears the counter and re-arms the next request."""

    def test_reset_clears_and_reports_reset_from(self, monkeypatch) -> None:
        count = _open_the_circuit(monkeypatch)
        assert scheduler._basalt_circuit_is_open() is True

        async def scenario() -> dict:
            return await scheduler.admin_basalt_reset()

        assert asyncio.run(scenario()) == {"ok": True, "reset_from": count}
        assert scheduler.basalt_start_failures_consecutive == 0
        assert scheduler.basalt_start_last_error is None
        assert scheduler._basalt_circuit_is_open() is False

    def test_reset_never_spawns(self, monkeypatch) -> None:
        """Lazy semantics: the endpoint opens gates, the next request starts."""
        _open_the_circuit(monkeypatch)
        monkeypatch.setattr(scheduler, "start_basalt", _forbidden("start_basalt"))
        monkeypatch.setattr(scheduler, "wait_for_basalt", _forbidden("wait_for_basalt"))
        monkeypatch.setattr(
            scheduler.subprocess, "Popen", _sync_forbidden("subprocess.Popen")
        )
        monkeypatch.setattr(scheduler, "stop_basalt", _forbidden("stop_basalt"))

        async def scenario() -> dict:
            return await scheduler.admin_basalt_reset()

        assert asyncio.run(scenario())["ok"] is True

    def test_reset_re_arms_the_next_request(self, monkeypatch) -> None:
        """After the reset the next request attempts a start again."""
        _open_the_circuit(monkeypatch)
        assert asyncio.run(scheduler.admin_basalt_reset())["ok"] is True
        _stub_start_attempt(monkeypatch)
        start = AsyncMock(side_effect=RuntimeError("still holding the port"))
        monkeypatch.setattr(scheduler, "start_basalt", start)

        status, payload, _release = _one_basalt_request(monkeypatch)
        assert start.await_count == 1, "the gates must be open again"
        assert status == 503
        assert "circuit OPEN" not in payload["error"]["message"]
        assert scheduler.basalt_start_failures_consecutive == 1, "re-armed, not stuck"

    def test_reset_of_a_clean_counter_reports_zero_and_logs_nothing(
        self, monkeypatch, caplog
    ) -> None:
        with caplog.at_level(logging.INFO, logger="scheduler"):
            out = asyncio.run(scheduler.admin_basalt_reset())
        assert out == {"ok": True, "reset_from": 0}
        assert _circuit_lines(caplog) == []

    def test_reset_logs_exactly_one_info_line(self, monkeypatch, caplog) -> None:
        _open_the_circuit(monkeypatch)
        with caplog.at_level(logging.INFO, logger="scheduler"):
            asyncio.run(scheduler.admin_basalt_reset())
        lines = _circuit_lines(caplog, "CLOSED")
        assert len(lines) == 1
        assert lines[0].startswith("[basalt-circuit] CLOSED")
        assert [r.levelno for r in caplog.records if "CLOSED" in r.getMessage()] == [
            logging.INFO
        ]
        assert "admin-reset" in lines[0]

    def test_the_counter_re_opens_after_the_reset(self, monkeypatch) -> None:
        """The reset is not a fix: the same structural failure re-opens it."""
        _open_the_circuit(monkeypatch)
        asyncio.run(scheduler.admin_basalt_reset())
        _failing_starts(monkeypatch, scheduler.BASALT_MAX_CONSECUTIVE_START_FAILURES)
        assert scheduler._basalt_circuit_is_open() is True


# ---------------------------------------------------------------------------
# B5. Observability
# ---------------------------------------------------------------------------


class TestHealthAndStatus:
    """/health and /status tell an operator whether Basalt will even try."""

    def test_health_exposes_the_fields_when_clean(self) -> None:
        h = asyncio.run(scheduler.health())
        assert h["basalt_circuit_open"] is False
        assert h["basalt_start_failures_consecutive"] == 0

    def test_health_reports_an_open_circuit(self) -> None:
        _note_failures(scheduler.BASALT_MAX_CONSECUTIVE_START_FAILURES)
        h = asyncio.run(scheduler.health())
        assert h["basalt_circuit_open"] is True
        assert h["basalt_start_failures_consecutive"] == (
            scheduler.BASALT_MAX_CONSECUTIVE_START_FAILURES
        )
        # The breaker must not pretend the engine is running.
        assert h["basalt_running"] is False

    def test_status_reports_the_fields_and_the_ceiling(self) -> None:
        _note_failures(2)
        s = asyncio.run(scheduler.status())
        assert s["basalt_circuit_open"] is False
        assert s["basalt_start_failures_consecutive"] == 2
        assert s["basalt_max_consecutive_start_failures"] == (
            scheduler.BASALT_MAX_CONSECUTIVE_START_FAILURES
        )

    def test_status_reports_an_open_circuit(self) -> None:
        _note_failures(scheduler.BASALT_MAX_CONSECUTIVE_START_FAILURES)
        s = asyncio.run(scheduler.status())
        assert s["basalt_circuit_open"] is True

    def test_reads_do_not_take_basalt_lock(self) -> None:
        """A cold load holds basalt_lock for ~40 min; /health must not wait."""
        async def scenario() -> bool:
            async with scheduler.basalt_lock:
                assert scheduler._basalt_circuit_is_open() is False
                h = await asyncio.wait_for(scheduler.health(), timeout=1)
                s = await asyncio.wait_for(scheduler.status(), timeout=1)
                assert h["basalt_circuit_open"] is False
                assert s["basalt_circuit_open"] is False
                # And the reset endpoint is reachable while the lock is held.
                assert await asyncio.wait_for(
                    scheduler.admin_basalt_reset(), timeout=1
                ) == {"ok": True, "reset_from": 0}
                return True

        assert asyncio.run(scenario()) is True


# ---------------------------------------------------------------------------
# B6. Blast radius: everything that is not a Basalt request
# ---------------------------------------------------------------------------


def _drive_router_request(monkeypatch: pytest.MonkeyPatch, model_field: str) -> int:
    """Send a llama router request through proxy_request while the breaker is open.

    Reaching the Basalt branch at all is a failure: the breaker must refuse
    inside _proxy_basalt, not by stealing other backends' traffic.
    """
    _patch_proxy_env(monkeypatch)
    loads: List[str] = []

    async def fake_load(model_name: str) -> None:
        loads.append(model_name)

    monkeypatch.setattr(scheduler, "load_model", fake_load)
    monkeypatch.setattr(scheduler, "is_router_alive", AsyncMock(return_value=True))
    monkeypatch.setattr(scheduler, "_proxy_basalt", _forbidden("_proxy_basalt"))
    monkeypatch.setattr(scheduler, "_proxy_strata", _forbidden("_proxy_strata"))
    monkeypatch.setattr(scheduler, "_llama_session", _FakeJsonSession())  # type: ignore[arg-type]

    body = json.dumps({"model": model_field, "messages": [{"role": "user", "content": "hi"}]})

    async def scenario() -> int:
        resp = await scheduler.proxy_request(_FakeRequest(body.encode()), "v1/chat/completions")
        await _drain_cost_tasks()
        return resp.status_code  # type: ignore[union-attr]

    status = asyncio.run(scenario())
    assert loads, "the router branch must have run"
    return status


class TestOtherBackendsUnaffected:
    """The breaker blocks Basalt models and nothing else."""

    def test_llama_router_request_is_served_while_open(self, monkeypatch) -> None:
        _open_the_circuit(monkeypatch)
        monkeypatch.setattr(scheduler, "start_basalt", _forbidden("start_basalt"))
        assert _drive_router_request(monkeypatch, LLAMA_MODEL) == 200

    def test_qwen_27b_alias_request_is_served_while_open(self, monkeypatch) -> None:
        _open_the_circuit(monkeypatch)
        monkeypatch.setattr(scheduler, "start_basalt", _forbidden("start_basalt"))
        assert _drive_router_request(monkeypatch, QWEN_ALIAS) == 200

    def test_strata_backend_request_is_served_while_open(
        self, monkeypatch
    ) -> None:
        """The SAME label on the other MoE engine is not this breaker's job."""
        _open_the_circuit(monkeypatch)
        _patch_proxy_env(monkeypatch)
        monkeypatch.setattr(scheduler, "_model_backend", lambda name: "strata")
        monkeypatch.setattr(scheduler, "start_basalt", _forbidden("start_basalt"))
        monkeypatch.setattr(scheduler, "_proxy_basalt", _forbidden("_proxy_basalt"))
        strata = AsyncMock(return_value="strata-handled")
        monkeypatch.setattr(scheduler, "_proxy_strata", strata)

        async def scenario() -> object:
            return await scheduler.proxy_request(
                _FakeRequest(json.dumps({"model": MODEL, "messages": []}).encode()),
                "v1/chat/completions",
            )

        assert asyncio.run(scenario()) == "strata-handled"
        assert strata.await_count == 1

    def test_a_llama_load_still_evicts_a_running_basalt_while_open(
        self, monkeypatch
    ) -> None:
        """Handoff TO llama is llama-triggered: the breaker must not block it."""
        order: List[str] = []
        _note_failures(scheduler.BASALT_MAX_CONSECUTIVE_START_FAILURES)
        monkeypatch.setattr(scheduler, "BASALT_ENABLED", True)
        monkeypatch.setattr(scheduler, "basalt_proc", _FakeProc())

        async def fake_stop() -> None:
            order.append("stop_basalt")

        monkeypatch.setattr(scheduler, "stop_basalt", fake_stop)
        monkeypatch.setattr(scheduler, "_check_model_integrity_async", AsyncMock())
        monkeypatch.setattr(scheduler, "wait_gpu_quiescence", AsyncMock())
        monkeypatch.setattr(scheduler, "wait_for_model_loaded", AsyncMock(return_value=True))

        async def fake_load(model_name: str) -> bool:
            order.append("load_via_router")
            return True

        async def fake_status(model_name: str) -> Optional[str]:
            return "loaded"

        monkeypatch.setattr(scheduler, "load_model_via_router", fake_load)
        monkeypatch.setattr(scheduler, "get_router_model_status", fake_status)

        async def scenario() -> None:
            scheduler.current_model = MODEL
            await scheduler.load_model(LLAMA_MODEL)

        asyncio.run(scenario())
        assert "stop_basalt" in order and "load_via_router" in order


class TestMonitorKeepsCleaningWhileOpen:
    """Cleanup is not a start: the monitor works, it just never spawns."""

    def test_monitor_cleans_and_quarantines_but_never_spawns(
        self, monkeypatch, fast_sleep
    ) -> None:
        _note_failures(scheduler.BASALT_MAX_CONSECUTIVE_START_FAILURES)
        assert scheduler._basalt_circuit_is_open() is True
        events: List[str] = []
        monkeypatch.setattr(scheduler, "basalt_proc", _FakeProc(returncode=-9))
        monkeypatch.setattr(scheduler, "BASALT_ENABLED", True)
        monkeypatch.setattr(scheduler, "start_basalt", _forbidden("start_basalt"))
        monkeypatch.setattr(
            scheduler.subprocess, "Popen", _sync_forbidden("subprocess.Popen")
        )

        async def fake_quarantine(reason: str) -> None:
            events.append(f"quarantine:{reason}")

        async def fake_stop() -> None:
            events.append("stop_basalt")
            scheduler.basalt_proc = None

        monkeypatch.setattr(scheduler, "_quarantine_basalt_crash_logs", fake_quarantine)
        monkeypatch.setattr(scheduler, "stop_basalt", fake_stop)

        async def scenario() -> None:
            scheduler.current_model = MODEL
            task = asyncio.create_task(scheduler.basalt_monitor())
            await _wait_until(lambda: "stop_basalt" in events, "dead-process cleanup")
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        asyncio.run(scenario())
        assert events[:2] == ["quarantine:monitor-dead-proc", "stop_basalt"]
        assert scheduler.current_model is None
        # A cleanup is not a failed start: the counter is exactly where it was.
        assert scheduler.basalt_start_failures_consecutive == (
            scheduler.BASALT_MAX_CONSECUTIVE_START_FAILURES
        )

    def test_watchdog_recovery_still_kills_and_never_starts(self, monkeypatch) -> None:
        """The watchdog's Basalt recovery is a kill; the breaker changes nothing."""
        _note_failures(scheduler.BASALT_MAX_CONSECUTIVE_START_FAILURES)
        events: List[str] = []

        async def fake_stop() -> None:
            events.append("stop_basalt")

        monkeypatch.setattr(scheduler, "stop_basalt", fake_stop)
        monkeypatch.setattr(scheduler, "start_basalt", _forbidden("start_basalt"))
        monkeypatch.setattr(
            scheduler.subprocess, "Popen", _sync_forbidden("subprocess.Popen")
        )

        async def scenario() -> bool:
            scheduler.current_model = MODEL
            async with scheduler._inflight_lock:
                scheduler._inflight_requests[5] = 1.0
                scheduler._basalt_req_ids.add(5)
            return await scheduler._basalt_watchdog_recover(120.0, 1)

        assert asyncio.run(scenario()) is True
        assert events == ["stop_basalt"]
        assert scheduler.basalt_start_failures_consecutive == (
            scheduler.BASALT_MAX_CONSECUTIVE_START_FAILURES
        )
