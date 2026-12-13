"""Basalt recovery hardening (P1-P4) after an engine crash with a live wrapper.

The incident shape: the engine child dies, the `python -m serve.server`
wrapper stays alive holding port 3998, so the next spawn exits instantly with
rc=2 "port in use" while `wait_for_basalt()` polls the live-but-useless server
for the whole startup timeout with `basalt_lock` held — every chat request
deadlocks behind it. What is pinned here:

  P1  `wait_for_basalt()` gives up as soon as the process it waits for has
      exited (and only then: a live spawn still polls to the timeout);
  P2  `start_basalt()` runs the stale-process cleanup (stop_basalt + pkill +
      settle) BEFORE attempt 1, not only between attempts;
  P3  `basalt_monitor()` also detects the inverse failure — process alive,
      /v1/models answering WITHOUT our model — after TWO consecutive strikes,
      never after one, and resets on a ready model / a foreign model;
  P4  every detected death quarantines a copy of `engine.log` (name pattern,
      sanitised reason slug, keep-newest-20 cap, never raises).

pytest-asyncio is not installed in this environment (same note as
tests/test_basalt_backend.py), so every scenario is a plain sync test driving
`asyncio.run(...)`, with the module's asyncio locks replaced per test.
"""

import asyncio
import contextlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple
from unittest.mock import AsyncMock, Mock

import pytest

import scheduler

# Silence the scheduler's INFO chatter (the monitors log per tick).
logging.getLogger("scheduler").setLevel(logging.CRITICAL)

# Captured BEFORE any asyncio.sleep patching: the harnesses use the real sleep.
_REAL_SLEEP = asyncio.sleep

MODEL = "Qwen3.8-Flash-Next-Q4_K_XL-256k"  # the shared MoE label (basalt-owned)
READY_BODY = json.dumps(
    {
        "object": "list",
        "data": [{"id": "Qwen3.8-FN-NVFP4", "status": {"value": "loaded"}}],
    }
)
# 200 with data:[] — the server answers, the model behind it is gone/loading.
EMPTY_BODY = json.dumps({"object": "list", "data": []})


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


class _FakeGetSession:
    """`_llama_session` stand-in whose GET /v1/models replays canned bodies."""

    def __init__(self, bodies: List[Tuple[int, Optional[str]]]) -> None:
        self.bodies = list(bodies)
        self.calls = 0

    def get(self, url: str, **kwargs):
        self.calls += 1
        status, body = self.bodies[min(self.calls - 1, len(self.bodies) - 1)]
        resp = Mock()
        resp.status = status
        resp.text = AsyncMock(return_value=body)
        return _AsyncCM(resp)


class _FakeProc:
    """`subprocess.Popen` stand-in: `returncode` drives poll(), nothing else."""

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


@pytest.fixture(scope="module", autouse=True)
def _leave_usable_event_loop():
    """Leave the main thread with a usable current event loop for later files.

    `asyncio.run()` closes its loop AND clears the thread's current loop, and
    tests/test_crash_recovery.py still uses the legacy `asyncio.get_event_loop()`
    — without this, whichever file runs last dies with "no current event loop".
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
    """Isolate the module globals every scenario touches, before and after."""
    monkeypatch.setattr(scheduler, "current_model", None)
    monkeypatch.setattr(scheduler, "basalt_proc", None)
    monkeypatch.setattr(scheduler, "strata_proc", None)
    monkeypatch.setattr(scheduler, "llama_proc", None)
    monkeypatch.setattr(scheduler, "active_requests", 0)
    monkeypatch.setattr(scheduler, "last_request_time", 0.0)
    monkeypatch.setattr(scheduler, "_llama_session", AsyncMock())
    monkeypatch.setattr(scheduler, "BASALT_ENABLED", True)
    monkeypatch.setattr(scheduler, "BASALT_MODELS", {MODEL})
    # The start circuit breaker is process-lifetime state (a failing
    # start_basalt() here counts +1) — isolate it and hand it on clean.
    monkeypatch.setattr(scheduler, "basalt_start_failures_consecutive", 0)
    monkeypatch.setattr(scheduler, "basalt_start_last_error", None)
    monkeypatch.setattr(scheduler, "_basalt_circuit_last_log", 0.0)
    for lock in ("model_lock", "basalt_lock", "strata_lock", "router_restart_lock",
                 "_active_requests_lock", "_inflight_lock", "_req_id_lock",
                 "basalt_circuit_lock"):
        monkeypatch.setattr(scheduler, lock, asyncio.Lock())
    yield
    scheduler.current_model = None
    scheduler.basalt_proc = None
    scheduler._llama_session = None
    scheduler.basalt_start_failures_consecutive = 0
    scheduler.basalt_start_last_error = None


@pytest.fixture
def fast_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clamp asyncio.sleep so the poll/monitor loops finish in milliseconds."""
    monkeypatch.setattr(asyncio, "sleep", _fast_sleep)


# ---------------------------------------------------------------------------
# P1 — wait_for_basalt notices the process it waits for
# ---------------------------------------------------------------------------


class TestWaitForBasaltFastFail:
    """A spawn that already exited can never become ready — stop polling it."""

    def test_gives_up_as_soon_as_the_spawn_exits(self, fast_sleep, caplog) -> None:
        async def scenario() -> Tuple[bool, int, float]:
            proc = _FakeProc(returncode=2)  # died on "port 3998 is in use"
            scheduler.basalt_proc = proc  # type: ignore[assignment]
            session = _FakeGetSession([(200, EMPTY_BODY)])
            scheduler._llama_session = session  # type: ignore[assignment]
            start = time.time()
            # The production timeout: 2400s of polling behind basalt_lock.
            ok = await scheduler.wait_for_basalt(
                timeout=scheduler.BASALT_STARTUP_TIMEOUT
            )
            return ok, session.calls, time.time() - start

        with caplog.at_level(logging.ERROR, logger="scheduler"):
            ok, polls, elapsed = asyncio.run(scenario())
        assert ok is False
        assert polls <= 2  # it noticed on the first polls, not the 2400th
        assert elapsed < 5  # far below BASALT_STARTUP_TIMEOUT
        assert "giving up early" in caplog.text
        assert "rc=2" in caplog.text

    def test_a_live_spawn_still_polls_to_the_timeout(self, fast_sleep) -> None:
        """The fast-fail must not turn into a premature give-up."""

        async def scenario() -> Tuple[bool, int]:
            scheduler.basalt_proc = _FakeProc(returncode=None)  # alive
            session = _FakeGetSession([(200, EMPTY_BODY)])
            scheduler._llama_session = session  # type: ignore[assignment]
            ok = await scheduler.wait_for_basalt(timeout=1)
            return ok, session.calls

        ok, polls = asyncio.run(scenario())
        assert ok is False
        assert polls > 1  # it really polled the whole window

    def test_no_spawn_handle_still_polls(self, fast_sleep) -> None:
        """Callers that wait without a process of ours keep the old semantics."""

        async def scenario() -> Tuple[bool, int]:
            scheduler.basalt_proc = None
            session = _FakeGetSession([(200, EMPTY_BODY)])
            scheduler._llama_session = session  # type: ignore[assignment]
            ok = await scheduler.wait_for_basalt(timeout=1)
            return ok, session.calls

        ok, polls = asyncio.run(scenario())
        assert ok is False
        assert polls > 1

    def test_readiness_wins_over_the_exit_check(self, fast_sleep) -> None:
        """A model that made it onto /v1/models is ready even if it just died."""

        async def scenario() -> bool:
            scheduler.basalt_proc = _FakeProc(returncode=-9)
            scheduler._llama_session = _FakeGetSession([(200, READY_BODY)])
            return await scheduler.wait_for_basalt(timeout=60)

        assert asyncio.run(scenario()) is True

    def test_stops_polling_at_the_first_dead_poll_without_sleeping(self) -> None:
        """No fast_sleep here: it returns BEFORE the first 5s poll interval."""

        async def scenario() -> float:
            scheduler.basalt_proc = _FakeProc(returncode=1)
            scheduler._llama_session = _FakeGetSession([(200, EMPTY_BODY)])
            start = time.time()
            assert await scheduler.wait_for_basalt(timeout=600) is False
            return time.time() - start

        assert asyncio.run(scenario()) < 1.0  # the 5s poll sleep never ran


# ---------------------------------------------------------------------------
# P2 — stale processes cleared before the FIRST spawn
# ---------------------------------------------------------------------------


class TestStartBasaltPreSpawnCleanup:
    """A stale-but-alive wrapper holding the port must be cleared up front."""

    def _run_start(self, monkeypatch: pytest.MonkeyPatch, order: List[str]) -> None:
        """Drive start_basalt() with the process plumbing stubbed out."""

        def fake_popen(args, **kwargs):
            order.append("spawn")
            proc = _FakeProc()
            proc.returncode = 1  # unhealthy: exercise both attempts
            return proc

        async def fake_stop() -> None:
            order.append("stop_basalt")
            scheduler.basalt_proc = None

        def fake_run(cmd, **kwargs):
            order.append(f"pkill:{cmd[-1]}")
            return Mock()

        monkeypatch.setattr(scheduler.subprocess, "Popen", fake_popen)
        monkeypatch.setattr(scheduler, "stop_basalt", fake_stop)
        monkeypatch.setattr(scheduler.subprocess, "run", fake_run)
        monkeypatch.setattr(scheduler, "wait_for_basalt", AsyncMock(return_value=False))
        monkeypatch.setattr(scheduler, "_gpu_gate_note_basalt_ready", AsyncMock())
        monkeypatch.setattr(
            scheduler, "_quarantine_basalt_crash_logs", AsyncMock()
        )

        async def scenario() -> None:
            with pytest.raises(RuntimeError):
                await scheduler.start_basalt()

        asyncio.run(scenario())

    def test_cleanup_runs_before_attempt_one(self, monkeypatch, fast_sleep) -> None:
        order: List[str] = []
        self._run_start(monkeypatch, order)
        clean = ["stop_basalt", f"pkill:{scheduler.BASALT_BINARY}"]
        assert order == clean + ["spawn"] + clean + ["spawn"] + clean, order
        # attempt 1 is preceded by the cleanup too (P2), and every retry as
        # well — the last one runs before start_basalt() raises.

    def test_pre_cleanup_survives_a_stop_failure(self, monkeypatch, fast_sleep) -> None:
        """A stop_basalt that raises (nothing of ours running) must not abort."""

        async def boom() -> None:
            raise RuntimeError("nothing to stop")

        monkeypatch.setattr(scheduler, "stop_basalt", boom)
        monkeypatch.setattr(scheduler.subprocess, "run", Mock(return_value=Mock()))
        spawned: List[str] = []

        async def scenario() -> None:
            await scheduler._basalt_kill_strays()  # must not raise
            spawned.append("survived")

        asyncio.run(scenario())
        assert spawned == ["survived"]


# ---------------------------------------------------------------------------
# P3 — monitor: engine dead behind a live wrapper
# ---------------------------------------------------------------------------


class TestMonitorEngineDeadBehindLiveWrapper:
    """Alive wrapper + /v1/models without our model = the engine died."""

    def _drive(self, monkeypatch: pytest.MonkeyPatch, bodies: List[Optional[str]],
               polls: int, model: str = MODEL,
               hold_lock: bool = False) -> Tuple[List[str], int]:
        """Run basalt_monitor() for `polls` completed ticks over a canned feed.

        Args:
            bodies: Bodies replayed per probe, indexed by probe number
                (None = the server did not answer at all).
            polls: Completed monitor ticks before the task is cancelled.
            model: What the scheduler believes is loaded (current_model).
            hold_lock: Hold basalt_lock the whole time (a start of ours is in
                flight, i.e. a cold load that must never be fought).

        Returns:
            (ordered event log, number of /v1/models probes that happened).
        """
        events: List[str] = []
        probes: List[int] = []
        ticks: List[int] = []
        monkeypatch.setattr(scheduler, "basalt_proc", _FakeProc())  # alive
        scheduler.current_model = model

        async def fake_sleep(delay: float, *args: object, **kwargs: object) -> None:
            ticks.append(1)  # one tick per monitor loop pass
            await _REAL_SLEEP(min(delay, 0.001))

        async def fake_body(timeout: int = 5) -> Optional[str]:
            probes.append(1)
            return bodies[min(len(probes) - 1, len(bodies) - 1)]

        async def fake_stop() -> None:
            events.append("stop_basalt")
            scheduler.basalt_proc = None

        async def fake_quarantine(reason: str) -> None:
            events.append(f"quarantine:{reason}")

        monkeypatch.setattr(asyncio, "sleep", fake_sleep)
        monkeypatch.setattr(scheduler, "_basalt_models_body", fake_body)
        monkeypatch.setattr(scheduler, "stop_basalt", fake_stop)
        monkeypatch.setattr(scheduler, "_quarantine_basalt_crash_logs", fake_quarantine)

        async def scenario() -> None:
            if hold_lock:
                await scheduler.basalt_lock.acquire()
            try:
                task = asyncio.create_task(scheduler.basalt_monitor())
                # ticks is appended at the TOP of the loop, so wait for one
                # extra: the `polls` ticks under test then ran to completion.
                await _wait_until(
                    lambda: len(ticks) > polls or task.done(),
                    f"{polls} monitor ticks",
                )
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            finally:
                if hold_lock:
                    scheduler.basalt_lock.release()

        asyncio.run(scenario())
        return events, len(probes)

    def test_two_consecutive_empty_polls_trip_the_cleanup(
        self, monkeypatch, caplog
    ) -> None:
        with caplog.at_level(logging.ERROR, logger="scheduler"):
            events, probes = self._drive(monkeypatch, [EMPTY_BODY, EMPTY_BODY], polls=4)
        assert events == [
            "quarantine:monitor-empty-models",
            "stop_basalt",
        ]
        assert probes == 2  # exactly two strikes were needed; then it stopped
        assert scheduler.current_model is None
        assert "engine dead behind live wrapper" in caplog.text
        assert "models empty twice in a row" in caplog.text

    def test_one_empty_poll_alone_does_nothing(self, monkeypatch) -> None:
        """A single empty /v1/models is a reload, not a dead engine."""
        events, probes = self._drive(
            monkeypatch, [EMPTY_BODY, READY_BODY, EMPTY_BODY, READY_BODY], polls=4
        )
        assert events == []
        assert probes >= 4  # it really looked on every tick
        assert scheduler.current_model == MODEL

    def test_non_consecutive_strikes_never_trip(self, monkeypatch) -> None:
        """Strikes reset on a ready model, so they must not add up over time."""
        events, probes = self._drive(
            monkeypatch, [EMPTY_BODY, READY_BODY] * 4, polls=8
        )
        assert events == []
        assert probes >= 8

    def test_no_http_answer_is_not_a_strike(self, monkeypatch) -> None:
        """body None means "not answering at all" — not this detection.

        Alternated with an empty body on purpose: if a missing answer counted
        as a strike (or even just preserved one), the second EMPTY would have
        made two in a row and tripped the cleanup here.
        """
        events, probes = self._drive(monkeypatch, [EMPTY_BODY, None] * 3, polls=6)
        assert events == []
        assert probes >= 6

    def test_a_foreign_model_is_not_judged(self, monkeypatch) -> None:
        """While a llama model owns the GPUs, an empty Basalt port is normal."""
        events, probes = self._drive(
            monkeypatch,
            [EMPTY_BODY],
            polls=4,
            model="Qwen3.8-27B-Q4_1-kv_q4_0_q4_0-256k",
        )
        assert events == []
        assert probes == 0  # it does not even probe for a foreign model

    def test_a_cold_load_of_ours_is_never_fought(self, monkeypatch) -> None:
        """basalt_lock held = our own start is in flight: empty means loading."""
        events, probes = self._drive(
            monkeypatch, [EMPTY_BODY], polls=4, hold_lock=True
        )
        assert events == []
        assert probes == 0  # it does not even look while the lock is held

    def test_dead_process_branch_still_cleans_up(
        self, monkeypatch, fast_sleep
    ) -> None:
        """The pre-existing detection is unchanged (plus its quarantine slug)."""
        events: List[str] = []
        dead = _FakeProc(returncode=-9)
        monkeypatch.setattr(scheduler, "basalt_proc", dead)
        scheduler.current_model = MODEL

        async def fake_stop() -> None:
            events.append("stop_basalt")
            scheduler.basalt_proc = None

        async def fake_quarantine(reason: str) -> None:
            events.append(f"quarantine:{reason}")

        monkeypatch.setattr(scheduler, "stop_basalt", fake_stop)
        monkeypatch.setattr(scheduler, "_quarantine_basalt_crash_logs", fake_quarantine)

        async def scenario() -> None:
            task = asyncio.create_task(scheduler.basalt_monitor())
            await _wait_until(lambda: len(events) >= 2, "dead-process cleanup")
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        asyncio.run(scenario())
        assert events[:2] == ["quarantine:monitor-dead-proc", "stop_basalt"]
        assert scheduler.current_model is None


# ---------------------------------------------------------------------------
# P4 — engine.log quarantine on every detected death
# ---------------------------------------------------------------------------


class TestCrashLogQuarantine:
    """Crash forensics: copy engine.log aside, never get in recovery's way."""

    def _fake_tree(self, tmp_path: Path, content: bytes = b"engine said no\n") -> Path:
        """A fake `/root/.cache/basalt/<hash>/engine.log` under tmp_path."""
        src_dir = tmp_path / "cache" / "basalt" / "deadbeef"
        src_dir.mkdir(parents=True)
        (src_dir / "engine.log").write_bytes(content)
        return src_dir

    def _point_at(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
        dest = tmp_path / "quarantine"
        monkeypatch.setattr(
            scheduler,
            "BASALT_ENGINE_LOG_GLOB",
            str(tmp_path / "cache" / "basalt" / "*" / "engine.log"),
        )
        monkeypatch.setattr(scheduler, "BASALT_CRASHLOG_DIR", str(dest))
        return dest

    def test_copies_with_the_reason_slug_name(self, monkeypatch, tmp_path) -> None:
        src_dir = self._fake_tree(tmp_path)
        dest = self._point_at(monkeypatch, tmp_path)

        asyncio.run(scheduler._quarantine_basalt_crash_logs("monitor-empty-models"))

        files = sorted(os.listdir(dest))
        assert len(files) == 1, files
        assert re.fullmatch(
            r"engine-\d{8}-\d{6}-monitor-empty-models(-\d+)?\.log", files[0]
        ), files[0]
        assert (dest / files[0]).read_bytes() == (src_dir / "engine.log").read_bytes()

    def test_reason_is_sanitised_to_a_filename_slug(
        self, monkeypatch, tmp_path
    ) -> None:
        self._fake_tree(tmp_path)
        dest = self._point_at(monkeypatch, tmp_path)

        asyncio.run(scheduler._quarantine_basalt_crash_logs("Spawn UNHEALTHY/../x"))

        files = os.listdir(dest)
        assert len(files) == 1, files
        assert "-spawn-unhealthy-x" in files[0], files[0]
        assert "/" not in files[0] and " " not in files[0]

    def test_missing_source_never_raises_and_creates_nothing(
        self, monkeypatch, tmp_path
    ) -> None:
        dest = self._point_at(monkeypatch, tmp_path)  # no engine.log anywhere

        asyncio.run(scheduler._quarantine_basalt_crash_logs("monitor-dead-proc"))

        assert not dest.exists()  # nothing to archive -> don't even mkdir

    def test_unwritable_destination_never_raises(
        self, monkeypatch, tmp_path, caplog
    ) -> None:
        self._fake_tree(tmp_path)
        blocker = tmp_path / "quarantine"
        blocker.write_text("a file where the dir should be")  # mkdir will fail
        self._point_at(monkeypatch, tmp_path)
        monkeypatch.setattr(scheduler, "BASALT_CRASHLOG_DIR", str(blocker))

        with caplog.at_level(logging.WARNING, logger="scheduler"):
            asyncio.run(scheduler._quarantine_basalt_crash_logs("spawn-unhealthy"))
        assert "[basalt-crashlog]" in caplog.text

    def test_prunes_oldest_beyond_the_cap(self, monkeypatch, tmp_path) -> None:
        self._fake_tree(tmp_path)
        dest = self._point_at(monkeypatch, tmp_path)
        dest.mkdir(parents=True)
        base = time.time() - 10_000
        for i in range(25):  # old-0 is the oldest by mtime
            path = dest / f"old-{i}.log"
            path.write_text("x")
            os.utime(path, (base + i, base + i))

        asyncio.run(scheduler._quarantine_basalt_crash_logs("monitor-dead-proc"))

        kept = sorted(os.listdir(dest))
        assert len(kept) <= scheduler.BASALT_CRASHLOG_KEEP, kept
        assert "old-0.log" not in kept  # oldest gone first
        assert "old-24.log" in kept  # newest pre-existing survived
        assert any(f.startswith("engine-") for f in kept)

    def test_multiple_engine_logs_all_get_archived(self, monkeypatch, tmp_path) -> None:
        for version in ("deadbeef", "cafebabe"):
            src = tmp_path / "cache" / "basalt" / version
            src.mkdir(parents=True)
            (src / "engine.log").write_text(version)
        dest = self._point_at(monkeypatch, tmp_path)

        asyncio.run(scheduler._quarantine_basalt_crash_logs("spawn-unhealthy"))

        archived = {p.read_text() for p in dest.iterdir()}
        assert archived == {"deadbeef", "cafebabe"}

    def test_config_defaults_do_not_need_config_yaml(self) -> None:
        """The keys are read defensively, so the shipped config stays as-is."""
        assert scheduler.BASALT_CRASHLOG_DIR
        assert scheduler.BASALT_ENGINE_LOG_GLOB.endswith("engine.log")
        with open(Path(scheduler.__file__).parent / "config.yaml") as f:
            assert "crash_log_quarantine_dir" not in f.read()

    def test_slug_helper(self) -> None:
        assert scheduler._crashlog_slug("Monitor DEAD-Proc") == "monitor-dead-proc"
        assert scheduler._crashlog_slug("") == "crash"
        assert scheduler._crashlog_slug("///") == "crash"


# ---------------------------------------------------------------------------
# Wiring: the call sites exist
# ---------------------------------------------------------------------------


class TestQuarantineCallSites:
    """start_basalt() archives the failed run before it kills it."""

    def test_unhealthy_spawn_quarantines_before_cleanup(
        self, monkeypatch, fast_sleep
    ) -> None:
        order: List[str] = []

        def fake_popen(args, **kwargs):
            order.append("spawn")
            proc = _FakeProc()
            proc.returncode = 2  # "port 3998 is in use"
            return proc

        async def fake_stop() -> None:
            order.append("stop_basalt")

        async def fake_quarantine(reason: str) -> None:
            order.append(f"quarantine:{reason}")

        monkeypatch.setattr(scheduler.subprocess, "Popen", fake_popen)
        monkeypatch.setattr(scheduler, "stop_basalt", fake_stop)
        monkeypatch.setattr(scheduler.subprocess, "run", Mock(return_value=Mock()))
        monkeypatch.setattr(scheduler, "wait_for_basalt", AsyncMock(return_value=False))
        monkeypatch.setattr(scheduler, "_gpu_gate_note_basalt_ready", AsyncMock())
        monkeypatch.setattr(scheduler, "_quarantine_basalt_crash_logs", fake_quarantine)

        async def scenario() -> None:
            with pytest.raises(RuntimeError):
                await scheduler.start_basalt()

        asyncio.run(scenario())
        assert order == [
            "stop_basalt",  # pre-spawn cleanup (P2)
            "spawn",
            "quarantine:spawn-unhealthy",  # archived before the kill (P4)
            "stop_basalt",
            "spawn",
            "quarantine:spawn-unhealthy",
            "stop_basalt",
        ], order


if __name__ == "__main__":  # keep the legacy driver style of the other files
    raise SystemExit(pytest.main([__file__, "-q"]))
