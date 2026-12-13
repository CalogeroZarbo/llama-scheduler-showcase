"""Handoff fix (31/10): GPU-quiescence gate + fast exit on a dead model instance.

Forensics (results/20261031-123217_p3, UTC 31/10): a 27B request arrived while
Basalt owned the cards -> stop_basalt() SIGKILLed the process group -> port
3998 closed in 33 ms -> the router spawned the 27B ~400 ms later -> the instance
died in 1 s with status 1 because the CUDA contexts of the SIGKILLed process
were still being destroyed asynchronously in the driver.
wait_for_model_loaded() read "unloaded" and polled 300 x 2 s = 10 minutes, 502.

Pinned here:

  * P1 `wait_gpu_quiescence()` — PID mode (the driver's compute-app list must
    stop reporting the PIDs stop_basalt() killed) and the namespace-mismatch
    fallback (per-GPU memory.used back to the startup "foreign" baseline +
    2 GiB). Every exit is soft: timeout -> WARNING -> proceed anyway.
  * P1 wiring — the gate runs ONLY on the Basalt handoff inside load_model():
    not behind stop_strata() (SIGTERM is handled there), not in the watchdog or
    in basalt_monitor() (no load follows them on the same cards).
  * P1 probes — nvidia-smi CSV parsing with subprocess mocked (GPU-free), and a
    broken nvidia-smi degrading into a disabled gate, never into an exception.
  * P3v2 `wait_for_model_loaded()` — a router entry carrying status.failed /
    status.exit_code (b11189 server-models.cpp: only a DEAD instance and a
    LOADING one share status.value "unloaded") ends the wait immediately; plain
    "unloaded" keeps polling exactly as before.

GPU-free by construction: nvidia-smi is never executed (subprocess.run is
replaced) and the poll/timeout loops run on a virtual clock.

pytest-asyncio is not installed in the dev venv used for these files, so every
scenario is a plain sync test driving asyncio.run(...), matching
tests/test_basalt_backend.py.
"""

import asyncio
import inspect
import io
import logging
import os
import subprocess
import time
import types
from typing import Callable, List, Optional
from unittest.mock import AsyncMock, Mock

import pytest

import scheduler

# Captured BEFORE any patching: the harnesses use the real ones.
_REAL_TIME = time

MODEL = "Qwen3.8-Flash-Next-Q4_K_XL-256k"           # the Basalt-owned label
LLAMA_MODEL = "Qwen3.8-27B-Q4_1-kv_q4_0_q4_0-256k"  # the router model that died
BASELINE = {0: 3000, 1: 1200}                       # foreign MiB at startup (small)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _FakeProc:
    """`subprocess.Popen` stand-in for the stop path."""

    def __init__(self, pid: int = 4242) -> None:
        self.pid = pid
        self.returncode: Optional[int] = None

    def poll(self) -> Optional[int]:
        return self.returncode

    def kill(self) -> None:
        self.returncode = -9

    def wait(self, timeout: Optional[int] = None) -> int:
        return 0


class _FakeSmi:
    """`subprocess.run` stand-in replaying canned nvidia-smi CSV output.

    Each poll consumes one entry of the relevant list and the last entry
    repeats forever — that is how "never settles" is expressed. An entry may be
    an exception instance (a poll that failed); compute entries may also be
    exception instances wrapped as a one-element list.
    """

    def __init__(
        self,
        compute_polls: Optional[List[object]] = None,
        mem_polls: Optional[List[object]] = None,
        raises: Optional[BaseException] = None,
        returncode: int = 0,
    ) -> None:
        self.compute_polls = compute_polls if compute_polls is not None else [[]]
        self.mem_polls = mem_polls if mem_polls is not None else [BASELINE]
        self.raises = raises
        self.returncode = returncode
        self.compute_calls = 0
        self.mem_calls = 0
        self.kwargs: List[dict] = []

    @property
    def polls(self) -> int:
        return self.compute_calls + self.mem_calls

    def __call__(self, cmd, **kwargs):
        self.kwargs.append(dict(kwargs))
        joined = " ".join(cmd)
        if "--query-compute-apps" in joined:
            i = min(self.compute_calls, len(self.compute_polls) - 1)
            entry = self.compute_polls[i]
            self.compute_calls += 1
            if self.raises is not None:
                raise self.raises
            if isinstance(entry, BaseException):
                raise entry
            out = "\n".join(f" {p}" for p in entry)
        elif "--query-gpu" in joined:
            i = min(self.mem_calls, len(self.mem_polls) - 1)
            entry = self.mem_polls[i]
            self.mem_calls += 1
            if self.raises is not None:
                raise self.raises
            if isinstance(entry, BaseException):
                raise entry
            out = "\n".join(f"{g}, {m}" for g, m in sorted(entry.items()))
        else:  # pragma: no cover - guards against a query we did not plan for
            raise AssertionError(f"unexpected nvidia-smi query: {joined}")
        return Mock(returncode=self.returncode,
                    stdout=(out + "\n") if out else "",
                    stderr="" if self.returncode == 0 else "driver is unhappy")


class _FakeModelsSession:
    """`_llama_session` stand-in serving one canned GET /models payload."""

    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls = 0

    def get(self, url: str, **kwargs):
        session = self

        class _CM:
            async def __aenter__(inner):
                session.calls += 1
                resp = Mock()
                resp.status = 200
                resp.json = AsyncMock(return_value=session.payload)
                return resp

            async def __aexit__(inner, *exc):
                return False

        return _CM()


def _models_payload(entry: dict) -> dict:
    return {"models": [entry], "data": [entry]}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def _leave_usable_event_loop():
    """Leave the main thread with a usable current loop for later files.

    Same hazard as in test_basalt_backend.py: asyncio.run() closes its loop and
    clears the thread's current loop, and the legacy tests still call
    asyncio.get_event_loop().
    """
    yield
    try:
        loop = asyncio.get_event_loop_policy().get_event_loop()
    except RuntimeError:
        loop = None
    if loop is None or loop.is_closed():
        asyncio.set_event_loop(asyncio.new_event_loop())


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch: pytest.MonkeyPatch):
    """Isolate every global the gate and the stop path touch, before+after."""
    saved = (
        scheduler._foreign_vram_mib,
        scheduler._gpu_gate_enabled,
        scheduler._gpu_pid_ns_mismatch,
        scheduler._basalt_killed_pids,
    )
    monkeypatch.setattr(scheduler, "current_model", None)
    monkeypatch.setattr(scheduler, "basalt_proc", None)
    monkeypatch.setattr(scheduler, "strata_proc", None)
    monkeypatch.setattr(scheduler, "llama_proc", None)
    monkeypatch.setattr(scheduler, "_llama_session", AsyncMock())
    monkeypatch.setattr(scheduler, "_foreign_vram_mib", dict(BASELINE))
    monkeypatch.setattr(scheduler, "_gpu_gate_enabled", True)
    monkeypatch.setattr(scheduler, "_gpu_pid_ns_mismatch", False)
    monkeypatch.setattr(scheduler, "_basalt_killed_pids", set())
    for lock in ("model_lock", "basalt_lock", "strata_lock", "router_restart_lock",
                 "_active_requests_lock", "_inflight_lock", "_req_id_lock"):
        monkeypatch.setattr(scheduler, lock, asyncio.Lock())
    yield
    (
        scheduler._foreign_vram_mib,
        scheduler._gpu_gate_enabled,
        scheduler._gpu_pid_ns_mismatch,
        scheduler._basalt_killed_pids,
    ) = saved
    scheduler.current_model = None
    scheduler.basalt_proc = None
    scheduler.strata_proc = None
    scheduler._llama_session = None


@pytest.fixture
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Virtual clock: a 90 s / 2 s-poll wait runs in microseconds.

    The gate and the load wait only read time.time() (through the module's
    `time` name) and await asyncio.sleep(interval), so advancing a counter on
    every sleep replays a full timeout instantly AND makes the poll count exact.
    """
    state = {"now": 1000.0}
    monkeypatch.setattr(
        scheduler, "time",
        types.SimpleNamespace(
            time=lambda: state["now"],
            monotonic=_REAL_TIME.monotonic,
            perf_counter=_REAL_TIME.perf_counter,
            sleep=_REAL_TIME.sleep,
            strftime=_REAL_TIME.strftime,
        ),
    )

    async def _advance(delay: float, *a: object, **k: object) -> None:
        state["now"] += delay

    monkeypatch.setattr(scheduler.asyncio, "sleep", _advance)
    return state


@pytest.fixture
def smi(monkeypatch: pytest.MonkeyPatch) -> Callable[..., _FakeSmi]:
    """Factory installing a _FakeSmi as scheduler.subprocess.run."""

    def _install(**kwargs) -> _FakeSmi:
        fake = _FakeSmi(**kwargs)
        monkeypatch.setattr(scheduler.subprocess, "run", fake)
        return fake

    return _install


@pytest.fixture
def warn(caplog) -> Callable[[], List[str]]:
    """Capture the scheduler's WARNING+ lines and expose their text."""
    caplog.set_level(logging.DEBUG, logger="scheduler")

    def _warnings() -> List[str]:
        return [
            r.getMessage()
            for r in caplog.records
            if r.name == "scheduler" and r.levelno >= logging.WARNING
        ]

    return _warnings


# ---------------------------------------------------------------------------
# 1. P1 probes: nvidia-smi parsing (subprocess mocked, never executed)
# ---------------------------------------------------------------------------


class TestProbes:
    """CSV parsing + the fail-safe rules for every nvidia-smi invocation."""

    def test_compute_app_pids_parses_csv(self, smi) -> None:
        fake = smi(compute_polls=[[777, 778]])
        assert scheduler._gpu_compute_app_pids() == {777, 778}
        kwargs = fake.kwargs[0]
        assert kwargs["capture_output"] is True and kwargs["text"] is True
        assert kwargs["timeout"] == scheduler.NVIDIA_SMI_TIMEOUT == 10

    def test_memory_used_parses_index_and_mib(self, smi) -> None:
        smi(mem_polls=[{0: 24576, 1: 512}])
        assert scheduler._gpu_memory_used_mib() == {0: 24576, 1: 512}

    def test_nonzero_rc_raises_for_the_caller_to_swallow(self, smi) -> None:
        smi(mem_polls=[{0: 1}], returncode=1)
        with pytest.raises(RuntimeError):
            scheduler._gpu_memory_used_mib()

    def test_empty_output_raises(self, smi) -> None:
        smi(mem_polls=[{}])
        with pytest.raises(RuntimeError):
            scheduler._gpu_memory_used_mib()

    def test_baseline_capture_stores_foreign_vram(self, smi) -> None:
        smi(mem_polls=[{0: 8192, 1: 4096}])
        asyncio.run(scheduler.capture_foreign_vram_baseline())
        assert scheduler._foreign_vram_mib == {0: 8192, 1: 4096}
        assert scheduler._gpu_gate_enabled is True

    def test_baseline_failure_disables_the_gate(self, smi, warn) -> None:
        """A broken nvidia-smi must disable the gate, never block startup."""
        scheduler._foreign_vram_mib = {}  # nothing was ever readable
        smi(raises=FileNotFoundError("nvidia-smi: command not found"))
        asyncio.run(scheduler.capture_foreign_vram_baseline())
        assert scheduler._foreign_vram_mib == {}
        assert scheduler._gpu_gate_enabled is False
        assert any("DISABLED" in m for m in warn())

    def test_baseline_capture_is_skipped_without_basalt(
        self, smi, monkeypatch
    ) -> None:
        smi(raises=AssertionError("the gate must not probe when Basalt is off"))
        monkeypatch.setattr(scheduler, "BASALT_ENABLED", False)
        asyncio.run(scheduler.capture_foreign_vram_baseline())
        assert scheduler._gpu_gate_enabled is True


# ---------------------------------------------------------------------------
# 2. P1 primary mode: per-PID
# ---------------------------------------------------------------------------


class TestGatePidMode:
    """Wait until the driver stops reporting the PIDs we killed."""

    def test_waits_then_passes_when_the_pids_leave(self, smi, fake_clock, warn) -> None:
        fake = smi(compute_polls=[[4242, 4243], [4242], []])
        result = asyncio.run(scheduler.wait_gpu_quiescence(killed_pids={4242, 4243}))
        assert result is True
        assert fake.compute_calls == 3  # two polls still resident, third clean
        assert warn() == []  # a successful wait is not a warning

    def test_pids_default_to_what_stop_basalt_recorded(self, smi, fake_clock) -> None:
        scheduler._basalt_killed_pids = {999}
        fake = smi(compute_polls=[[999], []])
        assert asyncio.run(scheduler.wait_gpu_quiescence()) is True
        assert fake.compute_calls == 2

    def test_never_clearing_pids_times_out_and_still_proceeds(
        self, smi, fake_clock, warn
    ) -> None:
        fake = smi(compute_polls=[[4242]])  # the last entry repeats forever
        result = asyncio.run(scheduler.wait_gpu_quiescence(killed_pids={4242}))
        assert result is False  # the caller proceeds regardless: no deadlock
        expected = scheduler.GPU_QUIESCENCE_TIMEOUT // scheduler.GPU_QUIESCENCE_POLL + 1
        assert expected == 90 // 2 + 1 == 46
        assert fake.compute_calls == expected
        assert fake_clock["now"] - 1000.0 == scheduler.GPU_QUIESCENCE_TIMEOUT
        msgs = warn()
        assert any("TIMEOUT" in m and "4242" in m for m in msgs), msgs

    def test_third_party_pids_do_not_hold_the_gate(self, smi, fake_clock) -> None:
        """The prompt rewriter's PID stays in compute-apps: irrelevant to us."""
        fake = smi(compute_polls=[[31337, 4242], [31337, 31338]])
        assert asyncio.run(scheduler.wait_gpu_quiescence(killed_pids={4242})) is True
        assert fake.compute_calls == 2

    def test_no_pids_recorded_skips_the_wait(self, smi, fake_clock) -> None:
        fake = smi(compute_polls=[[]])
        assert asyncio.run(scheduler.wait_gpu_quiescence(killed_pids=set())) is True
        assert fake.polls == 0

    def test_disabled_gate_never_touches_nvidia_smi(self, smi, fake_clock) -> None:
        scheduler._gpu_gate_enabled = False
        scheduler._basalt_killed_pids = {4242}
        fake = smi(compute_polls=[[4242]])
        assert asyncio.run(scheduler.wait_gpu_quiescence()) is True
        assert fake.polls == 0


# ---------------------------------------------------------------------------
# 3. P1 fallback mode: PID-namespace mismatch -> VRAM vs foreign baseline
# ---------------------------------------------------------------------------


class TestGateBaselineMode:
    """When nvidia-smi's PIDs are not ours, watch memory.used per GPU instead."""

    def test_namespace_probe_detects_the_mismatch(self, smi) -> None:
        scheduler.basalt_proc = _FakeProc(pid=4242)
        smi(compute_polls=[[31337]])  # the driver only sees somebody else's pids
        asyncio.run(scheduler._gpu_gate_note_basalt_ready())
        assert scheduler._gpu_pid_ns_mismatch is True

    def test_namespace_probe_confirms_pid_mode(self, smi) -> None:
        scheduler.basalt_proc = _FakeProc(pid=4242)
        smi(compute_polls=[[31337, 4242]])
        asyncio.run(scheduler._gpu_gate_note_basalt_ready())
        assert scheduler._gpu_pid_ns_mismatch is False

    def test_empty_compute_app_list_is_inconclusive(self, smi) -> None:
        """Basalt is ready BEFORE it loads weights (loads on first use).

        An empty compute-app list is no evidence of a namespace mismatch: the
        probe must stay in PID mode and ask again at the next start, not
        permanently fall back to the looser VRAM comparison.
        """
        scheduler.basalt_proc = _FakeProc(pid=4242)
        smi(compute_polls=[[]])
        asyncio.run(scheduler._gpu_gate_note_basalt_ready())
        assert scheduler._gpu_pid_ns_mismatch is False

    def test_namespace_probe_failure_keeps_pid_mode(self, smi, warn) -> None:
        scheduler.basalt_proc = _FakeProc(pid=4242)
        smi(raises=RuntimeError("nvidia-smi rc=1"))
        asyncio.run(scheduler._gpu_gate_note_basalt_ready())
        assert scheduler._gpu_pid_ns_mismatch is False
        assert any("namespace probe failed" in m for m in warn())

    def test_waits_until_every_gpu_is_back_to_baseline(self, smi, fake_clock, warn) -> None:
        scheduler._gpu_pid_ns_mismatch = True
        fake = smi(mem_polls=[
            {0: 3000 + 26000, 1: 1200 + 13000},  # Basalt's contexts still up
            {0: 3000 + 5000, 1: 1200 + 400},     # driver half done
            {0: 3000 + 2047, 1: 1200},           # strictly under the margin
        ])
        assert asyncio.run(scheduler.wait_gpu_quiescence(killed_pids={4242})) is True
        assert fake.mem_calls == 3
        assert scheduler.GPU_QUIESCENCE_MARGIN_MIB == 2048
        assert warn() == []

    def test_residents_already_in_the_baseline_do_not_hold_the_gate(
        self, smi, fake_clock
    ) -> None:
        """The pinned prompt rewriter on gpu1 was there at startup: none of ours.

        Per-GPU baseline comparison (never a global threshold) is what keeps a
        third-party service from being dragged into our wait — and from ever
        being killed or measured against a magic number.
        """
        scheduler._gpu_pid_ns_mismatch = True
        scheduler._foreign_vram_mib = {0: 3000, 1: 20000}
        fake = smi(mem_polls=[
            {0: 3000 + 26000, 1: 20000},   # gpu1's 20 GiB is the rewriter's
            {0: 3000, 1: 20000},           # ours released: quiescent
        ])
        assert asyncio.run(scheduler.wait_gpu_quiescence(killed_pids={4242})) is True
        assert fake.mem_calls == 2

    def test_sitting_exactly_on_the_margin_is_not_quiescent(
        self, smi, fake_clock, warn
    ) -> None:
        """Brief says "scenda SOTTO baseline + 2 GiB": equal is still ours."""
        scheduler._gpu_pid_ns_mismatch = True
        fake = smi(mem_polls=[{0: 3000 + 2048, 1: 1200}])
        assert asyncio.run(scheduler.wait_gpu_quiescence(killed_pids={4242})) is False
        assert fake.mem_calls == 46

    def test_a_card_without_a_baseline_is_not_judged(self, smi, fake_clock) -> None:
        """A GPU that appeared after the snapshot is none of our business."""
        scheduler._gpu_pid_ns_mismatch = True
        scheduler._foreign_vram_mib = {0: 3000}
        fake = smi(mem_polls=[{0: 3000, 1: 24000}])
        assert asyncio.run(scheduler.wait_gpu_quiescence(killed_pids={4242})) is True
        assert fake.mem_calls == 1

    def test_a_third_party_that_grew_after_the_baseline_costs_time_only(
        self, smi, fake_clock, warn
    ) -> None:
        """Known cost of fallback mode, accepted on purpose.

        Something that was NOT resident at startup and holds >2 GiB (a service
        started mid-life) keeps baseline mode waiting; the gate is bounded, so
        the price is GPU_QUIESCENCE_TIMEOUT and a WARNING, never a deadlock.
        PID mode is primary precisely because it cannot be affected this way.
        """
        scheduler._gpu_pid_ns_mismatch = True
        fake = smi(mem_polls=[
            {0: 3000, 1: 20000},   # gpu1 grew 19 GiB past its baseline, forever
        ])
        assert asyncio.run(scheduler.wait_gpu_quiescence(killed_pids={4242})) is False
        assert fake.mem_calls == 46
        assert any("TIMEOUT" in m for m in warn())

    def test_never_settling_times_out_and_still_proceeds(
        self, smi, fake_clock, warn
    ) -> None:
        scheduler._gpu_pid_ns_mismatch = True
        fake = smi(mem_polls=[{0: 3000 + 26000, 1: 1200}])
        assert asyncio.run(scheduler.wait_gpu_quiescence(killed_pids={4242})) is False
        assert fake.mem_calls == 46
        msgs = warn()
        assert any("TIMEOUT" in m and "limits" in m for m in msgs), msgs

    def test_baseline_mode_without_a_baseline_skips(self, smi, fake_clock, warn) -> None:
        scheduler._gpu_pid_ns_mismatch = True
        scheduler._foreign_vram_mib = {}
        fake = smi(mem_polls=[{0: 1}])
        assert asyncio.run(scheduler.wait_gpu_quiescence(killed_pids={4242})) is True
        assert fake.polls == 0
        assert any("no startup baseline" in m for m in warn())


# ---------------------------------------------------------------------------
# 4. P1 degradation: a driver we cannot query must not stall or fail a handoff
# ---------------------------------------------------------------------------


class TestGateDegradation:
    def test_three_failed_polls_then_proceed(self, smi, fake_clock, warn) -> None:
        fake = smi(raises=RuntimeError("NVML_ERROR_DRIVER_NOT_LOADED"))
        result = asyncio.run(scheduler.wait_gpu_quiescence(killed_pids={4242}))
        assert result is False
        assert fake.polls == scheduler.GPU_QUIESCENCE_MAX_POLL_FAILURES == 3
        assert any("proceeding unchecked" in m for m in warn())

    def test_transient_failures_reset_after_a_good_poll(self, smi, fake_clock) -> None:
        """fail, fail, resident, fail, fail, clean -> True (never 3 in a row)."""
        fake = smi(compute_polls=[
            RuntimeError("transient 1"), RuntimeError("transient 2"), [4242],
            RuntimeError("transient 3"), RuntimeError("transient 4"), [],
        ])
        assert asyncio.run(scheduler.wait_gpu_quiescence(killed_pids={4242})) is True
        assert fake.compute_calls == 6  # cumulative counting would have stopped at 4

    def test_broken_smi_leaves_the_stop_path_working(
        self, smi, fake_clock, warn, monkeypatch
    ) -> None:
        """The 31/10 stop sequence must still complete when probing is hopeless."""
        smi(raises=FileNotFoundError("no nvidia-smi"))
        asyncio.run(scheduler.capture_foreign_vram_baseline())  # gate disables itself
        assert scheduler._gpu_gate_enabled is False

        order: List[str] = []
        monkeypatch.setattr(scheduler.os, "getpgid", lambda pid: pid)
        monkeypatch.setattr(scheduler.os, "killpg", lambda pgid, sig: order.append("killpg"))
        monkeypatch.setattr(scheduler, "_port_in_use",
                            lambda port, host="127.0.0.1": False)
        monkeypatch.setattr(scheduler, "_basalt_kill_port_owner", AsyncMock())
        monkeypatch.setattr(scheduler, "basalt_proc", _FakeProc(pid=4242))

        asyncio.run(scheduler.stop_basalt())
        assert order == ["killpg"]
        assert scheduler.basalt_proc is None
        assert asyncio.run(scheduler.wait_gpu_quiescence()) is True


class TestStopBasaltCollectsPids:
    """The PID set has to exist BEFORE the kill: after it /proc is empty."""

    def test_pids_are_read_before_killpg_and_recorded(
        self, monkeypatch, fake_clock
    ) -> None:
        order: List[str] = []
        monkeypatch.setattr(
            scheduler, "_process_group_pids",
            lambda pid: (order.append("pids"), {pid, pid + 1, pid + 2})[1],
        )
        monkeypatch.setattr(scheduler.os, "getpgid", lambda pid: pid)
        monkeypatch.setattr(scheduler.os, "killpg", lambda pgid, sig: order.append("killpg"))
        monkeypatch.setattr(scheduler, "_port_in_use",
                            lambda port, host="127.0.0.1": False)
        monkeypatch.setattr(scheduler, "basalt_proc", _FakeProc(pid=4242))

        asyncio.run(scheduler.stop_basalt())

        assert order == ["pids", "killpg"]
        assert scheduler._basalt_killed_pids == {4242, 4243, 4244}

    def test_a_dead_process_keeps_the_previous_pid_set(
        self, monkeypatch, fake_clock
    ) -> None:
        """Watcher cleanup then handoff: the gate must still know who to hunt."""
        scheduler._basalt_killed_pids = {7, 8}
        proc = _FakeProc(pid=4242)
        proc.returncode = -9  # already dead when stop_basalt is called
        monkeypatch.setattr(scheduler, "basalt_proc", proc)
        monkeypatch.setattr(scheduler, "_port_in_use",
                            lambda port, host="127.0.0.1": False)
        asyncio.run(scheduler.stop_basalt())
        assert scheduler._basalt_killed_pids == {7, 8}


class TestProcessGroupPids:
    """psutil-free process-tree walk (the container image has no psutil)."""

    def test_unknown_pid_returns_at_least_itself(self) -> None:
        assert scheduler._process_group_pids(999_999_999) == {999_999_999}

    def test_stat_tail_skips_a_comm_with_spaces(self, monkeypatch) -> None:
        """comm can contain ')' and spaces: the fields start after the LAST ')'."""
        real_open = io.open
        fake_line = "9999 (weird (proc) name) S 1234 1234 1234 0 -1 0 0\n"

        def fake_open(path, *a, **k):
            if str(path).endswith("/stat"):
                return io.StringIO(fake_line)
            return real_open(path, *a, **k)

        monkeypatch.setattr("builtins.open", fake_open)
        tail = scheduler._proc_stat_tail(9999)
        assert tail[0] == "S" and tail[1] == "1234" and tail[2] == "1234"

    def test_descendants_of_a_real_child_are_included(self) -> None:
        """One real, harmless process tree: /bin/sh with two `sleep` children."""
        proc = subprocess.Popen(
            ["/bin/sh", "-c", "sleep 30 & sleep 31; wait"],
            start_new_session=True,
        )
        try:
            deadline = time.time() + 5
            found: set = {proc.pid}
            while time.time() < deadline:
                found = scheduler._process_group_pids(proc.pid)
                if len(found) >= 3:
                    break
                time.sleep(0.05)
            assert len(found) >= 3, f"only found {found} for shell {proc.pid}"
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), 9)
            except OSError:
                proc.kill()
            proc.wait()


# ---------------------------------------------------------------------------
# 5. P1 wiring: the gate sits on the Basalt handoff, nowhere else
# ---------------------------------------------------------------------------


class TestGatePlacement:
    """Exactly one call site: load_model(), after stop_basalt, before the load."""

    def test_handoff_order_stop_gate_then_load(self, monkeypatch, fake_clock) -> None:
        order: List[str] = []
        monkeypatch.setattr(scheduler, "basalt_proc", _FakeProc())
        monkeypatch.setattr(scheduler, "BASALT_ENABLED", True)

        async def fake_stop() -> None:
            order.append("stop_basalt")

        async def fake_gate(*args, **kwargs) -> bool:
            order.append("gpu_gate")
            return True

        async def fake_load(model_name: str) -> bool:
            order.append("load_via_router")
            return True

        monkeypatch.setattr(scheduler, "stop_basalt", fake_stop)
        monkeypatch.setattr(scheduler, "wait_gpu_quiescence", fake_gate)
        monkeypatch.setattr(scheduler, "load_model_via_router", fake_load)
        monkeypatch.setattr(scheduler, "_check_model_integrity_async", AsyncMock())
        monkeypatch.setattr(scheduler, "get_router_model_status",
                            AsyncMock(return_value="loaded"))

        async def scenario() -> None:
            scheduler.current_model = MODEL  # Basalt owns the GPUs right now
            await scheduler.load_model(LLAMA_MODEL)

        asyncio.run(scenario())
        assert order == ["stop_basalt", "gpu_gate", "load_via_router"]
        assert scheduler.current_model == LLAMA_MODEL

    def test_a_gave_up_gate_does_not_block_the_load(self, monkeypatch, fake_clock) -> None:
        """Gate returning False (timeout) is informational: the load proceeds."""
        order: List[str] = []
        monkeypatch.setattr(scheduler, "basalt_proc", _FakeProc())
        monkeypatch.setattr(scheduler, "BASALT_ENABLED", True)
        monkeypatch.setattr(scheduler, "stop_basalt", AsyncMock())
        monkeypatch.setattr(scheduler, "wait_gpu_quiescence", AsyncMock(return_value=False))
        monkeypatch.setattr(scheduler, "_check_model_integrity_async", AsyncMock())
        monkeypatch.setattr(scheduler, "get_router_model_status",
                            AsyncMock(return_value="loaded"))

        async def fake_load(model_name: str) -> bool:
            order.append("load_via_router")
            return True

        monkeypatch.setattr(scheduler, "load_model_via_router", fake_load)
        asyncio.run(scheduler.load_model(LLAMA_MODEL))
        assert order == ["load_via_router"]
        assert scheduler.current_model == LLAMA_MODEL

    def test_strata_handoff_does_not_run_the_gate(self, monkeypatch, fake_clock) -> None:
        """Strata handles SIGTERM and frees the GPU synchronously: no wait."""
        gate = AsyncMock(return_value=True)
        monkeypatch.setattr(scheduler, "wait_gpu_quiescence", gate)
        monkeypatch.setattr(scheduler, "strata_proc", _FakeProc())
        monkeypatch.setattr(scheduler, "STRATA_ENABLED", True)
        monkeypatch.setattr(scheduler, "BASALT_ENABLED", False)
        monkeypatch.setattr(scheduler, "stop_strata", AsyncMock())
        monkeypatch.setattr(scheduler, "_check_model_integrity_async", AsyncMock())
        monkeypatch.setattr(scheduler, "load_model_via_router",
                            AsyncMock(return_value=True))
        monkeypatch.setattr(scheduler, "get_router_model_status",
                            AsyncMock(return_value="loaded"))
        asyncio.run(scheduler.load_model(LLAMA_MODEL))
        gate.assert_not_awaited()

    def test_gate_is_absent_from_the_monitor_and_watchdog_paths(self) -> None:
        """Those stops are not followed by a load on the same cards (brief P1.5)."""
        for fn in (scheduler.stop_basalt, scheduler.basalt_monitor,
                   scheduler._basalt_watchdog_recover, scheduler.stop_strata,
                   scheduler._watchdog_recover):
            assert "wait_gpu_quiescence" not in inspect.getsource(fn), fn.__name__
        assert "wait_gpu_quiescence" in inspect.getsource(scheduler.load_model)


# ---------------------------------------------------------------------------
# 6. P3v2: a dead instance ends the wait immediately
# ---------------------------------------------------------------------------


class TestRouterFailureFields:
    """The payload layout is b11189's: failed/exit_code live inside status."""

    def test_failed_entry_is_reported(self) -> None:
        entry = {"id": LLAMA_MODEL,
                 "status": {"value": "unloaded", "failed": True, "exit_code": 1}}
        scheduler._llama_session = _FakeModelsSession(_models_payload(entry))
        assert asyncio.run(scheduler.get_router_model_failure(LLAMA_MODEL)) == {
            "failed": True, "exit_code": 1,
        }
        # and its status.value is still the "unloaded" the old code mistook
        # for "still loading"
        assert asyncio.run(scheduler.get_router_model_status(LLAMA_MODEL)) == "unloaded"

    def test_top_level_fields_are_tolerated(self) -> None:
        entry = {"id": LLAMA_MODEL, "status": {"value": "unloaded"},
                 "failed": True, "exit_code": 137}
        scheduler._llama_session = _FakeModelsSession(_models_payload(entry))
        assert asyncio.run(scheduler.get_router_model_failure(LLAMA_MODEL)) == {
            "failed": True, "exit_code": 137,
        }

    def test_plain_unloaded_or_loading_is_not_a_failure(self) -> None:
        for status in ({"value": "unloaded"}, {"value": "loading"},
                       {"value": "unloaded", "failed": False, "exit_code": 0}):
            entry = {"id": LLAMA_MODEL, "status": status}
            scheduler._llama_session = _FakeModelsSession(_models_payload(entry))
            assert asyncio.run(scheduler.get_router_model_failure(LLAMA_MODEL)) is None

    def test_unknown_model_is_not_a_failure(self) -> None:
        scheduler._llama_session = _FakeModelsSession({"data": []})
        assert asyncio.run(scheduler.get_router_model_failure(LLAMA_MODEL)) is None


class TestWaitForModelLoadedFastExit:
    """The 10-minute stall: "unloaded" used to always mean "still loading"."""

    def _wait(self, status: AsyncMock, failure: AsyncMock, timeout: int = 600):
        monkey = pytest.MonkeyPatch()
        monkey.setattr(scheduler, "get_router_model_status", status)
        monkey.setattr(scheduler, "get_router_model_failure", failure)
        try:
            return asyncio.run(scheduler.wait_for_model_loaded(LLAMA_MODEL,
                                                              timeout=timeout))
        finally:
            monkey.undo()

    def test_failed_instance_exits_within_two_polls(self, fake_clock, warn) -> None:
        status = AsyncMock(return_value="unloaded")
        failure = AsyncMock(return_value={"failed": True, "exit_code": 1})
        assert self._wait(status, failure) is False
        assert status.await_count <= 2, status.await_count
        msgs = warn()
        assert any("DIED" in m and "exit_code=1" in m for m in msgs), msgs

    def test_end_to_end_with_a_router_payload(self, fake_clock, warn) -> None:
        """Real parsers, mocked HTTP: the 31/10 death is caught on poll 1-2."""
        entry = {"id": LLAMA_MODEL,
                 "status": {"value": "unloaded", "failed": True, "exit_code": 1}}
        session = _FakeModelsSession(_models_payload(entry))
        monkey = pytest.MonkeyPatch()
        monkey.setattr(scheduler, "_llama_session", session)
        try:
            result = asyncio.run(scheduler.wait_for_model_loaded(LLAMA_MODEL,
                                                                timeout=600))
        finally:
            monkey.undo()
        assert result is False
        assert session.calls <= 2, session.calls  # not 600 GETs
        assert any("DIED" in m for m in warn())

    def test_plain_unloaded_keeps_polling_as_before(self, fake_clock, warn) -> None:
        """Old behaviour preserved: unloaded + no failure burns the whole budget."""
        status = AsyncMock(return_value="unloaded")
        failure = AsyncMock(return_value=None)
        assert self._wait(status, failure, timeout=10) is False
        assert status.await_count == 5  # 10s budget / 2s poll
        assert failure.await_count == status.await_count
        assert not any("DIED" in m for m in warn())

    def test_loading_then_loaded_still_succeeds(self, fake_clock, warn) -> None:
        statuses = iter(["loading", "loading", "loaded"])
        status = AsyncMock(side_effect=lambda *a, **k: next(statuses))
        assert self._wait(status, AsyncMock(return_value=None)) is True


class TestLoadModelReportsDeath:
    """load_model() must not maturate a 502 behind a corpse."""

    def test_dead_instance_raises_right_after_the_load_request(
        self, monkeypatch, fake_clock
    ) -> None:
        monkeypatch.setattr(scheduler, "_check_model_integrity_async", AsyncMock())
        monkeypatch.setattr(scheduler, "load_model_via_router",
                            AsyncMock(return_value=True))
        monkeypatch.setattr(scheduler, "get_router_model_status",
                            AsyncMock(return_value="unloaded"))
        monkeypatch.setattr(scheduler, "get_router_model_failure",
                            AsyncMock(return_value={"failed": True, "exit_code": 1}))
        with pytest.raises(RuntimeError):
            asyncio.run(scheduler.load_model(LLAMA_MODEL))
        assert scheduler.current_model is None
