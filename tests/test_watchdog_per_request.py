"""Unit tests for the per-request watchdog (`router_watchdog_monitor`).

The monitor tracks every in-flight request individually (`req_id -> last
token time`), so at parallel>1 a healthy stream cannot mask a wedged
sibling. A wedge is declared when a request has no tokens for
>= WATCHDOG_STALL seconds AND the GPU is idle (util <
WATCHDOG_GPU_IDLE_THRESHOLD); no tokens for >= WATCHDOG_HARD_CAP seconds
fires regardless of GPU; an unreadable GPU util (None) fails safe and does
NOT fire.

These tests drive the REAL `router_watchdog_monitor` loop with its
collaborators patched in the `scheduler` module namespace:

  * `WATCHDOG_INTERVAL` = 0.001 and `asyncio.sleep` clamped to <= 1ms so
    the loop spins fast,
  * `_get_gpu_util` -> a controllable fake (busy=90.0 / idle=3.0 / None),
  * `_watchdog_recover` -> a recorder that returns True (it must not kill
    anything; it mirrors the real recovery's bookkeeping of clearing
    `_inflight_requests`, which is what makes "called exactly once"
    deterministic — without it the stale entry would re-trigger recovery on
    every tick until the max-restarts cooldown kicked in),
  * `_capture_wedge_state` -> no-op.

Requests are simulated by inserting controlled timestamps into
`scheduler._inflight_requests` (the monitor reads a snapshot under
`_inflight_lock` each tick).

Note: pytest-asyncio is not installed in this environment (the 11
pre-existing failures in test_router_502_resync.py are exactly that), so
the tests are plain sync functions that drive their scenario with
`asyncio.run(...)`, matching the repo's existing async test style.
"""

import asyncio
import contextlib
import logging
import time
from typing import Callable, List, Optional, Tuple

import pytest

import scheduler

# Silence the watchdog's per-tick log spam (ERROR/WARNING on wedge ticks).
logging.getLogger("scheduler").setLevel(logging.CRITICAL)

# Captured BEFORE patching: the harness uses the real sleep for its own
# polling so it is not affected by the asyncio.sleep clamp.
_REAL_SLEEP = asyncio.sleep

GPU_BUSY = 90.0   # a healthy long prefill/think keeps the GPU at 80-90%
GPU_IDLE = 3.0    # a real wedge (CUDA deadlock) leaves the GPU at 0-5%


class _GpuSim:
    """Controllable stand-in for `scheduler._get_gpu_util`."""

    def __init__(self, value: Optional[float]) -> None:
        self.value: Optional[float] = value
        self.calls: int = 0

    async def __call__(self) -> Optional[float]:
        self.calls += 1
        return self.value


class _WatchdogHarness:
    """Runs the real `router_watchdog_monitor` with patched collaborators."""

    def __init__(self, gpu_value: Optional[float]) -> None:
        self.gpu = _GpuSim(gpu_value)
        self.recover_calls: List[Tuple[float, int]] = []
        self._monitor: Optional[asyncio.Task] = None

    async def fake_recover(self, stall: float, n_active: int) -> bool:
        """Recorder for `_watchdog_recover`: records (stall, n_active), kills nothing.

        Mirrors the real recovery's bookkeeping: a restart kills every
        in-flight request, so tracking is cleared. See module docstring for
        why this is required for the "exactly once" assertions.
        """
        self.recover_calls.append((stall, n_active))
        async with scheduler._inflight_lock:
            scheduler._inflight_requests.clear()
        return True

    async def noop_capture(self) -> None:
        return None

    async def fast_sleep(self, delay: float, *args: object, **kwargs: object) -> None:
        await _REAL_SLEEP(min(delay, 0.001))

    def start(self) -> None:
        self._monitor = asyncio.create_task(scheduler.router_watchdog_monitor())

    async def stop(self) -> None:
        if self._monitor is not None:
            self._monitor.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._monitor
            self._monitor = None

    async def wait_until(self, cond: Callable[[], bool], timeout: float = 5.0,
                         msg: str = "") -> None:
        deadline = time.monotonic() + timeout
        while not cond():
            if time.monotonic() > deadline:
                raise AssertionError(f"timed out waiting for: {msg}")
            await _REAL_SLEEP(0.002)

    async def sleep(self, seconds: float) -> None:
        await _REAL_SLEEP(seconds)


async def _insert(req_id: int, last_token_at: float) -> None:
    """Simulate a request entering in-flight tracking with a given clock."""
    async with scheduler._inflight_lock:
        scheduler._inflight_requests[req_id] = last_token_at


async def _keep_fresh(req_id: int) -> None:
    """Background stand-in for a healthy stream: keeps the entry's clock fresh."""
    while True:
        async with scheduler._inflight_lock:
            scheduler._inflight_requests[req_id] = time.time()
        await _REAL_SLEEP(0.002)


@pytest.fixture
def watchdog(monkeypatch: pytest.MonkeyPatch) -> _WatchdogHarness:
    """Patch the monitor's collaborators; yield a fresh harness; clean up.

    A FRESH `_inflight_lock` is installed per test: asyncio primitives in
    3.12 bind to the first loop that acquires them, and each test runs its
    scenario in its own `asyncio.run(...)` loop.
    """
    h = _WatchdogHarness(None)
    monkeypatch.setattr(scheduler, "WATCHDOG_ENABLED", True)
    monkeypatch.setattr(scheduler, "WATCHDOG_INTERVAL", 0.001)
    monkeypatch.setattr(scheduler, "WATCHDOG_STALL", 30)
    monkeypatch.setattr(scheduler, "WATCHDOG_HARD_CAP", 1800)
    monkeypatch.setattr(scheduler, "WATCHDOG_GPU_IDLE_THRESHOLD", 10.0)
    monkeypatch.setattr(scheduler, "WATCHDOG_GPU_IDLE_SAMPLES", 3)
    monkeypatch.setattr(scheduler, "_inflight_lock", asyncio.Lock())
    monkeypatch.setattr(scheduler, "_get_gpu_util", h.gpu)
    monkeypatch.setattr(scheduler, "_watchdog_recover", h.fake_recover)
    monkeypatch.setattr(scheduler, "_capture_wedge_state", h.noop_capture)
    monkeypatch.setattr(asyncio, "sleep", h.fast_sleep)
    scheduler._recovery_in_progress = False
    scheduler._inflight_requests.clear()
    yield h
    scheduler._recovery_in_progress = False
    scheduler._inflight_requests.clear()


class TestPerRequestWatchdog:
    """Drive the real router_watchdog_monitor loop; assert on the recorder."""

    def test_healthy_and_wedged_siblings_fire_exactly_once(self, watchdog: _WatchdogHarness) -> None:
        """(a) two in-flight: healthy (refreshed, GPU busy) + wedged (stale).

        The wedged sibling must fire the watchdog EXACTLY once, and only
        after its own stall passes WATCHDOG_STALL — the healthy stream must
        neither mask it (the pre-fix single-clock behavior) nor be blamed
        for it.
        """
        asyncio.run(self._scenario_a(watchdog))

    async def _scenario_a(self, h: _WatchdogHarness) -> None:
        healthy, wedged = 1, 2
        wedged_ts = time.time() - (scheduler.WATCHDOG_STALL - 1.0)  # 1s below STALL
        await _insert(healthy, time.time())
        await _insert(wedged, wedged_ts)
        h.gpu.value = GPU_BUSY  # the healthy stream is still producing tokens
        h.start()
        refresher = asyncio.create_task(_keep_fresh(healthy))
        try:
            # Let the wedged request's stall cross STALL while the GPU is
            # still busy: the monitor must hold (long-prefill discriminator).
            await h.wait_until(
                lambda: time.time() - wedged_ts >= scheduler.WATCHDOG_STALL,
                msg="wedged stall to cross STALL")
            assert h.recover_calls == []  # busy GPU: no fire yet
            # The wedge becomes visible: GPU drops idle.
            h.gpu.value = GPU_IDLE
            await h.wait_until(
                lambda: len(h.recover_calls) == 1,
                msg="recovery for the wedged sibling")
            stall, n_active = h.recover_calls[0]
            assert stall >= scheduler.WATCHDOG_STALL  # only after stall passed STALL
            assert n_active == 2                      # both requests were in the snapshot
            # A few more ticks: the wedged entry was cleared by the (fake)
            # recovery and the healthy one keeps refreshing -> nothing left
            # to fire on.
            await h.sleep(0.2)
            assert len(h.recover_calls) == 1
        finally:
            refresher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await refresher
            await h.stop()

    def test_busy_gpu_long_stall_does_not_fire(self, watchdog: _WatchdogHarness) -> None:
        """(b) one in-flight, GPU busy, stall in (STALL, HARD_CAP) -> no fire.

        The false-positive class the per-request fix eliminates: a healthy
        long prefill/think keeps the GPU at 80-90% and must not be killed.
        """
        asyncio.run(self._scenario_b(watchdog))

    async def _scenario_b(self, h: _WatchdogHarness) -> None:
        await _insert(1, time.time() - 100.0)  # > STALL, < HARD_CAP
        h.gpu.value = GPU_BUSY
        h.start()
        try:
            # The discriminator must actually be exercised
            # (stall >= STALL -> GPU read happens).
            await h.wait_until(lambda: h.gpu.calls > 0, msg="GPU util to be queried")
            await h.sleep(0.3)  # ~300 ticks, stall stays in (STALL, HARD_CAP)
            assert h.recover_calls == []
        finally:
            await h.stop()

    def test_hard_cap_fires_regardless_of_gpu(self, watchdog: _WatchdogHarness) -> None:
        """(c) one in-flight, stall >= HARD_CAP, GPU busy -> fire (backstop).

        Covers a spin-wait wedge that pins the GPU at 100% with no tokens:
        the hard cap must fire regardless of GPU.
        """
        asyncio.run(self._scenario_c(watchdog))

    async def _scenario_c(self, h: _WatchdogHarness) -> None:
        await _insert(1, time.time() - (scheduler.WATCHDOG_HARD_CAP + 50.0))
        h.gpu.value = GPU_BUSY  # busy on purpose: the hard cap must ignore it
        h.start()
        try:
            await h.wait_until(
                lambda: len(h.recover_calls) == 1, msg="hard-cap backstop to fire")
            stall, n_active = h.recover_calls[0]
            assert stall >= scheduler.WATCHDOG_HARD_CAP
            assert n_active == 1
            assert h.gpu.calls == 0  # hard cap short-circuits before any GPU read
            await h.sleep(0.2)
            assert len(h.recover_calls) == 1
        finally:
            await h.stop()

    def test_unreadable_gpu_fails_safe(self, watchdog: _WatchdogHarness) -> None:
        """(d) one in-flight, stall > STALL, GPU util unreadable (None) -> no fire.

        Fail-safe on an unreadable GPU: when nvidia-smi fails we must not
        kill a possibly-healthy router.
        """
        asyncio.run(self._scenario_d(watchdog))

    async def _scenario_d(self, h: _WatchdogHarness) -> None:
        await _insert(1, time.time() - 60.0)  # > STALL, < HARD_CAP
        h.gpu.value = None  # nvidia-smi failed
        h.start()
        try:
            # The fail-safe path must actually be exercised (GPU read happens).
            await h.wait_until(lambda: h.gpu.calls > 0, msg="GPU util to be queried")
            await h.sleep(0.3)
            assert h.recover_calls == []
        finally:
            await h.stop()

    def test_completed_request_stops_being_watched(self, watchdog: _WatchdogHarness) -> None:
        """(e) a request that COMPLETES (entry removed) stops being watched.

        Request A has been hanging for 60s (stale clock, GPU idle) but
        completes between two watchdog ticks — the proxy pops its entry on
        stream end, so the monitor never sees it. A separate request B
        (also stale) must still trigger the watchdog with n_active == 1:
        proof the monitor is armed after A's removal and that A — even with
        GPU idle and a stale clock — is no longer being watched.
        """
        asyncio.run(self._scenario_e(watchdog))

    async def _scenario_e(self, h: _WatchdogHarness) -> None:
        a, b = 1, 2
        h.gpu.value = GPU_IDLE
        h.start()
        try:
            # A completes between watchdog ticks: insert + pop happen within
            # one event-loop turn (an uncontended lock acquisition does not
            # yield), so the monitor can never observe A.
            async with scheduler._inflight_lock:
                scheduler._inflight_requests[a] = time.time() - 60.0
                scheduler._inflight_requests.pop(a, None)
            # B is a different request that has been hanging for 60s.
            await _insert(b, time.time() - 60.0)
            await h.wait_until(
                lambda: len(h.recover_calls) == 1,
                msg="monitor to fire for B (armed after A's removal)")
            stall, n_active = h.recover_calls[0]
            assert stall >= scheduler.WATCHDOG_STALL
            assert n_active == 1  # snapshot held only B — A was removed, not watched
            await h.sleep(0.2)
            assert len(h.recover_calls) == 1
        finally:
            await h.stop()

    def test_transient_idle_sample_does_not_fire(self, watchdog: _WatchdogHarness) -> None:
        """(f) Sustained-idle requirement (the false-positive guard).

        A single transient low-GPU sample must NOT fire: the streak resets on
        a busy sample and only WATCHDOG_GPU_IDLE_SAMPLES consecutive idle
        samples declare a wedge. Phase 1 alternates idle/busy (streak never
        exceeds 1) -> no fire. Phase 2 holds the GPU idle -> fires after 3
        consecutive idle samples.
        """
        asyncio.run(self._scenario_f(watchdog))

    async def _scenario_f(self, h: _WatchdogHarness) -> None:
        class _SeqGpu:
            """Sequence-driven GPU: 'alternate' (idle/busy) then 'idle' (all)."""

            def __init__(self) -> None:
                self.mode = "alternate"
                self.calls = 0

            async def __call__(self) -> float:
                self.calls += 1
                if self.mode == "alternate":
                    return GPU_IDLE if self.calls % 2 == 1 else GPU_BUSY
                return GPU_IDLE

        seq = _SeqGpu()
        h.gpu = seq  # type: ignore[assignment]
        scheduler._get_gpu_util = seq  # fixture bound the original sim; re-point
        await _insert(1, time.time() - 100.0)  # > STALL, so GPU is read every tick
        h.start()
        try:
            # Phase 1: alternate idle/busy -> streak never reaches 3 -> no fire.
            await h.wait_until(lambda: seq.calls >= 12, msg="12 GPU samples")
            await h.sleep(0.2)
            assert h.recover_calls == []  # transient idle samples never fired
            # Phase 2: hold the GPU idle -> 3 consecutive idle samples -> fire.
            seq.mode = "idle"
            await h.wait_until(
                lambda: len(h.recover_calls) == 1,
                msg="fire after 3 consecutive idle samples")
            stall, n_active = h.recover_calls[0]
            assert n_active == 1
            await h.sleep(0.2)
            assert len(h.recover_calls) == 1
        finally:
            await h.stop()
