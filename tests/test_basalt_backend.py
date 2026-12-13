"""P2 dual-backend: unit tests for the Basalt backend (GPU-free).

Basalt is a Blackwell-only fork of Strata that serves the SAME model label
(`Qwen3.8-Flash-Next-Q4_K_XL-256k`); the switch is that model entry's
`backend:` field in config.yaml, so these tests pin both the new behaviour and
the fact that the default is still Strata (the flip is P4, not P2).

What is covered, mirroring the two traps verified on the rig 30/10:

  * config parse — the `basalt:` section, `basalt-container.json` (port 3998,
    startup_timeout 2400) and the baked-venv interpreter wiring;
  * LAZY LOAD readiness — HTTP 200 with `data: []` is NOT ready, only a model
    id in the /v1/models body is (drives the real `wait_for_basalt`);
  * SIGTERM trap — `stop_basalt` SIGKILLs the process group (never
    terminate/SIGTERM) and falls back to the /proc port owner;
  * routing — the Basalt branch sits BEFORE the router health gate and
    `load_model()` (a Basalt model has no path/sha256 in the router: after
    them it would be a 502), and a `backend: strata` model never enters it;
  * watchdog — the stream registers `_inflight_requests` chunk-per-chunk (the
    blind spot the Strata path still has) and cleans up on exit;
  * keep-alive — a Basalt model name is never sent to the llama router.

pytest-asyncio is not installed in this environment (the failures in
test_router_502_resync.py are exactly that), so every scenario is a plain sync
test driving `asyncio.run(...)`, matching tests/test_watchdog_per_request.py.
"""

import asyncio
import contextlib
import inspect
import json
import logging
import os
import signal
from pathlib import Path
from typing import Callable, List, Optional, Tuple
from unittest.mock import AsyncMock, Mock

import pytest
import yaml

import scheduler

# Silence the scheduler's INFO chatter (the monitors log per tick).
logging.getLogger("scheduler").setLevel(logging.CRITICAL)

# Captured BEFORE any asyncio.sleep patching: the harnesses use the real sleep.
_REAL_SLEEP = asyncio.sleep

REPO = Path(__file__).resolve().parent.parent
MODEL = "Qwen3.8-Flash-Next-Q4_K_XL-256k"          # the shared MoE label
LLAMA_MODEL = "Qwen3.8-27B-Q4_1-kv_q4_0_q4_0-256k"  # a router model
READY_BODY = json.dumps({"object": "list", "data": [
    {"id": "Qwen3.8-FN-NVFP4", "status": {"value": "loaded"}}]})
LOADING_BODY = json.dumps({"object": "list", "data": []})
# boot load STARTED: Basalt already lists the model, status "unloaded"
# ("listed, loads on use") — declaring this ready is the 31/10 cutover bug
UNLOADED_LISTED_BODY = json.dumps({"object": "list", "data": [
    {"id": "Qwen3.8-FN-NVFP4", "status": {"value": "unloaded"}}]})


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
        resp.text = AsyncMock(return_value=body if body is not None else "")
        return _AsyncCM(resp)


class _FakeContent:
    """`resp.content` stand-in: yields SSE chunks, yielding to the loop."""

    def __init__(self, chunks: List[bytes]) -> None:
        self._chunks = chunks

    async def iter_any(self):
        for chunk in self._chunks:
            await _REAL_SLEEP(0)  # let the test observe state between chunks
            yield chunk


class _FakeRequestSession:
    """`_llama_session` stand-in for the proxy path (one streaming request)."""

    def __init__(self, chunks: List[bytes]) -> None:
        self.request = Mock(return_value=_AsyncCM(Mock(content=_FakeContent(chunks))))


class _FakeJsonSession:
    """`_llama_session` stand-in for the non-streaming proxy path."""

    def __init__(self, payload: dict) -> None:
        resp = Mock()
        resp.status = 200
        resp.read = AsyncMock(return_value=json.dumps(payload).encode())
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
    """`subprocess.Popen` stand-in: records how it was stopped."""

    def __init__(self, pid: int = 4242) -> None:
        self.pid = pid
        self.returncode: Optional[int] = None
        self.terminated = False
        self.killed = False
        self.wait_calls = 0
        self.stdout = None  # start_basalt's output pump must tolerate no pipe

    def poll(self) -> Optional[int]:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: Optional[int] = None) -> int:
        self.wait_calls += 1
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
    — with alphabetical collection (this file sorts first) those 7 tests would
    otherwise die with "There is no current event loop in thread 'MainThread'".
    The watchdog tests carry the same hazard; they just happen to sort last.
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

    A FRESH set of the module's asyncio locks is installed per test: in 3.10+
    a Lock binds to the first loop that acquires it, and each scenario runs in
    its own `asyncio.run(...)` loop (same trick as the watchdog tests).
    """
    monkeypatch.setattr(scheduler, "current_model", None)
    monkeypatch.setattr(scheduler, "basalt_proc", None)
    monkeypatch.setattr(scheduler, "strata_proc", None)
    monkeypatch.setattr(scheduler, "llama_proc", None)
    monkeypatch.setattr(scheduler, "active_requests", 0)
    monkeypatch.setattr(scheduler, "last_request_time", 0.0)
    monkeypatch.setattr(scheduler, "_llama_session", AsyncMock())
    # The start circuit breaker is process-lifetime state too: a failing
    # start_basalt() here (this file drives the request path) would otherwise
    # leave the breaker open for whichever module runs next.
    monkeypatch.setattr(scheduler, "basalt_start_failures_consecutive", 0)
    monkeypatch.setattr(scheduler, "basalt_start_last_error", None)
    monkeypatch.setattr(scheduler, "_basalt_circuit_last_log", 0.0)
    for lock in ("model_lock", "basalt_lock", "strata_lock", "router_restart_lock",
                 "_active_requests_lock", "_inflight_lock", "_req_id_lock",
                 "basalt_circuit_lock"):
        monkeypatch.setattr(scheduler, lock, asyncio.Lock())
    scheduler._inflight_requests.clear()
    scheduler._basalt_req_ids.clear()
    yield
    scheduler.current_model = None
    scheduler.basalt_proc = None
    scheduler.strata_proc = None
    scheduler._llama_session = None
    scheduler.basalt_start_failures_consecutive = 0
    scheduler.basalt_start_last_error = None
    scheduler._inflight_requests.clear()
    scheduler._basalt_req_ids.clear()


@pytest.fixture
def fast_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clamp asyncio.sleep so the poll/monitor loops finish in milliseconds."""
    monkeypatch.setattr(asyncio, "sleep", _fast_sleep)


# ---------------------------------------------------------------------------
# 1. Config parse
# ---------------------------------------------------------------------------


class TestBasaltConfig:
    """The `basalt:` section, the engine config file and the switch default."""

    def test_config_section_mirrors_strata(self) -> None:
        cfg = yaml.safe_load((REPO / "config.yaml").read_text())["basalt"]
        assert cfg["enabled"] is True
        assert cfg["python"] == "/opt/basalt-venv/bin/python"
        assert cfg["binary"] == "/opt/basalt/engine/bin/basalt"
        assert cfg["source"] == "/opt/basalt/engine"
        assert cfg["config"] == "/app/basalt-container.json"
        assert cfg["port"] == 3998
        # LAZY LOAD TRAP: a cold load of the ~131 GiB pack takes up to 40 min.
        assert cfg["startup_timeout"] == 2400
        assert cfg["models"] == [MODEL]

    def test_module_constants_match_config(self) -> None:
        assert scheduler.BASALT_ENABLED is True
        assert scheduler.BASALT_PYTHON == "/opt/basalt-venv/bin/python"
        assert scheduler.BASALT_BINARY == "/opt/basalt/engine/bin/basalt"
        assert scheduler.BASALT_SOURCE == "/opt/basalt/engine"
        assert scheduler.BASALT_CONFIG == "/app/basalt-container.json"
        assert scheduler.BASALT_PORT == 3998
        assert scheduler.BASALT_URL == "http://127.0.0.1:3998"
        assert scheduler.BASALT_STARTUP_TIMEOUT == 2400
        assert MODEL in scheduler.BASALT_MODELS

    def test_production_backend_is_basalt(self) -> None:
        """P4 cutover done (31/10): production default moved to basalt.
        Rollback is a config flip + recreate; the Strata section must stay
        intact so that flip is always one edit away."""
        cfg = yaml.safe_load((REPO / "config.yaml").read_text())
        assert cfg["models"][MODEL]["backend"] == "basalt"
        assert scheduler._model_backend(MODEL) == "basalt"
        # Strata's section is untouched by the cutover.
        assert cfg["strata"]["port"] == 3999
        assert cfg["strata"]["python"] == "/opt/strata-venv/bin/python"
        assert cfg["strata"]["startup_timeout"] == 300
        assert cfg["strata"]["models"] == [MODEL]

    def test_llama_models_have_no_backend_field(self) -> None:
        assert scheduler._model_backend(LLAMA_MODEL) == "llama"

    def test_basalt_container_json_shape(self) -> None:
        """Mirror of the working P1 config, on the scheduler's own port."""
        cfg = json.loads((REPO / "basalt-container.json").read_text())
        assert cfg["server"]["port"] == 3998
        assert cfg["server"]["gpu"] == "0,1"
        assert cfg["server"]["model"].endswith(".basalt")
        # Subset check, not equality: engine knobs are added by config
        # commits (peer-reserve-mib, 9258786) and the equality form broke
        # silently the first time one landed. The pinned values are the
        # ones whose change alters the memory/quality contract.
        assert {
            "expert-cache": "auto",
            "prefill": "auto",
            "kv": "int8",
            "resident-experts": True,
            "max-context": 262144,
            "peer-reserve-mib": 1000,
        }.items() <= cfg["engine"].items()

    def test_baked_venv_requirements(self) -> None:
        """basalt-requirements.txt = the engine's pins (P0 gap: image python 3.12)."""

        def pins(path: Path) -> List[str]:
            return [
                line.strip()
                for line in path.read_text().splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]

        text = (REPO / "basalt-requirements.txt").read_text()
        for pkg in ("numpy", "jinja2", "markupsafe", "pillow", "psutil", "regex"):
            assert any(line.startswith(f"{pkg}==") for line in text.splitlines()), pkg
        engine_req = Path(os.environ.get("BASALT_DIR", "/opt/basalt")) / "engine" / "requirements.txt"
        if engine_req.exists():  # host-only check (the file is not in this repo)
            assert pins(REPO / "basalt-requirements.txt") == pins(engine_req)

    def test_dockerfile_bakes_basalt_venv(self) -> None:
        dockerfile = (REPO / "Dockerfile").read_text()
        assert "COPY basalt-requirements.txt" in dockerfile
        assert "python3 -m venv /opt/basalt-venv" in dockerfile
        # The Strata venv stage must survive untouched.
        assert "python3 -m venv /opt/strata-venv" in dockerfile

    def test_compose_mounts_engine_and_pack(self) -> None:
        compose = REPO.parent / "ai-stack" / "docker-compose.yml"
        if not compose.exists():
            pytest.skip("ai-stack compose not reachable from this checkout")
        svc = yaml.safe_load(compose.read_text())["services"]["llama-scheduler"]
        assert "${BASALT_DIR}:/opt/basalt" in svc["volumes"]
        assert "${MODELS_DIR}:/models" in svc["volumes"]
        # Strata's mount stays (rollback = flip, both engines must stay mountable).
        assert "${STRATA_DIR}:/opt/strata" in svc["volumes"]


# ---------------------------------------------------------------------------
# 2. Readiness (LAZY LOAD TRAP)
# ---------------------------------------------------------------------------


class TestBasaltReadiness:
    """200 with `data: []` is the engine still loading — never "ready"."""

    def test_ready_predicate_rejects_loading_bodies(self) -> None:
        assert scheduler._basalt_models_ready(LOADING_BODY) is False
        assert scheduler._basalt_models_ready(None) is False
        assert scheduler._basalt_models_ready("") is False
        assert scheduler._basalt_models_ready("not json") is False
        assert scheduler._basalt_models_ready("{}") is False
        assert scheduler._basalt_models_ready('{"data": [{}]}') is False  # no id
        assert scheduler._basalt_models_ready('{"data": "nope"}') is False

    def test_ready_predicate_rejects_listed_but_unloaded(self) -> None:
        """Boot load started: id is listed with status "unloaded" — NOT ready.

        The 31/10 cutover died on exactly this: a bare-id check declared
        readiness 5s into a 40-min cold load, then the warmup 404'd.
        """
        assert scheduler._basalt_models_ready(UNLOADED_LISTED_BODY) is False
        assert scheduler._basalt_models_ready('{"data": [{"id": "x"}]}') is False

    def test_ready_predicate_accepts_loaded_model(self) -> None:
        assert scheduler._basalt_models_ready(READY_BODY) is True

    def test_model_alias_reads_served_id(self) -> None:
        """basalt_model_alias returns data[0].id whatever the status is."""

        async def scenario() -> None:
            for body, want in ((READY_BODY, "Qwen3.8-FN-NVFP4"),
                               (UNLOADED_LISTED_BODY, "Qwen3.8-FN-NVFP4"),
                               (LOADING_BODY, None), (None, None)):
                session = _FakeGetSession([(200, body)] if body else [(500, "")])
                scheduler._llama_session = session  # type: ignore[assignment]
                assert await scheduler.basalt_model_alias() == want

        asyncio.run(scenario())

    def test_wait_for_basalt_ignores_a_bare_200(self, fast_sleep) -> None:
        """The real wait_for_basalt: 200+data:[] polls keep polling, id ends it."""

        async def scenario() -> Tuple[bool, int]:
            session = _FakeGetSession([(200, LOADING_BODY)] * 3 + [(200, READY_BODY)])
            scheduler._llama_session = session  # type: ignore[assignment]
            ok = await scheduler.wait_for_basalt(timeout=60)
            return ok, session.calls

        ok, calls = asyncio.run(scenario())
        assert ok is True
        assert calls == 4  # three 200-with-data:[] polls were NOT readiness

    def test_wait_for_basalt_times_out_while_loading(self, fast_sleep) -> None:
        async def scenario() -> bool:
            session = _FakeGetSession([(200, LOADING_BODY)])
            scheduler._llama_session = session  # type: ignore[assignment]
            ok = await scheduler.wait_for_basalt(timeout=1)
            assert session.calls > 1  # it really polled
            return ok

        assert asyncio.run(scenario()) is False

    def test_is_basalt_alive_needs_process_and_id(self, fast_sleep) -> None:
        async def no_process() -> bool:
            scheduler.basalt_proc = None
            return await scheduler.is_basalt_alive()

        assert asyncio.run(no_process()) is False

        async def dead_process() -> bool:
            proc = _FakeProc()
            proc.returncode = -9
            scheduler.basalt_proc = proc  # type: ignore[assignment]
            return await scheduler.is_basalt_alive()

        assert asyncio.run(dead_process()) is False

        async def loading() -> bool:
            scheduler.basalt_proc = _FakeProc()  # type: ignore[assignment]
            scheduler._llama_session = _FakeGetSession([(200, LOADING_BODY)])  # type: ignore[assignment]
            return await scheduler.is_basalt_alive()

        assert asyncio.run(loading()) is False

        async def ready() -> bool:
            scheduler.basalt_proc = _FakeProc()  # type: ignore[assignment]
            scheduler._llama_session = _FakeGetSession([(200, READY_BODY)])  # type: ignore[assignment]
            return await scheduler.is_basalt_alive()

        assert asyncio.run(ready()) is True


# ---------------------------------------------------------------------------
# 3. Stop path (SIGTERM TRAP)
# ---------------------------------------------------------------------------


class TestBasaltStop:
    """Basalt ignores SIGTERM: stop = SIGKILL the group, then verify the port."""

    def test_stop_uses_sigkill_on_the_process_group(self, monkeypatch, fast_sleep) -> None:
        calls: List[Tuple[int, int]] = []
        monkeypatch.setattr(scheduler.os, "getpgid", lambda pid: pid * 100)
        monkeypatch.setattr(
            scheduler.os, "killpg",
            lambda pgid, sig: calls.append((pgid, int(sig))),
        )
        fallback = AsyncMock(return_value=False)
        monkeypatch.setattr(scheduler, "_basalt_kill_port_owner", fallback)
        monkeypatch.setattr(scheduler, "_port_in_use", lambda port, host="127.0.0.1": False)

        async def scenario() -> _FakeProc:
            proc = _FakeProc(pid=4242)
            scheduler.basalt_proc = proc  # type: ignore[assignment]
            await scheduler.stop_basalt()
            return proc

        proc = asyncio.run(scenario())

        assert calls == [(4242 * 100, int(signal.SIGKILL))]  # group, SIGKILL
        assert proc.terminated is False  # never SIGTERM
        assert proc.killed is False  # killpg was enough
        assert proc.wait_calls == 1  # the direct child was reaped
        assert scheduler.basalt_proc is None
        assert fallback.await_count == 0  # port was free: no fallback needed

    def test_stop_falls_back_to_the_proc_port_owner(self, monkeypatch, fast_sleep) -> None:
        """Port still bound after the group kill -> hunt the owner via /proc."""
        monkeypatch.setattr(scheduler.os, "getpgid", lambda pid: pid)
        monkeypatch.setattr(scheduler.os, "killpg", lambda pgid, sig: None)
        killed = AsyncMock(return_value=True)
        monkeypatch.setattr(scheduler, "_basalt_kill_port_owner", killed)
        monkeypatch.setattr(scheduler, "_port_in_use", lambda port, host="127.0.0.1": True)

        async def scenario() -> _FakeProc:
            proc = _FakeProc(pid=99)
            scheduler.basalt_proc = proc  # type: ignore[assignment]
            await scheduler.stop_basalt()
            return proc

        proc = asyncio.run(scenario())
        assert killed.await_count == 1
        assert proc.terminated is False  # still no SIGTERM anywhere

    def test_kill_process_group_never_sigterms(self, monkeypatch) -> None:
        seen: List[int] = []
        monkeypatch.setattr(scheduler.os, "getpgid", lambda pid: 7)
        monkeypatch.setattr(
            scheduler.os, "killpg", lambda pgid, sig: seen.append(int(sig))
        )
        proc = _FakeProc(pid=7)
        scheduler._kill_process_group(proc)  # type: ignore[arg-type]
        assert seen == [int(signal.SIGKILL)]
        assert proc.terminated is False

    def test_kill_process_group_survives_a_vanished_child(self, monkeypatch) -> None:
        def boom(pgid: int) -> int:
            raise ProcessLookupError("already dead")

        monkeypatch.setattr(scheduler.os, "getpgid", boom)
        killed: List[int] = []
        monkeypatch.setattr(scheduler.os, "killpg", lambda *a: killed.append(1))
        scheduler._kill_process_group(_FakeProc())  # type: ignore[arg-type]
        assert killed == []  # killpg raised before recording: nothing to clean

    def test_stop_tolerates_no_process(self, monkeypatch, fast_sleep) -> None:
        monkeypatch.setattr(scheduler, "_port_in_use", lambda port, host="127.0.0.1": False)

        async def scenario() -> None:
            await scheduler.stop_basalt()  # must not raise

        asyncio.run(scenario())
        assert scheduler.basalt_proc is None

    def test_listen_inodes_parses_proc_net_tcp(self) -> None:
        """Port 3998 = 0x0F9E; st 0A = LISTEN, 01 = ESTABLISHED."""
        header = (
            "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when "
            "retrnsmt   uid  timeout inode"
        )
        listen_3998 = (
            "   0: 0100007F:0F9E 00000000:0000 0A 00000000:00000000 00:00000000 "
            "00000000     0        0 111222333 1 0000000000000000 100 0 0 10 0"
        )
        established_3998 = (
            "   1: 0100007F:0F9E 0100007F:AE12 01 00000000:00000000 00:00000000 "
            "00000000     0        0 444555666 1 0000000000000000 100 0 0 10 0"
        )
        listen_other = (
            "   2: 0100007F:1FA3 00000000:0000 0A 00000000:00000000 00:00000000 "
            "00000000     0        0 777888999 1 0000000000000000 100 0 0 10 0"
        )
        text = "\n".join([header, listen_3998, established_3998, listen_other])
        assert scheduler._listen_inodes(text, 3998) == {"111222333"}
        assert scheduler._listen_inodes(text, 8080) == set()
        assert scheduler._listen_inodes("", 3998) == set()
        assert scheduler._listen_inodes("garbage\nshort line\n", 3998) == set()

    def test_start_basalt_command_uses_the_baked_venv(self, monkeypatch) -> None:
        """Direct `python -m serve.server --engine-bin <frozen>` — NOT the
        `bin/basalt serve` wrapper: serve.cpp cd's into a compile-time baked
        source path that does not exist in the container (rc=1, 31/10)."""
        captured: List[List[str]] = []
        captured_kwargs: dict = {}

        def fake_popen(args, **kwargs):
            captured.append(list(args))
            captured_kwargs.update(kwargs)
            proc = _FakeProc()
            proc.returncode = 1  # fail fast: the retry path is not under test
            return proc

        monkeypatch.setattr(scheduler.subprocess, "Popen", fake_popen)
        monkeypatch.setattr(scheduler, "wait_for_basalt", AsyncMock(return_value=False))
        monkeypatch.setattr(scheduler, "stop_basalt", AsyncMock())
        monkeypatch.setattr(scheduler.subprocess, "run", Mock(return_value=Mock()))

        async def scenario() -> None:
            with pytest.raises(RuntimeError):
                await scheduler.start_basalt()

        asyncio.run(scenario())
        assert captured, "the launcher was never spawned"
        args = captured[0]
        assert args[0] == scheduler.BASALT_PYTHON
        assert args[1:3] == ["-m", "serve.server"]
        assert args[args.index("--engine-bin") + 1] == scheduler.BASALT_BINARY
        assert "--python" not in args  # the wrapper is bypassed, not patched
        assert args[args.index("--config") + 1] == "/app/basalt-container.json"
        # Production flags validated on the rig 30/10 with the prod probe.
        assert args[args.index("--parallel") + 1] == "2"
        assert "--slot-full-context" in args
        assert args[args.index("--vision") + 1] == "dynamic"
        # serve.server imports the `serve` package from cwd = frozen version.
        assert captured_kwargs.get("cwd") == scheduler.BASALT_SOURCE
        # Child output must reach the scheduler log (DEVNULL hid the rc=1
        # reason for 40 minutes on 31/10).
        assert captured_kwargs.get("stderr") == scheduler.subprocess.STDOUT

    def test_start_basalt_refuses_when_disabled(self, monkeypatch) -> None:
        monkeypatch.setattr(scheduler, "BASALT_ENABLED", False)

        async def scenario() -> None:
            with pytest.raises(RuntimeError, match="disabled"):
                await scheduler.start_basalt()

        asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 4. Routing (placement + the `backend:` switch)
# ---------------------------------------------------------------------------


def _patch_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neutralise the shared plumbing proxy_request touches before dispatch."""
    monkeypatch.setattr(scheduler, "count_tokens", AsyncMock(return_value=3))
    monkeypatch.setattr(
        scheduler.rate_limiter, "acquire", AsyncMock(return_value=(True, "", 0))
    )
    monkeypatch.setattr(scheduler.rate_limiter, "release", AsyncMock())


def _forbidden(name: str):
    """Stub that blows up if the router path is entered at all."""

    async def _boom(*args, **kwargs):
        raise AssertionError(f"{name} must not be reached for a Basalt model")

    return _boom


class TestRouting:
    """Basalt must be dispatched before the router gate and load_model()."""

    def test_branch_is_placed_before_the_router_paths(self) -> None:
        src = inspect.getsource(scheduler.proxy_request)
        basalt = src.index("_proxy_basalt(")
        assert basalt < src.index("is_router_alive()"), "router gate first => 503"
        assert basalt < src.index("await load_model("), "load_model first => 502"
        # Same label: Basalt is tested first, otherwise Strata swallows it.
        assert basalt < src.index("_proxy_strata(")

    def test_basalt_model_never_touches_the_router(self, monkeypatch) -> None:
        _patch_proxy_env(monkeypatch)
        monkeypatch.setitem(
            scheduler.MODELS, MODEL, {**scheduler.MODELS[MODEL], "backend": "basalt"}
        )
        proxy = AsyncMock(return_value="basalt-handled")
        strata = AsyncMock(return_value="strata-handled")
        monkeypatch.setattr(scheduler, "_proxy_basalt", proxy)
        monkeypatch.setattr(scheduler, "_proxy_strata", strata)
        monkeypatch.setattr(scheduler, "is_router_alive", _forbidden("is_router_alive"))
        monkeypatch.setattr(scheduler, "load_model", _forbidden("load_model"))

        async def scenario() -> object:
            return await scheduler.proxy_request(
                _FakeRequest(body=json.dumps({"model": MODEL, "messages": []}).encode()),
                "v1/chat/completions",
            )

        assert asyncio.run(scenario()) == "basalt-handled"
        assert proxy.await_count == 1
        assert strata.await_count == 0
        # A watchdog request id is allocated for the Basalt request.
        req_id = proxy.await_args.args[9]
        assert isinstance(req_id, int) and req_id > 0

    def test_strata_backend_model_is_not_hijacked(self, monkeypatch) -> None:
        """Routing follows the `backend:` field, not model identity: a model
        resolving to strata is served by Strata even though it belongs to
        BASALT_MODELS. Backend is forced here so the test stays true no
        matter which backend config.yaml currently ships with."""
        _patch_proxy_env(monkeypatch)
        monkeypatch.setattr(scheduler, "_model_backend", lambda name: "strata")
        basalt = AsyncMock(return_value="basalt-handled")
        strata = AsyncMock(return_value="strata-handled")
        monkeypatch.setattr(scheduler, "_proxy_basalt", basalt)
        monkeypatch.setattr(scheduler, "_proxy_strata", strata)

        async def scenario() -> object:
            return await scheduler.proxy_request(
                _FakeRequest(body=json.dumps({"model": MODEL, "messages": []}).encode()),
                "v1/chat/completions",
            )

        assert asyncio.run(scenario()) == "strata-handled"
        assert basalt.await_count == 0

    def test_handoff_stops_basalt_before_a_llama_model_loads(self, monkeypatch) -> None:
        """GPU invariant: clear current_model BEFORE the kill (the S3 fix)."""
        order: List[str] = []
        proc = _FakeProc()
        monkeypatch.setattr(scheduler, "basalt_proc", proc)
        monkeypatch.setattr(scheduler, "BASALT_ENABLED", True)

        async def fake_stop() -> None:
            order.append(f"stop_basalt(current_model={scheduler.current_model})")

        monkeypatch.setattr(scheduler, "stop_basalt", fake_stop)
        monkeypatch.setattr(scheduler, "_check_model_integrity_async", AsyncMock())

        async def fake_load(model_name: str) -> bool:
            order.append("load_via_router")
            return True

        monkeypatch.setattr(scheduler, "load_model_via_router", fake_load)

        async def fake_status(model_name: str) -> Optional[str]:
            return "loaded"

        monkeypatch.setattr(scheduler, "get_router_model_status", fake_status)

        async def scenario() -> None:
            scheduler.current_model = MODEL  # Basalt owns the GPUs right now
            await scheduler.load_model(LLAMA_MODEL)

        asyncio.run(scenario())
        assert order == ["stop_basalt(current_model=None)", "load_via_router"]
        assert scheduler.current_model == LLAMA_MODEL

    def test_proxy_basalt_stops_strata_first(self, monkeypatch) -> None:
        """One MoE backend at a time: Basalt evicts Strata off the GPUs."""
        order: List[str] = []
        monkeypatch.setattr(scheduler, "is_basalt_alive", AsyncMock(return_value=False))
        monkeypatch.setattr(scheduler, "strata_proc", _FakeProc())
        monkeypatch.setattr(scheduler, "BASALT_ENABLED", True)

        async def fake_stop_strata() -> None:
            order.append("stop_strata")

        async def fake_stop_basalt() -> None:
            order.append("stop_basalt")

        async def fake_start() -> None:
            order.append("start_basalt")

        monkeypatch.setattr(scheduler, "stop_strata", fake_stop_strata)
        monkeypatch.setattr(scheduler, "stop_basalt", fake_stop_basalt)
        monkeypatch.setattr(scheduler, "start_basalt", fake_start)
        monkeypatch.setattr(scheduler, "unload_model_via_router", AsyncMock())
        monkeypatch.setattr(scheduler, "count_tokens", AsyncMock(return_value=1))
        monkeypatch.setattr(scheduler.rate_limiter, "release", AsyncMock())
        monkeypatch.setattr(scheduler, "cost_tracker", Mock(record=AsyncMock()))
        monkeypatch.setattr(  # the proxied upstream answer (non-streaming)
            scheduler, "_llama_session",
            _FakeJsonSession({"choices": [{"message": {"content": "c"}}],
                              "usage": {"prompt_tokens": 1, "completion_tokens": 1}}),
        )

        async def scenario() -> int:
            resp = await scheduler._proxy_basalt(
                _FakeRequest(), "v1/chat/completions", b"{}", {}, MODEL,
                False, "ip:x | a@b.c", "127.0.0.1", 1, 1,
            )
            return resp.status_code  # type: ignore[union-attr]

        assert asyncio.run(scenario()) == 200
        assert order[:2] == ["stop_strata", "start_basalt"]
        assert scheduler.current_model == MODEL

    def test_proxy_basalt_rewrites_model_to_engine_alias(self, monkeypatch) -> None:
        """Clients send OUR label; Basalt 404s unknown names — rewrite it.

        The 31/10 cutover warmup died exactly here: the proxy forwarded the
        client label and Basalt answered 404 "model not found".
        """
        monkeypatch.setattr(scheduler, "is_basalt_alive", AsyncMock(return_value=True))
        monkeypatch.setattr(scheduler, "count_tokens", AsyncMock(return_value=1))
        monkeypatch.setattr(scheduler.rate_limiter, "release", AsyncMock())
        monkeypatch.setattr(scheduler, "cost_tracker", Mock(record=AsyncMock()))
        monkeypatch.setattr(scheduler, "basalt_model_alias",
                            AsyncMock(return_value="Qwen3.8-Flash-Next NVIDIA-NVFP4"))
        session = _FakeJsonSession({"choices": [{"message": {"content": "c"}}],
                                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
        monkeypatch.setattr(scheduler, "_llama_session", session)

        body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]})

        async def scenario() -> int:
            resp = await scheduler._proxy_basalt(
                _FakeRequest(body.encode()), "v1/chat/completions", body.encode(),
                json.loads(body), MODEL, False, "u", "127.0.0.1", 1, 1,
            )
            return resp.status_code  # type: ignore[union-attr]

        assert asyncio.run(scenario()) == 200
        sent = json.loads(session.request.call_args.kwargs["data"])
        assert sent["model"] == "Qwen3.8-Flash-Next NVIDIA-NVFP4"
        assert sent["messages"] == [{"role": "user", "content": "hi"}]

    def test_proxy_basalt_keeps_body_when_alias_unreachable(self, monkeypatch) -> None:
        """No alias (server just died): forward unchanged, let upstream answer."""
        monkeypatch.setattr(scheduler, "is_basalt_alive", AsyncMock(return_value=True))
        monkeypatch.setattr(scheduler, "count_tokens", AsyncMock(return_value=1))
        monkeypatch.setattr(scheduler.rate_limiter, "release", AsyncMock())
        monkeypatch.setattr(scheduler, "cost_tracker", Mock(record=AsyncMock()))
        monkeypatch.setattr(scheduler, "basalt_model_alias", AsyncMock(return_value=None))
        session = _FakeJsonSession({"choices": [{"message": {"content": "c"}}],
                                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
        monkeypatch.setattr(scheduler, "_llama_session", session)

        body = json.dumps({"model": MODEL, "messages": []})

        async def scenario() -> int:
            resp = await scheduler._proxy_basalt(
                _FakeRequest(body.encode()), "v1/chat/completions", body.encode(),
                json.loads(body), MODEL, False, "u", "127.0.0.1", 1, 1,
            )
            return resp.status_code  # type: ignore[union-attr]

        assert asyncio.run(scenario()) == 200
        sent = json.loads(session.request.call_args.kwargs["data"])
        assert sent["model"] == MODEL

    def test_proxy_basalt_503_when_start_fails(self, monkeypatch) -> None:
        monkeypatch.setattr(scheduler, "is_basalt_alive", AsyncMock(return_value=False))
        monkeypatch.setattr(
            scheduler, "start_basalt", AsyncMock(side_effect=RuntimeError("nope"))
        )
        release = AsyncMock()
        monkeypatch.setattr(scheduler.rate_limiter, "release", release)

        async def scenario() -> int:
            resp = await scheduler._proxy_basalt(
                _FakeRequest(), "v1/chat/completions", b"{}", {}, MODEL,
                False, "u", "127.0.0.1", 1, 1,
            )
            return resp.status_code  # type: ignore[union-attr]

        assert asyncio.run(scenario()) == 503
        assert release.await_count == 1  # the rate-limit slot is not leaked


# ---------------------------------------------------------------------------
# 5. Watchdog visibility (the blind spot the Strata path still has)
# ---------------------------------------------------------------------------


class TestBasaltInflightTracking:
    """A Basalt stream must refresh its own watchdog clock chunk-per-chunk."""

    def test_stream_registers_and_clears_the_request(self, monkeypatch) -> None:
        chunks = [
            b'data: {"choices":[{"delta":{"content":"hel"}}]}\n\n',
            b'data: {"choices":[{"delta":{"reasoning_content":"lo"}}]}\n\n',
            b"data: [DONE]\n\n",
        ]
        monkeypatch.setattr(scheduler, "is_basalt_alive", AsyncMock(return_value=True))
        monkeypatch.setattr(scheduler, "_llama_session", _FakeRequestSession(chunks))  # type: ignore[arg-type]
        monkeypatch.setattr(scheduler, "count_tokens", AsyncMock(return_value=2))
        monkeypatch.setattr(scheduler.rate_limiter, "release", AsyncMock())
        monkeypatch.setattr(scheduler, "cost_tracker", Mock(record=AsyncMock()))
        req_id = 777

        async def scenario() -> List[bytes]:
            resp = await scheduler._proxy_basalt(
                _FakeRequest(), "v1/chat/completions", b"{}", {}, MODEL,
                True, "u", "127.0.0.1", 1, req_id,
            )
            # Prove the refresh comes from the stream, not from registration.
            async with scheduler._inflight_lock:
                scheduler._inflight_requests[req_id] = 0.0
                scheduler._basalt_req_ids.discard(req_id)
            out: List[bytes] = []
            first_seen: Tuple[float, bool] = (0.0, False)
            async for chunk in resp.body_iterator:
                out.append(chunk)
                if len(out) == 1:
                    async with scheduler._inflight_lock:
                        first_seen = (
                            scheduler._inflight_requests.get(req_id, 0.0),
                            req_id in scheduler._basalt_req_ids,
                        )
            return out, first_seen  # type: ignore[return-value]

        out, (clock, tagged) = asyncio.run(scenario())
        assert b"".join(out).count(b"data: ") == 3
        assert clock > 0.0, "the chunk did not refresh the watchdog clock"
        assert tagged, "the chunk did not tag the request as a Basalt one"
        assert req_id not in scheduler._inflight_requests  # cleaned up
        assert req_id not in scheduler._basalt_req_ids

    def test_watchdog_recovers_basalt_not_the_router(self, monkeypatch) -> None:
        order: List[str] = []
        monkeypatch.setattr(scheduler, "basalt_proc", _FakeProc())

        async def fake_stop() -> None:
            order.append("stop_basalt")

        async def fake_router_recover(stall: float, n: int) -> bool:
            order.append("router_recover")
            return True

        monkeypatch.setattr(scheduler, "stop_basalt", fake_stop)
        monkeypatch.setattr(scheduler, "_watchdog_recover", fake_router_recover)

        async def scenario() -> None:
            scheduler.current_model = MODEL
            async with scheduler._inflight_lock:
                scheduler._inflight_requests[5] = 1.0
                scheduler._basalt_req_ids.add(5)
            ok = await scheduler._basalt_watchdog_recover(120.0, 1)
            assert ok is True

        asyncio.run(scenario())
        assert order == ["stop_basalt"]  # the router was left alone
        assert scheduler.current_model is None
        assert scheduler._inflight_requests == {}
        assert scheduler._basalt_req_ids == set()

    def test_monitor_never_starts_basalt(self, monkeypatch, fast_sleep) -> None:
        """basalt_monitor cleans dead-child state; starting stays request-driven."""
        started: List[str] = []
        dead = _FakeProc()
        dead.returncode = -9
        monkeypatch.setattr(scheduler, "basalt_proc", dead)
        monkeypatch.setattr(scheduler, "BASALT_ENABLED", True)
        monkeypatch.setattr(scheduler, "start_basalt", _forbidden("start_basalt"))
        stopped: List[str] = []

        async def fake_stop() -> None:
            stopped.append("stop_basalt")
            scheduler.basalt_proc = None

        monkeypatch.setattr(scheduler, "stop_basalt", fake_stop)

        async def scenario() -> None:
            scheduler.current_model = MODEL
            task = asyncio.create_task(scheduler.basalt_monitor())
            await _wait_until(lambda: len(stopped) >= 1, "dead-process cleanup")
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        asyncio.run(scenario())
        assert stopped and scheduler.current_model is None

    def test_monitor_disabled_by_config(self, monkeypatch, fast_sleep) -> None:
        monkeypatch.setattr(scheduler, "BASALT_ENABLED", False)

        async def scenario() -> None:
            # Returns immediately instead of looping forever.
            await asyncio.wait_for(scheduler.basalt_monitor(), timeout=1)

        asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 6. Keep-alive guard
# ---------------------------------------------------------------------------


class TestKeepaliveGuard:
    """The llama router must never be told to unload a Basalt/Strata label."""

    def _run(self, monkeypatch: pytest.MonkeyPatch, model: str, expect_unload: bool) -> None:
        unloaded: List[str] = []

        async def fake_unload(model_name: str) -> bool:
            unloaded.append(model_name)
            return True

        monkeypatch.setattr(scheduler, "unload_model_via_router", fake_unload)
        monkeypatch.setattr(scheduler, "ROUTER_KEEP_ALIVE", 1)
        monkeypatch.setattr(asyncio, "sleep", _fast_sleep)

        async def scenario() -> None:
            scheduler.current_model = model
            scheduler.last_request_time = 1.0  # ancient => keep-alive expired
            task = asyncio.create_task(scheduler.router_keepalive_monitor())
            await _REAL_SLEEP(0.2)  # hundreds of ticks
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        asyncio.run(scenario())
        if expect_unload:
            assert unloaded == [model]
        else:
            assert unloaded == []

    def test_skips_basalt_model_names(self, monkeypatch) -> None:
        self._run(monkeypatch, MODEL, expect_unload=False)

    def test_still_unloads_llama_models(self, monkeypatch) -> None:
        """Control: the guard is a skip-list, not a dead monitor."""
        self._run(monkeypatch, LLAMA_MODEL, expect_unload=True)


# ---------------------------------------------------------------------------
# 7. Strata parity (this branch must not have touched it)
# ---------------------------------------------------------------------------


class TestStrataUntouched:
    """The Strata path stays byte-for-byte as shipped (rollback must work)."""

    def test_strata_stop_still_uses_terminate(self) -> None:
        src = inspect.getsource(scheduler.stop_strata)
        assert "terminate()" in src
        assert "SIGKILL" not in src

    def test_strata_proxy_still_has_no_inflight_registration(self) -> None:
        """Known Strata blind spot — P2 closes it for Basalt only."""
        src = inspect.getsource(scheduler._proxy_strata)
        assert "_inflight_requests" not in src
        basalt_src = inspect.getsource(scheduler._proxy_basalt)
        assert "_inflight_requests" in basalt_src

    def test_strata_lifecycle_functions_still_exist(self) -> None:
        for name in ("is_strata_alive", "wait_for_strata", "start_strata",
                     "stop_strata", "strata_monitor", "_proxy_strata"):
            assert callable(getattr(scheduler, name)), name
        assert scheduler.STRATA_PORT == 3999
