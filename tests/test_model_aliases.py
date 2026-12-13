"""P5 role aliases: unit tests for resolution at the scheduler API boundary.

The problem: ~9 client configs hardwire the long model label, so every engine
or quant change is a coordinated sweep. The fix: `aliases:` in config.yaml,
resolved ONLY inside the scheduler's request boundary — the canonical key is
what routing, spawn/handoff, the watchdog and cost attribution must see.

What is pinned here:

  * config parse — the `aliases:` block, the module constant, and the fact
    that NOTHING internal (models.ini sections, strata:/basalt: `models:`
    lists, config `models:` keys) adopts the alias;
  * the resolver itself — exact match only: canonical names pass through
    untouched and near-misses ('flash', 'Flash-Next', 'flash-next2', ...) are
    NOT resolved, so the unknown-name path is unchanged;
  * the routing decision AFTER resolution: `flash-next` takes the Basalt
    branch, `qwen-27b` takes the llama.cpp router branch (load_model with the
    canonical name, canonical name forwarded upstream), and the raw canonical
    names take the same branches exactly as before;
  * the interaction with Basalt's OWN engine-name rewrite (the client alias
    becomes the canonical label, then the label becomes Basalt's served id —
    the two rewrites must not collide);
  * cost attribution — the record carries the canonical model even when the
    request arrived with an alias, plus one INFO line naming alias and target;
  * /v1/models — raw canonical entries keep today's shape, alias entries add
    `resolved_model`, a dangling alias is never advertised; and
    GET /v1/models/{name} accepts an alias, while an unknown name still 404s.

pytest-asyncio is not installed in this environment, so — as in
tests/test_basalt_backend.py and tests/test_watchdog_per_request.py — every
scenario is a plain sync test driving `asyncio.run(...)`.
"""

import asyncio
import inspect
import json
import logging
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple
from unittest.mock import AsyncMock, Mock

import pytest
import yaml

import scheduler

# Silence the scheduler's INFO chatter (the monitors log per tick). Tests that
# need the INFO lines re-open the level locally with caplog.
logging.getLogger("scheduler").setLevel(logging.CRITICAL)

# Captured BEFORE any asyncio.sleep patching: the harnesses use the real sleep.
_REAL_SLEEP = asyncio.sleep

REPO = Path(__file__).resolve().parent.parent

FLASH_NEXT = "Qwen3.8-Flash-Next-Q4_K_XL-256k"                      # basalt label
FLASH_ALIAS = "flash-next"
QWEN_27B = "Qwen3.8-27B-Q4_1-kv_q4_0_q4_0-256k-dflash2"             # router label
QWEN_ALIAS = "qwen-27b"
# What the Basalt engine itself reports on /v1/models (serve/server.py): the
# proxy rewrites the canonical label into this before forwarding.
BASALT_ENGINE_ID = "Qwen3.8-FN-NVFP4"


# ---------------------------------------------------------------------------
# Fakes (same shapes as tests/test_basalt_backend.py)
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
    """`_llama_session` stand-in for the non-streaming path; records `data`."""

    def __init__(self, payload: Optional[dict] = None) -> None:
        resp = Mock()
        resp.status = 200
        resp.read = AsyncMock(
            return_value=json.dumps(
                payload
                if payload is not None
                else {
                    "choices": [{"message": {"content": "c"}}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 3},
                }
            ).encode()
        )
        self.request = Mock(return_value=_AsyncCM(resp))

    def sent_body(self) -> dict:
        """The JSON body the proxy forwarded upstream."""
        return json.loads(self.request.call_args.kwargs["data"])


class _FakeRequest:
    """Minimal `fastapi.Request` stand-in for the proxy paths."""

    def __init__(self, body: bytes = b"{}", headers: Optional[dict] = None) -> None:
        self._body = body
        self.headers = headers if headers is not None else {"content-type": "application/json"}
        self.method = "POST"
        self.client = Mock(host="203.0.113.7")

    async def body(self) -> bytes:
        return self._body


def _forbidden(name: str):
    """Stub that blows up if the branch under test is entered at all."""

    async def _boom(*args, **kwargs):
        raise AssertionError(f"{name} must not be reached in this scenario")

    return _boom


async def _wait_until(cond: Callable[[], bool], msg: str, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not cond():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(f"timed out waiting for: {msg}")
        await _REAL_SLEEP(0.002)


async def _drain_cost_tasks() -> None:
    """Await the fire-and-forget cost tasks the proxy queued.

    `track_cost` runs as a detached task (`asyncio.create_task`), so the cost
    record is not yet written when the response comes back.
    """
    for _ in range(50):
        tasks = list(scheduler._pending_cost_tasks)
        if not tasks:
            return
        await asyncio.gather(*tasks, return_exceptions=True)
        await _REAL_SLEEP(0)  # let the done-callbacks prune the set
    raise AssertionError("queued cost tasks did not settle")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def _leave_usable_event_loop():
    """Leave the main thread with a usable current event loop for later files.

    `asyncio.run()` closes its loop and clears the thread's current loop, and
    tests/test_crash_recovery.py still uses the legacy `asyncio.get_event_loop()`
    (same hazard and same fix as tests/test_basalt_backend.py).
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

    A FRESH set of the asyncio locks is installed per test: in 3.10+ a Lock
    binds to the first loop that acquires it, and each scenario runs in its own
    `asyncio.run(...)` loop.
    """
    monkeypatch.setattr(scheduler, "current_model", None)
    monkeypatch.setattr(scheduler, "basalt_proc", None)
    monkeypatch.setattr(scheduler, "strata_proc", None)
    monkeypatch.setattr(scheduler, "llama_proc", None)
    monkeypatch.setattr(scheduler, "active_requests", 0)
    monkeypatch.setattr(scheduler, "last_request_time", 0.0)
    monkeypatch.setattr(scheduler, "_llama_session", AsyncMock())
    # The Basalt start circuit breaker is process-lifetime state: without this
    # a breaker left open by an earlier module (tests/test_integration.py drives
    # the Basalt request path) would 503 the Basalt scenarios below.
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


# ---------------------------------------------------------------------------
# Scenario drivers
# ---------------------------------------------------------------------------


def _patch_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neutralise the shared plumbing proxy_request touches before dispatch."""
    monkeypatch.setattr(scheduler, "count_tokens", AsyncMock(return_value=3))
    monkeypatch.setattr(
        scheduler.rate_limiter, "acquire", AsyncMock(return_value=(True, "", 0))
    )
    monkeypatch.setattr(scheduler.rate_limiter, "release", AsyncMock())


def _drive_router_path(
    monkeypatch: pytest.MonkeyPatch, model_field: str
) -> Tuple[int, List[dict], dict]:
    """Send `model_field` down the llama.cpp router path.

    Returns (status code, cost-tracker record kwargs, forwarded upstream body).
    Reaching either MoE branch, or the router health gate's restart path, is a
    test failure — a router model must not touch them.
    """
    _patch_proxy_env(monkeypatch)
    records: List[dict] = []

    async def record(**kwargs) -> None:
        records.append(kwargs)

    monkeypatch.setattr(scheduler, "cost_tracker", Mock(record=record))
    loads: List[str] = []

    async def fake_load(model_name: str) -> None:
        loads.append(model_name)

    monkeypatch.setattr(scheduler, "load_model", fake_load)
    monkeypatch.setattr(scheduler, "is_router_alive", AsyncMock(return_value=True))
    monkeypatch.setattr(scheduler, "_proxy_basalt", _forbidden("_proxy_basalt"))
    monkeypatch.setattr(scheduler, "_proxy_strata", _forbidden("_proxy_strata"))
    session = _FakeJsonSession()
    monkeypatch.setattr(scheduler, "_llama_session", session)

    body = json.dumps(
        {"model": model_field, "messages": [{"role": "user", "content": "hi"}]}
    ).encode()

    async def scenario() -> int:
        resp = await scheduler.proxy_request(_FakeRequest(body), "v1/chat/completions")
        await _wait_until(lambda: len(records) == 1, "one cost record")
        await _drain_cost_tasks()
        return resp.status_code  # type: ignore[union-attr]

    status = asyncio.run(scenario())
    assert loads == [QWEN_27B], "router branch must load the canonical model"
    return status, records, session.sent_body()


def _drive_basalt_path(
    monkeypatch: pytest.MonkeyPatch, model_field: str
) -> Tuple[int, List[dict], dict]:
    """Send `model_field` through the real `_proxy_basalt` (engine already up)."""
    _patch_proxy_env(monkeypatch)
    records: List[dict] = []

    async def record(**kwargs) -> None:
        records.append(kwargs)

    monkeypatch.setattr(scheduler, "cost_tracker", Mock(record=record))
    monkeypatch.setattr(scheduler, "is_basalt_alive", AsyncMock(return_value=True))
    monkeypatch.setattr(scheduler, "basalt_model_alias",
                        AsyncMock(return_value=BASALT_ENGINE_ID))
    monkeypatch.setattr(scheduler, "_proxy_strata", _forbidden("_proxy_strata"))
    monkeypatch.setattr(scheduler, "is_router_alive", _forbidden("is_router_alive"))
    monkeypatch.setattr(scheduler, "load_model", _forbidden("load_model"))
    session = _FakeJsonSession()
    monkeypatch.setattr(scheduler, "_llama_session", session)

    body = json.dumps(
        {"model": model_field, "messages": [{"role": "user", "content": "hi"}]}
    ).encode()

    async def scenario() -> int:
        resp = await scheduler.proxy_request(_FakeRequest(body), "v1/chat/completions")
        await _wait_until(lambda: len(records) == 1, "one cost record")
        await _drain_cost_tasks()
        return resp.status_code  # type: ignore[union-attr]

    status = asyncio.run(scenario())
    return status, records, session.sent_body()


def _dispatch(monkeypatch: pytest.MonkeyPatch, model_field: str) -> str:
    """Which branch proxy_request picks for `model_field` (both stubbed)."""
    _patch_proxy_env(monkeypatch)
    monkeypatch.setattr(scheduler, "_proxy_basalt",
                        AsyncMock(return_value="basalt-handled"))
    monkeypatch.setattr(scheduler, "_proxy_strata",
                        AsyncMock(return_value="strata-handled"))
    monkeypatch.setattr(scheduler, "is_router_alive", _forbidden("is_router_alive"))
    monkeypatch.setattr(scheduler, "load_model", _forbidden("load_model"))

    async def scenario() -> Tuple[object, Any]:
        resp = await scheduler.proxy_request(
            _FakeRequest(json.dumps({"model": model_field, "messages": []}).encode()),
            "v1/chat/completions",
        )
        return resp, scheduler._proxy_basalt

    resp, basalt = asyncio.run(scenario())
    if resp == "basalt-handled":
        # args[4] is the `model_name` handed to the backend proxy.
        return f"basalt:{basalt.await_args.args[4]}"
    return f"strata:{scheduler._proxy_strata.await_args.args[4]}"


def _alias_log_lines(caplog: pytest.LogCaptureFixture) -> List[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if "[alias]" in r.getMessage()
    ]


# ---------------------------------------------------------------------------
# 1. Config parse — aliases exist, internals do not adopt them
# ---------------------------------------------------------------------------


class TestAliasConfig:
    """`aliases:` is a boundary mapping; internal keys stay canonical."""

    def test_config_block_maps_roles_to_canonical_keys(self) -> None:
        cfg = yaml.safe_load((REPO / "config.yaml").read_text())
        assert cfg["aliases"] == {FLASH_ALIAS: FLASH_NEXT, QWEN_ALIAS: QWEN_27B}

    def test_module_constant_matches_config(self) -> None:
        assert scheduler.ALIASES == {FLASH_ALIAS: FLASH_NEXT, QWEN_ALIAS: QWEN_27B}

    def test_aliases_are_not_model_keys(self) -> None:
        """The canonical names stay the only internal keys."""
        cfg = yaml.safe_load((REPO / "config.yaml").read_text())
        for alias in scheduler.ALIASES:
            assert alias not in cfg["models"]
            assert alias not in scheduler.MODELS
        for target in scheduler.ALIASES.values():
            assert target in cfg["models"]

    def test_internal_sections_untouched(self) -> None:
        """strata:/basalt: model lists and the router preset keep canonical names."""
        cfg = yaml.safe_load((REPO / "config.yaml").read_text())
        assert cfg["strata"]["models"] == [FLASH_NEXT]
        assert cfg["basalt"]["models"] == [FLASH_NEXT]
        assert cfg["models"][FLASH_NEXT]["backend"] == "basalt"
        ini = (REPO / "models.ini").read_text()
        assert f"[{QWEN_27B}]" in ini  # the router can actually load the target
        assert f"[{FLASH_ALIAS}]" not in ini
        assert f"[{QWEN_ALIAS}]" not in ini

    def test_alias_targets_pick_the_expected_engine(self) -> None:
        """Pins the expectation the routing tests rely on (P4 default: basalt)."""
        assert scheduler._model_backend(scheduler.ALIASES[FLASH_ALIAS]) == "basalt"
        assert scheduler._model_backend(scheduler.ALIASES[QWEN_ALIAS]) == "llama"


# ---------------------------------------------------------------------------
# 2. The resolver — exact match, nothing else
# ---------------------------------------------------------------------------


class TestResolveAlias:
    """`resolve_alias` maps exact aliases and nothing more."""

    def test_each_alias_maps_to_its_canonical(self) -> None:
        assert scheduler.resolve_alias(FLASH_ALIAS) == (FLASH_NEXT, True)
        assert scheduler.resolve_alias(QWEN_ALIAS) == (QWEN_27B, True)

    def test_canonical_names_pass_through_untouched(self) -> None:
        for canonical in (FLASH_NEXT, QWEN_27B):
            assert scheduler.resolve_alias(canonical) == (canonical, False)

    @pytest.mark.parametrize(
        "near_miss",
        [
            "flash",
            "next",
            "flash next",
            "flash_next",
            "Flash-Next",
            "FLASH-NEXT",
            "flash-next2",
            "flash-next-v2",
            "flash-next ",
            " flash-next",
            "qwen",
            "qwen-27b ",
            "Qwen-27B",
            "qwen-27b-dflash2",
            "",
            "Qwen3.8-Flash-Next-Q4_K_XL-256",  # truncated canonical
        ],
    )
    def test_near_misses_are_not_resolved(self, near_miss: str) -> None:
        name, used = scheduler.resolve_alias(near_miss)
        assert (name, used) == (near_miss, False)

    def test_non_string_model_is_not_resolved(self) -> None:
        # A JSON list/dict is unhashable: it must pass through, not raise.
        for value in (None, 7, ["flash-next"], {"model": "flash-next"}):
            assert scheduler.resolve_alias(value) == (value, False)

    def test_unknown_name_still_raises(self) -> None:
        """`resolve_model` is untouched: unknown names still raise ValueError."""
        with pytest.raises(ValueError, match="Unknown model 'flash-next2'"):
            scheduler.resolve_model("flash-next2")


# ---------------------------------------------------------------------------
# 3. The routing decision after resolution
# ---------------------------------------------------------------------------


class TestRoutingAfterResolution:
    """The rewrite happens before dispatch, so backends see canonical names."""

    def test_flash_next_alias_routes_to_basalt(self, monkeypatch) -> None:
        assert _dispatch(monkeypatch, FLASH_ALIAS) == f"basalt:{FLASH_NEXT}"

    def test_raw_flash_next_label_routes_to_basalt(self, monkeypatch) -> None:
        assert _dispatch(monkeypatch, FLASH_NEXT) == f"basalt:{FLASH_NEXT}"

    def test_qwen_27b_alias_routes_to_router(self, monkeypatch) -> None:
        status, records, sent = _drive_router_path(monkeypatch, QWEN_ALIAS)
        assert status == 200
        # load_model() was called with the canonical key (driver asserts), and
        # so was the body forwarded to the router: models.ini has no alias keys.
        assert sent["model"] == QWEN_27B

    def test_raw_qwen_27b_label_routes_to_router(self, monkeypatch) -> None:
        status, records, sent = _drive_router_path(monkeypatch, QWEN_27B)
        assert status == 200
        assert sent["model"] == QWEN_27B

    def test_alias_and_canonical_are_interchangeable_on_the_router_path(
        self, monkeypatch
    ) -> None:
        """Same load, same upstream body, same cost shape, both spellings."""
        alias_status, alias_records, alias_sent = _drive_router_path(
            monkeypatch, QWEN_ALIAS
        )
        raw_status, raw_records, raw_sent = _drive_router_path(monkeypatch, QWEN_27B)
        assert alias_status == raw_status == 200
        assert alias_sent == raw_sent
        assert [sorted(r) for r in alias_records] == [sorted(r) for r in raw_records]

    def test_strata_switch_still_reachable_through_the_alias(self, monkeypatch) -> None:
        """Routing follows `backend:`, not the alias: flip the switch and the
        same alias lands in the Strata branch with the canonical name."""
        monkeypatch.setattr(scheduler, "_model_backend", lambda name: "strata")
        assert _dispatch(monkeypatch, FLASH_ALIAS) == f"strata:{FLASH_NEXT}"

    def test_rewrite_happens_before_routing_and_cost(self) -> None:
        """Structural guard: the alias rewrite is upstream of everything."""
        src = inspect.getsource(scheduler.proxy_request)
        # Statement forms, not bare names: the comments mention them too.
        rewrite = src.index("requested_model, used_alias = resolve_alias(")
        assert rewrite < src.index("model_name = resolve_model("), \
            "resolve first => the alias 404s"
        assert rewrite < src.index("return await _proxy_basalt("), \
            "dispatch first => wrong backend"
        assert rewrite < src.index("return await _proxy_strata(")
        assert rewrite < src.index("await load_model(model_name)"), \
            "load first => the router gets an unknown name"
        assert rewrite < src.index("cost_tracker.record("), "cost sees the alias"
        # and the canonical name reaches the upstream body re-serialisation
        assert rewrite < src.index('body = json.dumps(body_json).encode()')
        # ONE rewrite, not one per endpoint: /v1/{path} and the catch-all both
        # delegate to proxy_request, which is the only place aliases resolve.
        assert src.count("resolve_alias(") == 1
        module_src = inspect.getsource(scheduler)
        for handler in ("openai_proxy", "generic_proxy"):
            start = module_src.index(f"async def {handler}(")
            delegate = module_src[start:].split("\n\n\n")[0]
            assert "await proxy_request(" in delegate, f"{handler} bypasses the rewrite"
        # No internal consumer may learn the alias: only the boundary does.
        for internal in ("load_model", "_proxy_basalt", "_proxy_strata",
                         "_model_backend", "wait_for_model_loaded", "resolve_model"):
            assert f"def {internal}(" in module_src, f"{internal} disappeared"
            body = module_src.split(f"def {internal}(", 1)[1].split("\n\n\n")[0]
            assert "resolve_alias(" not in body, f"{internal} must stay canonical"


# ---------------------------------------------------------------------------
# 4. Cost attribution and the migration log line
# ---------------------------------------------------------------------------


class TestCostAttribution:
    """The cost record is written under the canonical model, always."""

    def test_router_path_records_canonical_for_an_alias(self, monkeypatch) -> None:
        status, records, _sent = _drive_router_path(monkeypatch, QWEN_ALIAS)
        assert status == 200
        assert len(records) == 1
        assert records[0]["model"] == QWEN_27B
        assert records[0]["input_tokens"] == 2 and records[0]["output_tokens"] == 3

    def test_basalt_path_records_canonical_for_an_alias(self, monkeypatch) -> None:
        status, records, sent = _drive_basalt_path(monkeypatch, FLASH_ALIAS)
        assert status == 200
        assert records[0]["model"] == FLASH_NEXT
        # Basalt's OWN rewrite still wins for the upstream body: the P5 alias
        # must not collide with the engine served-name rewrite.
        assert sent["model"] == BASALT_ENGINE_ID

    def test_raw_names_record_exactly_as_before(self, monkeypatch) -> None:
        _s1, alias_records, _sent = _drive_router_path(monkeypatch, QWEN_ALIAS)
        _s2, raw_records, _sent = _drive_router_path(monkeypatch, QWEN_27B)
        assert alias_records == raw_records

    def test_one_info_line_per_alias_request(self, monkeypatch, caplog) -> None:
        with caplog.at_level(logging.INFO, logger="scheduler"):
            _drive_router_path(monkeypatch, QWEN_ALIAS)
        alias_records = [
            r for r in caplog.records if "[alias]" in r.getMessage()
        ]
        assert len(alias_records) == 1, "exactly one line per aliased request"
        assert alias_records[0].levelno == logging.INFO
        line = alias_records[0].getMessage()
        assert QWEN_ALIAS in line and QWEN_27B in line

    def test_no_alias_line_for_a_raw_name(self, monkeypatch, caplog) -> None:
        with caplog.at_level(logging.INFO, logger="scheduler"):
            _drive_router_path(monkeypatch, QWEN_27B)
        assert _alias_log_lines(caplog) == []


# ---------------------------------------------------------------------------
# 5. Unknown names: unchanged failure, no invented fallback
# ---------------------------------------------------------------------------


class TestUnknownNamesUnchanged:
    """An alias-like near-miss must fail exactly as an unknown name always did."""

    @pytest.mark.parametrize("unknown", ["flash-next2", "flash", "Flash-Next", "gpt-4o"])
    def test_unknown_model_still_404s(self, monkeypatch, unknown: str) -> None:
        _patch_proxy_env(monkeypatch)
        record = AsyncMock()
        monkeypatch.setattr(scheduler, "cost_tracker", Mock(record=record))
        monkeypatch.setattr(scheduler, "_proxy_basalt", _forbidden("_proxy_basalt"))
        monkeypatch.setattr(scheduler, "_proxy_strata", _forbidden("_proxy_strata"))
        monkeypatch.setattr(scheduler, "is_router_alive", _forbidden("is_router_alive"))
        monkeypatch.setattr(scheduler, "load_model", _forbidden("load_model"))

        async def scenario() -> Tuple[int, dict]:
            resp = await scheduler.proxy_request(
                _FakeRequest(json.dumps({"model": unknown, "messages": []}).encode()),
                "v1/chat/completions",
            )
            return resp.status_code, resp.body  # type: ignore[union-attr]

        status, raw = asyncio.run(scenario())
        assert status == 404, "unknown names must not gain a fallback backend"
        payload = json.loads(raw)
        assert payload["error"]["message"].startswith(f"Unknown model '{unknown}'")
        assert record.await_count == 0

    def test_probe_without_model_field_still_400s(self, monkeypatch) -> None:
        """The alias rewrite must sit AFTER the probe guard, not before it."""
        _patch_proxy_env(monkeypatch)
        monkeypatch.setattr(scheduler, "load_model", _forbidden("load_model"))

        async def scenario() -> int:
            resp = await scheduler.proxy_request(
                _FakeRequest(json.dumps({"messages": []}).encode()),
                "v1/chat/completions",
            )
            return resp.status_code  # type: ignore[union-attr]

        assert asyncio.run(scenario()) == 400


# ---------------------------------------------------------------------------
# 6. /v1/models (and the single-model endpoint) during the migration
# ---------------------------------------------------------------------------


class TestModelListing:
    """Both spellings are advertised; only the aliases say what they resolve to."""

    def _entries(self) -> List[dict]:
        payload = asyncio.run(scheduler.openai_models())
        assert payload["object"] == "list"
        return payload["data"]

    def test_lists_canonical_entries_and_aliases(self) -> None:
        ids = [e["id"] for e in self._entries()]
        assert ids == list(scheduler.MODELS) + list(scheduler.ALIASES)
        assert set(scheduler.MODELS) <= set(ids)
        for alias in scheduler.ALIASES:
            assert alias in ids

    def test_canonical_entries_keep_todays_shape(self) -> None:
        for entry in self._entries():
            if entry["id"] in scheduler.MODELS:
                assert set(entry) == {"id", "object", "created", "owned_by"}
                assert entry["object"] == "model"
                assert entry["owned_by"] == "llama-scheduler"

    def test_alias_entries_carry_resolved_model(self) -> None:
        by_id = {e["id"]: e for e in self._entries()}
        for alias, canonical in scheduler.ALIASES.items():
            entry = by_id[alias]
            assert entry["resolved_model"] == canonical
            assert entry["object"] == "model"
            assert entry["owned_by"] == "llama-scheduler"
            assert entry["id"] == alias

    def test_dangling_alias_is_not_advertised(self, monkeypatch) -> None:
        monkeypatch.setattr(
            scheduler, "ALIASES", {**scheduler.ALIASES, "ghost": "Gone-Model-128k"}
        )
        ids = [e["id"] for e in self._entries()]
        assert "ghost" not in ids
        assert ids == list(scheduler.MODELS) + [
            a for a in scheduler.ALIASES if a != "ghost"
        ]

    def test_single_model_endpoint_accepts_an_alias(self) -> None:
        resp = asyncio.run(scheduler.openai_model_info(FLASH_ALIAS))
        assert resp["id"] == FLASH_ALIAS
        assert resp["resolved_model"] == FLASH_NEXT

    def test_single_model_endpoint_raw_name_unchanged(self) -> None:
        resp = asyncio.run(scheduler.openai_model_info(FLASH_NEXT))
        assert resp["id"] == FLASH_NEXT
        assert "resolved_model" not in resp

    def test_single_model_endpoint_unknown_still_404s(self) -> None:
        resp = asyncio.run(scheduler.openai_model_info("flash-next2"))
        assert resp.status_code == 404  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Review follow-ups: /api/show alias resolution + shadowing-alias refusal
# ---------------------------------------------------------------------------


class _FakeShowRequest:
    """Minimal Request stand-in exposing only awaitable json() for api_show."""

    def __init__(self, payload: Any) -> None:
        self._payload = payload

    async def json(self) -> Any:
        return self._payload


class TestApiShowAliasResolution:
    def test_alias_shows_the_canonical_entry(self) -> None:
        resp = asyncio.run(
            scheduler.api_show(_FakeShowRequest({"model": FLASH_ALIAS}))
        )
        assert resp["model_info"]["general.name"] == FLASH_NEXT
        cfg = scheduler.MODELS[FLASH_NEXT]
        assert resp["model_info"]["general.context_length"] == cfg.get(
            "ctx_size", 262144
        )

    def test_raw_canonical_name_unchanged(self) -> None:
        resp = asyncio.run(
            scheduler.api_show(_FakeShowRequest({"model": FLASH_NEXT}))
        )
        assert resp["model_info"]["general.name"] == FLASH_NEXT

    def test_unknown_name_keeps_lenient_fallback(self) -> None:
        # Pre-existing behaviour for non-alias unknowns: no 404, generic info.
        resp = asyncio.run(
            scheduler.api_show(_FakeShowRequest({"model": "ghost-model-x"}))
        )
        assert resp["model_info"]["general.name"] == "ghost-model-x"

    def test_empty_body_falls_back_to_loaded_or_first(self) -> None:
        resp = asyncio.run(scheduler.api_show(_FakeShowRequest({})))
        assert resp["model_info"]["general.name"] in scheduler.MODELS


class TestShadowingAliasIsRefused:
    def test_loader_drops_alias_keyed_like_a_canonical_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        shadow = next(iter(scheduler.MODELS))
        aliases = {**scheduler.ALIASES, shadow: FLASH_NEXT}
        monkeypatch.setattr(
            scheduler, "CONFIG", {**scheduler.CONFIG, "aliases": aliases}
        )
        warnings: List[str] = []
        monkeypatch.setattr(
            scheduler.log, "warning", lambda msg: warnings.append(str(msg))
        )
        result = scheduler._load_aliases()
        assert shadow not in result
        assert all(a in result for a in scheduler.ALIASES)
        assert any("collides" in w for w in warnings)
