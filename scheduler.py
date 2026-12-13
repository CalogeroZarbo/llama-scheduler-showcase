"""
llama-server scheduler (router mode)

Manages model switching via llama-server router mode (--models-preset),
per-request proxy routing, tool-call conversion, cost tracking,
SHA256 integrity checks, rate limiting, and keep-alive model unloading.

Architecture:
  Client -> [Scheduler Proxy (FastAPI)] -> [llama-server router mode]
                |                               |
                +- Cost tracking                +- Model load/unload via API
                +- Schema flattening            +- LRU eviction
                +- Tool-call conversion         +- Speculative decoding
                +- Rate limiting
                +- Token counting
"""

import argparse
import asyncio
import atexit
import concurrent.futures
import functools
import glob
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

import aiohttp
import tiktoken
import uvicorn
import yaml
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

import usage_store  # local module: SQLite usage shadow store (U-01/U-02)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("scheduler")

# Load config
try:
    with open("config.yaml") as f:
        CONFIG = yaml.safe_load(f)
except FileNotFoundError:
    log.critical("[config] config.yaml not found. Please place it in the working directory.")
    sys.exit(1)
except yaml.YAMLError as e:
    log.critical(f"[config] config.yaml is malformed: {e}")
    sys.exit(1)

LLAMA_PORT = 8082
LLAMA_URL = f"http://127.0.0.1:{LLAMA_PORT}"
STARTUP_TIMEOUT = CONFIG["llama_server"]["startup_timeout"]
MODELS = CONFIG["models"]

# ---------------------------------------------------------------------------
# Role aliases (P5)
# ---------------------------------------------------------------------------
# Short client-facing names mapped to canonical model keys. They exist ONLY at
# this API boundary: the router's models.ini preset, the strata:/basalt:
# `models:` lists, load_model()/the GPU handoff, the watchdog and the cost
# tracker all keep speaking the canonical name, so an engine or quant change is
# one line in config.yaml instead of a sweep of the ~9 client configs that
# hardwire the long label. Matching is EXACT (no fuzzy/prefix/case folding):
# an unknown name must fail exactly as it did before aliases existed.
def _load_aliases() -> dict[str, str]:
    """Parse the top-level `aliases:` block, warning about shadows/dangling targets."""
    aliases = {str(k): str(v) for k, v in (CONFIG.get("aliases") or {}).items()}
    for alias in [a for a in aliases if a in MODELS]:
        # An alias keyed like a canonical model would silently redirect every
        # unmigrated client already sending that name (resolve_alias runs
        # before resolve_model). Canonical names are never aliases: refuse it.
        log.warning(
            f"[aliases] '{alias}' collides with a configured model name; "
            f"the alias is ignored, the canonical model keeps the name"
        )
        del aliases[alias]
    for alias, target in aliases.items():
        if target not in MODELS:
            # Config bug, not a request problem: surface it at startup and let
            # such a request hit the normal unknown-model 404 (no fallback).
            log.warning(
                f"[aliases] '{alias}' -> '{target}' is not a configured model; "
                f"requests using '{alias}' will be rejected as unknown"
            )
    return aliases


ALIASES: dict[str, str] = _load_aliases()

# Router config
ROUTER = CONFIG.get("router", {})
ROUTER_ENABLED = ROUTER.get("enabled", True)
ROUTER_MODELS_PRESET = ROUTER.get("models_preset", "models.ini")
ROUTER_MODELS_MAX = ROUTER.get("models_max", 1)
ROUTER_KEEP_ALIVE = ROUTER.get("keep_alive_seconds", 300)
ROUTER_LOAD_TIMEOUT = ROUTER.get("load_timeout", 300)

# Watchdog: detect a wedged model child (no tokens for N seconds while a
# request is in flight) and restart the router. The router's own /health
# stays 200 during a child hang, so the lazy-restart path never fires on its
# own — this is the safety net that replaces the manual restart.
WATCHDOG_ENABLED = ROUTER.get("watchdog_enabled", True)
WATCHDOG_STALL = int(ROUTER.get("watchdog_stall_seconds", 30))
WATCHDOG_GPU_IDLE_THRESHOLD = float(ROUTER.get("watchdog_gpu_idle_threshold", 10))   # % GPU util below which we call it idle
WATCHDOG_GPU_IDLE_SAMPLES = int(ROUTER.get("watchdog_gpu_idle_samples", 3))  # consecutive idle samples required before firing
WATCHDOG_HARD_CAP = int(ROUTER.get("watchdog_hard_cap_seconds", 1800))  # absolute no-token cap regardless of GPU
WATCHDOG_MAX_RESTARTS = int(ROUTER.get("watchdog_max_restarts", 3))
WATCHDOG_COOLDOWN = int(ROUTER.get("watchdog_cooldown_seconds", 60))
WATCHDOG_INTERVAL = 10  # detection poll cadence (seconds)
WATCHDOG_HEALTHY_RESET = 600  # reset restart budget after this much healthy time

# Global flags (set via CLI)
USE_EXPERIMENTAL = False
DEBUG_MODE = False

# State
current_model: Optional[str] = None
llama_proc: Optional[subprocess.Popen] = None  # Router process (started once at startup)
model_lock = asyncio.Lock()
last_request_time: float = 0
active_requests: int = 0
_active_requests_lock = asyncio.Lock()
router_restart_lock = asyncio.Lock()  # serializes router stop+start (proxy lazy-restart + watchdog)
_pending_cost_tasks: set[asyncio.Task] = set()
_model_integrity_cache: dict = {}
_integrity_last_checked: float = 0
# Watchdog: per-request tracking. req_id -> last token/activity time. Each
# in-flight request is watched individually so that at parallel>1 a healthy
# stream cannot mask a wedged sibling (a single global clock would).
_inflight_requests: dict[int, float] = {}
_inflight_lock = asyncio.Lock()
_req_id_counter = 0
_req_id_lock = asyncio.Lock()
_recovery_in_progress: bool = False  # True while the watchdog is restarting the router
_llama_session: Optional[aiohttp.ClientSession] = None

# ---------------------------------------------------------------------------
# Strata backend (S1 dual-backend)
# ---------------------------------------------------------------------------
# Qwen3.8-Flash-Next runs on the Strata engine (faster on the 5090), spawned
# by the scheduler on demand — same lifecycle pattern as the llama.cpp router.
# Only one backend holds the GPU at a time (models_max=1, single 5090): when
# Strata starts it unloads the llama model, and when the 27B fallback loads it
# stops Strata. The venv is baked into the image at /opt/strata-venv (rebuilt,
# NOT a host symlink); the engine binary + data are mounted (docker-compose).
STRATA = CONFIG.get("strata", {})
STRATA_ENABLED = STRATA.get("enabled", False)
STRATA_PYTHON = STRATA.get("python", "/opt/strata-venv/bin/python")
STRATA_SERVER = STRATA.get("server", "/opt/strata/serve/server.py")
STRATA_CONFIG = STRATA.get("config", "/app/strata-container.json")
STRATA_PORT = int(STRATA.get("port", 3999))
STRATA_URL = f"http://127.0.0.1:{STRATA_PORT}"
STRATA_STARTUP_TIMEOUT = int(STRATA.get("startup_timeout", 300))
STRATA_MODELS: set[str] = set(STRATA.get("models", []))

strata_proc: Optional[subprocess.Popen] = None  # Strata server process
strata_lock = asyncio.Lock()  # serializes strata stop+start (proxy + handoff)

# ---------------------------------------------------------------------------
# Basalt backend (P2 dual-backend)
# ---------------------------------------------------------------------------
# Basalt is a Blackwell-only fork of Strata (measured +180-210% decode on this
# rig, 30/10). Same lifecycle as Strata: spawned lazily on the first Flash
# Next request, stopped when the llama fallback needs the GPUs (one backend
# holds them at a time, models_max=1). It serves the SAME model name, and the
# switch is that model entry's `backend:` field in config.yaml — both sections
# stay enabled so a rollback is a flip + recreate with nothing moved.
# The venv is baked into the image at /opt/basalt-venv (P0: the image python
# 3.12 has no numpy/jinja2/pillow/psutil and the host .venv is 3.11, so it is
# not mountable); the engine binary and the model pack are mounted.
BASALT = CONFIG.get("basalt", {})
BASALT_ENABLED = BASALT.get("enabled", False)
BASALT_PYTHON = BASALT.get("python", "/opt/basalt-venv/bin/python")
BASALT_BINARY = BASALT.get("binary", "/opt/basalt/engine/bin/basalt")
BASALT_SOURCE = BASALT.get("source", "/opt/basalt/engine")
BASALT_CONFIG = BASALT.get("config", "/app/basalt-container.json")
BASALT_PORT = int(BASALT.get("port", 3998))
BASALT_URL = f"http://127.0.0.1:{BASALT_PORT}"
BASALT_STARTUP_TIMEOUT = int(BASALT.get("startup_timeout", 2400))
BASALT_MODELS: set[str] = set(BASALT.get("models", []))
# Start circuit breaker ceiling: how many CONSECUTIVE failed starts from the
# request path are tolerated before the breaker opens. 0 disables it (spawn
# forever, the pre-breaker behaviour).
BASALT_MAX_CONSECUTIVE_START_FAILURES = int(
    BASALT.get("max_consecutive_start_failures", 5)
)
# Crash forensics: engine.log is append-mode and lives in the engine's version
# cache, so the next start (or the next crash) keeps writing to the same file
# and a post-mortem can no longer tell which run produced what. Copying it
# aside at the moment we DETECT a death is the only artifact tied to that
# death. Best-effort by design — see _quarantine_basalt_crash_logs().
BASALT_CRASHLOG_DIR = BASALT.get("crash_log_quarantine_dir", "/app/crash-quarantine")
BASALT_ENGINE_LOG_GLOB = BASALT.get(
    "engine_log_glob", "/root/.cache/basalt/*/engine.log"
)
BASALT_CRASHLOG_KEEP = 20  # quarantine files kept, oldest-by-mtime pruned first
# Consecutive monitor polls with a live server and no model in /v1/models
# before we call the engine dead (a live reload also answers empty once).
BASALT_EMPTY_MODELS_STRIKES = 2

basalt_proc: Optional[subprocess.Popen] = None  # Basalt launcher/server process
basalt_lock = asyncio.Lock()  # serializes basalt stop+start (proxy + handoff)
# ---------------------------------------------------------------------------
# Basalt start circuit breaker
# ---------------------------------------------------------------------------
# The incident this closes out: Basalt dies for a STRUCTURAL reason (a
# stray wrapper holding port 3998, GPU contention) -> every request that finds
# it down runs the whole cleanup+spawn+wait sequence (start_basalt() even
# retries internally) -> OWUI/Hermes retry on the 503 -> the scheduler
# spawn-loops on the cards with no ceiling. The monitor from 1adf3ab makes the
# dead state visible and cleans it up, but it never STARTS anything, so it
# cannot bound that loop either. So: after
# basalt.max_consecutive_start_failures consecutive failed starts the circuit
# OPENS and a request for a Basalt-backed model is refused without any spawn
# attempt and without any GPU handoff, until an admin clears the counter
# (POST /admin/basalt/reset). Resets are free: any successful start closes it.
# Mutations run under basalt_circuit_lock — its OWN small asyncio.Lock, in the
# style of _inflight_lock/_req_id_lock, and NOT basalt_lock: that one is held
# across a ~40 min cold load, and reading or clearing the breaker must never
# queue behind a load (or behind /admin/basalt/reset).
basalt_start_failures_consecutive: int = 0
basalt_start_last_error: Optional[str] = None  # str() of the failure that counted
basalt_circuit_lock = asyncio.Lock()
# Anti-storm for the refusal log: same idea as basalt_monitor()'s
# 3-events-in-60s budget — the line an operator needs ONCE, not once per
# retrying client — the OWUI/Hermes retry storm is exactly what to mute.
BASALT_CIRCUIT_LOG_INTERVAL = 60  # seconds between repeated "refusing start" lines
_basalt_circuit_last_log = 0.0
# Watchdog: the in-flight req_ids that belong to a Basalt request, so a wedge
# on the MoE backend recovers Basalt instead of the llama.cpp router. Mutated
# under _inflight_lock together with the tracking dict itself.
_basalt_req_ids: set[int] = set()
# Basalt ignores SIGTERM (verified 30/10): stop = SIGKILL the process group,
# then make sure the port is really released before anything reloads the GPU.
BASALT_PORT_FREE_TIMEOUT = 60  # seconds to wait for the port after SIGKILL
BASALT_PORT_FREE_POLL = 2  # seconds between port checks

# ---------------------------------------------------------------------------
# GPU-quiescence gate (handoff fix, 31/10)
# ---------------------------------------------------------------------------
# What the 31/10 logs showed: request for the 27B -> stop_basalt() SIGKILLs the
# Basalt process group -> port 3998 closes in 33 ms -> the router spawns the
# 27B instance ~400 ms later -> it dies in 1 s with status 1, because the CUDA
# contexts of a SIGKILLed process are destroyed ASYNCHRONOUSLY in the driver:
# ~26 GiB was still nominally Basalt's when the new instance initialized.
# With Strata it never happened: SIGTERM was handled, so the release was
# synchronous. A closed port is therefore NOT "GPU free" — the only signals
# that mean that are (a) the driver no longer lists our killed PIDs as
# compute-apps, or (b) per-GPU memory.used back down to what everything NOT
# owned by us used at startup.
# PID mode is primary (exact, and it never looks at anybody else's VRAM: a
# pinned rewriter or any third-party GPU process can't delay or be delayed by
# it). VRAM-vs-baseline is the fallback for the case where nvidia-smi reports
# PIDs from a different namespace than ours. Never a hard gate: on timeout we
# log and proceed anyway — worst case is today's behaviour (one failed load),
# not a deadlock.
GPU_QUIESCENCE_TIMEOUT = int(BASALT.get("gpu_quiescence_timeout", 90))  # seconds
GPU_QUIESCENCE_POLL = 2  # seconds between polls (one nvidia-smi call each)
GPU_QUIESCENCE_MARGIN_MIB = 2048  # fallback mode: accepted overshoot above baseline
GPU_QUIESCENCE_MAX_POLL_FAILURES = 3  # consecutive failed polls -> proceed
NVIDIA_SMI_TIMEOUT = 10  # seconds for every nvidia-smi invocation

_foreign_vram_mib: dict[int, int] = {}  # gpu index -> MiB used by others at startup
_gpu_gate_enabled: bool = True  # cleared when nvidia-smi is unusable at startup
_gpu_pid_ns_mismatch: bool = False  # driver PIDs never match ours -> baseline mode
_basalt_killed_pids: set[int] = set()  # last stop_basalt() kill set, read by the gate


# ---------------------------------------------------------------------------
# Rate Limiter (#4: No rate limiting)
# ---------------------------------------------------------------------------

# Default limits (overridable via config.yaml)
_rate_limit_cfg = CONFIG.get("rate_limit", {})
RATE_LIMIT_PER_MINUTE = _rate_limit_cfg.get("requests_per_minute", 600)
RATE_LIMIT_CONCURRENT = _rate_limit_cfg.get("max_concurrent", 100)


class RateLimiter:
    """Sliding-window rate limiter per client IP.

    Tracks request timestamps and concurrent request counts per IP.
    Returns 429 Too Many Requests when limits are exceeded.
    """

    def __init__(self, requests_per_minute: int, max_concurrent: int):
        self.requests_per_minute = requests_per_minute
        self.max_concurrent = max_concurrent
        self._timestamps: dict[str, list[float]] = {}  # ip -> [timestamps]
        self._concurrent: dict[str, int] = {}  # ip -> count
        self._lock = asyncio.Lock()

    async def acquire(self, client_ip: str) -> tuple[bool, str, int]:
        """Try to acquire a rate limit slot.

        Returns:
            (allowed, message, retry_after) - If not allowed, message explains why
            and retry_after is the seconds to wait. 0 if allowed.
        """
        async with self._lock:
            now = time.time()
            window_start = now - 60  # 60-second sliding window

            # Clean old timestamps
            if client_ip in self._timestamps:
                self._timestamps[client_ip] = [
                    t for t in self._timestamps[client_ip] if t > window_start
                ]
            else:
                self._timestamps[client_ip] = []

            # Check rate limit
            if len(self._timestamps[client_ip]) >= self.requests_per_minute:
                oldest = min(self._timestamps[client_ip])
                retry_after = int(oldest + 60 - now) + 1
                return False, f"Rate limit exceeded. Retry after {retry_after}s.", retry_after

            # Check concurrent limit
            concurrent = self._concurrent.get(client_ip, 0)
            if concurrent >= self.max_concurrent:
                return False, f"Too many concurrent requests ({self.max_concurrent} max).", 1

            # Acquire slot
            self._timestamps[client_ip].append(now)
            self._concurrent[client_ip] = concurrent + 1
            return True, "", 0

    async def release(self, client_ip: str) -> None:
        """Release a rate limit slot after request completes."""
        async with self._lock:
            if client_ip in self._concurrent:
                self._concurrent[client_ip] = max(0, self._concurrent[client_ip] - 1)


rate_limiter = RateLimiter(RATE_LIMIT_PER_MINUTE, RATE_LIMIT_CONCURRENT)


# ---------------------------------------------------------------------------
# CostTracker
# ---------------------------------------------------------------------------
# Pricing: $3 per 1M input tokens, $15 per 1M output tokens
INPUT_PRICE_PER_1M = 3.0
OUTPUT_PRICE_PER_1M = 15.0

# Path inside the mounted open-webui volume
COSTS_FILE_PATH = os.environ.get("COSTS_FILE_PATH", "/openwebui-data/costs_total.json")

# ---------------------------------------------------------------------------
# SQLite shadow store (U-02)
# ---------------------------------------------------------------------------
# Dual-write mirror of every costs_total.json record into usage.sqlite
# (source='live'). STRICTLY shadow: the JSON file stays authoritative and a
# SQLite failure is downgraded to a WARNING — the scheduler must never break
# because of the shadow store. Both env vars are re-read at call time (same
# pattern as usage_store.usage_sqlite_path) so tests and ops can flip without
# re-import tricks; production compose does NOT set them until U-03's GO.
#   USAGE_SQLITE_DUAL_WRITE — explicit enable flag, default OFF ("" / false)
#   USAGE_SQLITE_PATH       — DB file path (U-01); empty = store disabled
_TRUE_VALUES = ("1", "true", "yes", "on")

# Dedicated single-thread executor for shadow writes (review finding 3):
# keeps them OFF the default asyncio to_thread pool (shared with sha256,
# file copies, strata waits) and serialises inserts against a contended DB.
# Created lazily on first use so a flag-OFF process pays nothing (no thread,
# no atexit shutdown hook is registered until the feature is actually on).
_usage_shadow_executor = None
_usage_shadow_executor_lock = threading.Lock()


def _get_usage_shadow_executor() -> concurrent.futures.ThreadPoolExecutor:
    global _usage_shadow_executor
    with _usage_shadow_executor_lock:
        if _usage_shadow_executor is None:
            _usage_shadow_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="usage-shadow"
            )
            atexit.register(_usage_shadow_executor.shutdown, wait=False)
        return _usage_shadow_executor


def _usage_shadow_flag() -> bool:
    """USAGE_SQLITE_DUAL_WRITE parsed as a lenient boolean (default OFF)."""
    return os.environ.get("USAGE_SQLITE_DUAL_WRITE", "").strip().lower() in _TRUE_VALUES


def _usage_shadow_enabled() -> bool:
    """Dual-write is ON only with an explicit flag AND a configured path.

    Flag ON with empty path is a misconfiguration: warn once per call site
    would spam the log, so we log at startup (see _usage_shadow_startup_check).
    """
    return _usage_shadow_flag() and bool(usage_store.usage_sqlite_path())


def _usage_shadow_startup_check() -> None:
    """Fail-fast PROBE of the shadow store at startup — never fatal.

    Surfaces a misconfigured path/permissions in the startup log instead of
    only in per-request warnings. Any failure just disables the feature for
    this run (JSON-only mode continues).
    """
    if not _usage_shadow_enabled():
        if _usage_shadow_flag():
            log.warning(
                "[cost_tracker] USAGE_SQLITE_DUAL_WRITE is set but "
                "USAGE_SQLITE_PATH is empty — shadow store stays OFF "
                "(JSON-only mode)."
            )
        return
    path = usage_store.usage_sqlite_path()
    try:
        conn = usage_store.open_usage_db(path)
        applied = usage_store.apply_migrations(conn)
        conn.close()
        log.info(
            f"[cost_tracker] usage shadow store ENABLED path={path} "
            f"(migrations applied: {applied}, source='live')"
        )
    except Exception as e:
        log.warning(
            f"[cost_tracker] usage shadow store ENABLED but NOT usable at "
            f"startup (path={path}): {e} — writes will retry per record and "
            f"only log warnings; JSON stays authoritative."
        )


_usage_shadow_startup_check()


class CostTracker:
    """Per-request cost tracker — reads from disk, modifies, writes back atomically.

    No in-memory state is kept between calls, so the file on disk is always
    the single source of truth and cannot drift or be lost on restart.

    File format (matches existing OpenWebUI reconciliation format):
    {
      "user_email@example.com": [
        {
          "model": "...",
          "timestamp": "2026-05-06T15:19:17.000000",
          "input_tokens": 17,
          "output_tokens": 223,
          "total_cost": "0.00000000"
        }
      ]
    }
    """

    def __init__(self):
        self._lock = asyncio.Lock()

    def _read(self) -> dict:
        """Synchronously read the costs file from disk."""
        if not os.path.exists(COSTS_FILE_PATH):
            return {}
        try:
            with open(COSTS_FILE_PATH, "r") as f:
                return json.load(f)
        except Exception as e:
            log.error(f"[cost_tracker] Failed to read {COSTS_FILE_PATH}: {e}")
            return {}

    def _write(self, data: dict) -> None:
        """Atomically write data to disk via tmp file + os.replace."""
        dir_name = os.path.dirname(COSTS_FILE_PATH)
        os.makedirs(dir_name, exist_ok=True)
        tmp_path = COSTS_FILE_PATH + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(data, f, indent=4)
        os.replace(tmp_path, COSTS_FILE_PATH)

    def _shadow_write(self, user: str, entry: dict) -> None:
        """Mirror one cost entry into the SQLite shadow store (U-02).

        Called only after the JSON write succeeded, under the tracker lock
        (serialises inserts). NEVER raises: any failure is a WARNING and the
        next record retries from scratch. Connection is opened per write (per
        ticket U-02) which keeps this thread-safe with asyncio.to_thread and
        self-healing: a deleted/replaced DB file is re-created on the next
        record without any cached-handle invalidation logic.

        JSON stays the authoritative record for OpenWebUI reconciliation;
        usage.sqlite is a shadow feed for U-03/U-05 (source='live').
        """
        if not _usage_shadow_enabled():
            return
        path = usage_store.usage_sqlite_path()
        conn = None
        try:
            conn = usage_store.open_usage_db(
                path, busy_timeout_ms=usage_store.SHADOW_BUSY_TIMEOUT_MS
            )
            usage_store.apply_migrations(conn)
            usage_store.insert_json_entry(conn, user, entry, source="live")
        except Exception as e:
            log.warning(
                f"[cost_tracker] usage shadow write failed (JSON "
                f"authoritative, path={path}): {e}"
            )
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    async def record(
        self,
        *,
        model: str,
        input_tokens: int,
        output_tokens: int,
        user: str = "anonymous",
    ) -> None:
        """Record a single API call — read, modify, write atomically under lock."""
        input_tokens = int(input_tokens)
        output_tokens = int(output_tokens)

        cost = (
            input_tokens * INPUT_PRICE_PER_1M + output_tokens * OUTPUT_PRICE_PER_1M
        ) / 1_000_000
        entry = {
            "model": model,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f"),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_cost": f"{cost:.8f}",
        }

        async with self._lock:
            data = await asyncio.to_thread(self._read)
            data.setdefault(user, []).append(entry)
            await asyncio.to_thread(self._write, data)
            # U-02: JSON written first and authoritative. Gate the flag BEFORE
            # dispatching (review finding 2): flag OFF pays zero thread hops,
            # not even a to_thread call. The shadow write runs on its own
            # single-thread executor (finding 3) and NEVER raises — failures
            # are WARNINGs inside _shadow_write; the await itself is wrapped
            # too so the shadow feed can never fail record().
            if _usage_shadow_enabled():
                loop = asyncio.get_running_loop()
                try:
                    await loop.run_in_executor(
                        _get_usage_shadow_executor(),
                        functools.partial(self._shadow_write, user, entry),
                    )
                except Exception as e:  # defensive: executor submit/other
                    log.warning(f"[cost_tracker] usage shadow dispatch failed: {e}")
            log.info(
                f"[cost_tracker] {user} | {model} | "
                f"in={input_tokens} out={output_tokens} | cost=${cost:.8f}"
            )

    async def get_summary(self) -> dict:
        """Return aggregated cost summary — reads fresh from disk under lock."""
        async with self._lock:
            data = await asyncio.to_thread(self._read)

        total_cost = 0.0
        total_input = 0
        total_output = 0
        total_calls = 0
        by_user: dict = {}

        for user, calls in data.items():
            user_cost = 0.0
            user_input = 0
            user_output = 0
            for c in calls:
                user_cost += float(c.get("total_cost", 0))
                user_input += c.get("input_tokens", 0)
                user_output += c.get("output_tokens", 0)
            total_cost += user_cost
            total_input += user_input
            total_output += user_output
            total_calls += len(calls)
            by_user[user] = {
                "total_cost_usd": f"{user_cost:.8f}",
                "total_input_tokens": user_input,
                "total_output_tokens": user_output,
                "total_calls": len(calls),
            }

        return {
            "total_cost_usd": f"{total_cost:.8f}",
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_calls": total_calls,
            "calls_by_user": by_user,
        }

    async def get_recent(self, limit: int = 50) -> dict:
        """Return the most recent N call records — reads fresh from disk."""
        async with self._lock:
            data = await asyncio.to_thread(self._read)

        all_calls: list = []
        for user, calls in data.items():
            for c in calls:
                all_calls.append({**c, "user": user})
        all_calls.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        return {
            "calls": all_calls[:limit],
            "total_count": len(all_calls),
        }


# Global cost tracker instance
cost_tracker = CostTracker()


# ---------------------------------------------------------------------------
# JSON Schema $ref flattening
# ---------------------------------------------------------------------------


def _count_refs(obj: dict | list) -> int:
    """Count all $ref occurrences in a JSON schema object tree."""
    count = 0
    if isinstance(obj, dict):
        if "$ref" in obj:
            count += 1
        for v in obj.values():
            count += _count_refs(v)
    elif isinstance(obj, list):
        for item in obj:
            count += _count_refs(item)
    return count


def _find_circular_definitions(definitions: dict) -> set[str]:
    """Find definitions that participate in circular reference chains.

    Uses DFS to detect which definition names are part of cycles.
    A definition is "circular" if resolving it eventually references itself.

    Args:
        definitions: Mapping of definition names to schema objects.

    Returns:
        Set of definition names that participate in circular references.
    """
    circular: set[str] = set()

    def _get_refs(obj) -> set[str]:
        """Extract all definition names referenced by $ref in this object tree."""
        refs: set[str] = set()
        if isinstance(obj, dict):
            ref = obj.get("$ref")
            if ref and isinstance(ref, str):
                ref_name = (
                    ref.lstrip("#/")
                    .replace("$defs/", "")
                    .replace("$definitions/", "")
                    .replace("definitions/", "")
                )
                if ref_name in definitions:
                    refs.add(ref_name)
            for v in obj.values():
                refs.update(_get_refs(v))
        elif isinstance(obj, list):
            for item in obj:
                refs.update(_get_refs(item))
        return refs

    # For each definition, do a DFS and see if we can reach it again
    for def_name in definitions:
        visited: set[str] = set()
        stack = list(_get_refs(definitions.get(def_name, {})))
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            if current == def_name:
                circular.add(def_name)
                break
            if current in definitions:
                for ref in _get_refs(definitions[current]):
                    if ref not in visited:
                        stack.append(ref)

    return circular


def _flatten_tool_schemas(body: dict, model_name: str = "") -> dict:
    """Inline $defs/$ref in tool parameter schemas.

    llama-server's grok parser cannot resolve $ref pointers in complex
    JSON schemas (e.g., Notion MCP tools with $defs). This function
    inlines the definitions and strips all $ref pointers so the schemas
    become flat and parseable.

    Strategy:
    1. Detect which definitions participate in circular reference chains
    2. For circular definitions: strip $ref (cannot safely inline)
    3. For non-circular definitions: inline the definition content
    4. For mixed $ref (where $ref coexists with other properties): strip $ref only

    Args:
        body: The request body dictionary (modified in-place).
        model_name: Optional model key from config.yaml to apply per-model schema settings.

    Returns:
        The modified body dictionary.
    """
    # Read per-model schema config (defaults: strip_metadata=false, aggressive=false)
    model_config = MODELS.get(model_name, {})
    schema_config = model_config.get("schema", {})
    strip_metadata = schema_config.get("strip_metadata", False)
    aggressive = schema_config.get("aggressive", False)
    tools = body.get("tools")
    if not tools:
        return body

    log.debug(f"[proxy] received {len(tools)} tools, checking for $defs/$ref")

    for tool in tools:
        func = tool.get("function", {})
        params = func.get("parameters")
        if not params or not isinstance(params, dict):
            log.debug(
                f"[proxy] tool '{func.get('name', 'unknown')}' has no parameters dict, skipping"
            )
            continue

        # Collect definitions from $defs or $definitions
        definitions = params.get("$defs", params.get("$definitions", {}))

        # Count $ref occurrences in the entire params tree
        ref_count = _count_refs(params)
        log.debug(
            f"[proxy] tool '{func.get('name', 'unknown')}': $defs={len(definitions)}, $ref count={ref_count}"
        )

        if not definitions and ref_count == 0:
            continue

        log.info(
            "[proxy] flattening tool schema '%s' with %d definitions and %d $ref occurrences",
            func.get("name", "unknown"),
            len(definitions),
            ref_count,
        )

        # Detect circular definitions
        circular_defs = _find_circular_definitions(definitions)
        if circular_defs:
            log.debug("[proxy] circular definitions detected: %s", circular_defs)

        # Remove the definitions block
        params.pop("$defs", None)
        params.pop("$definitions", None)

        # Recursively strip/resolve $ref pointers
        _strip_refs(
            params,
            depth=0,
            max_depth=15,
            strip_metadata=strip_metadata,
            aggressive=aggressive,
        )

    return body


# Fields removed by strip_metadata (~20-30% size reduction)
_METADATA_FIELDS = {
    "description",
    "title",
    "examples",
    "default",
    "format",
    "$comment",
    "readOnly",
    "writeOnly",
}

# Additional fields removed in aggressive mode (~60% total reduction)
_AGGRESSIVE_FIELDS = {
    "enum",
    "const",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "pattern",
    "multipleOf",
    "minItems",
    "maxItems",
    "uniqueItems",
    "minProperties",
    "maxProperties",
}


def _strip_refs(
    obj: dict | list,
    depth: int,
    max_depth: int,
    *,
    strip_metadata: bool = False,
    aggressive: bool = False,
):
    """Recursively strip $ref/$dynamicRef pointers and optionally simplify schema metadata.

    Strategy:
    1. Always strip $ref/$dynamicRef (required for grok parser compatibility)
    2. If strip_metadata: remove non-functional metadata fields (~20-30% reduction)
    3. If aggressive: also remove constraint fields (~60% total reduction)

    Args:
        obj: The schema object (dict or list) to process in-place.
        depth: Current recursion depth.
        max_depth: Maximum recursion depth to prevent stack overflow.
        strip_metadata: Remove description, title, examples, default, format, etc.
        aggressive: Also remove constraint fields (enum, min/max, pattern, etc.) and flatten bare objects.
    """
    if depth > max_depth:
        return

    if isinstance(obj, dict):
        # Always strip $ref and $dynamicRef — never inline
        obj.pop("$ref", None)
        obj.pop("$dynamicRef", None)

        # Strip metadata fields when enabled
        if strip_metadata:
            for field in _METADATA_FIELDS:
                obj.pop(field, None)
            # Remove additionalProperties: true (redundant)
            if obj.get("additionalProperties") is True:
                obj.pop("additionalProperties", None)

        # Aggressive stripping: remove constraints and flatten bare objects
        if aggressive:
            for field in _AGGRESSIVE_FIELDS:
                obj.pop(field, None)
            # Replace bare {"type": "object"} with {"type": "string"} to flatten nesting
            if (
                obj.get("type") == "object"
                and not obj.get("properties")
                and not obj.get("required")
            ):
                obj["type"] = "string"

        # Recurse into children
        for key, value in list(obj.items()):
            _strip_refs(
                value,
                depth + 1,
                max_depth,
                strip_metadata=strip_metadata,
                aggressive=aggressive,
            )

    elif isinstance(obj, list):
        for item in obj:
            _strip_refs(
                item,
                depth + 1,
                max_depth,
                strip_metadata=strip_metadata,
                aggressive=aggressive,
            )


def _inject_usage(response_json: dict, input_tokens: int, output_tokens: int) -> dict:
    """Inject token usage into the response.

    Appends Pi-compatible fields (input_tokens, output_tokens) alongside
    the standard OpenAI fields (prompt_tokens, completion_tokens, total_tokens)
    that llama-server already returns. This is purely additive — no existing
    fields are removed, so standard OpenAI clients remain unaffected.

    Args:
        response_json: The response dict (modified in-place).
        input_tokens: Input token count from tiktoken.
        output_tokens: Output token count from tiktoken.

    Returns:
        The modified response dict.
    """
    if "usage" not in response_json:
        response_json["usage"] = {}
    usage = response_json["usage"]

    # (#3) Always set usage from tiktoken counts — ensures accuracy even when
    # convert_tool_calls autoparser fallback injects hardcoded zeros
    usage["prompt_tokens"] = input_tokens
    usage["completion_tokens"] = output_tokens
    usage["total_tokens"] = input_tokens + output_tokens

    # Pi-compatible fields (openai-completions API compat layer)
    # Pi SDK expects: usage.input, usage.output, usage.totalTokens, usage.cacheRead, usage.cacheWrite
    usage["input"] = input_tokens
    usage["output"] = output_tokens
    usage["totalTokens"] = input_tokens + output_tokens
    usage["cacheRead"] = 0
    usage["cacheWrite"] = 0
    return response_json


def convert_tool_calls(response_json: dict) -> dict:
    """
    Convert Qwen3's thinking XML to OpenAI tool_calls JSON.
    Handles two cases:
    1. XML in choices[0].message.content (normal case)
    2. XML in error.message (llama-server autoparser crash case)
    """

    def extract_tool_calls(content: str):
        pattern = r"\u2425\s*<function=([\w-]+)>(.*?)</function>\s*\u2424"
        matches = re.findall(pattern, content, re.DOTALL)
        if not matches:
            return None

        tool_calls = []
        for i, (func_name, params_str) in enumerate(matches):
            params = {}
            param_pattern = r"<parameter=(\w+)>\s*(.*?)\s*</parameter>"
            for param_name, param_value in re.findall(
                param_pattern, params_str, re.DOTALL
            ):
                try:
                    params[param_name] = json.loads(param_value.strip())
                except Exception:
                    params[param_name] = param_value.strip()
            tool_calls.append(
                {
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {
                        "name": func_name,
                        "arguments": json.dumps(params),
                    },
                }
            )
        return tool_calls

    try:
        # Case 1: llama-server autoparser crashed — XML is in error.message
        error = response_json.get("error", {})
        if error and "\u2425" in error.get("message", ""):
            log.info(
                "[tool_call_convert] Intercepting llama-server autoparser crash, extracting XML from error"
            )
            tool_calls = extract_tool_calls(error["message"])
            if tool_calls:
                return {
                    "id": "chatcmpl-toolcall",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": response_json.get("model", ""),
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": tool_calls,
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                    },
                }

        # Case 2: XML in choices[0].message.content (normal case)
        choices = response_json.get("choices", [])
        for choice in choices:
            message = choice.get("message", {})
            content = message.get("content", "") or ""
            tool_calls = extract_tool_calls(content)
            if tool_calls:
                clean_content = re.sub(
                    r"\u2425.*?\u2424", "", content, flags=re.DOTALL
                ).strip()
                message["content"] = clean_content or None
                message["tool_calls"] = tool_calls
                choice["finish_reason"] = "tool_calls"

    except Exception as e:
        log.error(f"[tool_call_convert] Error: {e}")
        # Mark the response so callers know conversion failed
        response_json.setdefault("_tool_call_conversion_failed", True)

    return response_json


# ---------------------------------------------------------------------------
# SHA256 Integrity Checks
# ---------------------------------------------------------------------------


def compute_sha256(filepath: str) -> str:
    """Compute SHA256 of a file using streaming reads (handles large GGUFs).

    Args:
        filepath: Path to the file to hash.

    Returns:
        Hex digest string of the SHA256 hash.

    Raises:
        FileNotFoundError: If filepath does not exist.
    """
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def _check_file_integrity(
    filepath: str | None,
    expected_sha256: str | None,
    label: str,
) -> dict:
    """Check a single file's SHA256 against an expected value.

    Args:
        filepath: Path to the file.
        expected_sha256: Expected SHA256 hash.
        label: Human-readable label for logging.

    Returns:
        Dict with match status and expected/actual hashes.
    """
    if not filepath or not expected_sha256:
        return {"match": True, "expected": None, "actual": None, "skipped": True}
    if not os.path.exists(filepath):
        return {"match": False, "expected": expected_sha256, "actual": None, "skipped": False}
    actual = compute_sha256(filepath)
    return {"match": actual == expected_sha256, "expected": expected_sha256, "actual": actual, "skipped": False}


def _add_unique_file(unique_files: dict[str, str], filepath: str | None, label: str):
    """Add a file path to the unique files dict if it exists and is a file."""
    if filepath and os.path.isfile(filepath):
        if filepath not in unique_files:
            unique_files[filepath] = label


def _get_speculative_draft_cfg(model_cfg: dict) -> dict:
    """Get draft model config from the new speculative.dflash format.

    Supports both the new unified format:
      speculative:
        mtp_heads: true
        dflash:
          draft_model: ...
    And the legacy format:
      speculative:
        type: dflash
        dflash:
          draft_model: ...

    Args:
        model_cfg: Model configuration dictionary from config.yaml.

    Returns:
        Dictionary containing draft model configuration, or empty dict if none.
    """
    spec_cfg = model_cfg.get("speculative", {})
    dflash = spec_cfg.get("dflash", {})
    # New unified format: speculative.dflash is a dict with draft_model
    if isinstance(dflash, dict) and dflash.get("draft_model"):
        return dflash
    # Legacy format: speculative.type == "dflash"
    if spec_cfg.get("type") == "dflash" and isinstance(dflash, dict):
        return dflash
    # Legacy top-level dflash.enabled format
    top_dflash = model_cfg.get("dflash", {})
    if isinstance(top_dflash, dict) and top_dflash.get("enabled", False):
        return top_dflash
    return {}


async def _check_and_recover_with_cache(model_name: str, hash_cache: dict[str, str]) -> dict:
    """Check model integrity using pre-computed hash cache, recover if needed."""
    model_cfg = MODELS.get(model_name, {})
    if not model_cfg:
        return {"ok": False, "checks": {}}

    checks = {}
    recovery_needed = []

    # Check main model
    path = model_cfg.get("path")
    expected_sha = model_cfg.get("sha256")
    if path and expected_sha:
        actual = hash_cache.get(path)
        if actual:
            checks["main"] = {"match": actual == expected_sha, "expected": expected_sha, "actual": actual, "skipped": False}
            if actual != expected_sha:
                recovery_needed.append(("main", path, model_cfg.get("hf_repo")))
        else:
            checks["main"] = {"match": False, "expected": expected_sha, "actual": "<missing>", "skipped": False}
            recovery_needed.append(("main", path, model_cfg.get("hf_repo")))
    else:
        checks["main"] = {"match": True, "expected": None, "actual": None, "skipped": True}

    # Check draft model
    draft_cfg = _get_speculative_draft_cfg(model_cfg)
    draft_path = draft_cfg.get("draft_model")
    draft_sha = draft_cfg.get("draft_sha256")
    if draft_path and draft_sha:
        actual = hash_cache.get(draft_path)
        if actual:
            checks["draft"] = {"match": actual == draft_sha, "expected": draft_sha, "actual": actual, "skipped": False}
            if actual != draft_sha:
                recovery_needed.append(("draft", draft_path, draft_cfg.get("draft_hf_repo")))
        else:
            checks["draft"] = {"match": False, "expected": draft_sha, "actual": "<missing>", "skipped": False}
            recovery_needed.append(("draft", draft_path, draft_cfg.get("draft_hf_repo")))
    else:
        checks["draft"] = {"match": True, "expected": None, "actual": None, "skipped": True}

    # Check mmproj
    mmproj_path = model_cfg.get("mmproj")
    mmproj_sha = model_cfg.get("mmproj_sha256")
    if mmproj_path and mmproj_sha:
        actual = hash_cache.get(mmproj_path)
        if actual:
            checks["mmproj"] = {"match": actual == mmproj_sha, "expected": mmproj_sha, "actual": actual, "skipped": False}
            if actual != mmproj_sha:
                recovery_needed.append(("mmproj", mmproj_path, model_cfg.get("mmproj_hf_repo")))
        else:
            checks["mmproj"] = {"match": False, "expected": mmproj_sha, "actual": "<missing>", "skipped": False}
            recovery_needed.append(("mmproj", mmproj_path, model_cfg.get("mmproj_hf_repo")))
    else:
        checks["mmproj"] = {"match": True, "expected": None, "actual": None, "skipped": True}

    # Recover MISSING files only. A mismatched file (present but different hash)
    # is WARN-only: never redownload over an existing file, to avoid clobbering a
    # legitimately different or in-progress file (e.g. mid-transfer, local edit).
    for label, filepath, hf_repo in recovery_needed:
        if filepath in hash_cache:
            log.warning(
                f"[sha256] MISMATCH (no auto-redownload) {label}: "
                f"expected={checks[label]['expected'][:12]}… "
                f"actual={checks[label]['actual'][:12]}… "
                f"keeping file as-is: {filepath}"
            )
            continue
        if not hf_repo:
            log.error(f"[sha256] Cannot redownload {label}: no hf_repo in config")
            continue
        log.warning(f"[sha256] File missing, redownloading {label} from {hf_repo} -> {filepath}")
        ok = await asyncio.to_thread(_redownload_file, filepath, hf_repo)
        if ok:
            log.info(f"[sha256] Redownload complete for {label}")
            # Re-hash after recovery
            hash_cache[filepath] = await asyncio.to_thread(compute_sha256, filepath)
            # Update check result
            expected = checks[label]["expected"]
            actual = hash_cache[filepath]
            checks[label] = {"match": actual == expected, "expected": expected, "actual": actual, "skipped": False}
        else:
            log.error(f"[sha256] Redownload FAILED for {label}")

    passed = sum(1 for c in checks.values() if c["match"])
    total = sum(1 for c in checks.values() if not c["skipped"])
    ok = all(c["match"] for c in checks.values() if not c["skipped"])

    return {"ok": ok, "checks": checks, "passed": passed, "total": total}


def verify_model_integrity(model_name: str) -> dict:
    """Verify SHA256 integrity of all files for a model.

    Args:
        model_name: Key in config.yaml models section.

    Returns:
        Dict with overall ok status and per-file check results.
    """
    model_cfg = MODELS.get(model_name, {})
    if not model_cfg:
        return {"ok": False, "checks": {}}

    checks = {
        "main": _check_file_integrity(
            model_cfg.get("path"),
            model_cfg.get("sha256"),
            "main",
        ),
        "draft": _check_file_integrity(
            model_cfg.get("speculative", {}).get("dflash", {}).get("draft_model"),
            model_cfg.get("speculative", {}).get("dflash", {}).get("draft_sha256"),
            "dflash draft",
        ),
        "mmproj": _check_file_integrity(
            model_cfg.get("mmproj"),
            model_cfg.get("mmproj_sha256"),
            "mmproj",
        ),
    }

    passed = sum(1 for c in checks.values() if c["match"])
    total = sum(1 for c in checks.values() if not c["skipped"])
    ok = all(c["match"] for c in checks.values() if not c["skipped"])

    return {"ok": ok, "checks": checks, "passed": passed, "total": total}


def _redownload_file(filepath: str, hf_repo: str) -> bool:
    """Redownload a single file from HuggingFace using huggingface_hub.

    Args:
        filepath: Local path to save the file.
        hf_repo: HuggingFace repo (e.g. unsloth/Qwen3.6-27B-GGUF).

    Returns:
        True if download succeeded and file exists.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        log.warning("[sha256] huggingface_hub not installed - cannot redownload files. Install with: pip install huggingface_hub")
        return False

    filename = os.path.basename(filepath)
    parent_dir = os.path.dirname(filepath)
    os.makedirs(parent_dir, exist_ok=True)

    try:
        force = os.path.exists(filepath)
        downloaded = hf_hub_download(
            hf_repo, filename, local_dir=parent_dir, force_download=force
        )
        return os.path.exists(downloaded)
    except Exception as e:
        log.error(f"[sha256] Redownload failed for {filename} from {hf_repo}: {e}")
        return False


async def _check_model_integrity_async(model_name: str):
    """Non-blocking integrity check for a single model, runs in background."""
    global _model_integrity_cache, _integrity_last_checked
    try:
        model_cfg = MODELS.get(model_name, {})
        if not model_cfg:
            return
        unique_files: dict[str, str] = {}
        _add_unique_file(unique_files, model_cfg.get("path"), "main")
        _add_unique_file(unique_files, model_cfg.get("mmproj"), "mmproj")
        draft_cfg = _get_speculative_draft_cfg(model_cfg)
        _add_unique_file(unique_files, draft_cfg.get("draft_model"), "draft")

        hash_cache: dict[str, str] = {}
        for filepath in unique_files:
            hash_cache[filepath] = await asyncio.to_thread(compute_sha256, filepath)

        result = await _check_and_recover_with_cache(model_name, hash_cache)
        _model_integrity_cache[model_name] = result
        _integrity_last_checked = time.time()

        if not result["ok"]:
            log.warning(f"[sha256] Integrity check failed for {model_name}: {result['passed']}/{result['total']} passed")
        else:
            log.info(f"[sha256] Integrity OK for {model_name}: {result['passed']}/{result['total']} passed")
    except Exception as e:
        log.error(f"[sha256] Async integrity check failed for {model_name}: {e}")


def recover_model_integrity(model_name: str) -> dict:
    """Attempt to recover model integrity by redownloading mismatched files.

    Args:
        model_name: Key in config.yaml models section.

    Returns:
        Updated integrity check results after recovery attempt.
    """
    model_cfg = MODELS.get(model_name, {})
    if not model_cfg:
        return {"ok": False, "checks": {}}

    recovery_needed = []
    mismatched = []

    # Check main model file
    path = model_cfg.get("path")
    expected_sha = model_cfg.get("sha256")
    if path and expected_sha:
        if not os.path.exists(path):
            recovery_needed.append(("main", path, model_cfg.get("hf_repo")))
        else:
            actual = compute_sha256(path)
            if actual != expected_sha:
                mismatched.append(("main", path, expected_sha, actual))

    # Check draft model (DFlash only) — use helper for new unified config format
    draft_cfg = _get_speculative_draft_cfg(model_cfg)
    draft_path = draft_cfg.get("draft_model")
    draft_sha = draft_cfg.get("draft_sha256")
    if draft_path and draft_sha:
        if not os.path.exists(draft_path):
            recovery_needed.append(("draft", draft_path, draft_cfg.get("draft_hf_repo")))
        else:
            actual = compute_sha256(draft_path)
            if actual != draft_sha:
                mismatched.append(("draft", draft_path, draft_sha, actual))

    # Check mmproj
    mmproj_path = model_cfg.get("mmproj")
    mmproj_sha = model_cfg.get("mmproj_sha256")
    if mmproj_path and mmproj_sha:
        if not os.path.exists(mmproj_path):
            recovery_needed.append(("mmproj", mmproj_path, model_cfg.get("mmproj_hf_repo")))
        else:
            actual = compute_sha256(mmproj_path)
            if actual != mmproj_sha:
                mismatched.append(("mmproj", mmproj_path, mmproj_sha, actual))

    # Mismatched files: WARN only, never redownload over an existing file.
    for label, filepath, expected, actual in mismatched:
        log.warning(
            f"[sha256] MISMATCH (no auto-redownload) {label}: "
            f"expected={expected[:12]}… actual={actual[:12]}… keeping file: {filepath}"
        )

    for label, filepath, hf_repo in recovery_needed:
        if not hf_repo:
            log.error(f"[sha256] Cannot redownload {label}: no hf_repo in config")
            continue
        log.warning(f"[sha256] File missing, redownloading {label} from {hf_repo} -> {filepath}")
        ok = _redownload_file(filepath, hf_repo)
        if ok:
            log.info(f"[sha256] Redownload complete for {label}")
        else:
            log.error(f"[sha256] Redownload FAILED for {label}")

    return verify_model_integrity(model_name)


async def check_and_recover_model(model_name: str) -> dict:
    """Check model integrity and auto-recover if needed.

    Called before loading a model. Logs warnings on drift and attempts
    automatic redownload.

    Args:
        model_name: Key in config.yaml models section.

    Returns:
        Final integrity check result.
    """
    result = verify_model_integrity(model_name)

    if result["ok"]:
        log.info(f"[sha256] Model integrity verified: {model_name} ({result['passed']}/{result['total']} checks passed)")
        return result

    # Something is wrong — log big warning
    for label, check in result["checks"].items():
        if not check.get("skipped") and not check["match"]:
            log.warning(f"\n{'='*60}")
            log.warning(f"\u26a0\ufe0f  MODEL DRIFT DETECTED: {label}")
            log.warning(f"{'='*60}")
            log.warning(f"  Expected SHA256: {check.get('expected', 'N/A')}")
            log.warning(f"  Actual   SHA256: {check.get('actual', 'MISSING')}")
            log.warning(f"{'='*60}\n")

    log.warning(f"[sha256] Attempting auto-recovery for {model_name}...")
    result = recover_model_integrity(model_name)

    if result["ok"]:
        log.info(f"[sha256] \u2713 Model integrity restored for {model_name}")
    else:
        log.error(f"[sha256] \u2717 Model integrity STILL FAILED for {model_name} after redownload")
        for label, check in result["checks"].items():
            if not check.get("skipped") and not check["match"]:
                log.error(f"[sha256]   {label}: expected={check.get('expected')}, actual={check.get('actual')}")

    return result


# ---------------------------------------------------------------------------
# Router Mode — Model Loading/Unloading via API
# ---------------------------------------------------------------------------


async def get_router_model_status(model_name: str) -> Optional[str]:
    """Query the router for the real status of a model.

    Reads GET /models (native router endpoint) and returns the
    'status.value' of the model with the given id: 'loaded', 'loading',
    'sleeping', 'unloaded' or None if the model is unknown or the
    router is unreachable.

    Args:
        model_name: Alias/key as defined in models.ini.

    Returns:
        Status string, or None on lookup failure.
    """
    entry = await get_router_model_entry(model_name)
    if entry is None:
        return None
    status = entry.get("status") or {}
    return status.get("value")


async def get_router_model_entry(model_name: str) -> Optional[dict]:
    """Full per-model entry of GET /models, or None (unknown / unreachable).

    The router's own view of a model instance — status.value plus, for a dead
    child, the failure fields (see get_router_model_failure).
    """
    try:
        async with _llama_session.get(
            f"{LLAMA_URL}/models",
            timeout=aiohttp.ClientTimeout(total=5),
        ) as r:
            if r.status != 200:
                return None
            data = await r.json()
            for m in data.get("data", []):
                if m.get("id") == model_name:
                    return m
    except Exception as e:
        log.debug(f"[router] Status lookup failed for {model_name}: {e}")
    return None


async def get_router_model_failure(model_name: str) -> Optional[dict]:
    """{'failed': bool, 'exit_code': int|None} when the router says the child died.

    Source of truth, b11189 tools/server/server-models.cpp (get_router_models):

        if (meta.is_failed()) { status["exit_code"] = ...; status["failed"] = true; }

    with is_failed() == (status == UNLOADED && exit_code != 0). So a DEAD
    instance and one still LOADING are the same status.value ("unloaded") —
    the nested failed/exit_code pair is the only difference, and the 31/10
    stall was us ignoring it for 300 polls. None means healthy, unknown or
    unreachable: keep polling exactly as before.
    """
    entry = await get_router_model_entry(model_name)
    if not entry:
        return None
    # b11189 nests both keys inside 'status'; accept a top-level pair too.
    for holder in (entry.get("status") or {}, entry):
        code = holder.get("exit_code")
        failed = holder.get("failed")
        nonzero = isinstance(code, int) and not isinstance(code, bool) and code != 0
        if failed is True or nonzero:
            return {
                "failed": bool(failed),
                "exit_code": code if isinstance(code, int) and not isinstance(code, bool) else None,
            }
    return None


async def load_model_via_router(model_name: str) -> bool:
    """Tell the router to load a model via POST /models/load.

    Args:
        model_name: Alias/key as defined in models.ini.

    Returns:
        True if the router accepted the load request, or if the model
        is already running (loaded/loading/sleeping) — in that case the
        router rejects the load with 400 'model is already running',
        which is not an error: the model is where we want it.

        'model limit reached' (500) is transient: with models_max=1 the
        router must evict the currently-loaded model before loading a
        new one, and eviction fails while that model has active requests.
        The router's message is literally 'try again later', so we retry
        with backoff instead of surfacing a 502.
    """
    max_retries = 5
    retry_delay = 10
    for attempt in range(max_retries + 1):
        try:
            async with _llama_session.post(
                f"{LLAMA_URL}/models/load",
                json={"model": model_name},
                timeout=aiohttp.ClientTimeout(total=120),
            ) as resp:
                body = await resp.text()
                if resp.status == 200:
                    log.info(f"[router] Model {model_name} load request accepted — response: {body[:200]}")
                    return True
                # Router rejects loads for models already in
                # loaded/loading/sleeping state (is_running()). Treat as
                # success: wait_for_model_loaded() will confirm readiness.
                if "already running" in body:
                    log.info(f"[router] Model {model_name} already running — skipping load")
                    return True
                # Transient: models_max=1 eviction in progress (the
                # currently-loaded model still has active requests).
                # Wait and retry — the router says 'try again later'.
                if "model limit reached" in body and attempt < max_retries:
                    log.warning(
                        f"[router] Load {model_name}: model limit reached "
                        f"(attempt {attempt + 1}/{max_retries + 1}) — "
                        f"eviction in progress, retrying in {retry_delay}s"
                    )
                    await asyncio.sleep(retry_delay)
                    continue
                log.error(f"[router] Load {model_name} failed: {resp.status} {body}")
                return False
        except Exception as e:
            log.error(f"[router] Load {model_name} request failed: {e}")
            return False
    log.error(
        f"[router] Load {model_name} failed after {max_retries + 1} attempts "
        f"(model limit reached — currently-loaded model still busy)"
    )
    return False


async def wait_for_model_loaded(model_name: str, timeout: int | None = None) -> bool:
    """Poll the router until the requested model reports a usable status.

    Uses GET /models (native router endpoint) and checks the per-model
    'status.value'. The model is ready when the status is 'loaded' or
    'sleeping' (sleeping keeps weights in RAM and wakes on demand).

    Args:
        model_name: Alias/key as defined in models.ini.
        timeout: Maximum seconds to wait (default: ROUTER_LOAD_TIMEOUT).

    Returns:
        True if the model is loaded and ready.
    """
    wait_seconds: int = timeout if timeout is not None else ROUTER_LOAD_TIMEOUT
    start = time.time()
    poll_interval = 2
    attempt = 0

    while time.time() - start < wait_seconds:
        attempt += 1
        status = await get_router_model_status(model_name)
        if status in ("loaded", "sleeping"):
            elapsed = int(time.time() - start)
            log.info(
                f"[router] Model {model_name} ready (status={status}) "
                f"after {elapsed}s ({attempt} polls)"
            )
            return True
        if status == "unloaded":
            # P3v2: "unloaded" is ALSO what a dead instance looks like (the
            # router marks the child failed and keeps the entry). Ask before
            # burning another 2s: an instance that already exited can never
            # become loaded, and maturating the full ROUTER_LOAD_TIMEOUT behind
            # it is what turned one crashed 27B into a 10-minute stall on
            # 31/10. One extra GET /models per poll, only in this branch — the
            # window where we want to see the death as early as possible.
            failure = await get_router_model_failure(model_name)
            if failure is not None:
                elapsed = int(time.time() - start)
                log.error(
                    f"[router] Model {model_name} instance DIED: router reports "
                    f"failed={failure['failed']} exit_code={failure['exit_code']} "
                    f"after {elapsed}s ({attempt} polls) — giving up now instead "
                    f"of waiting out the {wait_seconds}s load timeout (the "
                    f"child's own output, if it wrote any, is in the "
                    f"[llama-server] lines above)"
                )
                return False
            pass  # still loading — keep polling
        else:
            log.debug(f"[router] Model {model_name} status={status} — polling")

        elapsed = int(time.time() - start)
        max_attempts = wait_seconds // poll_interval
        log.info(f"[router] Waiting for model {model_name} to load... ({attempt}/{max_attempts}, {elapsed}s)")
        await asyncio.sleep(poll_interval)

    log.error(f"[router] Model {model_name} did not load within {wait_seconds}s")
    return False


async def unload_model_via_router(model_name: str) -> bool:
    """Tell the router to unload a model via POST /models/unload.

    Args:
        model_name: Alias/key as defined in models.ini.

    Returns:
        True if the router accepted the unload request.
    """
    try:
        async with _llama_session.post(
            f"{LLAMA_URL}/models/unload",
            json={"model": model_name},
            timeout=aiohttp.ClientTimeout(total=30),
        ) as resp:
            if resp.status == 200:
                log.info(f"[router] Model {model_name} unload request accepted")
                return True
            else:
                body = await resp.text()
                log.warning(f"[router] Unload {model_name} response: {resp.status} {body}")
                return False
    except Exception as e:
        log.error(f"[router] Unload {model_name} request failed: {e}")
        return False


async def wait_for_router(timeout: int = STARTUP_TIMEOUT) -> bool:
    """Wait for the router to become healthy.

    Args:
        timeout: Maximum seconds to wait.

    Returns:
        True if router is healthy.
    """
    start = time.time()
    while time.time() - start < timeout:
        try:
            async with _llama_session.get(
                f"{LLAMA_URL}/health", timeout=aiohttp.ClientTimeout(total=2)
            ) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        await asyncio.sleep(1)
    return False


async def is_router_alive() -> bool:
    """Quick health check — returns True if router /health responds 200.

    Returns:
        True if the router process is alive and responding.
    """
    # First check if the process is still running
    if llama_proc is None or llama_proc.poll() is not None:
        return False
    try:
        async with _llama_session.get(
            f"{LLAMA_URL}/health", timeout=aiohttp.ClientTimeout(total=2)
        ) as r:
            return r.status == 200
    except Exception:
        return False


async def _stop_dead_router():
    """Kill the existing router process if it is still alive."""
    global llama_proc
    if llama_proc and llama_proc.poll() is None:
        log.info("[router] Terminating existing router process...")
        llama_proc.terminate()
        try:
            llama_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            log.warning("[router] Router did not exit gracefully, forcing kill")
            llama_proc.kill()
            llama_proc.wait()
    llama_proc = None


async def load_model(model_name: str):
    """Load a model via router API and wait until it is ready in VRAM.

    Replaces the old subprocess-based model loading with router API calls.
    After sending POST /models/load, polls the router per-model status
    until it reports loaded/sleeping (up to 120s timeout).

    If the load is rejected but the router reports the model as already
    running (state divergence after a scheduler restart or a keepalive
    unload race), the local state is resynced instead of failing.
    """
    global current_model
    async with model_lock:
        if current_model == model_name:
            log.info(f"Model {model_name} already loaded")
            return
        # P2 dual-backend: same rule for Basalt — when it runs it owns the
        # GPUs. current_model is cleared BEFORE the kill (the S3 race fix
        # below), inside the lock, so a concurrent Basalt request cannot race
        # this handoff into a double-start on the same cards. The basalt and
        # strata locks are taken one at a time (never nested here) so this
        # path cannot deadlock against _proxy_basalt, which takes them nested.
        if BASALT_ENABLED and basalt_proc is not None and basalt_proc.poll() is None:
            log.info(f"[basalt] Handoff: stopping Basalt to load llama model {model_name}")
            async with basalt_lock:
                current_model = None
                await stop_basalt()
                # P1 (31/10): stop_basalt returns when the PORT is closed, and
                # that was ~400 ms too early — the driver frees the CUDA
                # contexts asynchronously after a SIGKILL, so the 27B the
                # router spawned right after died in its CUDA init (rc=1) with
                # ~26 GiB still nominally Basalt's. Wait for the driver to stop
                # reporting our killed PIDs (or for VRAM to fall back to the
                # startup baseline), then hand the cards to the router. Inside
                # basalt_lock so nothing can start a new engine meanwhile; it
                # caps at 90s and proceeds on timeout — never a deadlock.
                await wait_gpu_quiescence()
        # P1 note: there is deliberately no such wait behind stop_strata() —
        # Strata handles SIGTERM and releases the GPU synchronously — and none
        # in basalt_monitor()/the watchdog recovery path, which are not
        # followed by a load on the same cards.
        # S1 dual-backend: if Strata is running it owns the GPU — stop it
        # before loading a llama model (the reverse of the Strata handoff in
        # _proxy_strata). Only one backend holds the 5090 at a time.
        # S3: clear current_model BEFORE stopping Strata. Otherwise a
        # concurrent Strata request in _proxy_strata sees the stale
        # current_model, tries to unload it via the router, and can race
        # this handoff into a double-start on the same GPU.
        if STRATA_ENABLED and strata_proc is not None and strata_proc.poll() is None:
            log.info(f"[strata] Handoff: stopping Strata to load llama model {model_name}")
            async with strata_lock:
                current_model = None
                await stop_strata()
        # Async integrity check (non-blocking, runs in background)
        asyncio.create_task(_check_model_integrity_async(model_name))
        log.info(f"Loading {model_name} via router...")
        ok = await load_model_via_router(model_name)
        if not ok:
            # Load request rejected — check the real router state. The
            # model may already be running (scheduler restarted while the
            # router kept it loaded, or an unload race).
            status = await get_router_model_status(model_name)
            if status in ("loaded", "sleeping"):
                log.warning(
                    f"[router] Load rejected but {model_name} is already "
                    f"{status} — resyncing scheduler state"
                )
                current_model = model_name
                return
            raise RuntimeError(f"Failed to load model {model_name} via router")
        # Wait for the model to actually be loaded into VRAM
        ready = await wait_for_model_loaded(model_name)
        if not ready:
            raise RuntimeError(
                f"Model {model_name} was accepted by router but did not load "
                f"within {ROUTER_LOAD_TIMEOUT}s"
            )
        current_model = model_name
    log.info(f"Model {model_name} ready via router")


# ---------------------------------------------------------------------------
# Strata backend lifecycle (S1)
# ---------------------------------------------------------------------------
# Strata is a single-session engine: one request at a time, the model is
# resident in GPU+RAM once loaded. It owns the GPU while running, so the
# llama.cpp router must have its model UNLOADED before Strata starts (and vice
# versa). The scheduler mediates that handoff in proxy_request.

async def is_strata_alive() -> bool:
    """Quick health check — Strata /health responds 200 when the engine is ready."""
    if strata_proc is None or strata_proc.poll() is not None:
        return False
    try:
        async with _llama_session.get(
            f"{STRATA_URL}/health", timeout=aiohttp.ClientTimeout(total=2)
        ) as r:
            return r.status == 200
    except Exception:
        return False


async def wait_for_strata(timeout: int = STRATA_STARTUP_TIMEOUT) -> bool:
    """Wait for Strata /health to report ready (engine load can take ~50s)."""
    start = time.time()
    while time.time() - start < timeout:
        try:
            async with _llama_session.get(
                f"{STRATA_URL}/health", timeout=aiohttp.ClientTimeout(total=2)
            ) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        await asyncio.sleep(1)
    return False


async def start_strata() -> None:
    """Spawn the Strata server (in the container venv) and wait for /health.

    Mirrors start_router(): spawn + health check + one retry (the retry guards
    a port-bind desync where our spawn fails but a stray server answers).
    """
    global strata_proc
    if not STRATA_ENABLED:
        raise RuntimeError("Strata backend is disabled (strata.enabled=false)")

    args = [STRATA_PYTHON, STRATA_SERVER, "--engine", "strata",
            "--config", STRATA_CONFIG, "--port", str(STRATA_PORT)]
    log.info(f"[strata] Starting: {' '.join(args)}")

    async def _spawn() -> None:
        global strata_proc
        strata_proc = subprocess.Popen(
            args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

    for attempt in (1, 2):
        await _spawn()
        ok = await wait_for_strata()
        proc_alive = strata_proc is not None and strata_proc.poll() is None
        if ok and proc_alive:
            log.info("[strata] Server started and healthy")
            return
        log.warning(
            f"[strata] spawn attempt {attempt} unhealthy "
            f"(health={ok}, our_proc_alive={proc_alive}) — killing stray and retrying"
        )
        strata_proc = None
        try:
            await asyncio.to_thread(
                subprocess.run, ["pkill", "-9", "-f", STRATA_SERVER],
                capture_output=True, timeout=10,
            )
        except Exception as e:
            log.warning(f"[strata] stray pkill failed: {e}")
        await asyncio.sleep(3)
    raise RuntimeError(f"Strata failed to start within {STRATA_STARTUP_TIMEOUT}s")


async def stop_strata() -> None:
    """Stop the Strata server (frees the GPU for the llama.cpp fallback)."""
    global strata_proc
    if strata_proc and strata_proc.poll() is None:
        log.info("[strata] Terminating Strata server (freeing GPU)...")
        strata_proc.terminate()
        try:
            await asyncio.to_thread(strata_proc.wait, timeout=10)
        except subprocess.TimeoutExpired:
            log.warning("[strata] Strata did not exit gracefully, forcing kill")
            strata_proc.kill()
            await asyncio.to_thread(strata_proc.wait)
    strata_proc = None


# ---------------------------------------------------------------------------
# Basalt backend lifecycle (P2)
# ---------------------------------------------------------------------------
# Basalt owns the GPUs while it runs, so the llama.cpp router must have its
# model UNLOADED before it starts (and vice versa) — the scheduler mediates
# that handoff in proxy_request and load_model(), exactly like Strata.
#
# Two traps verified on this rig (30/10) shape this code:
#   LAZY LOAD — the HTTP server comes up BEFORE the ~131 GiB model loads and
#     /v1/models answers 200 with `data: []` the whole time. A 200 is NOT
#     readiness: the model id has to be in the body (same rule as the P1
#     probe's get_alias()). A cold load takes up to ~40 min => startup_timeout
#     2400 in config.yaml.
#   SIGTERM — Basalt ignores it. Stop = SIGKILL the process group, then verify
#     the port is free (fallback: SIGKILL the port owner found via /proc).


def _basalt_models_ready(body: Optional[str]) -> bool:
    """True when a /v1/models body lists a LOADED model.

    The lazy-load trap has two layers (serve/handler.py): while the model is
    still loading Basalt answers HTTP 200 with `{"data": []}`, and once the
    boot load has STARTED it already lists the model with
    `status.value == "unloaded"` ("listed, loads on use"). Readiness is
    therefore "data[0] carries an id AND status.value == loaded" — a bare-id
    check declared readiness 5s into a 40-min cold load (31/10 cutover).

    Args:
        body: Raw /v1/models JSON body, or None when the server was
            unreachable (not ready, by definition).

    Returns:
        True only when a loaded model id is present in the body.
    """
    if not body:
        return False
    try:
        data = json.loads(body).get("data", [])
        first = data[0]
        return bool(first.get("id")) and (
            first.get("status") or {}
        ).get("value") == "loaded"
    except (json.JSONDecodeError, AttributeError, TypeError, IndexError):
        return False


async def basalt_model_alias() -> Optional[str]:
    """The model id Basalt serves, read from its /v1/models (or None).

    Basalt answers 404 for any request whose `model` field is not one of its
    served names (serve/handler.py served_names check). Clients send OUR
    label, so the proxy rewrites the field to this alias before forwarding.
    """
    body = await _basalt_models_body(timeout=5)
    if not body:
        return None
    try:
        data = json.loads(body).get("data", [])
        return data[0].get("id") if data else None
    except (json.JSONDecodeError, AttributeError, TypeError, IndexError):
        return None


async def _basalt_models_body(timeout: int = 5) -> Optional[str]:
    """GET /v1/models on the Basalt port.

    Args:
        timeout: Seconds before the probe gives up.

    Returns:
        The response body, or None when the server is unreachable or
        answers non-200 ("not ready" — never raises).
    """
    try:
        async with _llama_session.get(
            f"{BASALT_URL}/v1/models", timeout=aiohttp.ClientTimeout(total=timeout)
        ) as r:
            if r.status != 200:
                return None
            return await r.text()
    except Exception as e:
        log.debug(f"[basalt] /v1/models probe failed: {e}")
        return None


async def is_basalt_alive() -> bool:
    """Quick health check — process up AND a model id listed on /v1/models.

    Returns:
        True when Basalt is running and actually serving the model (a live
        server still loading its weights is NOT alive: see the lazy-load trap).
    """
    if basalt_proc is None or basalt_proc.poll() is not None:
        return False
    return _basalt_models_ready(await _basalt_models_body(timeout=2))


async def wait_for_basalt(timeout: int = BASALT_STARTUP_TIMEOUT) -> bool:
    """Wait until Basalt lists the model on /v1/models (cold load ~40 min).

    Fast-fails when the process this call is waiting for has already exited:
    a dead spawn can never become ready, and polling it for the full
    startup_timeout used to hold basalt_lock for the whole time, which
    deadlocked every chat request behind a corpse.

    Args:
        timeout: Maximum seconds to wait (default: basalt.startup_timeout).

    Returns:
        True once a model id appears in the /v1/models body; False on timeout
        or as soon as the spawned process is gone.
    """
    start = time.time()
    attempt = 0
    while time.time() - start < timeout:
        attempt += 1
        body = await _basalt_models_body()
        if _basalt_models_ready(body):
            log.info(
                f"[basalt] Model ready on port {BASALT_PORT} after "
                f"{int(time.time() - start)}s ({attempt} polls)"
            )
            return True
        # Read the handle each poll: start_basalt() owns that global and a
        # retry replaces it, so caching it here would watch the wrong process.
        proc = basalt_proc
        if proc is not None and proc.poll() is not None:
            log.error(
                f"[basalt] spawned process exited (rc={proc.returncode}) while "
                f"waiting; giving up early after {int(time.time() - start)}s"
            )
            return False
        if attempt == 1 or attempt % 15 == 0:
            # "server answers, data:[]" only when it REALLY answers 200 — a
            # dead process used to hide behind this line for 40 minutes (31/10).
            state = (
                "server answers, data:[] while loading"
                if body is not None
                else "no HTTP answer yet (server down or not bound)"
            )
            log.info(
                f"[basalt] Waiting for model load... poll {attempt}, "
                f"{int(time.time() - start)}s ({state})"
            )
        await asyncio.sleep(5)
    log.error(f"[basalt] No model on port {BASALT_PORT} within {timeout}s")
    return False


def _crashlog_slug(reason: str) -> str:
    """Detection-site name -> filename-safe slug (lowercase [a-z0-9-])."""
    slug = re.sub(r"[^a-z0-9-]+", "-", (reason or "").lower()).strip("-")
    return slug or "crash"


async def _quarantine_basalt_crash_logs(reason: str) -> None:
    """Copy every Basalt engine.log aside, tagged with the detection site.

    engine.log is append-mode inside this container and survives a restart of
    the scheduler, so by the time anybody reads it the next run has already
    written over the trail. The copy taken at the moment of DETECTION is the
    one that provably belongs to the crash being investigated.

    Never raises: forensics must not change recovery behaviour, so every step
    is best-effort and failures are logged at warning level only.

    Args:
        reason: Short slug naming the caller (monitor-dead-proc,
            monitor-empty-models, spawn-unhealthy); anything that is not
            [a-z0-9-] is folded into '-'.
    """
    try:
        sources = await asyncio.to_thread(glob.glob, BASALT_ENGINE_LOG_GLOB)
        if not sources:
            # Nothing to archive — do not even create the destination dir.
            log.debug(
                f"[basalt-crashlog] no engine.log matched {BASALT_ENGINE_LOG_GLOB}"
            )
            return
        dest_dir = BASALT_CRASHLOG_DIR
        slug = _crashlog_slug(reason)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        await asyncio.to_thread(os.makedirs, dest_dir, exist_ok=True)

        def _prune() -> None:
            """Drop oldest-by-mtime until there is room for one more file."""
            entries = [
                os.path.join(dest_dir, name)
                for name in os.listdir(dest_dir)
                if os.path.isfile(os.path.join(dest_dir, name))
            ]
            entries.sort(key=os.path.getmtime)  # oldest first
            excess = max(0, len(entries) - (BASALT_CRASHLOG_KEEP - 1))
            for victim in entries[:excess]:
                os.remove(victim)

        await asyncio.to_thread(_prune)
        for index, src in enumerate(sorted(sources)):
            # More than one <hash> dir means more than one engine version is
            # cached — suffix the extras instead of clobbering the first copy.
            suffix = "" if index == 0 else f"-{index}"
            dest = os.path.join(dest_dir, f"engine-{stamp}-{slug}{suffix}.log")
            await asyncio.to_thread(shutil.copyfile, src, dest)
            log.info(f"[basalt-crashlog] quarantined {src} -> {dest}")
    except Exception as e:
        log.warning(
            f"[basalt-crashlog] quarantine of {BASALT_ENGINE_LOG_GLOB} failed: {e}"
        )


async def _basalt_kill_strays() -> None:
    """Stop our Basalt, pkill anything Basalt-shaped, let the port settle.

    A stale-but-alive `serve.server` wrapper keeps port 3998 bound while its
    engine child is dead; the next spawn then exits instantly with rc=2
    "port 3998 is in use" and the retry burns the startup timeout. So the
    cleanup runs BEFORE the first spawn as well as between attempts.
    stop_basalt() is a no-op when nothing of ours is running (it just finds
    the port already closed), so calling it unconditionally is safe.
    """
    try:
        await stop_basalt()
    except Exception as e:
        log.warning(f"[basalt] pre-spawn stop_basalt failed: {e}")
    try:
        # Belt and braces: a child that escaped our process group can hold
        # the port and the VRAM (the exec'd server cmdline carries the
        # engine path, so this matches it too).
        await asyncio.to_thread(
            subprocess.run, ["pkill", "-9", "-f", BASALT_BINARY],
            capture_output=True, timeout=10,
        )
    except Exception as e:
        log.warning(f"[basalt] stray pkill failed: {e}")
    await asyncio.sleep(2)  # give the kernel back the socket and the VRAM


def _basalt_circuit_is_open() -> bool:
    """True while the start circuit breaker refuses to spawn Basalt.

    Reads the counter without taking basalt_circuit_lock, the way every
    /health reader of basalt_proc already does: a single int read is atomic
    under the GIL and can only be stale by one increment, and a hot path that
    runs on every request must not queue behind anything to answer "open?".

    Returns:
        True when the consecutive-failure counter has reached
        BASALT_MAX_CONSECUTIVE_START_FAILURES. A ceiling of 0 or less means
        the breaker is disabled (max_consecutive_start_failures: 0) and it is
        therefore never open.
    """
    if BASALT_MAX_CONSECUTIVE_START_FAILURES <= 0:
        return False
    return basalt_start_failures_consecutive >= BASALT_MAX_CONSECUTIVE_START_FAILURES


def _basalt_circuit_message() -> str:
    """The refusal text sent to clients while the circuit is open.

    Greppable first words ('Basalt start circuit OPEN'), then the three things
    a human needs without opening the scheduler log: how many starts failed,
    where the forensics are, and the only way back out.

    Returns:
        One-line error message for the 503 body.
    """
    return (
        f"Basalt start circuit OPEN after {basalt_start_failures_consecutive} "
        f"consecutive start failures — structural problem. Check "
        f"{BASALT_CRASHLOG_DIR}/ and stray basalt processes (port "
        f"{BASALT_PORT}), then POST /admin/basalt/reset or restart the "
        f"scheduler. Last error: {basalt_start_last_error}"
    )


def _basalt_log_circuit_refusal() -> None:
    """Log 'circuit open, refusing start' at most once per interval.

    Rate-limited on purpose (basalt_monitor()'s 3-in-60s budget is the model):
    the refusal is deterministic, so repeating it per retrying client is the
    log storm 1adf3ab was written to prevent, in a new place.
    """
    global _basalt_circuit_last_log
    now = time.time()
    if (
        BASALT_CIRCUIT_LOG_INTERVAL > 0
        and _basalt_circuit_last_log
        and now - _basalt_circuit_last_log < BASALT_CIRCUIT_LOG_INTERVAL
    ):
        return
    _basalt_circuit_last_log = now
    log.warning(f"[basalt-circuit] OPEN, refusing start attempt: {_basalt_circuit_message()}")


async def _basalt_note_start_failure(error: object) -> int:
    """Record one failed Basalt start from the request path.

    Called for EVERY exception escaping start_basalt() on the request path
    (RuntimeError or anything else): that call site is the only place Basalt
    gets spawned for a request, so it is the only place a structural failure
    can be counted.

    Args:
        error: The exception that came out of start_basalt(); its str() (one
            line, truncated) becomes the last error quoted in every refusal.

    Returns:
        The counter value after this increment.
    """
    global basalt_start_failures_consecutive, basalt_start_last_error
    global _basalt_circuit_last_log
    async with basalt_circuit_lock:
        basalt_start_failures_consecutive += 1
        basalt_start_last_error = " ".join(str(error).split())[:300]
        count = basalt_start_failures_consecutive
        just_opened = (
            BASALT_MAX_CONSECUTIVE_START_FAILURES > 0
            and count == BASALT_MAX_CONSECUTIVE_START_FAILURES
        )
        last = basalt_start_last_error
    if just_opened:
        # Exactly ONE line for the transition (the refusals after it are
        # rate-limited, and the counter cannot climb while open: no spawns).
        _basalt_circuit_last_log = time.time()
        log.error(
            f"[basalt-circuit] OPEN after {count} consecutive Basalt start "
            f"failures — no further spawn attempts until "
            f"POST /admin/basalt/reset or a scheduler restart. "
            f"Check {BASALT_CRASHLOG_DIR}/ and stray processes on port "
            f"{BASALT_PORT}. Last error: {last}"
        )
    return count


async def _basalt_clear_start_failures(reason: str) -> int:
    """Close the breaker: counter back to 0, last error dropped.

    Called on any successful start (so every start path closes it: baseline,
    on-demand, or a respawn after a watchdog/monitor kill) and by the admin
    reset endpoint. No-op-safe: an already-clean counter logs nothing.

    Args:
        reason: Who closed it (start-ok, admin-reset) — log line only.

    Returns:
        The counter value it was cleared from (0 when nothing was pending).
    """
    global basalt_start_failures_consecutive, basalt_start_last_error
    async with basalt_circuit_lock:
        reset_from = basalt_start_failures_consecutive
        last = basalt_start_last_error
        basalt_start_failures_consecutive = 0
        basalt_start_last_error = None
    if reset_from:
        log.info(
            f"[basalt-circuit] CLOSED — counter reset from {reset_from} "
            f"consecutive start failures ({reason}); last error was: {last}"
        )
    return reset_from


async def start_basalt() -> None:
    """Spawn the Basalt server (baked venv) and wait until the model is ready.

    Mirrors start_strata(): pre-spawn cleanup + spawn + readiness check + one
    retry (the retry guards a port-bind desync where our spawn fails but a
    stray server answers).

    We bypass `bin/basalt serve` on purpose: serve.cpp cd's into
    BASALT_SOURCE_DIR, a path baked into the binary at COMPILE time (the
    host checkout), which does not exist inside this container — the wrapper
    dies with rc=1 "cannot enter the source tree" (verified 31/10). The
    wrapper is 30 lines: it execs `<python> -m serve.server --engine-bin
    <this binary>` from the source tree, so we run exactly that with
    cwd=BASALT_SOURCE (the frozen version tree — engine binary AND python
    server both come from the pinned version, per the deprecation rule).

    The flags are the production set validated on this rig 30/10 with the prod
    probe: --parallel 2 --slot-full-context --vision dynamic.

    Raises:
        RuntimeError: Basalt is disabled, or it did not become ready.
    """
    global basalt_proc
    if not BASALT_ENABLED:
        raise RuntimeError("Basalt backend is disabled (basalt.enabled=false)")

    args = [
        BASALT_PYTHON,
        "-m",
        "serve.server",
        "--engine-bin",
        BASALT_BINARY,
        "--config",
        BASALT_CONFIG,
        "--parallel",
        "2",
        "--slot-full-context",
        "--vision",
        "dynamic",
    ]
    log.info(f"[basalt] Starting: {' '.join(args)} (cwd={BASALT_SOURCE})")

    async def _spawn() -> None:
        global basalt_proc
        basalt_proc = subprocess.Popen(
            args,
            cwd=BASALT_SOURCE,
            # Engine/server errors are how a failed spawn gets diagnosed —
            # DEVNULL lost the rc=1 reason for 40 minutes on 31/10.
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            universal_newlines=False,
            # Own process group: stop_basalt() SIGKILLs the whole tree (Basalt
            # ignores SIGTERM) and killpg can never hit the scheduler itself.
            start_new_session=True,
        )
        proc = basalt_proc

        async def _pump_output() -> None:
            """Log the child's output line by line while it runs."""
            if not proc.stdout:
                return
            try:
                while True:
                    line = await asyncio.to_thread(proc.stdout.readline)
                    if not line:
                        break
                    text = line.decode("utf-8", errors="replace").rstrip()
                    if text:
                        log.info(f"[basalt] {text}")
            except Exception as e:  # pipe closes on kill — normal at stop
                log.debug(f"[basalt] output pump ended: {e}")

        asyncio.create_task(_pump_output())

    # A wrapper left alive by an earlier crash keeps holding the port, and a
    # fresh spawn cannot outwait that: it dies with rc=2 before it can bind.
    # Clear the slate before attempt 1, not only between attempts.
    await _basalt_kill_strays()

    for attempt in (1, 2):
        await _spawn()
        ok = await wait_for_basalt()
        proc_alive = basalt_proc is not None and basalt_proc.poll() is None
        if ok and proc_alive:
            log.info("[basalt] Server started and healthy")
            # A start that WORKED is the only honest proof the problem was not
            # structural: close the breaker here, not at the call sites, so
            # every start path (request, respawn after a watchdog kill, a
            # future monitor restart) closes it the same way.
            await _basalt_clear_start_failures("start-ok")
            # First moment we KNOW a Basalt of ours is resident on the cards:
            # the only reliable time to test whether nvidia-smi's PIDs are the
            # same namespace as ours (the gate's mode switch, see above).
            await _gpu_gate_note_basalt_ready()
            return
        log.warning(
            f"[basalt] spawn attempt {attempt} unhealthy "
            f"(ready={ok}, our_proc_alive={proc_alive}) — killing stray and retrying"
        )
        # Archive the engine log BEFORE the kill: this is the run that just
        # failed, and the next spawn appends to the same file.
        await _quarantine_basalt_crash_logs("spawn-unhealthy")
        await _basalt_kill_strays()
    raise RuntimeError(f"Basalt failed to start within {BASALT_STARTUP_TIMEOUT}s")


def _proc_cmdline(pid: int) -> str:
    """Space-joined cmdline of a PID (empty string when unreadable)."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            raw = f.read().decode("utf-8", errors="replace")
        return raw.replace("\x00", " ").strip()
    except OSError:
        return ""


def _listen_inodes(tcp_text: str, port: int) -> set[str]:
    """Socket inodes LISTENing on `port`, parsed from /proc/net/tcp[6] text.

    Args:
        tcp_text: Full contents of /proc/net/tcp or /proc/net/tcp6.
        port: TCP port to look for.

    Returns:
        The inode strings of the matching LISTEN sockets (empty when the port
        has no listener).
    """
    inodes: set[str] = set()
    for line in tcp_text.splitlines()[1:]:  # skip the header line
        fields = line.split()
        if len(fields) < 10:
            continue
        if fields[3] != "0A":  # st == TCP_LISTEN
            continue
        try:
            local_port = int(fields[1].rsplit(":", 1)[1], 16)
        except (IndexError, ValueError):
            continue
        if local_port == port:
            inodes.add(fields[9])
    return inodes


def _pids_for_socket_inodes(inodes: set[str]) -> dict[int, str]:
    """PIDs owning the given socket inodes, mapped to their cmdline.

    Args:
        inodes: Socket inode strings (as reported by /proc/net/tcp).

    Returns:
        {pid: cmdline} for every readable process holding one of them. The
        scheduler's own PID is never included.
    """
    pids: dict[int, str] = {}
    if not inodes:
        return pids
    wanted = {f"socket:[{inode}]" for inode in inodes}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == os.getpid():
            continue  # never kill ourselves
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                try:
                    if os.readlink(f"/proc/{pid}/fd/{fd}") in wanted:
                        pids[pid] = _proc_cmdline(pid)
                        break
                except OSError:
                    continue
        except OSError:
            continue  # process vanished or is not ours to read
    return pids


async def _basalt_kill_port_owner() -> bool:
    """SIGKILL a stray Basalt process that still holds BASALT_PORT.

    Mirrors run-prod-probe.sh kill_port_owner(): a process that holds the port
    and is NOT basalt is left alone — something else owns that socket and
    killing it is not our call.

    Returns:
        True when at least one port owner was found and signalled.
    """
    def _find() -> list[int]:
        inodes: set[str] = set()
        for proto in ("tcp", "tcp6"):
            try:
                with open(f"/proc/net/{proto}") as f:
                    inodes |= _listen_inodes(f.read(), BASALT_PORT)
            except OSError:
                continue
        return [
            pid
            for pid, cmd in _pids_for_socket_inodes(inodes).items()
            if "basalt" in cmd
        ]

    try:
        owners = await asyncio.to_thread(_find)
    except Exception as e:
        log.warning(f"[basalt] port owner lookup failed: {e}")
        return False
    for pid in owners:
        log.warning(f"[basalt] pid {pid} still holds port {BASALT_PORT} — SIGKILL")
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError as e:
            log.warning(f"[basalt] SIGKILL {pid} failed: {e}")
    return bool(owners)


def _kill_process_group(proc: subprocess.Popen) -> None:
    """SIGKILL the child's whole process group (Basalt ignores SIGTERM).

    The launcher execs the python server, which in turn spawns the engine and
    the vision sidecar: killing only the direct child would leave them holding
    ~131 GiB. The child is its own group leader (start_new_session=True), so
    killpg can never reach the scheduler's own group.
    """
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass  # already gone
    except OSError as e:
        log.warning(f"[basalt] killpg failed ({e}) — killing the direct child only")
        try:
            proc.kill()
        except OSError:
            pass


def _port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """True when something accepts a TCP connection on host:port."""
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


# ---------------------------------------------------------------------------
# GPU-quiescence gate: probes + the wait itself
# ---------------------------------------------------------------------------


def _nvidia_smi(*args: str) -> str:
    """Run nvidia-smi and return stdout; raise RuntimeError on ANY failure.

    Every caller wraps this (a failed poll is a poll that told us nothing, not
    a reason to fail a handoff). capture_output + text + timeout: the gate runs
    on the request path, it may never hang.
    """
    try:
        proc = subprocess.run(
            ["nvidia-smi", *args],
            capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT,
        )
    except FileNotFoundError as e:
        raise RuntimeError(f"nvidia-smi is not installed: {e}") from e
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"nvidia-smi timed out after {NVIDIA_SMI_TIMEOUT}s") from e
    except OSError as e:
        raise RuntimeError(f"nvidia-smi could not run: {e}") from e
    if proc.returncode != 0:
        raise RuntimeError(
            f"nvidia-smi {' '.join(args)} rc={proc.returncode}: "
            f"{(proc.stderr or '').strip()[:200]}"
        )
    return proc.stdout or ""


def _gpu_compute_app_pids() -> set[int]:
    """PIDs the driver reports as holding GPU contexts (its own namespace).

    Verified in the llama-scheduler container 31/10 (P0): --query-compute-apps
    works and names the process behind every context.
    """
    out = _nvidia_smi("--query-compute-apps=pid", "--format=csv,noheader")
    pids: set[int] = set()
    for line in out.splitlines():
        token = line.split(",")[0].strip()
        if token.isdigit():
            pids.add(int(token))
    return pids


def _gpu_memory_used_mib() -> dict[int, int]:
    """GPU index -> memory.used [MiB], one entry per card the driver reports."""
    out = _nvidia_smi("--query-gpu=index,memory.used", "--format=csv,noheader,nounits")
    used: dict[int, int] = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            used[int(parts[0])] = int(parts[1])
    if not used:
        raise RuntimeError(f"nvidia-smi reported no GPU rows: {out.strip()[:120]!r}")
    return used


def _proc_stat_tail(pid: int) -> list[str]:
    """Fields of /proc/<pid>/stat AFTER the comm field, [] when unreadable.

    [0]=state [1]=ppid [2]=pgrp. comm can contain spaces and parens, so the
    split must start after the LAST ')' of the line.
    """
    try:
        with open(f"/proc/{pid}/stat") as f:
            text = f.read()
    except OSError:
        return []
    cut = text.rfind(")")
    if cut < 0:
        return []
    return text[cut + 1:].split()


def _process_group_pids(pid: int) -> set[int]:
    """PIDs whose GPU context dies with `pid`: itself + descendants + group.

    Stand-in for psutil.Process(pid).children(recursive=True) + itself — the
    image has no psutil (see the note in the Basalt config block), one /proc
    scan does it. MUST be called BEFORE the kill: after SIGKILL the /proc
    entries are already gone and there is nothing left to look for in the
    driver's compute-app list.

    Both criteria are unioned on purpose: killpg reaches everything sharing
    the group, while the parent links also catch a child that re-set its own
    pgid (survives the kill, still holds VRAM — exactly what we must wait for).
    """
    pids: set[int] = {pid}
    try:
        candidates = [int(e) for e in os.listdir("/proc") if e.isdigit()]
    except OSError:
        return pids

    tail = _proc_stat_tail(pid)
    group = int(tail[2]) if len(tail) >= 3 and tail[2].isdigit() else None
    children: dict[int, list[int]] = {}
    for other in candidates:
        other_tail = _proc_stat_tail(other)  # [] when it exited mid-scan
        if len(other_tail) < 3 or not other_tail[1].isdigit():
            continue
        children.setdefault(int(other_tail[1]), []).append(other)
        if (
            group is not None and other != pid
            and other_tail[2].isdigit() and int(other_tail[2]) == group
        ):
            pids.add(other)

    stack = [pid]
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in pids:
                pids.add(child)
                stack.append(child)
    return pids


async def capture_foreign_vram_baseline() -> None:
    """Snapshot the VRAM that is NOT ours, before this scheduler spawns anything.

    Called once at startup, with the GPUs still untouched by the router and by
    Basalt: everything resident at that moment is "foreign" (the pinned prompt
    rewriter on the 5070 Ti, anything third-party). The gate's fallback mode
    then waits for a killed Basalt to drop each card back to
    baseline + GPU_QUIESCENCE_MARGIN_MIB instead of subtracting Basalt's size
    by hand — no global threshold, so nobody else's memory matters.

    Never fatal: if nvidia-smi is unusable the gate disables itself and logs.

    Caveat worth knowing: a stray router surviving from the previous scheduler
    life counts as "foreign" here. In practice it holds nothing at that instant
    (models load lazily on the first request), and PID mode is the primary mode
    — this baseline only ever makes a fallback wait more conservative.
    """
    global _foreign_vram_mib, _gpu_gate_enabled
    if not BASALT_ENABLED:
        return  # no Basalt to handoff away from — nothing to baseline
    try:
        used = await asyncio.to_thread(_gpu_memory_used_mib)
    except Exception as e:
        _gpu_gate_enabled = False
        log.warning(
            f"[gpu-gate] DISABLED — cannot read VRAM at startup ({e}): handoffs "
            "will not wait for the driver to release a killed Basalt's contexts"
        )
        return
    _foreign_vram_mib = used
    log.info(
        "[gpu-gate] foreign VRAM baseline (everything alive before us): "
        + ", ".join(f"gpu{g}={m}MiB" for g, m in sorted(used.items()))
    )


async def _gpu_gate_note_basalt_ready() -> None:
    """Pick the gate's mode while Basalt is provably resident on the cards.

    PID mode is exact but assumes nvidia-smi and we see the same PIDs. If the
    driver's compute-app list never intersects our own process tree while
    Basalt is up and serving, that assumption is false (driver in the host
    namespace, or PID namespacing) and the gate switches to VRAM-baseline mode
    for the rest of the process life. Fail-open: on any error we keep PID
    mode, which the gate already tolerates by timing out.
    """
    global _gpu_pid_ns_mismatch
    if not BASALT_ENABLED or not _gpu_gate_enabled or _gpu_pid_ns_mismatch:
        return
    proc = basalt_proc
    if proc is None:
        return
    try:
        ours = await asyncio.to_thread(_process_group_pids, proc.pid)
        resident = await asyncio.to_thread(_gpu_compute_app_pids)
    except Exception as e:
        log.warning(f"[gpu-gate] namespace probe failed ({e}) — staying in PID mode")
        return
    if ours & resident:
        log.info(
            f"[gpu-gate] PID mode confirmed: the driver reports our own "
            f"{sorted(ours & resident)} holding GPU contexts"
        )
        return
    if not resident:
        # Inconclusive, not a mismatch: Basalt is "ready" before it has loaded
        # anything (it loads on first use), so it may legitimately own no
        # context yet. No evidence the namespaces differ — stay in PID mode and
        # the probe runs again at the next start.
        log.info("[gpu-gate] namespace probe inconclusive (the driver reports no "
                 "compute apps yet) — staying in PID mode")
        return
    _gpu_pid_ns_mismatch = True
    log.warning(
        f"[gpu-gate] driver compute-apps {sorted(resident)} contain none of our "
        f"Basalt pids {sorted(ours)} — PID namespace mismatch, the gate switches "
        "to per-GPU VRAM-vs-baseline mode"
    )
    if not _foreign_vram_mib:
        # Late baseline: it already includes Basalt's own footprint, so the
        # threshold is too generous and the gate may pass early. Documented
        # trade-off — a gate that sometimes does not wait is still not a
        # deadlock, and PID mode was never going to work here.
        log.warning("[gpu-gate] no startup baseline — capturing it now (includes "
                    "Basalt's own VRAM: fallback waits will be optimistic)")
        await capture_foreign_vram_baseline()


async def wait_gpu_quiescence(
    killed_pids: Optional[set[int]] = None,
    timeout: int = GPU_QUIESCENCE_TIMEOUT,
    poll: int = GPU_QUIESCENCE_POLL,
) -> bool:
    """Wait until the driver has really released a killed Basalt's GPU contexts.

    Called by the handoff path AFTER stop_basalt() and BEFORE the replacement
    is loaded. Semantics, deliberately soft:

      True  — quiescence confirmed, or nothing to wait for / gate disabled.
      False — we gave up (timeout or repeated poll failures). Logged as a
              WARNING and the caller proceeds anyway: the pre-gate behaviour
              (one failed load + a fast P3v2 exit) is better than a deadlock.

    Args:
        killed_pids: PIDs to look for in the driver's compute-app list; defaults
            to what stop_basalt() recorded just before it pulled the trigger.
        timeout: total seconds to wait before proceeding anyway.
        poll: seconds between polls; each poll is exactly one nvidia-smi call.
    """
    pids = set(_basalt_killed_pids) if killed_pids is None else set(killed_pids)
    fallback = _gpu_pid_ns_mismatch

    if not _gpu_gate_enabled:
        log.info("[gpu-gate] disabled (no usable nvidia-smi) — proceeding")
        return True
    if fallback and not _foreign_vram_mib:
        log.warning("[gpu-gate] baseline mode but no startup baseline captured "
                    "— skipping the wait")
        return True
    if not fallback and not pids:
        log.info("[gpu-gate] no Basalt PIDs recorded — nothing to wait for")
        return True

    mode = "vram-baseline" if fallback else "pid"
    # fallback mode: a card is "back to normal" strictly below its own baseline
    # plus the margin — a global threshold would put every other resident of
    # the cards (pinned rewriter, future Handy) under the gate too.
    limits = {
        g: base + GPU_QUIESCENCE_MARGIN_MIB for g, base in _foreign_vram_mib.items()
    }
    started = time.time()
    failures = 0
    polls = 0
    resident: object = None
    log.info(
        f"[gpu-gate] waiting for the driver to release the GPUs "
        f"(mode={mode}{'' if fallback else ', pids=' + str(sorted(pids))}, "
        f"timeout={timeout}s)..."
    )
    while True:
        polls += 1
        try:
            if fallback:
                used = await asyncio.to_thread(_gpu_memory_used_mib)
                # strictly BELOW baseline + margin counts as released (a card
                # sitting exactly on the limit is still holding ours). A card
                # with no baseline (appeared later) is none of our business.
                over = {
                    g: m for g, m in used.items()
                    if g in limits and m >= limits[g]
                }
                resident = over or None
                settled = not over
            else:
                still_there = pids & await asyncio.to_thread(_gpu_compute_app_pids)
                resident = still_there or None
                settled = not still_there
        except Exception as e:
            failures += 1
            log.warning(
                f"[gpu-gate] poll {polls} failed ({failures}/"
                f"{GPU_QUIESCENCE_MAX_POLL_FAILURES}): {e}"
            )
            if failures >= GPU_QUIESCENCE_MAX_POLL_FAILURES:
                log.warning(
                    "[gpu-gate] nvidia-smi unusable during the wait — proceeding "
                    "unchecked (worst case: the replacement load fails fast and "
                    "the router retries)"
                )
                return False
        else:
            failures = 0
            if settled:
                log.info(
                    f"[gpu-gate] GPUs quiescent after "
                    f"{int(time.time() - started)}s ({polls} polls) — safe to "
                    "load the replacement"
                )
                return True

        if time.time() - started >= timeout:
            break
        await asyncio.sleep(poll)

    log.warning(
        f"[gpu-gate] TIMEOUT after {int(time.time() - started)}s "
        f"({polls} polls, mode={mode}): still resident = {resident}"
        + (f", per-GPU limits = {limits}" if fallback else "")
        + " — proceeding anyway, the replacement load may fail with an "
        "OOM/CUDA-init error (that is now a fast exit, not a 10-minute stall)"
    )
    return False


async def stop_basalt() -> None:
    """Stop Basalt and make sure the GPUs and the port are actually released.

    Basalt ignores SIGTERM (verified 30/10): terminate() would look like a
    clean shutdown while the engine keeps the cards claimed. So: SIGKILL the
    process group, reap the direct child, then wait for the port to close. If
    something still holds it (a child that escaped the group), SIGKILL the
    port owner found through /proc — but only when it is a basalt process.

    Note what this does NOT do: it does not wait for the VRAM. A closed port
    only means the socket died; the handoff caller (load_model) runs the GPU
    quiescence gate after this returns, because the PIDs have to be collected
    here, while they still exist.
    """
    global basalt_proc, _basalt_killed_pids
    if basalt_proc is not None and basalt_proc.poll() is None:
        # Before the kill: once SIGKILL lands the /proc entries are gone and
        # the gate would have nothing to match against nvidia-smi. Kept in a
        # module global (not cleared when there was no live process) so a
        # watcher cleanup followed by a handoff still knows who to look for.
        _basalt_killed_pids = await asyncio.to_thread(_process_group_pids, basalt_proc.pid)
        log.info(
            f"[basalt] SIGKILL process group (Basalt ignores SIGTERM) — "
            f"pids={sorted(_basalt_killed_pids)}"
        )
        await asyncio.to_thread(_kill_process_group, basalt_proc)
        try:
            await asyncio.to_thread(basalt_proc.wait, 10)
        except subprocess.TimeoutExpired:
            log.warning("[basalt] direct child still alive after SIGKILL of its group")
        except Exception as e:
            log.debug(f"[basalt] wait after kill failed: {e}")
    basalt_proc = None

    for _ in range(max(1, BASALT_PORT_FREE_TIMEOUT // BASALT_PORT_FREE_POLL)):
        if not await asyncio.to_thread(_port_in_use, BASALT_PORT):
            return
        await asyncio.sleep(BASALT_PORT_FREE_POLL)

    killed = await _basalt_kill_port_owner()
    for _ in range(5):
        if not await asyncio.to_thread(_port_in_use, BASALT_PORT):
            return
        await asyncio.sleep(BASALT_PORT_FREE_POLL)
    log.error(
        f"[basalt] port {BASALT_PORT} still busy after {BASALT_PORT_FREE_TIMEOUT}s "
        f"(stray port owner killed={killed}) — the next start may fail to bind"
    )


# ---------------------------------------------------------------------------
# Router Process Management (startup/shutdown only)
# ---------------------------------------------------------------------------


def _get_router_binary() -> str:
    """Get the binary to use for the router."""
    if USE_EXPERIMENTAL:
        return CONFIG["llama_server"]["binary_experimental"]
    return CONFIG["llama_server"]["binary"]


async def start_router():
    """Start llama-server in router mode with --models-preset.

    This is called once at startup. The router manages model loading/unloading.
    Uses models-experimental.ini (with speculative decoding) for BeeLlama,
    or models.ini (standard) for llama.cpp.
    """
    global llama_proc
    binary = _get_router_binary()

    # Pick the correct preset file based on mode
    if USE_EXPERIMENTAL:
        preset_path = "models-experimental.ini"
    else:
        preset_path = "models.ini"

    if not os.path.isfile(preset_path):
        log.error(f"[router] Preset file not found: {preset_path}")
        raise RuntimeError(f"Models preset file not found: {preset_path}")

    args = [
        binary,
        "--models-preset", preset_path,
        "--models-max", str(ROUTER_MODELS_MAX),
        "--port", str(LLAMA_PORT),
        "--host", "127.0.0.1",
    ]

    log.info(f"[router] Starting llama-server router mode: {' '.join(args)}")

    async def _spawn_router() -> None:
        """Spawn the router process (module-global llama_proc)."""
        global llama_proc
        if DEBUG_MODE:
            llama_proc = subprocess.Popen(
                args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                bufsize=1, universal_newlines=False
            )

            # Read stderr line-by-line in real-time (non-blocking)
            #
            # P2 observability check (31/10, for the 27B that died with rc=1):
            # the router DOES forward every line its model instances print —
            # b11189 tools/server/server-models.cpp, server_monitor::on_line()
            # calls LOG("[%5d] %s", port, line), and plain LOG() is
            # LOG_LEVEL_OUTPUT (common/log.h), i.e. printed at ANY verbosity,
            # with the child's stdout+stderr already merged at spawn
            # (subprocess_option_combined_stdout_stderr). So there is NO router
            # flag to add here: nothing gets filtered on the way up, and
            # raising --verbosity would only add the router's own debug lines.
            # Conclusion: on 31/10 the 27B child really did print nothing
            # before exiting (killed in CUDA init, output lost with it) — the
            # useful signal is the exit code, which the router exposes and
            # get_router_model_failure() now reads. TODO(observability, only if
            # a future death is still unexplained): capture the instance's own
            # port/log file from models.ini; do NOT build log plumbing for a
            # failure the P1 gate now prevents.
            async def log_stderr():
                """Read stderr line by line and log in real-time."""
                proc = llama_proc
                if not proc or not proc.stderr:
                    return
                try:
                    while True:
                        line = await asyncio.to_thread(proc.stderr.readline)
                        if not line:
                            break
                        text = line.decode("utf-8", errors="replace").rstrip()
                        if text:
                            log.info(f"[llama-server] {text}")
                except Exception as e:
                    log.error(f"[llama-server] stderr reader error: {e}")

            asyncio.create_task(log_stderr())
        else:
            llama_proc = subprocess.Popen(
                args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )

    # Spawn + health check, with one retry. The retry guards the desync
    # where our spawn fails to bind (port still held by a stray router)
    # but wait_for_router() returns True because the STRAY answers /health —
    # leaving llama_proc pointing at a dead process. That desync is what
    # fed the "Router is dead" restart storm.
    for attempt in (1, 2):
        await _spawn_router()
        ok = await wait_for_router()
        proc_alive = llama_proc is not None and llama_proc.poll() is None
        if ok and proc_alive:
            log.info("[router] Router mode started and healthy")
            return
        log.warning(
            f"[router] spawn attempt {attempt} unhealthy "
            f"(health={ok}, our_proc_alive={proc_alive}) — "
            f"killing stray router holding the port and retrying"
        )
        llama_proc = None
        try:
            await asyncio.to_thread(
                subprocess.run, ["pkill", "-9", "-f", binary],
                capture_output=True, timeout=10,
            )
        except Exception as e:
            log.warning(f"[router] stray router pkill failed: {e}")
        await asyncio.sleep(3)
    raise RuntimeError(
        f"Router failed to start within {STARTUP_TIMEOUT}s"
    )


# ---------------------------------------------------------------------------
# Token counting via tiktoken
# ---------------------------------------------------------------------------
_tiktoken_cache: dict[str, tiktoken.Encoding] = {}


def _get_encoding(model_name: str) -> tiktoken.Encoding:
    """Return a tiktoken.Encoding for the given model, cached in memory."""
    encoding_name = MODELS.get(model_name, {}).get("tokenizer_encoding", "cl100k_base")
    if encoding_name not in _tiktoken_cache:
        _tiktoken_cache[encoding_name] = tiktoken.get_encoding(encoding_name)
    return _tiktoken_cache[encoding_name]


async def count_tokens(text: str, model_name: str) -> int:
    """Count tokens using tiktoken, offloaded to a thread to avoid blocking the event loop."""
    enc = _get_encoding(model_name)
    return len(await asyncio.to_thread(enc.encode, text, disallowed_special=()))


def resolve_model(requested: str) -> str:
    if requested in MODELS:
        return requested
    raise ValueError(f"Unknown model '{requested}'. Available: {list(MODELS.keys())}")


def resolve_alias(requested) -> tuple[str, bool]:
    """Map a role alias (config `aliases:`) to its canonical model name.

    Boundary-only translation (P5): called once per routed request, before
    `resolve_model()` and before any backend dispatch, so everything downstream
    sees the canonical key.

    Args:
        requested: The `model` field exactly as the client sent it.

    Returns:
        (name, used_alias): the canonical key plus True when `requested` is
        EXACTLY an alias; otherwise (requested, False) — a canonical name is
        returned untouched, and so is any near-miss (no fuzzy matching), which
        keeps the existing unknown-model behaviour intact.
    """
    target = ALIASES.get(requested) if isinstance(requested, str) else None
    if target is None:
        return requested, False
    return target, True


def _model_backend(model_name: str) -> str:
    """Which engine serves a configured model.

    The `backend:` field of the model entry in config.yaml is the single
    switch between the two MoE engines ('strata' | 'basalt'); an entry
    without the field is a llama.cpp router model.

    Args:
        model_name: Model key as configured in config.yaml.

    Returns:
        'strata', 'basalt' or 'llama' (lowercased, 'llama' when unset).
    """
    return str(MODELS.get(model_name, {}).get("backend", "llama")).lower()


# ---------------------------------------------------------------------------
# Proxy Request Handler
# ---------------------------------------------------------------------------


async def _proxy_strata(request: Request, path: str, body: bytes, body_json: dict,
                        model_name: str, is_stream: bool, user_id: str,
                        client_ip: str, input_tokens: int):
    """Proxy a request to the Strata backend (S1).

    GPU handoff: Strata is single-GPU and needs the llama.cpp model unloaded
    first (models_max=1, one 5090). On the first Strata request we unload the
    llama model, spawn Strata, and proxy. The reverse handoff (Strata -> llama)
    happens in load_model() when a llama model is requested while Strata runs.

    Strata is single-session (one request at a time) — the server serializes
    internally, so we just proxy; concurrent requests queue in Strata's FIFO.
    """
    global current_model, active_requests, last_request_time
    async with strata_lock:
        if not await is_strata_alive():
            # Free the GPU: unload the llama model (if one is loaded) before
            # Strata starts, so both don't fight for VRAM.
            if current_model:
                log.info(f"[strata] Handoff: unloading llama model {current_model} to free GPU")
                try:
                    await unload_model_via_router(current_model)
                except Exception as e:
                    log.warning(f"[strata] llama unload before Strata start failed: {e}")
                current_model = None
            try:
                await start_strata()
            except RuntimeError as e:
                log.error(f"[strata] Failed to start Strata: {e}")
                await rate_limiter.release(client_ip)
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": {
                            "message": "Strata backend unavailable. Please try again later.",
                            "type": "service_unavailable",
                        }
                    },
                )
        current_model = model_name

    async with _active_requests_lock:
        active_requests += 1
    last_request_time = time.time()

    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length")
    }
    timeout = aiohttp.ClientTimeout(total=3600)

    async def track_cost(i: int, o: int):
        if i > 0 or o > 0:
            await cost_tracker.record(model=model_name, input_tokens=i,
                                      output_tokens=o, user=user_id)

    if is_stream:
        output_buffer: list[str] = []

        async def stream_gen():
            global active_requests
            try:
                async with _llama_session.request(
                    method=request.method,
                    url=f"{STRATA_URL}{path}",
                    headers=headers,
                    data=body,
                    timeout=timeout,
                ) as resp:
                    async for chunk in resp.content.iter_any():
                        yield chunk
                        text = chunk.decode("utf-8", errors="replace")
                        for line in text.split("\n"):
                            if not line.startswith("data: "):
                                continue
                            payload = line[6:]
                            if payload == "[DONE]":
                                continue
                            try:
                                sse_data = json.loads(payload)
                            except json.JSONDecodeError:
                                continue
                            for choice in sse_data.get("choices", []):
                                delta = choice.get("delta")
                                if delta:
                                    c = delta.get("content", "")
                                    if c:
                                        output_buffer.append(c)
                                    r = delta.get("reasoning_content", "")
                                    if r:
                                        output_buffer.append(r)
            except (aiohttp.ClientError, ConnectionError, asyncio.CancelledError) as e:
                # A CancelledError here means the CLIENT went away mid-stream
                # (uvicorn/anyio cancels this generator) — the strata upstream
                # is fine. Only real upstream drops deserve ERROR.
                if isinstance(e, asyncio.CancelledError):
                    log.info(
                        "[strata][stream] client disconnected mid-stream "
                        f"(cancelled): {e}"
                    )
                else:
                    log.error(f"[strata][stream] Upstream connection lost: {e}")
                error_event = {
                    "error": {
                        "message": "Strata server connection lost",
                        "type": "upstream_disconnected",
                    }
                }
                yield f"data: {json.dumps(error_event)}\n\n".encode("utf-8")
            except Exception as e:
                log.error(f"[strata][stream] Error: {e}")
            finally:
                async with _active_requests_lock:
                    active_requests -= 1
                await rate_limiter.release(client_ip)
                output_tokens = 0
                if output_buffer:
                    output_tokens = await count_tokens("".join(output_buffer), model_name)
                log.info(f"[strata][stream] tiktoken counts: in={input_tokens}, out={output_tokens}")
                cost_task = asyncio.create_task(track_cost(input_tokens, output_tokens))
                _pending_cost_tasks.add(cost_task)
                cost_task.add_done_callback(_pending_cost_tasks.discard)

        return StreamingResponse(
            stream_gen(), status_code=200, media_type="text/event-stream"
        )

    # Non-streaming
    else:
        try:
            async with _llama_session.request(
                method=request.method,
                url=f"{STRATA_URL}{path}",
                headers=headers,
                data=body,
                timeout=timeout,
            ) as resp:
                content = await resp.read()
                response_json = json.loads(content)
                native_usage = response_json.get("usage", {})
                native_input = native_usage.get("prompt_tokens", 0)
                native_output = native_usage.get("completion_tokens", 0)
                if native_input and native_output:
                    final_input, final_output = native_input, native_output
                else:
                    final_input = input_tokens
                    output_text = ""
                    for choice in response_json.get("choices", []):
                        c = choice.get("message", {}).get("content", "") or ""
                        if c:
                            output_text += c
                    final_output = await count_tokens(output_text, model_name) if output_text else 0
                task = asyncio.create_task(track_cost(final_input, final_output))
                _pending_cost_tasks.add(task)
                task.add_done_callback(_pending_cost_tasks.discard)
                _inject_usage(response_json, final_input, final_output)
                return JSONResponse(
                    content=response_json,
                    status_code=200 if "choices" in response_json else resp.status,
                )
        except (asyncio.TimeoutError, asyncio.CancelledError):
            log.error("[strata] Upstream request timed out")
            return JSONResponse(
                status_code=504,
                content={"error": {"message": "Strata model server timed out", "type": "timeout"}},
            )
        except Exception as e:
            log.error(f"[strata] Upstream request failed: {e}")
            return JSONResponse(
                status_code=502,
                content={"error": {"message": "Strata model server error", "type": "server_error", "detail": str(e)}},
            )
        finally:
            async with _active_requests_lock:
                active_requests -= 1
            await rate_limiter.release(client_ip)


async def _proxy_basalt(request: Request, path: str, body: bytes, body_json: dict,
                        model_name: str, is_stream: bool, user_id: str,
                        client_ip: str, input_tokens: int, req_id: int):
    """Proxy a request to the Basalt backend (P2).

    GPU handoff (one backend at a time, models_max=1): before Basalt starts we
    unload the llama model and stop Strata if either holds the cards. The
    reverse handoff (Basalt -> llama) is in load_model().

    The delta convention is Basalt's own: thinking streams as delta
    `reasoning_content` and tool_calls are native (verified by the P1 probe),
    identical to Strata — so the existing reasoning promotion applies
    unchanged and no mapping is needed here.

    Start circuit breaker: when the consecutive-failure counter has reached
    basalt.max_consecutive_start_failures this returns a 503 BEFORE taking
    basalt_lock, before any handoff and before any spawn. Skipping the handoff
    matters as much as skipping the spawn — a request that is not allowed to
    start anything must not be able to evict the llama model that is serving
    traffic to pay for an attempt that will never happen.

    Unlike the Strata path, this request IS registered in _inflight_requests
    (refreshed chunk-per-chunk on the stream) so the watchdog sees Basalt
    streams from day one — the known Strata blind spot is not repeated.
    Registration happens after the handoff, mirroring the llama path (which
    registers after load_model): a ~40 min cold load must not be watched as a
    wedged stream.

    Args:
        req_id: Watchdog request id allocated by proxy_request.
    """
    global current_model, active_requests, last_request_time
    if _basalt_circuit_is_open():
        # Fail fast, no side effects: no spawn, no llama unload, no Strata
        # stop, no current_model change, no inflight/watchdog registration.
        _basalt_log_circuit_refusal()
        await rate_limiter.release(client_ip)
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "message": _basalt_circuit_message(),
                    "type": "service_unavailable",
                    "code": "basalt_start_circuit_open",
                }
            },
        )
    async with basalt_lock:
        if not await is_basalt_alive():
            # Free the GPUs: unload the llama model (if one is loaded) before
            # Basalt starts, so both don't fight for VRAM.
            if current_model:
                log.info(f"[basalt] Handoff: unloading llama model {current_model} to free GPU")
                try:
                    await unload_model_via_router(current_model)
                except Exception as e:
                    log.warning(f"[basalt] llama unload before Basalt start failed: {e}")
                current_model = None
            # Basalt and Strata are the same engine class on the same cards:
            # if the other MoE backend runs, it goes first.
            if strata_proc is not None and strata_proc.poll() is None:
                log.info("[basalt] Handoff: stopping Strata (one MoE backend at a time)")
                async with strata_lock:
                    await stop_strata()
            try:
                await start_basalt()
            except Exception as e:
                # Count EVERY escaping exception, not just RuntimeError: a
                # FileNotFoundError on the engine tree is the most structural
                # failure there is and the breaker must see it. The reply
                # stays as shipped though — a non-RuntimeError is a scheduler
                # bug, and swallowing it into a 503 would hide it (it still
                # counts, so the loop around it is bounded either way).
                failures = await _basalt_note_start_failure(e)
                log.error(
                    f"[basalt] Failed to start Basalt: {e} "
                    f"(consecutive start failures: {failures}"
                    f"/{BASALT_MAX_CONSECUTIVE_START_FAILURES or 'off'})"
                )
                if not isinstance(e, RuntimeError):
                    raise
                await rate_limiter.release(client_ip)
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": {
                            "message": "Basalt backend unavailable. Please try again later.",
                            "type": "service_unavailable",
                        }
                    },
                )
        current_model = model_name

    # Basalt 404s any request whose `model` field is not one of its served
    # names (serve/handler.py served_names check) — clients send OUR label,
    # so rewrite the field to the engine's alias before forwarding. Cost
    # tracking and the client-visible name keep `model_name` untouched.
    alias = await basalt_model_alias()
    if alias and isinstance(body_json, dict) and body_json.get("model") not in (None, alias):
        body_json = {**body_json, "model": alias}
        body = json.dumps(body_json).encode("utf-8")

    async with _active_requests_lock:
        active_requests += 1
    last_request_time = time.time()

    # Watchdog: arm this request now that the engine is up (see docstring).
    async with _inflight_lock:
        _inflight_requests[req_id] = time.time()
        _basalt_req_ids.add(req_id)

    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length")
    }
    timeout = aiohttp.ClientTimeout(total=3600)

    async def track_cost(i: int, o: int):
        if i > 0 or o > 0:
            await cost_tracker.record(model=model_name, input_tokens=i,
                                      output_tokens=o, user=user_id)

    if is_stream:
        output_buffer: list[str] = []

        async def stream_gen():
            global active_requests
            try:
                async with _llama_session.request(
                    method=request.method,
                    url=f"{BASALT_URL}{path}",
                    headers=headers,
                    data=body,
                    timeout=timeout,
                ) as resp:
                    async for chunk in resp.content.iter_any():
                        # Watchdog: Basalt produced output — refresh THIS
                        # request's clock (and mark it as a basalt request).
                        async with _inflight_lock:
                            _inflight_requests[req_id] = time.time()
                            _basalt_req_ids.add(req_id)
                        yield chunk
                        text = chunk.decode("utf-8", errors="replace")
                        for line in text.split("\n"):
                            if not line.startswith("data: "):
                                continue
                            payload = line[6:]
                            if payload == "[DONE]":
                                continue
                            try:
                                sse_data = json.loads(payload)
                            except json.JSONDecodeError:
                                continue
                            for choice in sse_data.get("choices", []):
                                delta = choice.get("delta")
                                if delta:
                                    c = delta.get("content", "")
                                    if c:
                                        output_buffer.append(c)
                                    # Basalt streams thinking as delta
                                    # `reasoning_content` (same convention as
                                    # Strata) — counted like content.
                                    r = delta.get("reasoning_content", "")
                                    if r:
                                        output_buffer.append(r)
            except (aiohttp.ClientError, ConnectionError, asyncio.CancelledError) as e:
                # A CancelledError here means the CLIENT went away mid-stream
                # (uvicorn/anyio cancels this generator) — the basalt upstream
                # is fine. Only real upstream drops deserve ERROR.
                if isinstance(e, asyncio.CancelledError):
                    log.info(
                        "[basalt][stream] client disconnected mid-stream "
                        f"(cancelled): {e}"
                    )
                else:
                    log.error(f"[basalt][stream] Upstream connection lost: {e}")
                error_event = {
                    "error": {
                        "message": "Basalt server connection lost",
                        "type": "upstream_disconnected",
                    }
                }
                yield f"data: {json.dumps(error_event)}\n\n".encode("utf-8")
            except Exception as e:
                log.error(f"[basalt][stream] Error: {e}")
            finally:
                # Watchdog: no longer observable — stop tracking this request.
                async with _inflight_lock:
                    _inflight_requests.pop(req_id, None)
                    _basalt_req_ids.discard(req_id)
                async with _active_requests_lock:
                    active_requests -= 1
                await rate_limiter.release(client_ip)
                output_tokens = 0
                if output_buffer:
                    output_tokens = await count_tokens("".join(output_buffer), model_name)
                log.info(f"[basalt][stream] tiktoken counts: in={input_tokens}, out={output_tokens}")
                cost_task = asyncio.create_task(track_cost(input_tokens, output_tokens))
                _pending_cost_tasks.add(cost_task)
                cost_task.add_done_callback(_pending_cost_tasks.discard)

        return StreamingResponse(
            stream_gen(), status_code=200, media_type="text/event-stream"
        )

    # Non-streaming
    else:
        try:
            async with _llama_session.request(
                method=request.method,
                url=f"{BASALT_URL}{path}",
                headers=headers,
                data=body,
                timeout=timeout,
            ) as resp:
                content = await resp.read()
                response_json = json.loads(content)
                native_usage = response_json.get("usage", {})
                native_input = native_usage.get("prompt_tokens", 0)
                native_output = native_usage.get("completion_tokens", 0)
                if native_input and native_output:
                    final_input, final_output = native_input, native_output
                else:
                    final_input = input_tokens
                    output_text = ""
                    for choice in response_json.get("choices", []):
                        message = choice.get("message", {})
                        c = message.get("content", "") or ""
                        r = message.get("reasoning_content", "") or ""
                        # Thinking tokens are billed like content — count them
                        # here exactly as the stream path counts delta
                        # `reasoning_content`.
                        output_text += c + r
                    final_output = await count_tokens(output_text, model_name) if output_text else 0
                task = asyncio.create_task(track_cost(final_input, final_output))
                _pending_cost_tasks.add(task)
                task.add_done_callback(_pending_cost_tasks.discard)
                _inject_usage(response_json, final_input, final_output)
                return JSONResponse(
                    content=response_json,
                    status_code=200 if "choices" in response_json else resp.status,
                )
        except (asyncio.TimeoutError, asyncio.CancelledError):
            log.error("[basalt] Upstream request timed out")
            return JSONResponse(
                status_code=504,
                content={"error": {"message": "Basalt model server timed out", "type": "timeout"}},
            )
        except Exception as e:
            log.error(f"[basalt] Upstream request failed: {e}")
            return JSONResponse(
                status_code=502,
                content={"error": {"message": "Basalt model server error", "type": "server_error", "detail": str(e)}},
            )
        finally:
            async with _active_requests_lock:
                active_requests -= 1
            # Watchdog: request done (success, 504 or 502) — single cleanup
            # point for every non-streaming exit path.
            async with _inflight_lock:
                _inflight_requests.pop(req_id, None)
                _basalt_req_ids.discard(req_id)
            await rate_limiter.release(client_ip)


async def proxy_request(request: Request, path: str):
    global last_request_time, active_requests, _pending_cost_tasks, current_model, _req_id_counter

    body = await request.body()
    try:
        body_json = json.loads(body) if body else {}
    except Exception:
        body_json = {}

    # Extract user identity: IP always, name from body `user` or `X-User-Email` header
    client_ip = request.client.host or "unknown"
    user_name = body_json.get("user") or request.headers.get("X-User-Email")
    user_id = f"ip:{client_ip} | {user_name or 'anonymous'}"

    # Server-level probes and malformed requests must not trigger model loads.
    # Real completion requests always carry a `model` field; anything without
    # one is a metadata probe or a client bug — reject it cleanly (no model
    # load, no cost entry, no rate-limit budget consumed).
    if not isinstance(body_json, dict) or "model" not in body_json:
        log.info(f"[proxy] No 'model' in body for {path} ({user_id}) — rejecting probe")
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": "Missing required 'model' field",
                    "type": "invalid_request_error",
                }
            },
        )

    # Resolve the model up front so unknown names get a clean 404 instead of
    # an unhandled ValueError (500) deep in the proxy path.
    #
    # P5: role aliases are rewritten HERE — after parsing/identity, before
    # resolve_model() and before every routing decision below — so the Basalt
    # and Strata dispatch, load_model() and the GPU handoff, the watchdog,
    # the body forwarded upstream and cost attribution all see the canonical
    # key. `body` is re-serialised from body_json further down, so the rewrite
    # reaches the engine too. A raw canonical name takes the untouched path
    # (used_alias False) exactly as before aliases existed.
    requested_model, used_alias = resolve_alias(body_json["model"])
    if used_alias:
        # One line per request so unmigrated clients stay countable in the log.
        log.info(
            f"[alias] {path}: model '{body_json['model']}' -> "
            f"'{requested_model}' for {user_id}"
        )
        body_json["model"] = requested_model
    try:
        model_name = resolve_model(requested_model)
    except ValueError as e:
        log.warning(f"[proxy] Unknown model '{requested_model}' from {user_id}")
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": str(e),
                    "type": "invalid_request_error",
                }
            },
        )

    # (#4) Rate limiting check
    allowed, rate_msg, retry_after = await rate_limiter.acquire(client_ip)
    if not allowed:
        log.warning(f"[rate_limit] {client_ip}: {rate_msg}")
        return JSONResponse(
            status_code=429,
            content={"error": {"message": rate_msg, "type": "rate_limit_exceeded"}},
            headers={"Retry-After": str(retry_after)},
        )

    # Flatten $defs/$ref in tool schemas — llama-server grok parser cannot resolve them.
    if body_json.get("tools"):
        model_config = MODELS.get(model_name, {})
        if "schema" in model_config:
            body_json = _flatten_tool_schemas(body_json, model_name=model_name)

    body = json.dumps(body_json).encode()

    msgs = body_json.get("messages", [])
    if len(msgs) > 2:
        last_msgs = [m for m in msgs if m.get("role") != "system"][-2:]
        log.debug(
            f"[proxy] last msgs ({len(msgs)} total): {json.dumps(last_msgs)[:3000]}"
        )
    is_stream = body_json.get("stream", False)

    # -----------------------------------------------------------------------
    # Basalt backend (P2): Flash Next requests go to Basalt, NOT the llama.cpp
    # router. Same placement rule as the Strata branch below — this must run
    # BEFORE the router health gate and load_model(): Basalt owns this model
    # (no path/sha256 in the router), so the router can't load it and would
    # 502. _proxy_basalt does the GPU handoff (unloads the llama model, stops
    # Strata, spawns Basalt, proxies).
    #
    # The switch is the model entry's `backend:` field, NOT membership in
    # BASALT_MODELS: both backends list the same model name (that is what
    # makes the flip a one-line config change), so gating on the set alone
    # would silently hijack Strata before the flip.
    # -----------------------------------------------------------------------
    if model_name in BASALT_MODELS and _model_backend(model_name) == "basalt":
        input_tokens = await count_tokens(json.dumps(msgs), model_name)
        # Watchdog: allocate the request id here (the llama path does it after
        # load_model); _proxy_basalt arms the clock once the engine is up.
        async with _req_id_lock:
            _req_id_counter += 1
            req_id = _req_id_counter
        return await _proxy_basalt(request, path, body, body_json, model_name,
                                   is_stream, user_id, client_ip, input_tokens,
                                   req_id)

    # -----------------------------------------------------------------------
    # Strata backend (S1): Flash Next requests go to Strata, NOT the llama.cpp
    # router. This must run BEFORE the router health gate and load_model()
    # below: Strata owns this model (no path/sha256 in the router), so the
    # router can't load it and would 502. _proxy_strata does the GPU handoff
    # (unloads the llama model to free VRAM, spawns Strata, proxies). The
    # reverse handoff (Strata -> llama) happens in load_model().
    # -----------------------------------------------------------------------
    if model_name in STRATA_MODELS:
        input_tokens = await count_tokens(json.dumps(msgs), model_name)
        return await _proxy_strata(request, path, body, body_json, model_name,
                                   is_stream, user_id, client_ip, input_tokens)

    # Helper to record cost tracking
    async def track_cost(input_tokens: int, output_tokens: int):
        if input_tokens > 0 or output_tokens > 0:
            await cost_tracker.record(
                model=model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                user=user_id,
            )

    # -----------------------------------------------------------------------
    # Router health gate: detect dead router and attempt lazy restart.
    # Only restarts on-demand at request time — no background auto-restart.
    # -----------------------------------------------------------------------
    if not await is_router_alive():
        log.warning("[proxy] Router is dead — attempting lazy restart...")
        try:
            # Serialize with the watchdog's recovery: without the lock, a
            # client retry and a watchdog restart both call stop+start in
            # parallel and kill each other's spawn (port 8082 bind storm).
            async with router_restart_lock:
                if not await is_router_alive():
                    # Re-check under the lock: another caller may have
                    # already restarted the router while we waited.
                    await _stop_dead_router()
                    await start_router()
            if await is_router_alive():
                log.info("[proxy] Router restarted successfully")
            else:
                raise RuntimeError("router not healthy after restart")
        except RuntimeError as e:
            log.error(f"[proxy] Router restart failed: {e}")
            current_model = None  # Reset so next request doesn't assume a model is loaded
            await rate_limiter.release(client_ip)
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "message": "Model server is unavailable. Please try again later.",
                        "type": "service_unavailable",
                    }
                },
            )

    # (Router mode) Load model via router API if not already loaded
    # Uses load_model() which waits for the model to be ready in VRAM before returning
    try:
        await load_model(model_name)
    except RuntimeError as e:
        log.error(f"[proxy] Failed to load {model_name}: {e}")
        await rate_limiter.release(client_ip)
        return JSONResponse(
            status_code=502,
            content={"error": {"message": str(e), "type": "upstream_error"}},
        )

    async with _active_requests_lock:
        active_requests += 1

    # Watchdog: register this request so the monitor tracks its token flow
    # per-request (the clock starts here and covers the prefill phase).
    async with _req_id_lock:
        _req_id_counter += 1
        req_id = _req_id_counter
    async with _inflight_lock:
        _inflight_requests[req_id] = time.time()

    last_request_time = time.time()

    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length")
    }
    # Upstream timeout: must cover long single-shot generations (e.g. Graft
    # --deep concept synthesis on a thinking model) and long tool-call turns.
    # Was 600s — cut Graft's synthesis batch and long non-streaming requests.
    timeout = aiohttp.ClientTimeout(total=3600)

    # Count input tokens via tiktoken (per-request, no cross-contamination)
    input_text = json.dumps(msgs)
    input_tokens = await count_tokens(input_text, model_name)

    if is_stream:
        # Mutable container so the nested generator can accumulate output text
        output_buffer: list[str] = []

        async def stream_gen():
            """Pass-through streaming generator with cost tracking."""
            global active_requests
            try:
                async with _llama_session.request(
                    method=request.method,
                    url=f"{LLAMA_URL}{path}",
                    headers=headers,
                    data=body,
                    timeout=timeout,
                ) as resp:
                    async for chunk in resp.content.iter_any():
                        # Watchdog: child produced output — refresh THIS
                        # request's last-activity time (hot path, dict update).
                        async with _inflight_lock:
                            _inflight_requests[req_id] = time.time()
                        yield chunk
                        text = chunk.decode("utf-8", errors="replace")
                        for line in text.split("\n"):
                            if not line.startswith("data: "):
                                continue
                            payload = line[6:]
                            if payload == "[DONE]":
                                continue
                            try:
                                sse_data = json.loads(payload)
                            except json.JSONDecodeError:
                                continue

                            for choice in sse_data.get("choices", []):
                                if choice.get("finish_reason") == "length":
                                    log.warning(
                                        f"[stream] {model_name} hit max output token limit "
                                        f"(finish_reason=length) — response truncated. "
                                        f"Raise the client's max_tokens setting."
                                    )
                                delta = choice.get("delta")
                                if delta:
                                    delta_content = delta.get("content", "")
                                    if delta_content:
                                        output_buffer.append(delta_content)
                                    reasoning = delta.get("reasoning_content", "")
                                    if reasoning:
                                        output_buffer.append(reasoning)
                                    for tc in delta.get("tool_calls", []):
                                        args_text = tc.get("function", {}).get("arguments", "")
                                        if args_text:
                                            output_buffer.append(args_text)
            except (aiohttp.ClientError, ConnectionError, asyncio.CancelledError) as e:
                # CancelledError = the CLIENT went away mid-stream, the model
                # server is fine. Only real upstream drops deserve ERROR.
                if isinstance(e, asyncio.CancelledError):
                    log.info(
                        f"[stream] client disconnected mid-stream (cancelled): {e}"
                    )
                else:
                    log.error(f"[stream] Upstream connection lost: {e}")
                # Yield a proper error event so the client knows the stream died
                error_event = {
                    "error": {
                        "message": "Model server connection lost",
                        "type": "upstream_disconnected",
                    }
                }
                yield f"data: {json.dumps(error_event)}\n\n".encode("utf-8")
            except Exception as e:
                log.error(f"[stream] Error: {e}")
            finally:
                # Watchdog: no longer observable — stop tracking this request
                async with _inflight_lock:
                    _inflight_requests.pop(req_id, None)
                # Guaranteed cleanup FIRST: a client disconnect raises
                # GeneratorExit at the current yield point, which skips all
                # code after it — so the counter release must run before any
                # further yield or it leaks the rate-limit slot forever.
                async with _active_requests_lock:
                    active_requests -= 1
                await rate_limiter.release(client_ip)

                # Best-effort usage accounting (skipped if client disconnected)
                output_tokens = 0
                if output_buffer:
                    output_tokens = await count_tokens(
                        "".join(output_buffer), model_name
                    )
                log.info(
                    f"[stream] tiktoken counts: in={input_tokens}, out={output_tokens}"
                )
                usage_chunk = {
                    "id": f"chatcmpl-stream-{int(time.time())}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": MODELS.get(model_name, {}).get("path", "").split("/")[-1] if model_name in MODELS else "",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": input_tokens,
                        "completion_tokens": output_tokens,
                        "total_tokens": input_tokens + output_tokens,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                    },
                }
                try:
                    yield f"data: {json.dumps(usage_chunk)}\n\n".encode("utf-8")
                except RuntimeError:
                    # Generator is being closed (client disconnect) — the
                    # usage chunk can't be delivered; cleanup already ran.
                    return

                cost_task = asyncio.create_task(track_cost(input_tokens, output_tokens))
                _pending_cost_tasks.add(cost_task)
                cost_task.add_done_callback(_pending_cost_tasks.discard)

        return StreamingResponse(
            stream_gen(),
            status_code=200,
            media_type="text/event-stream",
        )
    # Non-streaming pass-through
    else:
        try:
            async with _llama_session.request(
                method=request.method,
                url=f"{LLAMA_URL}{path}",
                headers=headers,
                data=body,
                timeout=timeout,
            ) as resp:
                content = await resp.read()
                # Watchdog: no intermediate tokens on this path — the entry
                # keeps its request-start time, which is the correct clock.
                response_json = json.loads(content)

                # Warn if the model hit the max output token limit (truncated).
                # Reasoning tokens count against this budget, so thinking models
                # (e.g. Qwen3.8) are more likely to hit it. Fix: raise the
                # client's max_tokens (e.g. Cline "Max Output Tokens").
                for choice in response_json.get("choices", []):
                    if choice.get("finish_reason") == "length":
                        log.warning(
                            f"[proxy] {model_name} hit max output token limit "
                            f"(finish_reason=length) — response truncated. "
                            f"Raise the client's max_tokens setting."
                        )

                response_json = convert_tool_calls(response_json)
                if response_json.pop("_tool_call_conversion_failed", False):
                    log.warning("[proxy] tool-call conversion failed, returning raw response")

                native_usage = response_json.get("usage", {})
                native_input = native_usage.get("prompt_tokens", 0)
                native_output = native_usage.get("completion_tokens", 0)

                if native_input and native_output:
                    final_input = native_input
                    final_output = native_output
                else:
                    final_input = input_tokens
                    output_text = ""
                    for choice in response_json.get("choices", []):
                        message = choice.get("message", {})
                        c = message.get("content", "") or ""
                        if c:
                            output_text += c
                    final_output = (
                        await count_tokens(output_text, model_name)
                        if output_text
                        else 0
                    )

                task = asyncio.create_task(track_cost(final_input, final_output))
                _pending_cost_tasks.add(task)
                task.add_done_callback(_pending_cost_tasks.discard)

                _inject_usage(response_json, final_input, final_output)

                return JSONResponse(
                    content=response_json,
                    status_code=200 if "choices" in response_json else resp.status,
                )
        except (asyncio.TimeoutError, asyncio.CancelledError):
            log.error("[proxy] Upstream request timed out")
            return JSONResponse(
                status_code=504,
                content={
                    "error": {
                        "message": "Upstream model server timed out",
                        "type": "timeout",
                    }
                },
            )
        except Exception as e:
            log.error(f"[proxy] Upstream request failed: {e}")
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": "Upstream model server error",
                        "type": "server_error",
                        "detail": str(e),
                    }
                },
            )
        finally:
            async with _active_requests_lock:
                active_requests -= 1
            # Watchdog: request done (success, 504 timeout, or 502 error) —
            # single cleanup point for all non-streaming exit paths.
            async with _inflight_lock:
                _inflight_requests.pop(req_id, None)
            await rate_limiter.release(client_ip)


# ---------------------------------------------------------------------------
# Background Tasks
# ---------------------------------------------------------------------------


async def _integrity_monitor():
    """Background task: check model integrity periodically (every hour)."""
    global _model_integrity_cache, _integrity_last_checked
    while True:
        try:
            log.info("[sha256] Background integrity check starting...")
            unique_files: dict[str, str] = {}
            for model_name in MODELS:
                m = MODELS[model_name]
                _add_unique_file(unique_files, m.get("path"), "main")
                _add_unique_file(unique_files, m.get("mmproj"), "mmproj")
                draft_cfg = _get_speculative_draft_cfg(m)
                _add_unique_file(unique_files, draft_cfg.get("draft_model"), "draft")

            hash_cache: dict[str, str] = {}
            for filepath in unique_files:
                hash_cache[filepath] = await asyncio.to_thread(compute_sha256, filepath)

            passed = 0
            failed = 0
            for model_name in MODELS:
                result = await _check_and_recover_with_cache(model_name, hash_cache)
                _model_integrity_cache[model_name] = result
                if result["ok"]:
                    passed += 1
                else:
                    failed += 1
            _integrity_last_checked = time.time()
            log.info(f"[sha256] Background check complete: {passed} passed, {failed} failed")
            if failed > 0:
                log.warning(f"[sha256] {failed} model(s) failed integrity check")
        except Exception as e:
            log.error(f"[sha256] Background integrity check failed: {e}")
        await asyncio.sleep(3600)


async def router_keepalive_monitor():
    """Monitor idle time and unload models via router API after keep-alive expires."""
    global current_model
    while True:
        await asyncio.sleep(30)
        model_to_unload = None
        idle = 0.0
        async with model_lock:
            if current_model and last_request_time:
                async with _active_requests_lock:
                    if active_requests > 0:
                        continue
                idle = time.time() - last_request_time
                if idle > ROUTER_KEEP_ALIVE:
                    model_to_unload = current_model
        if model_to_unload:
            # S1 dual-backend: never route a Strata model name to the llama
            # router (it doesn't know it). Strata's idle lifetime is managed
            # by its own conversation cache; the 27B fallback stops Strata in
            # load_model() when it needs the GPU.
            # P2: same guard for the Basalt names — they share the label, and
            # Basalt's idle lifetime is its own conversation cache too.
            if model_to_unload in STRATA_MODELS or model_to_unload in BASALT_MODELS:
                continue
            log.info(
                f"[router] Keep-alive expired for {model_to_unload} after {idle:.0f}s idle, unloading"
            )
            unloaded = await unload_model_via_router(model_to_unload)
            if unloaded:
                async with model_lock:
                    if current_model == model_to_unload:
                        current_model = None
            else:
                # Unload rejected/failed — the router still holds the
                # model. Keep current_model in sync with the router so
                # the next request doesn't try to load it again.
                log.warning(
                    f"[router] Unload of {model_to_unload} failed — "
                    f"keeping model loaded"
                )


# ---------------------------------------------------------------------------
# Router Watchdog (wedged-child detection + auto-restart)
# ---------------------------------------------------------------------------


async def _get_gpu_util() -> Optional[float]:
    """Return current GPU utilization (0-100) or None if unreadable.

    Fail-safe: on any error return None so the caller does NOT fire.
    """
    try:
        gpu = await asyncio.to_thread(
            subprocess.run,
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if gpu.returncode == 0:
            return float(gpu.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return None


async def _capture_wedge_state() -> None:
    """Best-effort capture of the wedged child's state before killing it.

    Diagnostic only: tells us whether the hang is a spin-wait (GPU util ~100%)
    or a blocked sync (GPU util ~0%), and dumps the child's process state.
    Never blocks the recovery path — every step is wrapped and timed out.
    """
    try:
        gpu = await asyncio.to_thread(
            subprocess.run,
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if gpu.returncode == 0:
            log.warning(f"[watchdog] GPU state at wedge: {gpu.stdout.strip()}")
        else:
            log.warning(f"[watchdog] nvidia-smi failed: {gpu.stderr.strip()[:200]}")
    except Exception as e:
        log.warning(f"[watchdog] nvidia-smi capture failed: {e}")

    if llama_proc is None:
        return
    router_pid = llama_proc.pid
    try:
        children = await asyncio.to_thread(
            subprocess.run, ["pgrep", "-P", str(router_pid)],
            capture_output=True, text=True, timeout=10,
        )
        child_pids = [p for p in children.stdout.split() if p.strip()]
        log.warning(f"[watchdog] router pid={router_pid}, model child pid(s)={child_pids}")
        for cp in child_pids:
            try:
                st = await asyncio.to_thread(
                    subprocess.run, ["cat", f"/proc/{cp}/status"],
                    capture_output=True, text=True, timeout=5,
                )
                if st.returncode == 0:
                    for line in st.stdout.splitlines():
                        if line.startswith(("State:", "Threads:", "VmRSS:")):
                            log.warning(f"[watchdog] child {cp} {line}")
            except Exception:
                pass
    except Exception as e:
        log.warning(f"[watchdog] child state capture failed: {e}")


async def _watchdog_recover(stall: float, n_active: int) -> bool:
    """Kill the wedged router (and its child) and start a fresh one.

    Returns True if the router is back up and healthy.
    """
    global current_model
    log.warning(
        f"[watchdog] RECOVERY: child hung {stall:.0f}s with {n_active} active "
        f"request(s) — killing router and restarting"
    )
    # Serialize with the proxy's lazy-restart: both paths stop+start the
    # router and mutate the global llama_proc. Without the lock they race
    # (client retries during a wedge) and spawn multiple routers on port
    # 8082 — the bind storm that desynced llama_proc.
    async with router_restart_lock:
        await _stop_dead_router()
        # Belt and braces: a wedged child may have escaped the router's
        # process group and still hold VRAM. Kill any stray process on the
        # router binary.
        try:
            binary = _get_router_binary()
            await asyncio.to_thread(
                subprocess.run, ["pkill", "-9", "-f", binary],
                capture_output=True, timeout=10,
            )
        except Exception as e:
            log.warning(f"[watchdog] stray child pkill failed: {e}")
        # Give the GPU a moment to release the wedged child's memory
        await asyncio.sleep(3)
        try:
            await start_router()
        except RuntimeError as e:
            log.error(f"[watchdog] Router restart failed: {e}")
            return False
    # The router came up, but the model was in the wedged child — it's gone.
    # Reset so the next request triggers a fresh load.
    current_model = None
    # All in-flight requests are dead (the child was killed) — clear tracking
    async with _inflight_lock:
        _inflight_requests.clear()
    log.info("[watchdog] Router restarted — model will reload on next request")
    return True


async def _basalt_watchdog_recover(stall: float, n_active: int) -> bool:
    """Kill a wedged Basalt instead of the llama.cpp router.

    The wedged request belongs to Basalt (its req_id is in _basalt_req_ids),
    so the router is not the culprit: restarting it would drop a healthy llama
    child and leave the hang untouched. The recovery is a kill — Basalt is
    spawned lazily by the next request, same doctrine as basalt_monitor(): a
    background task never STARTS an engine that could race a llama request
    for the GPUs.

    Args:
        stall: Seconds the wedged request produced nothing.
        n_active: In-flight requests at detection time (log line only).

    Returns:
        True once Basalt is down and the state is clean for a fresh handoff.
    """
    global current_model
    log.warning(
        f"[watchdog] RECOVERY (basalt): child hung {stall:.0f}s with {n_active} "
        f"active request(s) — killing Basalt, the next request respawns it"
    )
    async with basalt_lock:
        await stop_basalt()
        # The model was in the killed child — it's gone. Reset so the next
        # request triggers a fresh handoff instead of a stale proxy.
        current_model = None
    # All in-flight requests are dead (the child was killed) — clear tracking.
    async with _inflight_lock:
        _inflight_requests.clear()
        _basalt_req_ids.clear()
    log.info("[watchdog] Basalt stopped — model will reload on next request")
    return True


async def router_watchdog_monitor():
    """Detect a wedged model child and restart the router.

    Each in-flight request is tracked separately (req_id -> last token time),
    so at parallel>1 a healthy stream cannot mask a wedged sibling. A wedge is
    declared when a request has no tokens for >= WATCHDOG_STALL seconds AND
    the GPU has been idle (util < WATCHDOG_GPU_IDLE_THRESHOLD) for
    WATCHDOG_GPU_IDLE_SAMPLES consecutive samples: a real wedge (CUDA
    deadlock) leaves the GPU at 0-5% with the child in State S, while a
    healthy long prefill/think keeps it at 80-90%. The sustained-idle
    requirement (WATCHDOG_GPU_IDLE_SAMPLES consecutive idle samples, one per
    WATCHDOG_INTERVAL poll) eliminates false positives from a single
    transient low-GPU sample. As a backstop, no tokens for
    >= WATCHDOG_HARD_CAP seconds fires regardless of GPU (covers a
    spin-wait wedge that pins the GPU at 100% with no tokens, and the
    unknown). If the GPU util is unreadable the idle streak resets and we
    fail safe (no fire).

    The recovery is process-level ("nuclear"): a wedge blocks the whole child
    llama-server, so the router+child must be restarted — the safety net that
    replaces the manual restart.

    Anti-thrash: after WATCHDOG_MAX_RESTARTS within the cooldown window it
    backs off (leaves the model down, lets the next request fail cleanly).
    The budget resets after WATCHDOG_HEALTHY_RESET seconds of healthy time.
    """
    global _recovery_in_progress
    if not WATCHDOG_ENABLED:
        log.info("[watchdog] disabled via config (router.watchdog_enabled=false)")
        return
    log.info(
        f"[watchdog] active: stall={WATCHDOG_STALL}s, "
        f"gpu_idle_threshold={WATCHDOG_GPU_IDLE_THRESHOLD:.0f}%, "
        f"gpu_idle_samples={WATCHDOG_GPU_IDLE_SAMPLES}, "
        f"hard_cap={WATCHDOG_HARD_CAP}s, "
        f"max_restarts={WATCHDOG_MAX_RESTARTS}, cooldown={WATCHDOG_COOLDOWN}s"
    )
    restarts = 0
    first_restart_at = 0.0
    # Per-request streak of consecutive GPU-idle samples (req_id -> count).
    # A wedge fires only after WATCHDOG_GPU_IDLE_SAMPLES consecutive idle
    # samples, so one transient low-GPU read cannot kill a healthy request.
    idle_streaks: dict[int, int] = {}
    while True:
        await asyncio.sleep(WATCHDOG_INTERVAL)
        if _recovery_in_progress:
            continue
        now = time.time()
        # Reset the restart budget after a long healthy stretch
        if restarts > 0 and first_restart_at and (now - first_restart_at) > WATCHDOG_HEALTHY_RESET:
            restarts = 0
            first_restart_at = 0.0
        async with _inflight_lock:
            snapshot = dict(_inflight_requests)
        if not snapshot:
            continue
        # Per-request wedge detection: hard cap first (regardless of GPU),
        # then the sustained GPU-idle discriminator.
        wedge_req: Optional[int] = None
        wedge_reason = ""
        wedge_stall = 0.0
        gpu: Optional[float] = None
        gpu_read = False
        for req_id, last_t in snapshot.items():
            stall = now - last_t
            if stall >= WATCHDOG_HARD_CAP:
                wedge_req = req_id
                wedge_stall = stall
                wedge_reason = f"no tokens for {stall:.0f}s (hard cap {WATCHDOG_HARD_CAP}s)"
                break
            if stall < WATCHDOG_STALL:
                idle_streaks.pop(req_id, None)  # young request: no idle streak
                continue
            if not gpu_read:
                # The GPU is a single global device: one read per tick serves
                # every stalled request.
                gpu = await _get_gpu_util()
                gpu_read = True
            if gpu is None:
                # Can't read GPU -> fail-safe, do not fire this tick
                idle_streaks[req_id] = 0
                continue
            if gpu < WATCHDOG_GPU_IDLE_THRESHOLD:
                idle_streaks[req_id] = idle_streaks.get(req_id, 0) + 1
                if idle_streaks[req_id] >= WATCHDOG_GPU_IDLE_SAMPLES:
                    wedge_req = req_id
                    wedge_stall = stall
                    wedge_reason = (
                        f"no tokens for {stall:.0f}s AND GPU idle "
                        f"({gpu:.0f}% < {WATCHDOG_GPU_IDLE_THRESHOLD:.0f}%) "
                        f"for {idle_streaks[req_id]} consecutive samples"
                    )
                    break
            else:
                # GPU busy -> healthy long prefill/think, keep waiting
                idle_streaks[req_id] = 0
        if wedge_req is None:
            continue
        # Wedge detected
        in_cooldown = (
            restarts >= WATCHDOG_MAX_RESTARTS
            and first_restart_at
            and (now - first_restart_at) < WATCHDOG_COOLDOWN
        )
        if in_cooldown:
            log.error(
                f"[watchdog] child wedged again after {restarts} restarts "
                f"(req {wedge_req}: {wedge_reason}) — backing off, "
                f"request will fail cleanly"
            )
            continue
        log.error(
            f"[watchdog] CHILD HANG (req {wedge_req}): {wedge_reason} — "
            f"triggering recovery"
        )
        _recovery_in_progress = True
        try:
            await _capture_wedge_state()
            # P2: a wedge on the MoE backend must be recovered by restarting
            # Basalt — restarting the router would kill a healthy llama child
            # and leave the hang in place.
            if wedge_req in _basalt_req_ids:
                ok = await _basalt_watchdog_recover(wedge_stall, len(snapshot))
            else:
                ok = await _watchdog_recover(wedge_stall, len(snapshot))
            if ok:
                restarts += 1
                first_restart_at = time.time()
        finally:
            _recovery_in_progress = False


# ---------------------------------------------------------------------------
# Strata safety monitor (S3)
# ---------------------------------------------------------------------------


async def strata_monitor():
    """Safety net for the Strata backend (single-session, owns the GPU).

    Strata has no watchdog of its own: if its server process dies mid-session
    (OOM, engine crash, port conflict), nothing else notices — the GPU is left
    half-claimed and the next request either deadlocks on a dead process or
    double-starts. This monitor closes that gap:

    - every 30s, if strata_proc is set but the process is dead, clean it up
      (stop_strata + clear current_model) so the next request does a fresh,
      clean handoff instead of racing a zombie;
    - anti-thrash: after 3 dead-process events within 60s it stops logging a
      storm and leaves the state clean (the next request still retries the
      start, which has its own 2-attempt logic).

    It never STARTS Strata itself — starts are request-driven (lazy), same as
    the llama router. It only prevents the dead-state from corrupting the
    handoff.
    """
    global current_model
    if not STRATA_ENABLED:
        log.info("[strata-monitor] disabled (strata.enabled=false)")
        return
    log.info("[strata-monitor] active: 30s poll, dead-process cleanup")
    dead_events = 0
    first_dead_at = 0.0
    while True:
        await asyncio.sleep(30)
        proc = strata_proc
        if proc is None or proc.poll() is None:
            # Healthy (or not started) — reset the event budget after a calm
            # stretch so a burst of crashes doesn't permanently mute logging.
            if dead_events > 0 and proc is None:
                dead_events = 0
                first_dead_at = 0.0
            continue
        now = time.time()
        if dead_events >= 3 and first_dead_at and (now - first_dead_at) < 60:
            # Thrash guard: 3+ dead events in 60s — clean up silently.
            continue
        if dead_events == 0:
            first_dead_at = now
        dead_events += 1
        log.error(
            f"[strata-monitor] Strata process died (rc={proc.returncode}, "
            f"event {dead_events}) — cleaning up state for a fresh handoff"
        )
        try:
            async with strata_lock:
                await stop_strata()
                if current_model and current_model in STRATA_MODELS:
                    current_model = None
        except Exception as e:
            log.error(f"[strata-monitor] cleanup failed: {e}")


# ---------------------------------------------------------------------------
# Basalt safety monitor (P2)
# ---------------------------------------------------------------------------


async def _basalt_monitor_cleanup(reason: str) -> None:
    """Reset every bit of state for a Basalt that stopped serving.

    Shared by both detection sites (dead process, dead engine behind a live
    wrapper) so they can never drift apart.

    Args:
        reason: Crash-log slug naming the detection site (see
            _quarantine_basalt_crash_logs).
    """
    global current_model
    # Forensics BEFORE the kill: stop_basalt() SIGKILLs the tree, and the next
    # start keeps appending to the same engine.log.
    await _quarantine_basalt_crash_logs(reason)
    async with basalt_lock:
        await stop_basalt()
        if current_model and current_model in BASALT_MODELS:
            current_model = None


async def basalt_monitor():
    """Safety net for the Basalt backend (single-session, owns the GPUs).

    Mirror of strata_monitor(). Basalt has no watchdog of its own beyond the
    router's (which only watches requests it registered): if its server dies
    mid-session (OOM, engine crash, port conflict) nothing else notices — the
    GPUs are left half-claimed and the next request either deadlocks on a dead
    process or double-starts.

    - every 30s, if basalt_proc is set but the process is dead, clean it up
      (stop_basalt + clear current_model) so the next request does a fresh,
      clean handoff instead of racing a zombie — and so the port is verified
      free before anything reloads the cards (Basalt ignores SIGTERM, a dead
      child can keep it bound for seconds);
    - every 30s ALSO the inverse failure, which is the one that actually took
      the rig down: the wrapper is alive (it holds the port) but its engine
      child is dead, so the server answers /v1/models WITHOUT the model we
      believe is loaded. Requests routed to it never get an answer and
      wait_for_basalt() would wait out the whole startup timeout with
      basalt_lock held. Two CONSECUTIVE empty-models polls are required (a
      live reload answers `data: []` too), and never while basalt_lock is
      held — that is our own cold load running, which may legitimately answer
      empty for 40 minutes. The cleanup itself is the same one.
    - anti-thrash: after 3 events within 60s it stops logging a storm and
      leaves the state clean (the next request still retries the start, which
      has its own 2-attempt logic). Both detection sites share ONE budget on
      purpose — they report the same fact ("Basalt is down, state cleared"),
      and separate budgets would halve the protection against a log storm.

    It never STARTS Basalt itself — starts are request-driven (lazy), same as
    the llama router and Strata. It only prevents the dead-state from
    corrupting the handoff. That rule is what keeps the start circuit breaker
    (see _basalt_circuit_is_open) honest: while the circuit is OPEN this
    monitor still detects, quarantines the engine log and cleans state — a
    cleanup is not a start — but it must never spawn, and since spawning was
    never on its menu the breaker only has to keep it that way. Nothing here
    reads or writes basalt_start_failures_consecutive: a death this monitor
    finds is not a failed START, and counting it would open the circuit on
    ordinary crashes.
    """
    global current_model
    if not BASALT_ENABLED:
        log.info("[basalt-monitor] disabled (basalt.enabled=false)")
        return
    log.info(
        "[basalt-monitor] active: 30s poll, dead-process and "
        "engine-dead-behind-live-wrapper cleanup"
    )
    dead_events = 0
    first_dead_at = 0.0
    empty_strikes = 0  # consecutive live-wrapper polls with no model listed
    while True:
        await asyncio.sleep(30)
        proc = basalt_proc
        if proc is not None and proc.poll() is None:
            # Alive. What is left to check is the engine behind it: our books
            # say a Basalt model is resident, so a /v1/models that ANSWERS
            # (body is not None) without listing it means the engine died.
            if current_model and current_model in BASALT_MODELS:
                if basalt_lock.locked():
                    # A start of ours is in flight: the proxy holds this lock
                    # across start_basalt(), where an empty /v1/models is a
                    # cold load that config.yaml allows to run for ~40 min.
                    # Never fight a load we started ourselves.
                    empty_strikes = 0
                else:
                    body = await _basalt_models_body(timeout=5)
                    if body is not None and not _basalt_models_ready(body):
                        empty_strikes += 1
                    else:
                        # Ready again — or no HTTP answer at all, which is the
                        # dead-process/no-server case, not this one.
                        empty_strikes = 0
            else:
                # Not a Basalt model: whoever owns the GPUs now is not ours to
                # judge from BASALT_MODELS, so do not accumulate strikes.
                empty_strikes = 0
            if empty_strikes < BASALT_EMPTY_MODELS_STRIKES:
                continue
            now = time.time()
            if dead_events >= 3 and first_dead_at and (now - first_dead_at) < 60:
                # Thrash guard: 3+ events in 60s — clean up silently.
                continue
            if dead_events == 0:
                first_dead_at = now
            dead_events += 1
            empty_strikes = 0
            log.error(
                "[basalt-monitor] Basalt engine dead behind live wrapper "
                "(models empty twice in a row) — cleaning up for a fresh "
                f"handoff (event {dead_events})"
            )
            try:
                await _basalt_monitor_cleanup("monitor-empty-models")
            except Exception as e:
                log.error(f"[basalt-monitor] cleanup failed: {e}")
            continue
        if proc is None:
            # Not started (or already cleaned up) — reset the event budget
            # after a calm stretch so a burst of crashes doesn't permanently
            # mute logging.
            empty_strikes = 0
            if dead_events > 0:
                dead_events = 0
                first_dead_at = 0.0
            continue
        # Dead process: the strike counter only describes a LIVE wrapper.
        empty_strikes = 0
        now = time.time()
        if dead_events >= 3 and first_dead_at and (now - first_dead_at) < 60:
            # Thrash guard: 3+ dead events in 60s — clean up silently.
            continue
        if dead_events == 0:
            first_dead_at = now
        dead_events += 1
        log.error(
            f"[basalt-monitor] Basalt process died (rc={proc.returncode}, "
            f"event {dead_events}) — cleaning up state for a fresh handoff"
        )
        try:
            await _basalt_monitor_cleanup("monitor-dead-proc")
        except Exception as e:
            log.error(f"[basalt-monitor] cleanup failed: {e}")


# ---------------------------------------------------------------------------
# FastAPI Lifespan / Startup / Shutdown
# ---------------------------------------------------------------------------


_background_tasks: set[asyncio.Task] = set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _llama_session
    _llama_session = aiohttp.ClientSession()

    # P1: snapshot the VRAM that belongs to nobody we manage, while the cards
    # are still untouched by this process — the router and Basalt are both
    # started by the background tasks below. Non-fatal by design: an
    # unreadable nvidia-smi disables the handoff gate and startup continues.
    await capture_foreign_vram_baseline()

    # Start background tasks with proper reference tracking
    for coro in (
        _start_router_background(),
        router_keepalive_monitor(),
        router_watchdog_monitor(),
        strata_monitor(),
        basalt_monitor(),
        _integrity_monitor(),
    ):
        task = asyncio.create_task(coro)
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)

    log.info(f"Scheduler started on port {CONFIG['server']['port']}")
    log.info(f"Available models: {list(MODELS.keys())}")
    yield

    global llama_proc

    if _llama_session:
        await _llama_session.close()
        _llama_session = None

    if _pending_cost_tasks:
        log.info(f"Draining {len(_pending_cost_tasks)} pending cost tracking tasks...")
        results = await asyncio.gather(*_pending_cost_tasks, return_exceptions=True)
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                log.error(f"[cost_tracker] Background task failed: {result}")
        _pending_cost_tasks.clear()

    if llama_proc and llama_proc.poll() is None:
        log.info("Shutting down llama-server router")
        llama_proc.terminate()
        try:
            llama_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            log.warning("[shutdown] Router did not exit gracefully, forcing kill")
            llama_proc.kill()
            llama_proc.wait()

    # S1 dual-backend: shut down Strata too (it owns the GPU while running).
    if STRATA_ENABLED:
        await stop_strata()

    # P2 dual-backend: shut down Basalt too (it owns the GPUs while running,
    # and it ignores SIGTERM — stop_basalt SIGKILLs its process group).
    if BASALT_ENABLED:
        await stop_basalt()


async def _start_router_background():
    """Start the router in the background without blocking startup."""
    try:
        await start_router()
    except RuntimeError as e:
        log.error(f"[router] Failed to start router: {e}")
        log.warning("[router] Scheduler will continue — model loading will fail until router is available")


# ---------------------------------------------------------------------------
# FastAPI App & Routes
# ---------------------------------------------------------------------------

app = FastAPI(lifespan=lifespan)


@app.get("/")
async def root_check():
    """Intercept root requests so they don't crash the proxy"""
    return {"status": "ok", "message": "Llama Scheduler is active (router mode)"}


@app.get("/favicon.ico")
async def favicon():
    """Intercept browser favicon requests"""
    return Response(status_code=204)


@app.get("/health")
async def health():
    integrity = _model_integrity_cache.get(current_model)
    return {
        "status": "ok",
        "current_model": current_model,
        "active_requests": active_requests,
        "llama_running": llama_proc is not None and llama_proc.poll() is None,
        "strata_running": strata_proc is not None and strata_proc.poll() is None,
        "basalt_running": basalt_proc is not None and basalt_proc.poll() is None,
        "basalt_circuit_open": _basalt_circuit_is_open(),
        "basalt_start_failures_consecutive": basalt_start_failures_consecutive,
        "model_integrity": integrity,
        "integrity_last_checked": _integrity_last_checked,
        "router_mode": True,
    }


@app.post("/admin/basalt/reset")
async def admin_basalt_reset():
    """Re-arm the Basalt start circuit breaker (counter -> 0, last error gone).

    Lazy by design: this ONLY opens the gates again, it never spawns anything.
    The next request for a Basalt-backed model then does a normal start
    attempt (with start_basalt()'s own 2 attempts), and the circuit re-opens
    after another basalt.max_consecutive_start_failures failures. Clearing it
    without fixing the structural cause is therefore safe: worst case is 5
    more failed starts, then the breaker shuts again on its own.

    UNAUTHENTICATED, on purpose: scheduler.py has no auth layer at all on this
    LAN-only box (/health, /status, /metrics and every proxy endpoint are
    already open to anyone who can reach the port), so an /admin prefix here
    would be theatre rather than a control. Treat it as the LAN kill-switch it
    is: anyone on the network can re-arm the breaker, which cannot start a
    model or serve traffic any more than GET /health already can.

    Returns:
        {"ok": True, "reset_from": <counter value before the clear>}.
    """
    # The reset itself logs the one INFO line (naming 'admin-reset' as the
    # reason), so an already-clean counter stays silent and the response body
    # carries the answer for the caller.
    reset_from = await _basalt_clear_start_failures("admin-reset")
    return {"ok": True, "reset_from": reset_from}


@app.get("/status")
async def status():
    idle_for = time.time() - last_request_time if last_request_time else 0
    integrity = _model_integrity_cache.get(current_model)
    return {
        "current_model": current_model,
        "active_requests": active_requests,
        "idle_seconds": round(idle_for),
        "keep_alive_seconds": ROUTER_KEEP_ALIVE,
        "available_models": list(MODELS.keys()),
        "llama_running": llama_proc is not None and llama_proc.poll() is None,
        "strata_running": strata_proc is not None and strata_proc.poll() is None,
        "basalt_running": basalt_proc is not None and basalt_proc.poll() is None,
        "basalt_circuit_open": _basalt_circuit_is_open(),
        "basalt_start_failures_consecutive": basalt_start_failures_consecutive,
        "basalt_max_consecutive_start_failures": BASALT_MAX_CONSECUTIVE_START_FAILURES,
        "model_integrity": integrity,
        "integrity_last_checked": _integrity_last_checked,
        "router_mode": True,
    }


@app.get("/metrics")
async def metrics_proxy():
    """Proxy llama-server Prometheus /metrics endpoint."""
    try:
        async with _llama_session.get(
            f"{LLAMA_URL}/metrics", timeout=aiohttp.ClientTimeout(total=5)
        ) as resp:
            data = await resp.text()
        return Response(content=data, media_type="text/plain")
    except Exception as e:
        return Response(
            content=f"# Error fetching metrics: {e}\n",
            status_code=502,
            media_type="text/plain",
        )


@app.get("/v1/debug/memory")
async def debug_memory():
    try:
        async with _llama_session.get(
            f"{LLAMA_URL}/metrics", timeout=aiohttp.ClientTimeout(total=5)
        ) as resp:
            data = await resp.text()
        return {"llama_metrics": data}
    except Exception:
        return {"message": "Model not available yet."}


@app.get("/api/tags")
async def ollama_tags():
    """Return all configured models statically — no model loading needed."""
    models = []
    for name in MODELS:
        models.append(
            {
                "name": name,
                "model": name,
                "modified_at": "",
                "size": 0,
                "digest": "",
                "details": {
                    "parent_model": "",
                    "format": "gguf",
                    "family": "",
                    "families": [],
                    "parameter_size": "",
                    "quantization_level": "",
                },
            }
        )
    return {"models": models}


@app.get("/v1/models")
async def openai_models():
    """Return all configured models in OpenAI format — no model loading needed.

    During the alias migration (P5) the list carries BOTH the raw canonical
    entries (shape unchanged: clients already sending the long name see nothing
    new) and one entry per role alias. An alias entry adds the extra
    `resolved_model` field (the OpenAI model object tolerates extra fields) so a
    client can see what it will actually hit. An alias whose target is not a
    configured model is not advertised: a client must never be offered a name
    that would 404.
    """
    models = []
    for name in MODELS:
        models.append(
            {
                "id": name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "llama-scheduler",
            }
        )
    for alias, canonical in ALIASES.items():
        if canonical not in MODELS:
            continue
        models.append(
            {
                "id": alias,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "llama-scheduler",
                "resolved_model": canonical,
            }
        )
    return {"object": "list", "data": models}


@app.get("/costs/summary")
async def costs_summary():
    """Return aggregated cost summary (lightweight, no full JSON)."""
    return await cost_tracker.get_summary()


@app.get("/costs/recent")
async def costs_recent(limit: int = 50):
    """Return the most recent N call records across all users."""
    return await cost_tracker.get_recent(min(limit, 500))


# ---------------------------------------------------------------------------
# Probe / metadata endpoints (Option B)
#
# Clients (e.g. Hermes) send metadata probes that carry no `model` field.
# Historically these fell through to the generic proxy, which defaulted to
# the first configured model and triggered a spurious model load + cost
# entry. These explicit handlers answer the probes with real metadata and
# NEVER load a model.
# ---------------------------------------------------------------------------


def _model_props(model_name: str) -> dict:
    """Build llama.cpp /v1/props-style properties for a model (no load)."""
    cfg = MODELS.get(model_name, {})
    cache = cfg.get("cache", {})
    exp = CONFIG.get("experimental", {})
    return {
        "total_slots": CONFIG["server"].get("parallel_slots", 1),
        "n_ctx_train": cfg.get("model_ctx_size", 262144),
        "n_ctx": cfg.get("ctx_size", 262144),
        "n_batch": exp.get("batch_size", 2048),
        "n_ubatch": exp.get("microbatch", 256),
        "n_parallel": CONFIG["server"].get("parallel_slots", 1),
        "cache_type_k": cache.get("type-k", "f16"),
        "cache_type_v": cache.get("type-v", "f16"),
    }


def _model_details(model_name: str) -> tuple[str, str]:
    """Derive (parameter_size, quantization_level) from a model name.

    Names follow the pattern '<family>-<size>-<quant>-...' (e.g.
    'Qwen3.8-27B-Q4_1-kv_q4_0_q4_0-256k', 'Nex-N2-mini-UD-Q5_K_XL-...').
    Returns empty strings for parts that cannot be determined.
    """
    param_match = re.search(r"-(\d+B|mini)(?:-|$)", model_name)
    quant_match = re.search(r"-(Q\d+(?:_[A-Z0-9]+)*)(?:-|$)", model_name)
    return (
        param_match.group(1) if param_match else "",
        quant_match.group(1) if quant_match else "",
    )


@app.get("/v1/props")
async def v1_props():
    """Return server properties (llama.cpp format) without loading a model.

    Clients use this to detect context length and capabilities. Returns the
    currently loaded model's properties, or the first configured model's
    properties if none is loaded. Never triggers a model load.
    """
    model_name = current_model or next(iter(MODELS))
    return _model_props(model_name)


@app.post("/api/show")
async def api_show(request: Request):
    """Return model info (Ollama /api/show format) without loading a model.

    Clients (e.g. Hermes) use this to inspect model metadata. Returns info
    for the model named in the request body, or the currently loaded model
    if none is specified. Never triggers a model load.
    """
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    requested = (
        body.get("name")
        or body.get("model")
        or current_model
        or next(iter(MODELS))
    )
    # A role alias here must describe the canonical entry it resolves to
    # (this is a discovery endpoint clients inspect before sending traffic).
    # A non-alias unknown name keeps the pre-existing lenient fallback.
    model_name = resolve_alias(requested)[0] if isinstance(requested, str) else requested
    cfg = MODELS.get(model_name, {})
    param_size, quant_level = _model_details(model_name)
    return {
        "modelfile": f"# Modelfile generated by llama-scheduler\nFROM {cfg.get('path', '')}",
        "model_info": {
            "general.name": model_name,
            "general.architecture": "llama",
            "general.file_type": "gguf",
            "general.context_length": cfg.get("ctx_size", 262144),
            "general.embedding_length": 0,
        },
        "parameters": "",
        "template": "",
        "details": {
            "parent_model": "",
            "format": "gguf",
            "family": "",
            "families": [],
            "parameter_size": param_size,
            "quantization_level": quant_level,
        },
    }


@app.get("/version")
async def version():
    """Return scheduler version info (no model load)."""
    return {"version": "llama-scheduler/1.0", "scheduler": True}


@app.get("/api/v1/models")
async def api_v1_models():
    """Ollama-style model list alias (no model load)."""
    return await ollama_tags()


@app.get("/v1/models/{model}")
async def openai_model_info(model: str):
    """Return a single model's info in OpenAI format (no model load).

    Returns 404 if the model is not configured.

    A role alias (P5) is accepted here too, and answers with the extra
    `resolved_model` field (same shape as its entry in the /v1/models list, so
    a client that listed then fetches sees the same `id`); the unknown-name 404
    is unchanged.
    """
    requested = model
    canonical, used_alias = resolve_alias(requested)
    if canonical not in MODELS:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": f"Model '{requested}' not found",
                    "type": "invalid_request_error",
                }
            },
        )
    info = {
        "id": requested,
        "object": "model",
        "created": int(time.time()),
        "owned_by": "llama-scheduler",
    }
    if used_alias:
        info["resolved_model"] = canonical
    return info


@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def openai_proxy(path: str, request: Request):
    return await proxy_request(request, f"/v1/{path}")


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def generic_proxy(path: str, request: Request):
    return await proxy_request(request, f"/{path}")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


def main():
    """Entry point for the scheduler."""
    global USE_EXPERIMENTAL, DEBUG_MODE

    parser = argparse.ArgumentParser(description="Llama Server Scheduler (Router Mode)")
    parser.add_argument(
        "--experimental",
        action="store_true",
        help="Use BeeLlama binary with TurboQuant/TCQ cache and DFlash speculative decoding",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Capture and log llama-server stdout/stderr for debugging",
    )
    args = parser.parse_args()

    USE_EXPERIMENTAL = args.experimental
    DEBUG_MODE = args.debug

    if USE_EXPERIMENTAL:
        log.info("Experimental mode ENABLED - BeeLlama binary")
    else:
        log.info("Experimental mode DISABLED - using standard llama.cpp binary")

    if DEBUG_MODE:
        log.info("Debug mode ENABLED - llama-server stdout/stderr will be logged")
    else:
        log.info("Debug mode DISABLED - llama-server output suppressed")

    uvicorn.run(app, host=CONFIG["server"]["host"], port=CONFIG["server"]["port"])


if __name__ == "__main__":
    main()
