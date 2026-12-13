"""U-02 tests: CostTracker dual-write JSON -> SQLite shadow.

Proves the three hard requirements from the ticket:
  (a) with USAGE_SQLITE_DUAL_WRITE=1 + USAGE_SQLITE_PATH set, every record
      appended to costs_total.json gets an identical SQLite row (source='live',
      ip/user split from the "ip:<ip> | <user>" bag key);
  (b) a broken/unusable SQLite store degrades to a WARNING only — record()
      still writes the JSON and the scheduler never sees an exception;
  (c) with the flag OFF (default), zero SQLite writes happen and the JSON
      path is byte-for-byte the pre-U-02 behaviour.

Stdlib + pytest-asyncio only; no network, no GPU, no config beyond what the
module import already reads. COSTS_FILE_PATH is a module-level constant read
inside _read/_write, so it is monkeypatched on the scheduler module.
"""

import asyncio
import functools
import json
import os
import sqlite3
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scheduler
import usage_store

MODEL = "Qwen3.8-27B-Q4_1-kv_q4_0_q4_0-256k"


@pytest.fixture()
def costs_file(tmp_path, monkeypatch):
    """Point COSTS_FILE_PATH at a private temp file."""
    path = tmp_path / "costs_total.json"
    monkeypatch.setattr(scheduler, "COSTS_FILE_PATH", str(path))
    return path


@pytest.fixture()
def shadow_on(tmp_path, monkeypatch):
    """Enable the shadow store against a fresh temp DB."""
    db = tmp_path / "usage.sqlite"
    monkeypatch.setenv("USAGE_SQLITE_DUAL_WRITE", "1")
    monkeypatch.setenv("USAGE_SQLITE_PATH", str(db))
    return db


def _sqlite_rows(db: Path) -> list[dict]:
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        return [
            dict(r) for r in conn.execute("SELECT * FROM usage_records ORDER BY id")
        ]
    finally:
        conn.close()


async def _record(tracker, user: str, i: int = 10, o: int = 20) -> None:
    await tracker.record(model=MODEL, input_tokens=i, output_tokens=o, user=user)


# ---------------------------------------------------------------------------
# (a) coherent dual-write
# ---------------------------------------------------------------------------


class TestDualWriteCoherent:
    pytestmark = pytest.mark.asyncio

    async def test_one_record_lands_in_both_stores(self, costs_file, shadow_on):
        tracker = scheduler.CostTracker()
        await _record(tracker, "ip:10.0.0.5 | alice", i=17, o=223)

        data = json.loads(costs_file.read_text())
        assert len(data["ip:10.0.0.5 | alice"]) == 1

        rows = _sqlite_rows(shadow_on)
        assert len(rows) == 1
        jentry = data["ip:10.0.0.5 | alice"][0]
        row = rows[0]
        # Same data, verbatim (cost as 8-decimals TEXT, timestamp exact).
        assert row["model"] == jentry["model"] == MODEL
        assert row["timestamp"] == jentry["timestamp"]
        assert row["input_tokens"] == jentry["input_tokens"] == 17
        assert row["output_tokens"] == jentry["output_tokens"] == 223
        assert (
            row["total_cost"]
            == jentry["total_cost"]
            == f"{(17 * 3.0 + 223 * 15.0) / 1_000_000:.8f}"
        )
        assert row["source"] == "live"
        # Bag key split per ticket: "ip:<ip> | <user>" -> separate columns.
        assert row["ip"] == "10.0.0.5"
        assert row["user"] == "alice"

    async def test_many_records_bag_semantics_preserved(self, costs_file, shadow_on):
        tracker = scheduler.CostTracker()
        users = ["ip:10.0.0.5 | alice", "ip:10.0.0.9 | bob", "anonymous"]
        for u in users:
            for i in range(3):
                await _record(tracker, u, i=10 + i, o=20)
        # Natural duplicates (same user, same token counts) must NOT be deduped.
        await _record(tracker, users[0], i=10, o=20)

        data = json.loads(costs_file.read_text())
        json_count = sum(len(v) for v in data.values())
        rows = _sqlite_rows(shadow_on)
        assert json_count == len(rows) == 10

        # Per-user counts match on both sides.
        def _db_count(u: str) -> int:
            if u.startswith("ip:"):
                ip, _, name = u[3:].partition(" | ")
                return sum(1 for r in rows if r["ip"] == ip and r["user"] == name)
            return sum(1 for r in rows if r["ip"] is None and r["user"] == u)

        for u, expected in zip(users, (4, 3, 3)):
            assert len(data[u]) == _db_count(u) == expected
        # 'anonymous' -> no ip part: user column only.
        assert all(r["ip"] is None for r in rows if r["user"] == "anonymous")


# ---------------------------------------------------------------------------
# (b) broken store => scheduler alive, JSON keeps working
# ---------------------------------------------------------------------------


class TestBrokenStoreNeverBreaksScheduler:
    pytestmark = pytest.mark.asyncio

    async def test_missing_parent_dir_logs_warning_json_survives(
        self, costs_file, tmp_path, monkeypatch, caplog
    ):
        bad = tmp_path / "no" / "such" / "dir" / "usage.sqlite"
        monkeypatch.setenv("USAGE_SQLITE_DUAL_WRITE", "1")
        monkeypatch.setenv("USAGE_SQLITE_PATH", str(bad))

        tracker = scheduler.CostTracker()
        with caplog.at_level("WARNING", logger="scheduler"):
            await _record(tracker, "ip:10.0.0.5 | alice")  # must NOT raise

        data = json.loads(costs_file.read_text())
        assert len(data["ip:10.0.0.5 | alice"]) == 1
        assert any("shadow write failed" in r.message for r in caplog.records)

    async def test_sqlite_error_mid_injection_json_survives(
        self, costs_file, shadow_on, caplog
    ):
        tracker = scheduler.CostTracker()
        await _record(tracker, "ip:10.0.0.5 | alice")  # good baseline row

        with patch(
            "usage_store.insert_json_entry",
            side_effect=sqlite3.DatabaseError("database disk image is malformed"),
        ), caplog.at_level("WARNING", logger="scheduler"):
            await _record(tracker, "ip:10.0.0.5 | alice")  # must NOT raise

        data = json.loads(costs_file.read_text())
        assert len(data["ip:10.0.0.5 | alice"]) == 2  # JSON authoritative
        assert len(_sqlite_rows(shadow_on)) == 1  # shadow row lost, logged
        assert any("shadow write failed" in r.message for r in caplog.records)

    async def test_self_heals_after_db_file_deleted(self, costs_file, shadow_on):
        """Deleted DB (e.g. U-03 window accident) => next record re-creates.

        A half-deleted file (main gone, -wal left behind) can land SQLite in a
        state where its schema survived but the version bookkeeping did not;
        the per-write migration then fails (log-only) and the NEXT record —
        with the stale WAL checkpointed away — lands on a freshly migrated
        store. JSON stays complete throughout (authoritative).
        """
        tracker = scheduler.CostTracker()
        await _record(tracker, "ip:10.0.0.5 | alice")
        os.remove(shadow_on)

        for _ in range(3):  # must NOT raise, ever
            await _record(tracker, "ip:10.0.0.5 | alice")

        data = json.loads(costs_file.read_text())
        assert len(data["ip:10.0.0.5 | alice"]) == 4  # JSON complete
        # Shadow feed self-heals: by the last record the store is migrated
        # again and the newest row is present (lost rows are U-03's concern).
        rows = _sqlite_rows(shadow_on)
        assert rows[-1]["user"] == "alice"

    @pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
    async def test_readonly_dir_json_survives(self, costs_file, tmp_path, monkeypatch):
        ro = tmp_path / "ro"
        ro.mkdir()
        ro.chmod(0o555)
        monkeypatch.setenv("USAGE_SQLITE_DUAL_WRITE", "1")
        monkeypatch.setenv("USAGE_SQLITE_PATH", str(ro / "usage.sqlite"))
        try:
            tracker = scheduler.CostTracker()
            await _record(tracker, "ip:10.0.0.5 | alice")  # must NOT raise
            data = json.loads(costs_file.read_text())
            assert len(data["ip:10.0.0.5 | alice"]) == 1
        finally:
            ro.chmod(0o755)


# ---------------------------------------------------------------------------
# (c) flag OFF (default) => zero SQLite involvement, JSON behaviour intact
# ---------------------------------------------------------------------------


class TestFlagOffIsNoop:
    pytestmark = pytest.mark.asyncio

    async def test_flag_unset_creates_no_db(self, costs_file, shadow_on, monkeypatch):
        monkeypatch.delenv("USAGE_SQLITE_DUAL_WRITE", raising=False)
        tracker = scheduler.CostTracker()
        await _record(tracker, "ip:10.0.0.5 | alice")
        assert not shadow_on.exists()
        assert costs_file.exists()

    async def test_flag_false_creates_no_db(self, costs_file, shadow_on, monkeypatch):
        monkeypatch.setenv("USAGE_SQLITE_DUAL_WRITE", "false")
        tracker = scheduler.CostTracker()
        await _record(tracker, "ip:10.0.0.5 | alice")
        assert not shadow_on.exists()

    async def test_json_format_unchanged_with_flag_off(self, costs_file, monkeypatch):
        """Byte-format regression: indent=4 dump, 8-decimal cost string."""
        monkeypatch.delenv("USAGE_SQLITE_DUAL_WRITE", raising=False)
        monkeypatch.delenv("USAGE_SQLITE_PATH", raising=False)
        tracker = scheduler.CostTracker()
        await _record(tracker, "ip:10.0.0.5 | alice", i=17, o=223)

        raw = costs_file.read_text()
        data = json.loads(raw)
        assert raw == json.dumps(data, indent=4)  # writer untouched
        entry = data["ip:10.0.0.5 | alice"][0]
        assert sorted(entry) == [
            "input_tokens",
            "model",
            "output_tokens",
            "timestamp",
            "total_cost",
        ]
        assert entry["total_cost"] == "0.00339600"

    async def test_flag_on_empty_path_records_without_db(self, costs_file, monkeypatch):
        """Misconfiguration must degrade to JSON-only, never crash."""
        monkeypatch.setenv("USAGE_SQLITE_DUAL_WRITE", "1")
        monkeypatch.delenv("USAGE_SQLITE_PATH", raising=False)
        tracker = scheduler.CostTracker()
        await _record(tracker, "ip:10.0.0.5 | alice")
        data = json.loads(costs_file.read_text())
        assert len(data["ip:10.0.0.5 | alice"]) == 1


# ---------------------------------------------------------------------------
# Threading contract (review findings 2 + 3)
# ---------------------------------------------------------------------------


class TestShadowThreadingContract:
    pytestmark = pytest.mark.asyncio

    async def test_flag_off_pays_zero_thread_dispatches(
        self, costs_file, shadow_on, monkeypatch
    ):
        """Finding 2: the OFF path must not even dispatch the shadow closure
        through to_thread — exactly the two JSON dispatches (read+write)."""
        monkeypatch.delenv("USAGE_SQLITE_DUAL_WRITE", raising=False)
        calls: list = []
        real_to_thread = asyncio.to_thread

        async def spy_to_thread(fn, *a, **kw):
            calls.append(fn)
            return await real_to_thread(fn, *a, **kw)

        monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)
        tracker = scheduler.CostTracker()
        await _record(tracker, "ip:10.0.0.5 | alice")
        assert calls.count(tracker._shadow_write) == 0
        assert len(calls) == 2  # _read + _write only
        assert not shadow_on.exists()

    async def test_shadow_write_opens_with_dedicated_executor_and_short_timeout(
        self, costs_file, shadow_on
    ):
        """Findings 2+3 at the seam: _shadow_write (whatever dispatch runs it)
        must use the dedicated single-thread executor's worker AND a short
        busy_timeout ceiling on its connection."""
        seen: dict = {}
        real_open = usage_store.open_usage_db

        def spy_open(path, *, busy_timeout_ms=usage_store.SHADOW_BUSY_TIMEOUT_MS, **kw):
            seen["thread"] = threading.current_thread().name
            seen["timeout"] = busy_timeout_ms
            return real_open(path, busy_timeout_ms=busy_timeout_ms, **kw)

        tracker = scheduler.CostTracker()
        loop = asyncio.get_running_loop()
        with patch("usage_store.open_usage_db", side_effect=spy_open):
            await loop.run_in_executor(
                scheduler._get_usage_shadow_executor(),
                functools.partial(
                    tracker._shadow_write,
                    "ip:10.0.0.5 | alice",
                    {
                        "model": MODEL,
                        "timestamp": "2026-11-06T00:00:00.000000",
                        "input_tokens": 1,
                        "output_tokens": 2,
                        "total_cost": "0.00003000",
                    },
                ),
            )
        assert seen["thread"] == "usage-shadow_0"
        assert (
            seen["timeout"] == usage_store.SHADOW_BUSY_TIMEOUT_MS <= 500
        ), "shadow must cap busy_timeout (finding 3)"
        assert len(_sqlite_rows(shadow_on)) == 1

    async def test_executor_submit_failure_never_breaks_record(
        self, costs_file, shadow_on, caplog
    ):
        """Defensive contract: even executor rejection degrades to WARNING;
        JSON (authoritative) still lands."""
        tracker = scheduler.CostTracker()
        with patch.object(
            scheduler,
            "_get_usage_shadow_executor",
            side_effect=RuntimeError("executor gone"),
        ), caplog.at_level("WARNING", logger="scheduler"):
            await _record(tracker, "ip:10.0.0.5 | alice")  # must NOT raise
        data = json.loads(costs_file.read_text())
        assert len(data["ip:10.0.0.5 | alice"]) == 1
        assert any("shadow dispatch failed" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Startup probe (fail-fast feedback, never fatal)
# ---------------------------------------------------------------------------


class TestStartupCheck:
    def test_misconfig_flag_without_path_warns(self, monkeypatch, caplog):
        monkeypatch.setenv("USAGE_SQLITE_DUAL_WRITE", "1")
        monkeypatch.setenv("USAGE_SQLITE_PATH", "")
        with caplog.at_level("WARNING", logger="scheduler"):
            scheduler._usage_shadow_startup_check()
        assert any("USAGE_SQLITE_PATH is empty" in r.message for r in caplog.records)

    def test_enabled_path_logged(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setenv("USAGE_SQLITE_DUAL_WRITE", "true")
        monkeypatch.setenv("USAGE_SQLITE_PATH", str(tmp_path / "usage.sqlite"))
        with caplog.at_level("INFO", logger="scheduler"):
            scheduler._usage_shadow_startup_check()
        assert any("shadow store ENABLED" in r.message for r in caplog.records)
        assert (tmp_path / "usage.sqlite").exists()  # migrations applied

    def test_unusable_path_warns_not_raises(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setenv("USAGE_SQLITE_DUAL_WRITE", "on")
        monkeypatch.setenv(
            "USAGE_SQLITE_PATH", str(tmp_path / "missing" / "usage.sqlite")
        )
        with caplog.at_level("WARNING", logger="scheduler"):
            scheduler._usage_shadow_startup_check()  # must NOT raise
        assert any("NOT usable at startup" in r.message for r in caplog.records)

    def test_flag_off_is_silent(self, monkeypatch, caplog):
        monkeypatch.delenv("USAGE_SQLITE_DUAL_WRITE", raising=False)
        with caplog.at_level("WARNING", logger="scheduler"):
            scheduler._usage_shadow_startup_check()
        assert not [r for r in caplog.records if "shadow store" in r.message]
