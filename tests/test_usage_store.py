"""U-01 tests for usage_store: schema migration, key split, write/read plumbing.

Stdlib-only (sqlite3 + tmp_path). These run without the scheduler, network or
GPU, so CI on the feature/sqlite-usage-store branch is cheap and self-contained.
"""

import os
import sqlite3
import sys
from datetime import datetime

import pytest

sys.path.insert(0, str(__file__.rsplit("/", 2)[0]))

import usage_store
from usage_store import (
    MIGRATIONS,
    apply_migrations,
    insert_json_entry,
    insert_usage_record,
    open_usage_db,
    read_usage_records,
    split_user_key,
    usage_sqlite_path,
)


@pytest.fixture()
def db(tmp_path):
    conn = open_usage_db(str(tmp_path / "usage.sqlite"))
    apply_migrations(conn)
    yield conn
    conn.close()


# --- flag / config -----------------------------------------------------------


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv(usage_store.USAGE_SQLITE_PATH_ENV, raising=False)
    assert usage_sqlite_path() == ""
    monkeypatch.setenv(usage_store.USAGE_SQLITE_PATH_ENV, "  ")
    assert usage_sqlite_path() == ""
    monkeypatch.setenv(usage_store.USAGE_SQLITE_PATH_ENV, "/x/y/usage.sqlite")
    assert usage_sqlite_path() == "/x/y/usage.sqlite"


# --- migration ---------------------------------------------------------------


def test_migrations_create_schema_and_version(db):
    names = {
        r["name"]
        for r in db.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table','index')"
        )
    }
    assert {
        "usage_records",
        "schema_version",
        "idx_usage_user_day",
        "idx_usage_ts",
    } <= names
    v = db.execute("SELECT MAX(version) AS v FROM schema_version").fetchone()["v"]
    assert v == len(MIGRATIONS)


def test_migrations_idempotent(db):
    assert apply_migrations(db) == 0
    assert apply_migrations(db) == 0
    n = db.execute("SELECT COUNT(*) AS c FROM schema_version").fetchone()["c"]
    assert n == len(MIGRATIONS)


def test_migration_failure_rolls_back_ddl_and_retries(tmp_path):
    """Regression for review finding 1: a crash between DDL and the
    schema_version row must NOT wedge the store. Python-sqlite3 autocommits
    DDL outside an explicit transaction, so the pairing only works inside a
    raw BEGIN IMMEDIATE (isolation_level=None). Simulate the crash: fail on
    the schema_version INSERT after the DDL statements ran."""
    path = str(tmp_path / "usage.sqlite")
    conn = open_usage_db(path)

    class BoomOnVersionInsert:
        """Delegating wrapper (Connection.execute is read-only on CPython)."""

        def __init__(self, real):
            self._real = real

        def execute(self, sql, *args, **kwargs):
            if "INSERT INTO schema_version" in str(sql):
                raise sqlite3.OperationalError("simulated crash before version row")
            return self._real.execute(sql, *args, **kwargs)

    with pytest.raises(sqlite3.OperationalError):
        apply_migrations(BoomOnVersionInsert(conn))  # type: ignore[arg-type]

    # Half-applied DDL must be gone (rolled back with the failed version row).
    names = {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert "usage_records" not in names
    assert conn.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == 0

    # Retry after the half-crash succeeds cleanly.
    assert apply_migrations(conn) == 1
    assert conn.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == 1
    insert_usage_record(
        conn,
        model="m",
        timestamp="2026-11-06T00:00:00.000000",
        input_tokens=1,
        output_tokens=2,
        total_cost="0.00003000",
        user_key="alice",
    )
    assert len(read_usage_records(conn)) == 1
    conn.close()


def test_orphan_table_raises_without_weding_future_retries(tmp_path):
    """An orphan usage_records predating schema_version (e.g. hand-made or
    pre-fix DB) must fail loudly but leave the DB no worse: no version row,
    and a later call fails identically (retry-safe, never auto-mismarked)."""
    path = str(tmp_path / "usage.sqlite")
    conn = open_usage_db(path)
    conn.execute("CREATE TABLE usage_records (id INTEGER PRIMARY KEY)")
    with pytest.raises(sqlite3.OperationalError):
        apply_migrations(conn)
    assert conn.execute("SELECT COUNT(*) FROM schema_version").fetchone()[0] == 0
    with pytest.raises(sqlite3.OperationalError):
        apply_migrations(conn)  # same failure, no silent success either way
    conn.close()


def test_posthoc_version_check_detects_stale_schema(tmp_path, monkeypatch):
    """If the recorded version can never match len(MIGRATIONS) (skewed DB —
    e.g. a version row ahead of the migration list), apply_migrations must
    raise, not return a fake success."""
    conn = open_usage_db(str(tmp_path / "usage.sqlite"))
    apply_migrations(conn)  # real schema at version 1
    monkeypatch.setattr(usage_store, "MIGRATIONS", [])  # "rolled-back" list
    conn.execute("INSERT INTO schema_version VALUES (2, 'x')")
    with pytest.raises(sqlite3.Error, match="wedged"):
        apply_migrations(conn)
    conn.close()


def test_inserted_at_carries_utc_offset(tmp_path):
    """Review nit 5: inserted_at must be tz-aware ISO-8601 ('+00:00')."""
    conn = open_usage_db(str(tmp_path / "usage.sqlite"))
    apply_migrations(conn)
    insert_usage_record(
        conn,
        model="m",
        timestamp="2026-11-06T00:00:00.000000",
        input_tokens=1,
        output_tokens=1,
        total_cost="0",
        user_key="alice",
    )
    row = read_usage_records(conn)[0]
    assert row["inserted_at"].endswith("+00:00")
    parsed = datetime.fromisoformat(row["inserted_at"])
    assert parsed.utcoffset() is not None
    conn.close()


def test_busy_timeout_is_configurable(tmp_path):
    """Review finding 3 plumbing: shadow opens with the short ceiling."""
    conn = open_usage_db(
        str(tmp_path / "a.sqlite"), busy_timeout_ms=usage_store.SHADOW_BUSY_TIMEOUT_MS
    )
    assert int(conn.execute("PRAGMA busy_timeout").fetchone()[0]) == 500
    conn.close()
    with pytest.raises(ValueError):
        open_usage_db(str(tmp_path / "b.sqlite"), busy_timeout_ms=-1)


# --- pragmas / dir guards ------------------------------------------------------


def test_wal_and_busy_timeout(tmp_path):
    conn = open_usage_db(str(tmp_path / "usage.sqlite"))
    assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert int(conn.execute("PRAGMA busy_timeout").fetchone()[0]) >= 5000
    conn.close()


def test_open_requires_existing_writable_dir(tmp_path):
    missing = str(tmp_path / "nope" / "usage.sqlite")
    with pytest.raises(RuntimeError, match="does not exist"):
        open_usage_db(missing)
    if os.geteuid() != 0:  # root ignores DAC; skip the perm case in privileged CI
        ro = tmp_path / "ro"
        ro.mkdir()
        ro.chmod(0o555)
        try:
            with pytest.raises(RuntimeError, match="not writable"):
                open_usage_db(str(ro / "usage.sqlite"))
        finally:
            ro.chmod(0o755)


# --- key split -----------------------------------------------------------------


@pytest.mark.parametrize(
    "key,ip,user",
    [
        ("ip:10.0.0.5 | alice", "10.0.0.5", "alice"),
        ("ip:10.0.0.5 | ", "10.0.0.5", None),
        ("ip:10.0.0.5", "10.0.0.5", None),
        ("ip: | alice", None, "alice"),
        ("10.0.0.5 | alice", "10.0.0.5", "alice"),
        ("alice", None, "alice"),
        ("", None, None),
        ("ip:", None, None),
        ("ip:1.2.3.4 | a | b", "1.2.3.4", "a | b"),  # split once, user keeps rest
    ],
)
def test_split_user_key(key, ip, user):
    assert split_user_key(key) == (ip, user)


# --- write/read plumbing ---------------------------------------------------------


def test_insert_read_roundtrip_decimal_fidelity(db):
    rid = insert_usage_record(
        db,
        model="Qwen3.8-27B",
        timestamp="2026-11-05T10:11:12.000123",
        input_tokens=17,
        output_tokens=223,
        total_cost="0.00001734",
        ip="10.0.0.5",
        user="alice",
    )
    assert rid >= 1
    rows = read_usage_records(db, user="alice", day="2026-11-05")
    assert len(rows) == 1
    r = rows[0]
    assert r["total_cost"] == "0.00001734"  # TEXT, byte-exact
    assert r["input_tokens"] == 17 and r["output_tokens"] == 223
    assert r["source"] == "live" and r["inserted_at"]


def test_insert_from_user_key_and_json_entry(db):
    entry = {
        "model": "M",
        "timestamp": "2026-11-01T00:00:00.000000",
        "input_tokens": 1,
        "output_tokens": 2,
        "total_cost": "0.12345678",
    }
    insert_json_entry(db, "ip:192.168.1.9 | bob@example.com", entry, source="backfill")
    rows = read_usage_records(db, user="bob@example.com")
    assert len(rows) == 1
    assert rows[0]["ip"] == "192.168.1.9"
    assert rows[0]["total_cost"] == "0.12345678"
    assert rows[0]["source"] == "backfill"


def test_duplicates_preserved_no_dedup(db):
    for _ in range(3):
        insert_json_entry(
            db,
            "ip:1.1.1.1 | dup",
            {
                "model": "M",
                "timestamp": "2026-11-02T00:00:00.000000",
                "input_tokens": 5,
                "output_tokens": 5,
                "total_cost": "0.00000010",
            },
        )
    assert len(read_usage_records(db, user="dup")) == 3


def test_read_filters_and_limit(db):
    for i, (u, d) in enumerate(
        [("a", "2026-11-01"), ("a", "2026-11-02"), ("b", "2026-11-02")]
    ):
        insert_usage_record(
            db,
            model="M",
            timestamp=f"{d}T12:00:0{i}.000000",
            input_tokens=i,
            output_tokens=i,
            total_cost="0",
            user=u,
        )
    assert len(read_usage_records(db, user="a")) == 2
    assert len(read_usage_records(db, day="2026-11-02")) == 2
    assert len(read_usage_records(db, user="a", day="2026-11-02")) == 1
    assert len(read_usage_records(db, limit=2)) == 2


def test_quotes_in_values_are_data_not_sql(db):
    evil = "x'); DROP TABLE usage_records;--"
    insert_usage_record(
        db,
        model=evil,
        timestamp="2026-11-03T00:00:00.000000",
        input_tokens=0,
        output_tokens=0,
        total_cost="0",
        user=evil,
    )
    rows = read_usage_records(db, user=evil)
    assert len(rows) == 1 and rows[0]["model"] == evil
    # table still alive:
    assert db.execute("SELECT COUNT(*) AS c FROM usage_records").fetchone()["c"] == 1
