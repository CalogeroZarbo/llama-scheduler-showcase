"""SQLite usage store — schema migrations + write/read plumbing (U-01).

Target DB: ``ai-stack/data/usage.sqlite`` (bind-mounted rw into the scheduler
container; WAL mode, so the directory must stay writable for ``-shm``/``-wal``).

Scope discipline (U-01): this module is plumbing ONLY.
Nothing imports it from ``scheduler.py`` yet — the dual-write wiring into
``CostTracker.record()`` is U-02  and is gated by the
``USAGE_SQLITE_PATH`` env var (empty = feature OFF, current behaviour intact).

Policy notes (review focus):
  * Every statement that takes external values is parameterized (no f-string SQL).
  * ``total_cost`` is stored as TEXT for decimal fidelity (JSON writes
    ``f"{cost:.8f}"`` — a float REAL column would not round-trip it).
  * Fail-mode contract for the caller (U-02): any exception raised here must be
    caught by the dual-write layer and downgraded to a warning — the JSON write
    stays authoritative and must never fail because of SQLite.
  * ``usage_records`` is an append-only bag: NO unique constraint over content
    fields (natural duplicates in the JSON history are preserved by design;
    dedup is U-03 backfill's concern — see ticket runbook).
"""

from __future__ import annotations

import os
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any, Optional

USAGE_SQLITE_PATH_ENV = "USAGE_SQLITE_PATH"

BUSY_TIMEOUT_MS = 5000

# Shadow-store ceiling (review finding 3): a live SQLite lock held by a
# consumer process must never stall CostTracker.record() for seconds — the
# shadow write degrades fast instead of waiting the full BUSY_TIMEOUT_MS.
SHADOW_BUSY_TIMEOUT_MS = 500

# Append-only migration list. NEVER edit an applied entry — add a new one.
# v1 schema per ticket U-02 (approved plan rev.3: ip/user separate columns,
# total_cost TEXT).
MIGRATIONS: list[str] = [
    """
    CREATE TABLE usage_records (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ip TEXT,
        user TEXT,
        model TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        input_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        total_cost TEXT NOT NULL DEFAULT '0',
        source TEXT NOT NULL DEFAULT 'live',
        inserted_at TEXT NOT NULL
    );
    CREATE INDEX idx_usage_user_day ON usage_records(user, substr(timestamp,1,10));
    CREATE INDEX idx_usage_ts ON usage_records(timestamp);
    """,
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def usage_sqlite_path() -> str:
    """Configured store path; empty string means the feature is OFF."""
    return os.environ.get(USAGE_SQLITE_PATH_ENV, "").strip()


def open_usage_db(
    path: str,
    *,
    busy_timeout_ms: int = BUSY_TIMEOUT_MS,
) -> sqlite3.Connection:
    """Open (creating if needed) the usage DB with WAL + busy_timeout.

    ``busy_timeout_ms`` is configurable so the shadow feed can use a short
    ceiling (SHADOW_BUSY_TIMEOUT_MS) — a contended DB must fail fast there,
    never hold the CostTracker path for seconds.

    ``isolation_level=None`` puts the connection in Python-sqlite3 autocommit
    mode: every transaction is then opened EXPLICITLY (see apply_migrations),
    which is the only way to run DDL inside a real transaction — with the
    default legacy isolation mode Python auto-begins before DML only and
    autocommits DDL, so a crash between DDL and bookkeeping is NOT rollback-
    able. INSERTs here already commit explicitly (insert_usage_record).

    Raises RuntimeError if the parent directory is missing or not writable:
    WAL cannot run on a read-only directory (no -shm), and failing loudly at
    open time is cheaper than losing inserts later. The CALLER decides how to
    degrade (U-02: log warning, keep JSON).
    """
    parent = os.path.dirname(os.path.abspath(path)) or "."
    if not os.path.isdir(parent):
        raise RuntimeError(f"usage store dir does not exist: {parent}")
    if not os.access(parent, os.W_OK):
        raise RuntimeError(f"usage store dir not writable (WAL requires it): {parent}")
    timeout_ms = int(busy_timeout_ms)
    if timeout_ms < 0:
        raise ValueError("busy_timeout_ms must be non-negative")
    conn = sqlite3.connect(path, timeout=timeout_ms / 1000.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(f"PRAGMA busy_timeout={timeout_ms}")
    return conn


def apply_migrations(conn: sqlite3.Connection) -> int:
    """Apply pending MIGRATIONS; returns the number applied (0 = up to date).

    Each migration runs inside an explicit ``BEGIN IMMEDIATE`` transaction
    together with its schema_version row, so a crash mid-migration cannot
    leave a half-applied version marked as done. Python-sqlite3 DDL is
    transactional ONLY inside an explicit transaction (legacy implicit
    transactions cover DML alone and autocommit DDL), hence
    ``isolation_level=None`` in open_usage_db plus the raw BEGIN here.
    Idempotent: safe to call on every startup and after any failed attempt —
    a rolled-back or never-marked version is simply retried, and a DB whose
    schema already exists at the target version is a no-op.

    Raises sqlite3.Error (e.g. an orphan table that predates schema_version)
    without recording anything; the retry stays safe.
    """
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_version ("
        "  version INTEGER NOT NULL,"
        "  applied_at TEXT NOT NULL"
        ")"
    )
    row = conn.execute(
        "SELECT COALESCE(MAX(version), 0) AS v FROM schema_version"
    ).fetchone()
    current: int = row["v"]
    applied = 0
    for idx in range(current, len(MIGRATIONS)):
        # executescript is deliberately avoided: it commits any open
        # transaction and runs outside our BEGIN pairing. Statements are split
        # instead (migration scripts are plain DDL; no ';' inside literals).
        statements = [s.strip() for s in MIGRATIONS[idx].split(";") if s.strip()]
        conn.execute("BEGIN IMMEDIATE")
        try:
            for stmt in statements:
                conn.execute(stmt)
            conn.execute(
                "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                (idx + 1, utc_now_iso()),
            )
        except Exception:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
        applied += 1
    # Post-hoc version check (review finding 1): the schema must actually be
    # at the target version even when a concurrent process applied first.
    row = conn.execute(
        "SELECT COALESCE(MAX(version), 0) AS v FROM schema_version"
    ).fetchone()
    if row["v"] != len(MIGRATIONS):
        raise sqlite3.Error(
            f"usage store wedged: schema_version={row['v']} but "
            f"{len(MIGRATIONS)} migrations expected"
        )
    return applied


def split_user_key(key: str) -> tuple[Optional[str], Optional[str]]:
    """Split a CostTracker JSON key into (ip, user).

    Production key format (scheduler.py L3340): ``f"ip:{client_ip} | {user_name}"``.
    Lenient by design (historical keys are a 102-entry bag of hand-made shapes):

      "ip:10.0.0.5 | alice" -> ("10.0.0.5", "alice")
      "ip:10.0.0.5"         -> ("10.0.0.5", None)
      "10.0.0.5 | alice"    -> ("10.0.0.5", "alice")   # prefix-less tolerated
      "alice"               -> (None, "alice")
      "" / garbage          -> never raises; at worst (None, None)
    """
    key = key or ""
    parts = re.split(r"\s+\|\s+", key, maxsplit=1)
    if len(parts) == 2:
        left, right = parts[0].strip(), parts[1].strip()
        ip = left[3:].strip() if left.startswith("ip:") else left
        return (ip or None), (right or None)
    key = key.strip()
    if key.startswith("ip:"):
        return (key[3:].strip() or None), None
    return None, (key or None)


def insert_usage_record(
    conn: sqlite3.Connection,
    *,
    model: str,
    timestamp: str,
    input_tokens: int,
    output_tokens: int,
    total_cost: Any,
    ip: Optional[str] = None,
    user: Optional[str] = None,
    user_key: Optional[str] = None,
    source: str = "live",
    inserted_at: Optional[str] = None,
) -> int:
    """Append one usage row; returns the new row id.

    Pass either ``ip``/``user`` directly or the raw CostTracker ``user_key``
    (split via split_user_key when ip/user are not given). ``total_cost`` is
    str()-ed verbatim — pass the JSON string, never a rounded float.
    """
    if user_key is not None and ip is None and user is None:
        ip, user = split_user_key(user_key)
    cur = conn.execute(
        "INSERT INTO usage_records"
        " (ip, user, model, timestamp, input_tokens, output_tokens,"
        "  total_cost, source, inserted_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            ip,
            user,
            model,
            timestamp,
            int(input_tokens),
            int(output_tokens),
            str(total_cost),
            source,
            inserted_at or utc_now_iso(),
        ),
    )
    conn.commit()
    return int(cur.lastrowid or -1)


def insert_json_entry(
    conn: sqlite3.Connection,
    user_key: str,
    entry: dict,
    *,
    source: str = "live",
) -> int:
    """Insert one CostTracker JSON entry dict (keys: model, timestamp,
    input_tokens, output_tokens, total_cost) under its bag key."""
    return insert_usage_record(
        conn,
        model=entry["model"],
        timestamp=str(entry["timestamp"]),
        input_tokens=entry.get("input_tokens", 0),
        output_tokens=entry.get("output_tokens", 0),
        total_cost=entry.get("total_cost", "0"),
        user_key=user_key,
        source=source,
    )


def read_usage_records(
    conn: sqlite3.Connection,
    *,
    user: Optional[str] = None,
    day: Optional[str] = None,
    source: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[sqlite3.Row]:
    """Parameterized read plumbing (dashboards / reconciliation in U-04/U-05).

    ``day`` is 'YYYY-MM-DD' matched on the timestamp prefix (uses
    idx_usage_user_day when combined with user).
    """
    sql = ["SELECT * FROM usage_records WHERE 1=1"]
    params: list[Any] = []
    if user is not None:
        sql.append("AND user = ?")
        params.append(user)
    if day is not None:
        sql.append("AND substr(timestamp,1,10) = ?")
        params.append(day)
    if source is not None:
        sql.append("AND source = ?")
        params.append(source)
    sql.append("ORDER BY id")
    if limit is not None:
        sql.append("LIMIT ?")
        params.append(int(limit))
    return conn.execute(" ".join(sql), params).fetchall()
