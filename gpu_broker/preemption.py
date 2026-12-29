"""Durable Ambrose-hosted Dyad In Frame preemption controller.

Control plane invariants:
- Lives and runs strictly on Ambrose (`gpu_broker/state/broker.sqlite3`), completely
  independent of Ducasse (Windows) or any calling client session.
- Never polls Ducasse, Monad, or Machen to decide or verify Dyad preemption.
- Interacts with Dyad over existing authenticated SSH as `robotdad` ONLY in two ways:
  1. Read-only live telemetry probe (`SparkSshProbe("dyad")`) to verify GPU processes,
     `prose-detector.service` (protected), In Frame backfill workers, `gpu.lock`
     (GPU-only; transfer/upload lock is ignored), headroom, and existing `.hold` ages.
  2. Dedicated marker directory `~/inframe-worker/.ambrose-holds/` containing one
     file per active hold named `<opaque-id>.hold` (`^[A-Za-z0-9_-]{1,64}$`), created
     and refreshed atomically via same-directory temp file + `mv -f` using Dyad's
     local clock, and removed on release/expiry.
- NEVER sends OS signals to processes, NEVER edits Dyad worker scripts, NEVER stops
  Telltale (`prose-detector.service`), Monad, or Ducasse's upload/queue dispatcher.
- Refresh cadence defaults to 20s (strictly <= 30s) via an independent Ambrose
  background keeper process so long holds stay well inside Dyad's 120s local-clock
  freshness window even if the requesting client disconnects or Ambrose restarts.
- All holds carry bounded TTLs (`30s .. 14400s`), support overlapping holds, clean up
  expired/stale markers, respect active protected runs & unrelated GPU work, and allow
  backfill to resume ONLY after all holds clear and fresh telemetry confirms Dyad is clear.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import signal
import sqlite3
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol, Sequence

from .backfill import evaluate_backfill_coordination
from .live_probes import SparkSshProbe, default_fleet_profiles
from .models import (
    Actor,
    ActorRole,
    HostSnapshot,
    LeaseKind,
    ObservedHoldMarker,
    TelemetryConfidence,
    WorkloadClass,
    ensure_utc,
    iso_utc,
    parse_iso_utc,
)
from .store import AuthorizationError, BrokerStore
from .telemetry import FleetTelemetryCollector, SparkTelemetryAdapter

PREEMPTION_SCHEMA_VERSION = "gpu-broker.dyad-preemption.v1"

DYAD_HOST_ID = "dyad"
DYAD_HOLD_DIR_REL = "inframe-worker/.ambrose-holds"
DYAD_MARKER_FRESH_WINDOW_SECONDS = 120
DEFAULT_REFRESH_INTERVAL_SECONDS = 20
DEFAULT_KEEPER_POLL_SECONDS = 5
DEFAULT_KEEPER_HEARTBEAT_SECONDS = 15
DEFAULT_TTL_SECONDS = 900
MIN_TTL_SECONDS = 30
MAX_TTL_SECONDS = 14400  # 4 hours bounded TTL
KEEPER_STALE_AFTER_SECONDS = 60

HOLD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "state" / "broker.sqlite3"


class PreemptionError(Exception):
    """Base error for Dyad preemption controller operations."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "PREEMPTION_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


class HoldNotFoundError(PreemptionError):
    def __init__(self, hold_id: str) -> None:
        super().__init__(
            f"preemption hold not found: {hold_id}",
            code="NOT_FOUND",
            details={"hold_id": hold_id},
        )


class HoldStateError(PreemptionError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="STATE_CONFLICT", details=details)


class HoldBlockedError(PreemptionError):
    def __init__(
        self,
        message: str,
        *,
        code: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


def validate_hold_id(hold_id: str) -> str:
    """Validate opaque hold ID strictly against `^[A-Za-z0-9_-]{1,64}$`."""
    if not isinstance(hold_id, str) or not HOLD_ID_RE.fullmatch(hold_id):
        raise ValueError(
            "hold_id must be 1..64 characters of letters, digits, hyphen, or underscore only"
        )
    return hold_id


def validate_ttl_seconds(ttl_seconds: int) -> int:
    if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int):
        raise ValueError("ttl_seconds must be an integer")
    if ttl_seconds < MIN_TTL_SECONDS or ttl_seconds > MAX_TTL_SECONDS:
        raise ValueError(
            f"ttl_seconds must be within bounded range [{MIN_TTL_SECONDS}, {MAX_TTL_SECONDS}]"
        )
    return ttl_seconds


@dataclass(frozen=True)
class PreemptionHoldRecord:
    hold_id: str
    host_id: str
    principal: str
    state: str  # 'active', 'released', 'expired'
    reason: str
    ttl_seconds: int
    created_at: datetime
    updated_at: datetime
    expires_at: datetime
    released_at: datetime | None
    released_by: str | None
    release_reason: str | None
    marker_state: str  # 'pending_create', 'active', 'pending_remove', 'absent', 'error'
    last_marker_sync_at: datetime | None
    last_marker_error: str | None
    allow_unrelated_gpu: bool = False

    def to_dict(self, *, actor: Actor | None = None) -> dict[str, Any]:
        is_owner_or_self = actor is None or (
            actor.role == ActorRole.OWNER or actor.principal == self.principal
        )
        payload: dict[str, Any] = {
            "hold_id": self.hold_id,
            "host_id": self.host_id,
            "state": self.state,
            "created_at": iso_utc(self.created_at),
            "updated_at": iso_utc(self.updated_at),
            "expires_at": iso_utc(self.expires_at),
            "ttl_seconds": self.ttl_seconds,
            "marker_state": self.marker_state,
            "marker_path": f"~/{DYAD_HOLD_DIR_REL}/{self.hold_id}.hold",
            "last_marker_sync_at": iso_utc(self.last_marker_sync_at),
        }
        if is_owner_or_self:
            payload["principal"] = self.principal
            payload["reason"] = self.reason
            payload["allow_unrelated_gpu"] = self.allow_unrelated_gpu
            if self.released_at is not None:
                payload["released_at"] = iso_utc(self.released_at)
                payload["released_by"] = self.released_by
                payload["release_reason"] = self.release_reason
            if self.last_marker_error:
                payload["last_marker_error"] = self.last_marker_error
        return payload


@dataclass(frozen=True)
class MarkerSyncResult:
    ok: bool
    touched_ids: tuple[str, ...] = ()
    removed_ids: tuple[str, ...] = ()
    pruned_stale_ids: tuple[str, ...] = ()
    present_markers: tuple[ObservedHoldMarker, ...] = ()
    error: str | None = None


class HoldMarkerBackend(Protocol):
    """Interlock backend maintaining `<opaque-id>.hold` files in `.ambrose-holds/`."""

    def sync(
        self,
        active_hold_ids: Sequence[str],
        remove_hold_ids: Sequence[str],
        *,
        prune_stale_seconds: int = DYAD_MARKER_FRESH_WINDOW_SECONDS,
    ) -> MarkerSyncResult:
        ...


# Strictly bounded, non-injectable marker sync script executed ONLY on `dyad`.
# Never signals processes, never touches worker scripts, never creates the hold
# directory when active_csv is empty.
DYAD_MARKER_SYNC_SCRIPT = r"""set -eu
PRUNE_SECS="${1:-120}"
ACTIVE_CSV="${2:-NONE}"
REMOVE_CSV="${3:-NONE}"

case "$PRUNE_SECS" in
  ''|*[!0-9]*) echo "ERR,invalid_prune_seconds" >&2; exit 2 ;;
esac

HOLD_DIR="$HOME/inframe-worker/.ambrose-holds"

is_valid_id() {
  case "$1" in
    ''|*[!A-Za-z0-9_-]*) return 1 ;;
    *)
      [ "${#1}" -le 64 ] || return 1
      return 0
      ;;
  esac
}

ACTIVE_LIST=""
if [ "$ACTIVE_CSV" != "NONE" ] && [ -n "$ACTIVE_CSV" ]; then
  OLD_IFS="$IFS"
  IFS=','
  for id in $ACTIVE_CSV; do
    [ -n "$id" ] || continue
    is_valid_id "$id" || { echo "ERR,invalid_active_id" >&2; exit 2; }
    ACTIVE_LIST="$ACTIVE_LIST $id "
  done
  IFS="$OLD_IFS"
fi

REMOVE_LIST=""
if [ "$REMOVE_CSV" != "NONE" ] && [ -n "$REMOVE_CSV" ]; then
  OLD_IFS="$IFS"
  IFS=','
  for id in $REMOVE_CSV; do
    [ -n "$id" ] || continue
    is_valid_id "$id" || { echo "ERR,invalid_remove_id" >&2; exit 2; }
    REMOVE_LIST="$REMOVE_LIST $id "
  done
  IFS="$OLD_IFS"
fi

if [ -n "$ACTIVE_LIST" ]; then
  mkdir -p "$HOLD_DIR"
  chmod 700 "$HOLD_DIR"
  for id in $ACTIVE_LIST; do
    tmp="$HOLD_DIR/.tmp.${id}.$$.part"
    printf '{"hold_id":"%s","host_id":"dyad","controller":"ambrose-gpu-broker"}\n' "$id" > "$tmp"
    chmod 600 "$tmp"
    touch "$tmp"
    mv -f "$tmp" "$HOLD_DIR/${id}.hold"
    echo "TOUCHED,${id}"
  done
fi

if [ -d "$HOLD_DIR" ]; then
  for id in $REMOVE_LIST; do
    case "$ACTIVE_LIST" in
      *" $id "*) continue ;;
    esac
    if [ -e "$HOLD_DIR/${id}.hold" ]; then
      rm -f "$HOLD_DIR/${id}.hold"
      echo "REMOVED,${id}"
    fi
  done

  NOW_EPOCH=$(date +%s)
  for f in "$HOLD_DIR"/*.hold; do
    [ -f "$f" ] || continue
    bn=$(basename "$f" .hold)
    is_valid_id "$bn" || continue
    mt=$(stat -c '%Y' "$f" 2>/dev/null || continue)
    case "$mt" in
      ''|*[!0-9]*) continue ;;
    esac
    age=$((NOW_EPOCH - mt))
    case "$ACTIVE_LIST" in
      *" $bn "*)
        echo "PRESENT,${bn},${age}"
        ;;
      *)
        if [ "$age" -gt "$PRUNE_SECS" ]; then
          rm -f "$f"
          echo "PRUNED,${bn},${age}"
        else
          echo "PRESENT,${bn},${age}"
        fi
        ;;
    esac
  done

  for tf in "$HOLD_DIR"/.tmp.*.part; do
    [ -f "$tf" ] || continue
    mt=$(stat -c '%Y' "$tf" 2>/dev/null || continue)
    case "$mt" in
      ''|*[!0-9]*) continue ;;
    esac
    age=$((NOW_EPOCH - mt))
    if [ "$age" -gt "$PRUNE_SECS" ]; then
      rm -f "$tf"
    fi
  done
fi
"""


def parse_marker_sync_output(stdout: str) -> MarkerSyncResult:
    touched: list[str] = []
    removed: list[str] = []
    pruned: list[str] = []
    present: list[ObservedHoldMarker] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(",")
        tag = parts[0]
        if tag == "TOUCHED" and len(parts) >= 2 and HOLD_ID_RE.fullmatch(parts[1]):
            touched.append(parts[1])
        elif tag == "REMOVED" and len(parts) >= 2 and HOLD_ID_RE.fullmatch(parts[1]):
            removed.append(parts[1])
        elif tag == "PRUNED" and len(parts) >= 2 and HOLD_ID_RE.fullmatch(parts[1]):
            pruned.append(parts[1])
        elif tag == "PRESENT" and len(parts) >= 3 and HOLD_ID_RE.fullmatch(parts[1]):
            try:
                age_s = float(parts[2])
            except ValueError:
                continue
            present.append(
                ObservedHoldMarker(
                    hold_id=parts[1],
                    age_seconds=age_s,
                    fresh_within_window=(-5.0 <= age_s <= float(DYAD_MARKER_FRESH_WINDOW_SECONDS)),
                )
            )
    return MarkerSyncResult(
        ok=True,
        touched_ids=tuple(touched),
        removed_ids=tuple(removed),
        pruned_stale_ids=tuple(pruned),
        present_markers=tuple(present),
    )


class DyadSshHoldMarkerBackend:
    """SSH backend locked strictly to `dyad` and `~/inframe-worker/.ambrose-holds/`."""

    def __init__(
        self,
        *,
        host_alias: str = DYAD_HOST_ID,
        timeout_seconds: float = 10.0,
    ) -> None:
        if host_alias != DYAD_HOST_ID:
            raise ValueError(f"DyadSshHoldMarkerBackend is strictly locked to {DYAD_HOST_ID!r}")
        self._host_alias = host_alias
        self._timeout_seconds = float(timeout_seconds)

    def sync(
        self,
        active_hold_ids: Sequence[str],
        remove_hold_ids: Sequence[str],
        *,
        prune_stale_seconds: int = DYAD_MARKER_FRESH_WINDOW_SECONDS,
    ) -> MarkerSyncResult:
        clean_active = sorted({validate_hold_id(hid) for hid in active_hold_ids})
        active_set = set(clean_active)
        clean_remove = sorted(
            {validate_hold_id(hid) for hid in remove_hold_ids if hid not in active_set}
        )
        if prune_stale_seconds < 1 or prune_stale_seconds > 86400:
            raise ValueError("prune_stale_seconds out of range")

        active_csv = ",".join(clean_active) if clean_active else "NONE"
        remove_csv = ",".join(clean_remove) if clean_remove else "NONE"

        ssh_cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=5",
            self._host_alias,
            "bash",
            "-s",
            "--",
            str(int(prune_stale_seconds)),
            active_csv,
            remove_csv,
        ]
        try:
            proc = subprocess.run(
                ssh_cmd,
                input=DYAD_MARKER_SYNC_SCRIPT,
                capture_output=True,
                text=True,
                timeout=self._timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return MarkerSyncResult(ok=False, error="ssh_timeout_to_dyad")
        except OSError as exc:
            return MarkerSyncResult(ok=False, error=f"ssh_os_error:{exc.strerror or exc}")

        if proc.returncode != 0:
            stderr_clean = (proc.stderr or "").strip().splitlines()
            short_err = stderr_clean[-1][:160] if stderr_clean else f"rc={proc.returncode}"
            return MarkerSyncResult(ok=False, error=f"dyad_ssh_failed:{short_err}")

        return parse_marker_sync_output(proc.stdout)


class LocalDirHoldMarkerBackend:
    """Offline fixture backend mirroring Dyad's exact `.ambrose-holds/` marker semantics."""

    def __init__(
        self,
        hold_dir: str | Path,
        *,
        clock: Callable[[], datetime] | None = None,
        fail_error: str | None = None,
    ) -> None:
        self.hold_dir = Path(hold_dir)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.fail_error = fail_error
        self.sync_calls: int = 0

    def _now_epoch(self) -> float:
        return ensure_utc(self._clock()).timestamp()

    def observe_markers(self) -> tuple[ObservedHoldMarker, ...]:
        """Read-only observation of existing markers using the fixture Dyad local clock."""
        if not self.hold_dir.is_dir():
            return ()
        now_ep = self._now_epoch()
        markers: list[ObservedHoldMarker] = []
        for p in sorted(self.hold_dir.glob("*.hold")):
            if not p.is_file():
                continue
            hid = p.stem
            if not HOLD_ID_RE.fullmatch(hid):
                continue
            age = now_ep - p.stat().st_mtime
            markers.append(
                ObservedHoldMarker(
                    hold_id=hid,
                    age_seconds=round(age, 2),
                    fresh_within_window=(-5.0 <= age <= float(DYAD_MARKER_FRESH_WINDOW_SECONDS)),
                )
            )
        return tuple(markers)

    def sync(
        self,
        active_hold_ids: Sequence[str],
        remove_hold_ids: Sequence[str],
        *,
        prune_stale_seconds: int = DYAD_MARKER_FRESH_WINDOW_SECONDS,
    ) -> MarkerSyncResult:
        self.sync_calls += 1
        if self.fail_error:
            return MarkerSyncResult(ok=False, error=self.fail_error)

        clean_active = sorted({validate_hold_id(hid) for hid in active_hold_ids})
        active_set = set(clean_active)
        clean_remove = sorted(
            {validate_hold_id(hid) for hid in remove_hold_ids if hid not in active_set}
        )
        now_ep = self._now_epoch()
        touched: list[str] = []
        removed: list[str] = []
        pruned: list[str] = []

        if clean_active:
            self.hold_dir.mkdir(parents=True, exist_ok=True)
            os.chmod(self.hold_dir, 0o700)
            for hid in clean_active:
                tmp = self.hold_dir / f".tmp.{hid}.{os.getpid()}.part"
                payload = json.dumps(
                    {
                        "hold_id": hid,
                        "host_id": DYAD_HOST_ID,
                        "controller": "ambrose-gpu-broker",
                    },
                    separators=(",", ":"),
                ) + "\n"
                tmp.write_text(payload, encoding="utf-8")
                os.chmod(tmp, 0o600)
                os.utime(tmp, (now_ep, now_ep))
                os.replace(tmp, self.hold_dir / f"{hid}.hold")
                touched.append(hid)

        if self.hold_dir.is_dir():
            for hid in clean_remove:
                target = self.hold_dir / f"{hid}.hold"
                if target.exists():
                    target.unlink()
                    removed.append(hid)

            for p in sorted(self.hold_dir.glob("*.hold")):
                if not p.is_file():
                    continue
                hid = p.stem
                if not HOLD_ID_RE.fullmatch(hid):
                    continue
                if hid in active_set:
                    continue
                age = now_ep - p.stat().st_mtime
                if age > float(prune_stale_seconds):
                    p.unlink()
                    pruned.append(hid)

        return MarkerSyncResult(
            ok=True,
            touched_ids=tuple(touched),
            removed_ids=tuple(removed),
            pruned_stale_ids=tuple(pruned),
            present_markers=self.observe_markers(),
        )


class PreemptionStore:
    """WAL SQLite persistence for Dyad preemption holds, events, and keeper health."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        busy_timeout_ms: int = 5000,
        lock_retry_seconds: float = 5.0,
    ) -> None:
        self._db_path = str(db_path)
        self._busy_timeout_ms = int(busy_timeout_ms)
        self._lock_retry_seconds = float(lock_retry_seconds)

        if self._db_path != ":memory:":
            parent = Path(self._db_path).parent
            parent.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(parent, 0o700)
            except OSError:
                pass

        self._conn = sqlite3.connect(
            self._db_path,
            timeout=self._busy_timeout_ms / 1000.0,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._init_schema()
        if self._db_path != ":memory:":
            for suffix in ("", "-wal", "-shm"):
                p = Path(f"{self._db_path}{suffix}")
                if p.exists():
                    try:
                        os.chmod(p, 0o600)
                    except OSError:
                        pass

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()

    def _configure_pragmas(self) -> None:
        deadline = time.monotonic() + self._lock_retry_seconds
        while True:
            try:
                self._conn.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms};")
                self._conn.execute("PRAGMA foreign_keys = ON;")
                if self._db_path != ":memory:":
                    self._conn.execute("PRAGMA journal_mode = WAL;")
                    self._conn.execute("PRAGMA synchronous = FULL;")
                return
            except sqlite3.OperationalError as exc:
                if self._is_lock_error(exc) and time.monotonic() < deadline:
                    time.sleep(random.uniform(0.005, 0.025))
                    continue
                raise

    @staticmethod
    def _is_lock_error(exc: sqlite3.OperationalError) -> bool:
        msg = str(exc).lower()
        return "locked" in msg or "busy" in msg

    @contextmanager
    def _write_transaction(self) -> Iterator[sqlite3.Connection]:
        deadline = time.monotonic() + self._lock_retry_seconds
        while True:
            try:
                self._conn.execute("BEGIN IMMEDIATE;")
                break
            except sqlite3.OperationalError as exc:
                if self._is_lock_error(exc) and time.monotonic() < deadline:
                    time.sleep(random.uniform(0.005, 0.025))
                    continue
                raise
        try:
            yield self._conn
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK;")
            raise
        else:
            if self._conn.in_transaction:
                self._conn.execute("COMMIT;")

    def _init_schema(self) -> None:
        with self._write_transaction() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS preemption_holds (
                    hold_id TEXT PRIMARY KEY,
                    host_id TEXT NOT NULL,
                    principal TEXT NOT NULL,
                    state TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    ttl_seconds INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    released_at TEXT,
                    released_by TEXT,
                    release_reason TEXT,
                    marker_state TEXT NOT NULL,
                    last_marker_sync_at TEXT,
                    last_marker_error TEXT,
                    allow_unrelated_gpu INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_preemption_holds_host_state
                    ON preemption_holds (host_id, state);

                CREATE INDEX IF NOT EXISTS idx_preemption_holds_marker_state
                    ON preemption_holds (marker_state);

                CREATE TABLE IF NOT EXISTS preemption_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    hold_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    detail TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_preemption_events_hold
                    ON preemption_events (hold_id, event_id);

                CREATE TABLE IF NOT EXISTS preemption_keeper_state (
                    keeper_id TEXT PRIMARY KEY,
                    pid INTEGER NOT NULL,
                    started_at TEXT NOT NULL,
                    last_tick_at TEXT NOT NULL,
                    last_sync_at TEXT,
                    last_error TEXT,
                    active_hold_count INTEGER NOT NULL DEFAULT 0,
                    pending_cleanup_count INTEGER NOT NULL DEFAULT 0
                );
                """
            )

    @staticmethod
    def _row_to_hold(row: sqlite3.Row) -> PreemptionHoldRecord:
        created_at = parse_iso_utc(row["created_at"])
        updated_at = parse_iso_utc(row["updated_at"])
        expires_at = parse_iso_utc(row["expires_at"])
        assert created_at is not None and updated_at is not None and expires_at is not None
        return PreemptionHoldRecord(
            hold_id=row["hold_id"],
            host_id=row["host_id"],
            principal=row["principal"],
            state=row["state"],
            reason=row["reason"],
            ttl_seconds=int(row["ttl_seconds"]),
            created_at=created_at,
            updated_at=updated_at,
            expires_at=expires_at,
            released_at=parse_iso_utc(row["released_at"]),
            released_by=row["released_by"],
            release_reason=row["release_reason"],
            marker_state=row["marker_state"],
            last_marker_sync_at=parse_iso_utc(row["last_marker_sync_at"]),
            last_marker_error=row["last_marker_error"],
            allow_unrelated_gpu=bool(row["allow_unrelated_gpu"]),
        )

    def _append_event(
        self,
        conn: sqlite3.Connection,
        *,
        hold_id: str,
        event_type: str,
        actor: Actor,
        occurred_at: datetime,
        detail: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO preemption_events (
                hold_id, event_type, actor, actor_role, occurred_at, detail
            ) VALUES (?, ?, ?, ?, ?, ?);
            """,
            (
                hold_id,
                event_type,
                actor.principal,
                actor.role.value,
                iso_utc(occurred_at),
                detail,
            ),
        )

    def get_hold(self, hold_id: str) -> PreemptionHoldRecord | None:
        row = self._conn.execute(
            "SELECT * FROM preemption_holds WHERE hold_id = ?;",
            (hold_id,),
        ).fetchone()
        return self._row_to_hold(row) if row is not None else None

    def list_holds(
        self,
        *,
        include_inactive: bool = False,
        only_needing_sync: bool = False,
    ) -> list[PreemptionHoldRecord]:
        clauses = ["host_id = ?"]
        params: list[Any] = [DYAD_HOST_ID]
        if only_needing_sync:
            clauses.append("(state = 'active' OR marker_state != 'absent')")
        elif not include_inactive:
            clauses.append("state = 'active'")
        where_sql = " AND ".join(clauses)
        rows = self._conn.execute(
            f"SELECT * FROM preemption_holds WHERE {where_sql} ORDER BY created_at ASC, hold_id ASC;",
            params,
        ).fetchall()
        return [self._row_to_hold(r) for r in rows]

    def count_active_holds(self, now_utc: datetime) -> int:
        now_iso = iso_utc(now_utc)
        assert now_iso is not None
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM preemption_holds
            WHERE host_id = ? AND state = 'active' AND expires_at > ?;
            """,
            (DYAD_HOST_ID, now_iso),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def create_hold(
        self,
        actor: Actor,
        *,
        now_utc: datetime,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        reason: str = "",
        hold_id: str | None = None,
        allow_unrelated_gpu: bool = False,
    ) -> PreemptionHoldRecord:
        if actor.role == ActorRole.READ_ONLY:
            raise AuthorizationError("read_only actor cannot create preemption holds")
        ttl = validate_ttl_seconds(ttl_seconds)
        now = ensure_utc(now_utc)
        hid = validate_hold_id(hold_id) if hold_id is not None else f"hold-{uuid.uuid4().hex[:16]}"
        expires_at = now + timedelta(seconds=ttl)

        with self._write_transaction() as conn:
            existing = conn.execute(
                "SELECT hold_id, state FROM preemption_holds WHERE hold_id = ?;",
                (hid,),
            ).fetchone()
            if existing is not None:
                raise HoldStateError(
                    f"hold_id already exists: {hid}",
                    details={"hold_id": hid, "existing_state": existing["state"]},
                )

            now_iso = iso_utc(now)
            exp_iso = iso_utc(expires_at)
            assert now_iso is not None and exp_iso is not None
            conn.execute(
                """
                INSERT INTO preemption_holds (
                    hold_id, host_id, principal, state, reason, ttl_seconds,
                    created_at, updated_at, expires_at,
                    released_at, released_by, release_reason,
                    marker_state, last_marker_sync_at, last_marker_error,
                    allow_unrelated_gpu
                ) VALUES (
                    ?, ?, ?, 'active', ?, ?,
                    ?, ?, ?,
                    NULL, NULL, NULL,
                    'pending_create', NULL, NULL,
                    ?
                );
                """,
                (
                    hid,
                    DYAD_HOST_ID,
                    actor.principal,
                    (reason or "").strip()[:256],
                    ttl,
                    now_iso,
                    now_iso,
                    exp_iso,
                    1 if allow_unrelated_gpu else 0,
                ),
            )
            self._append_event(
                conn,
                hold_id=hid,
                event_type="created",
                actor=actor,
                occurred_at=now,
                detail=f"ttl_seconds={ttl} expires_at={exp_iso}",
            )
            row = conn.execute(
                "SELECT * FROM preemption_holds WHERE hold_id = ?;",
                (hid,),
            ).fetchone()
            assert row is not None
            return self._row_to_hold(row)

    def renew_hold(
        self,
        actor: Actor,
        hold_id: str,
        *,
        now_utc: datetime,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ) -> PreemptionHoldRecord:
        if actor.role == ActorRole.READ_ONLY:
            raise AuthorizationError("read_only actor cannot renew preemption holds")
        hid = validate_hold_id(hold_id)
        ttl = validate_ttl_seconds(ttl_seconds)
        now = ensure_utc(now_utc)

        with self._write_transaction() as conn:
            row = conn.execute(
                "SELECT * FROM preemption_holds WHERE hold_id = ?;",
                (hid,),
            ).fetchone()
            if row is None:
                raise HoldNotFoundError(hid)
            rec = self._row_to_hold(row)
            if actor.role != ActorRole.OWNER and actor.principal != rec.principal:
                raise AuthorizationError(
                    f"principal {actor.principal!r} cannot renew hold owned by {rec.principal!r}"
                )
            if rec.state != "active":
                raise HoldStateError(
                    f"cannot renew hold {hid} in state {rec.state!r}",
                    details={"hold_id": hid, "state": rec.state},
                )
            if now >= rec.expires_at:
                now_iso = iso_utc(now)
                conn.execute(
                    """
                    UPDATE preemption_holds
                    SET state = 'expired',
                        updated_at = ?,
                        released_at = ?,
                        released_by = 'broker:ttl-expiry',
                        release_reason = 'ttl_expired_before_renew',
                        marker_state = CASE WHEN marker_state = 'absent' THEN 'absent' ELSE 'pending_remove' END
                    WHERE hold_id = ?;
                    """,
                    (now_iso, now_iso, hid),
                )
                self._append_event(
                    conn,
                    hold_id=hid,
                    event_type="expired",
                    actor=actor,
                    occurred_at=now,
                    detail="ttl_expired_before_renew",
                )
                raise HoldStateError(
                    f"hold {hid} expired before renewal",
                    details={"hold_id": hid, "state": "expired"},
                )

            new_expires = now + timedelta(seconds=ttl)
            now_iso = iso_utc(now)
            exp_iso = iso_utc(new_expires)
            conn.execute(
                """
                UPDATE preemption_holds
                SET ttl_seconds = ?,
                    updated_at = ?,
                    expires_at = ?
                WHERE hold_id = ?;
                """,
                (ttl, now_iso, exp_iso, hid),
            )
            self._append_event(
                conn,
                hold_id=hid,
                event_type="renewed",
                actor=actor,
                occurred_at=now,
                detail=f"ttl_seconds={ttl} expires_at={exp_iso}",
            )
            updated = conn.execute(
                "SELECT * FROM preemption_holds WHERE hold_id = ?;",
                (hid,),
            ).fetchone()
            assert updated is not None
            return self._row_to_hold(updated)

    def release_hold(
        self,
        actor: Actor,
        hold_id: str,
        *,
        now_utc: datetime,
        reason: str = "",
        force: bool = False,
    ) -> PreemptionHoldRecord:
        if actor.role == ActorRole.READ_ONLY:
            raise AuthorizationError("read_only actor cannot release preemption holds")
        hid = validate_hold_id(hold_id)
        now = ensure_utc(now_utc)

        with self._write_transaction() as conn:
            row = conn.execute(
                "SELECT * FROM preemption_holds WHERE hold_id = ?;",
                (hid,),
            ).fetchone()
            if row is None:
                raise HoldNotFoundError(hid)
            rec = self._row_to_hold(row)
            if not force and actor.role != ActorRole.OWNER and actor.principal != rec.principal:
                raise AuthorizationError(
                    f"principal {actor.principal!r} cannot release hold owned by {rec.principal!r}"
                )
            if rec.state != "active":
                return rec

            now_iso = iso_utc(now)
            rel_reason = (reason or "caller_release").strip()[:256]
            next_marker = "absent" if rec.marker_state == "absent" else "pending_remove"
            conn.execute(
                """
                UPDATE preemption_holds
                SET state = 'released',
                    updated_at = ?,
                    released_at = ?,
                    released_by = ?,
                    release_reason = ?,
                    marker_state = ?
                WHERE hold_id = ?;
                """,
                (now_iso, now_iso, actor.principal, rel_reason, next_marker, hid),
            )
            self._append_event(
                conn,
                hold_id=hid,
                event_type="released",
                actor=actor,
                occurred_at=now,
                detail=rel_reason,
            )
            updated = conn.execute(
                "SELECT * FROM preemption_holds WHERE hold_id = ?;",
                (hid,),
            ).fetchone()
            assert updated is not None
            return self._row_to_hold(updated)

    def expire_due_holds(self, now_utc: datetime) -> list[str]:
        now = ensure_utc(now_utc)
        now_iso = iso_utc(now)
        assert now_iso is not None
        expired_ids: list[str] = []
        system_actor = Actor(principal="broker:preemption-keeper", role=ActorRole.OWNER)

        with self._write_transaction() as conn:
            rows = conn.execute(
                """
                SELECT hold_id, expires_at, marker_state
                FROM preemption_holds
                WHERE host_id = ? AND state = 'active';
                """,
                (DYAD_HOST_ID,),
            ).fetchall()
            for r in rows:
                exp_dt = parse_iso_utc(r["expires_at"])
                if exp_dt is not None and now >= exp_dt:
                    hid = r["hold_id"]
                    next_marker = (
                        "absent" if r["marker_state"] == "absent" else "pending_remove"
                    )
                    conn.execute(
                        """
                        UPDATE preemption_holds
                        SET state = 'expired',
                            updated_at = ?,
                            released_at = ?,
                            released_by = 'broker:ttl-expiry',
                            release_reason = 'bounded_ttl_expired',
                            marker_state = ?
                        WHERE hold_id = ?;
                        """,
                        (now_iso, now_iso, next_marker, hid),
                    )
                    self._append_event(
                        conn,
                        hold_id=hid,
                        event_type="expired",
                        actor=system_actor,
                        occurred_at=now,
                        detail="bounded_ttl_expired",
                    )
                    expired_ids.append(hid)
        return expired_ids

    def record_sync_result(
        self,
        *,
        active_ids: Sequence[str],
        remove_ids: Sequence[str],
        result: MarkerSyncResult,
        now_utc: datetime,
    ) -> None:
        now = ensure_utc(now_utc)
        now_iso = iso_utc(now)
        present_set = {m.hold_id for m in result.present_markers}

        with self._write_transaction() as conn:
            if result.ok:
                for hid in active_ids:
                    m_state = "active" if hid in present_set else "error"
                    m_err = None if hid in present_set else "marker_not_present_after_sync"
                    conn.execute(
                        """
                        UPDATE preemption_holds
                        SET marker_state = ?,
                            last_marker_sync_at = ?,
                            last_marker_error = ?,
                            updated_at = ?
                        WHERE hold_id = ? AND state = 'active';
                        """,
                        (m_state, now_iso, m_err, now_iso, hid),
                    )
                for hid in remove_ids:
                    if hid not in present_set:
                        conn.execute(
                            """
                            UPDATE preemption_holds
                            SET marker_state = 'absent',
                                last_marker_sync_at = ?,
                                last_marker_error = NULL,
                                updated_at = ?
                            WHERE hold_id = ? AND state != 'active';
                            """,
                            (now_iso, now_iso, hid),
                        )
                    else:
                        conn.execute(
                            """
                            UPDATE preemption_holds
                            SET marker_state = 'pending_remove',
                                last_marker_error = 'marker_still_present_after_remove',
                                updated_at = ?
                            WHERE hold_id = ? AND state != 'active';
                            """,
                            (now_iso, hid),
                        )
            else:
                err_msg = (result.error or "marker_sync_failed")[:256]
                for hid in active_ids:
                    conn.execute(
                        """
                        UPDATE preemption_holds
                        SET marker_state = 'error',
                            last_marker_error = ?,
                            updated_at = ?
                        WHERE hold_id = ? AND state = 'active';
                        """,
                        (err_msg, now_iso, hid),
                    )
                for hid in remove_ids:
                    conn.execute(
                        """
                        UPDATE preemption_holds
                        SET marker_state = 'pending_remove',
                            last_marker_error = ?,
                            updated_at = ?
                        WHERE hold_id = ? AND state != 'active';
                        """,
                        (err_msg, now_iso, hid),
                    )

    def update_keeper_heartbeat(
        self,
        *,
        pid: int,
        started_at: datetime,
        now_utc: datetime,
        last_sync_at: datetime | None,
        last_error: str | None,
        active_hold_count: int,
        pending_cleanup_count: int,
    ) -> None:
        with self._write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO preemption_keeper_state (
                    keeper_id, pid, started_at, last_tick_at,
                    last_sync_at, last_error, active_hold_count, pending_cleanup_count
                ) VALUES ('dyad-keeper', ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(keeper_id) DO UPDATE SET
                    pid = excluded.pid,
                    started_at = excluded.started_at,
                    last_tick_at = excluded.last_tick_at,
                    last_sync_at = COALESCE(excluded.last_sync_at, preemption_keeper_state.last_sync_at),
                    last_error = excluded.last_error,
                    active_hold_count = excluded.active_hold_count,
                    pending_cleanup_count = excluded.pending_cleanup_count;
                """,
                (
                    int(pid),
                    iso_utc(started_at),
                    iso_utc(now_utc),
                    iso_utc(last_sync_at),
                    last_error,
                    int(active_hold_count),
                    int(pending_cleanup_count),
                ),
            )

    def get_keeper_state(self, now_utc: datetime) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT * FROM preemption_keeper_state WHERE keeper_id = 'dyad-keeper';"
        ).fetchone()
        if row is None:
            return {
                "running": False,
                "pid": None,
                "started_at": None,
                "last_tick_at": None,
                "last_sync_at": None,
                "age_seconds": None,
                "last_error": "keeper_never_started",
            }
        last_tick = parse_iso_utc(row["last_tick_at"])
        age_s = (
            max(0.0, (ensure_utc(now_utc) - last_tick).total_seconds())
            if last_tick is not None
            else None
        )
        running = age_s is not None and age_s <= float(KEEPER_STALE_AFTER_SECONDS)
        return {
            "running": running,
            "pid": int(row["pid"]),
            "started_at": row["started_at"],
            "last_tick_at": row["last_tick_at"],
            "last_sync_at": row["last_sync_at"],
            "age_seconds": round(age_s, 1) if age_s is not None else None,
            "last_error": row["last_error"],
        }

    def list_events(self, hold_id: str | None = None) -> list[dict[str, Any]]:
        if hold_id is not None:
            rows = self._conn.execute(
                "SELECT * FROM preemption_events WHERE hold_id = ? ORDER BY event_id ASC;",
                (hold_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM preemption_events ORDER BY event_id ASC;"
            ).fetchall()
        return [dict(r) for r in rows]


class DyadPreemptionController:
    """Ambrose-hosted preemption controller strictly scoped to Dyad In Frame backfill."""

    def __init__(
        self,
        *,
        broker_store: BrokerStore,
        preemption_store: PreemptionStore,
        dyad_adapter: SparkTelemetryAdapter,
        marker_backend: HoldMarkerBackend,
        clock: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        refresh_interval_seconds: int = DEFAULT_REFRESH_INTERVAL_SECONDS,
    ) -> None:
        if dyad_adapter.host_id != DYAD_HOST_ID:
            raise ValueError(
                f"DyadPreemptionController requires dyad adapter, got {dyad_adapter.host_id!r}"
            )
        if refresh_interval_seconds < 5 or refresh_interval_seconds > 30:
            raise ValueError(
                "refresh_interval_seconds must be within [5, 30] to satisfy <=30s refresh contract"
            )
        self._broker_store = broker_store
        self._preemption_store = preemption_store
        self._dyad_adapter = dyad_adapter
        self._dyad_collector = FleetTelemetryCollector([dyad_adapter])
        self._marker_backend = marker_backend
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep_fn or time.sleep
        self._refresh_interval_seconds = int(refresh_interval_seconds)

    def _now(self) -> datetime:
        return ensure_utc(self._clock())

    def _collect_dyad(self, now_utc: datetime) -> tuple[HostSnapshot, dict[str, Any]]:
        report = self._dyad_collector.collect(now_utc)
        snap = report.snapshots[0]
        diag = report.diagnostics[DYAD_HOST_ID]
        return snap, diag.to_dict()

    def _has_active_protected_reservation(
        self, snapshot: HostSnapshot, now_utc: datetime
    ) -> tuple[bool, list[str]]:
        from .lifecycle import evaluate_reservation

        protected_ids: list[str] = []
        for rec in self._broker_store.list_reservations(
            include_inactive=False, host_id=DYAD_HOST_ID
        ):
            eff = evaluate_reservation(rec, snapshot, now_utc)
            if eff.is_blocking and (
                rec.kind == LeaseKind.PROTECTED
                or rec.workload_class == WorkloadClass.PROTECTED_NON_PREEMPTIBLE
            ):
                protected_ids.append(rec.reservation_id)
        return bool(protected_ids), protected_ids

    def _build_dyad_status(
        self,
        *,
        actor: Actor,
        snapshot: HostSnapshot,
        diag_dict: dict[str, Any],
        now_utc: datetime,
        allow_unrelated_gpu: bool = False,
    ) -> dict[str, Any]:
        active_holds = self._preemption_store.list_holds(include_inactive=False)
        pending_cleanup = [
            h
            for h in self._preemption_store.list_holds(only_needing_sync=True)
            if h.state != "active"
        ]
        broker_reservations = self._broker_store.list_reservations(
            include_inactive=False, host_id=DYAD_HOST_ID
        )
        coord = evaluate_backfill_coordination(
            actor=actor,
            snapshot=snapshot,
            active_reservations=broker_reservations,
            collected_at=now_utc,
            now_utc=now_utc,
            worker_family="in_frame",
            active_preemption_hold_count=len(active_holds),
        )
        protected_res_active, _ = self._has_active_protected_reservation(snapshot, now_utc)
        is_fresh = snapshot.telemetry_confidence == TelemetryConfidence.FRESH
        backfill_cleared = bool(
            coord["gpu_release_verification"]["gpu_actually_clear_of_backfill"]
        )
        unrelated_active = bool(coord["non_backfill_gpu_processes"]["active"])
        gpu_ready_for_caller = (
            is_fresh
            and backfill_cleared
            and (not protected_res_active)
            and (allow_unrelated_gpu or not unrelated_active)
        )
        fresh_markers = [
            m for m in snapshot.observed_hold_markers if m.fresh_within_window
        ]
        backfill_allowed_to_resume = (
            len(active_holds) == 0
            and len(pending_cleanup) == 0
            and len(fresh_markers) == 0
            and bool(coord["safe_to_resume"])
        )

        return {
            "host_id": DYAD_HOST_ID,
            "telemetry_confidence": snapshot.telemetry_confidence.value,
            "observed_at": iso_utc(snapshot.observed_at),
            "telemetry_diagnostic": diag_dict,
            "in_frame_backfill_cleared": backfill_cleared,
            "gpu_ready_for_caller": gpu_ready_for_caller,
            "backfill_allowed_to_resume": backfill_allowed_to_resume,
            "recommended_backfill_action": coord["recommended_action"],
            "blocking_reasons": coord["reasons"],
            "active_hold_count": len(active_holds),
            "pending_cleanup_count": len(pending_cleanup),
            "protected_reservations_active": protected_res_active,
            "protected_services": coord["protected_services"],
            "yieldable_backfill": coord["yieldable_backfill"],
            "non_backfill_gpu_processes": coord["non_backfill_gpu_processes"],
            "headroom": coord["host_headroom"],
            "dyad_markers_observed": [
                {
                    "hold_id": m.hold_id,
                    "age_seconds": round(m.age_seconds, 1),
                    "fresh_within_120s": m.fresh_within_window,
                }
                for m in snapshot.observed_hold_markers
            ],
            "gpu_only_note": (
                "GPU-only preemption: transfer/upload lock is ignored; "
                "Telltale prose-detector.service, Monad, and Ducasse are never stopped or polled."
            ),
        }

    def reconcile(
        self,
        *,
        force_sync: bool = False,
        only_if_due: bool = False,
    ) -> dict[str, Any]:
        """Expire due holds and synchronize Dyad markers atomically."""
        now_utc = self._now()
        expired_ids = self._preemption_store.expire_due_holds(now_utc)
        needing_sync = self._preemption_store.list_holds(only_needing_sync=True)
        active = [h for h in needing_sync if h.state == "active"]
        to_remove = [h for h in needing_sync if h.state != "active"]

        needs_ssh_sync = force_sync or bool(to_remove)
        if not needs_ssh_sync and active:
            if not only_if_due:
                needs_ssh_sync = True
            else:
                for h in active:
                    if (
                        h.marker_state != "active"
                        or h.last_marker_sync_at is None
                        or (now_utc - h.last_marker_sync_at).total_seconds()
                        >= float(self._refresh_interval_seconds)
                    ):
                        needs_ssh_sync = True
                        break

        sync_result: MarkerSyncResult | None = None
        if needs_ssh_sync:
            active_ids = [h.hold_id for h in active]
            remove_ids = [h.hold_id for h in to_remove]
            sync_result = self._marker_backend.sync(
                active_ids,
                remove_ids,
                prune_stale_seconds=DYAD_MARKER_FRESH_WINDOW_SECONDS,
            )
            self._preemption_store.record_sync_result(
                active_ids=active_ids,
                remove_ids=remove_ids,
                result=sync_result,
                now_utc=now_utc,
            )

        remaining_active = self._preemption_store.list_holds(include_inactive=False)
        remaining_pending = [
            h
            for h in self._preemption_store.list_holds(only_needing_sync=True)
            if h.state != "active"
        ]
        return {
            "schema_version": PREEMPTION_SCHEMA_VERSION,
            "reconciled_at": iso_utc(now_utc),
            "expired_hold_ids": expired_ids,
            "synced_with_dyad": needs_ssh_sync,
            "sync_ok": sync_result.ok if sync_result is not None else True,
            "sync_error": sync_result.error if sync_result is not None else None,
            "touched_ids": list(sync_result.touched_ids) if sync_result else [],
            "removed_ids": list(sync_result.removed_ids) if sync_result else [],
            "pruned_stale_ids": list(sync_result.pruned_stale_ids) if sync_result else [],
            "active_hold_count": len(remaining_active),
            "pending_cleanup_count": len(remaining_pending),
        }

    def begin(
        self,
        actor: Actor,
        *,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        reason: str = "",
        hold_id: str | None = None,
        wait: bool = False,
        wait_timeout_seconds: int = 60,
        poll_interval_seconds: float = 2.0,
        allow_unrelated_gpu: bool = False,
    ) -> dict[str, Any]:
        """Begin a durable Dyad In Frame preemption hold and optionally wait for true GPU release."""
        if actor.role == ActorRole.READ_ONLY:
            raise AuthorizationError("read_only actor cannot begin preemption holds")
        ttl = validate_ttl_seconds(ttl_seconds)
        if wait_timeout_seconds < 1 or wait_timeout_seconds > 300:
            raise ValueError("wait_timeout_seconds must be within [1, 300]")
        if poll_interval_seconds < 0.1 or poll_interval_seconds > 30.0:
            raise ValueError("poll_interval_seconds must be within [0.1, 30.0]")

        now_utc = self._now()
        self._preemption_store.expire_due_holds(now_utc)

        # 1. Read-only live probe of Dyad ONLY (never Ducasse/Monad/Machen)
        snapshot, diag_dict = self._collect_dyad(now_utc)
        if snapshot.telemetry_confidence != TelemetryConfidence.FRESH:
            raise HoldBlockedError(
                f"dyad telemetry is {snapshot.telemetry_confidence.value}; failing closed",
                code="TELEMETRY_UNAVAILABLE",
                details={
                    "telemetry_confidence": snapshot.telemetry_confidence.value,
                    "diagnostic": diag_dict,
                },
            )

        # 2. Never interfere with active protected non-preemptible broker runs on Dyad
        protected_active, _ = self._has_active_protected_reservation(snapshot, now_utc)
        if protected_active:
            raise HoldBlockedError(
                "dyad has an active protected non-preemptible reservation; refusing preemption",
                code="PROTECTED_RUN_ACTIVE",
                details={
                    "dyad": self._build_dyad_status(
                        actor=actor,
                        snapshot=snapshot,
                        diag_dict=diag_dict,
                        now_utc=now_utc,
                        allow_unrelated_gpu=allow_unrelated_gpu,
                    )
                },
            )

        # 3. Protect unrelated non-backfill GPU processes (prose-detector.service is allowed)
        unrelated_procs = [
            p
            for p in snapshot.gpu_processes
            if not p.protected_service and p.worker_class != "in_frame_backfill"
        ]
        if unrelated_procs and not allow_unrelated_gpu:
            raise HoldBlockedError(
                "dyad has unrelated non-backfill GPU process(es) active; "
                "refusing exclusive preemption (pass allow_unrelated_gpu=true for co-resident hold)",
                code="UNRELATED_GPU_WORK_ACTIVE",
                details={
                    "non_backfill_gpu_count": len(unrelated_procs),
                    "non_backfill_vram_gib": round(
                        sum(p.vram_mib for p in unrelated_procs) / 1024.0, 2
                    ),
                    "dyad": self._build_dyad_status(
                        actor=actor,
                        snapshot=snapshot,
                        diag_dict=diag_dict,
                        now_utc=now_utc,
                        allow_unrelated_gpu=False,
                    ),
                },
            )

        # 4. Persist hold durably in SQLite BEFORE syncing marker to Dyad
        hold = self._preemption_store.create_hold(
            actor,
            now_utc=now_utc,
            ttl_seconds=ttl,
            reason=reason,
            hold_id=hold_id,
            allow_unrelated_gpu=allow_unrelated_gpu,
        )

        # 5. Synchronously create/refresh marker on Dyad right now
        rec_out = self.reconcile(force_sync=True)
        if not rec_out["sync_ok"]:
            # Roll back hold to released/pending_remove so caller is never misled
            self._preemption_store.release_hold(
                actor,
                hold.hold_id,
                now_utc=self._now(),
                reason=f"initial_marker_sync_failed:{rec_out['sync_error']}",
                force=True,
            )
            raise PreemptionError(
                f"failed to create hold marker on dyad: {rec_out['sync_error']}",
                code="MARKER_SYNC_FAILED",
                details={"hold_id": hold.hold_id, "sync_error": rec_out["sync_error"]},
            )

        # 6. Optional bounded wait for verified true Dyad GPU release via fresh telemetry
        waited_seconds = 0.0
        timed_out = False
        poll_count = 0
        start_time = self._now()
        last_refresh = start_time

        snapshot, diag_dict = self._collect_dyad(self._now())
        dyad_status = self._build_dyad_status(
            actor=actor,
            snapshot=snapshot,
            diag_dict=diag_dict,
            now_utc=self._now(),
            allow_unrelated_gpu=allow_unrelated_gpu,
        )

        if wait and not dyad_status["in_frame_backfill_cleared"]:
            deadline = start_time + timedelta(seconds=wait_timeout_seconds)
            while True:
                now_loop = self._now()
                if now_loop >= deadline:
                    timed_out = True
                    break
                # Keep marker fresh during longer waits
                if (now_loop - last_refresh).total_seconds() >= float(
                    self._refresh_interval_seconds
                ):
                    self.reconcile(force_sync=True)
                    last_refresh = self._now()

                remaining = (deadline - now_loop).total_seconds()
                step = min(float(poll_interval_seconds), max(0.05, remaining))
                self._sleep(step)
                poll_count += 1

                now_after = self._now()
                self._preemption_store.expire_due_holds(now_after)
                latest_hold = self._preemption_store.get_hold(hold.hold_id)
                if latest_hold is None or latest_hold.state != "active":
                    break
                snapshot, diag_dict = self._collect_dyad(now_after)
                dyad_status = self._build_dyad_status(
                    actor=actor,
                    snapshot=snapshot,
                    diag_dict=diag_dict,
                    now_utc=now_after,
                    allow_unrelated_gpu=allow_unrelated_gpu,
                )
                if dyad_status["in_frame_backfill_cleared"]:
                    break

            waited_seconds = max(0.0, (self._now() - start_time).total_seconds())

        refreshed_hold = self._preemption_store.get_hold(hold.hold_id) or hold
        now_final = self._now()
        return {
            "schema_version": PREEMPTION_SCHEMA_VERSION,
            "action": "begin",
            "hold": refreshed_hold.to_dict(actor=actor),
            "ready": bool(dyad_status["gpu_ready_for_caller"]),
            "in_frame_backfill_cleared": bool(dyad_status["in_frame_backfill_cleared"]),
            "timed_out": timed_out,
            "waited_seconds": round(waited_seconds, 2),
            "poll_count": poll_count,
            "dyad": dyad_status,
            "keeper": self._preemption_store.get_keeper_state(now_final),
        }

    def status(
        self,
        actor: Actor,
        *,
        hold_id: str | None = None,
    ) -> dict[str, Any]:
        """Read-only status of Dyad preemption holds, marker ages, GPU clearance, and keeper."""
        now_utc = self._now()
        snapshot, diag_dict = self._collect_dyad(now_utc)
        dyad_status = self._build_dyad_status(
            actor=actor,
            snapshot=snapshot,
            diag_dict=diag_dict,
            now_utc=now_utc,
        )
        active_holds = self._preemption_store.list_holds(include_inactive=False)
        selected_hold: dict[str, Any] | None = None
        if hold_id is not None:
            hid = validate_hold_id(hold_id)
            rec = self._preemption_store.get_hold(hid)
            if rec is None:
                raise HoldNotFoundError(hid)
            selected_hold = rec.to_dict(actor=actor)

        return {
            "schema_version": PREEMPTION_SCHEMA_VERSION,
            "action": "status",
            "checked_at": iso_utc(now_utc),
            "hold": selected_hold,
            "active_holds": [h.to_dict(actor=actor) for h in active_holds],
            "dyad": dyad_status,
            "keeper": self._preemption_store.get_keeper_state(now_utc),
        }

    def renew(
        self,
        actor: Actor,
        *,
        hold_id: str,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ) -> dict[str, Any]:
        """Extend an active hold's bounded TTL and immediately refresh its Dyad marker."""
        now_utc = self._now()
        updated = self._preemption_store.renew_hold(
            actor,
            hold_id,
            now_utc=now_utc,
            ttl_seconds=ttl_seconds,
        )
        rec_out = self.reconcile(force_sync=True)
        final_hold = self._preemption_store.get_hold(updated.hold_id) or updated
        return {
            "schema_version": PREEMPTION_SCHEMA_VERSION,
            "action": "renew",
            "renewed": True,
            "hold": final_hold.to_dict(actor=actor),
            "sync_ok": rec_out["sync_ok"],
            "sync_error": rec_out["sync_error"],
            "keeper": self._preemption_store.get_keeper_state(self._now()),
        }

    def end(
        self,
        actor: Actor,
        *,
        hold_id: str | None = None,
        all_own: bool = False,
        force_all: bool = False,
        reason: str = "",
    ) -> dict[str, Any]:
        """Release one hold (or caller's active holds), remove its Dyad marker, and re-verify status."""
        if actor.role == ActorRole.READ_ONLY:
            raise AuthorizationError("read_only actor cannot end preemption holds")
        if force_all and actor.role != ActorRole.OWNER:
            raise AuthorizationError("force_all requires local owner/operator role")
        if hold_id is None and not all_own and not force_all:
            raise ValueError("end requires hold_id (or all_own=true)")

        now_utc = self._now()
        self._preemption_store.expire_due_holds(now_utc)
        released_records: list[PreemptionHoldRecord] = []

        if hold_id is not None:
            rec = self._preemption_store.release_hold(
                actor,
                hold_id,
                now_utc=now_utc,
                reason=reason or "caller_end",
                force=(actor.role == ActorRole.OWNER),
            )
            released_records.append(rec)
        else:
            active_holds = self._preemption_store.list_holds(include_inactive=False)
            for h in active_holds:
                if force_all or h.principal == actor.principal:
                    rec = self._preemption_store.release_hold(
                        actor,
                        h.hold_id,
                        now_utc=now_utc,
                        reason=reason or ("operator_end_all" if force_all else "caller_end_all"),
                        force=force_all,
                    )
                    released_records.append(rec)

        rec_out = self.reconcile(force_sync=bool(released_records))
        refreshed_released = [
            (self._preemption_store.get_hold(r.hold_id) or r).to_dict(actor=actor)
            for r in released_records
        ]

        now_after = self._now()
        snapshot, diag_dict = self._collect_dyad(now_after)
        dyad_status = self._build_dyad_status(
            actor=actor,
            snapshot=snapshot,
            diag_dict=diag_dict,
            now_utc=now_after,
        )
        return {
            "schema_version": PREEMPTION_SCHEMA_VERSION,
            "action": "end",
            "released": True,
            "released_holds": refreshed_released,
            "sync_ok": rec_out["sync_ok"],
            "sync_error": rec_out["sync_error"],
            "cleanup_pending": rec_out["pending_cleanup_count"] > 0,
            "remaining_active_hold_count": dyad_status["active_hold_count"],
            "backfill_allowed_to_resume": dyad_status["backfill_allowed_to_resume"],
            "dyad": dyad_status,
            "keeper": self._preemption_store.get_keeper_state(now_after),
        }

    def run_keeper_tick(
        self,
        *,
        pid: int,
        started_at: datetime,
        last_heartbeat_at: datetime | None,
        heartbeat_interval_seconds: int = DEFAULT_KEEPER_HEARTBEAT_SECONDS,
        force_sync: bool = False,
    ) -> tuple[dict[str, Any], datetime | None]:
        """Execute one keeper tick (safe to invoke in tests or daemon loop)."""
        now_utc = self._now()
        rec_out = self.reconcile(force_sync=force_sync, only_if_due=not force_sync)
        should_hb = (
            rec_out["synced_with_dyad"]
            or last_heartbeat_at is None
            or (now_utc - last_heartbeat_at).total_seconds()
            >= float(heartbeat_interval_seconds)
        )
        new_hb = last_heartbeat_at
        if should_hb:
            self._preemption_store.update_keeper_heartbeat(
                pid=pid,
                started_at=started_at,
                now_utc=now_utc,
                last_sync_at=now_utc if rec_out["synced_with_dyad"] else None,
                last_error=rec_out["sync_error"],
                active_hold_count=int(rec_out["active_hold_count"]),
                pending_cleanup_count=int(rec_out["pending_cleanup_count"]),
            )
            new_hb = now_utc
        return rec_out, new_hb

    def run_keeper_forever(
        self,
        *,
        poll_interval_seconds: float = DEFAULT_KEEPER_POLL_SECONDS,
        heartbeat_interval_seconds: int = DEFAULT_KEEPER_HEARTBEAT_SECONDS,
    ) -> int:
        """Independent Ambrose keeper loop surviving client disconnect and reboot."""
        stop_requested = False

        def _handle_stop(signum: int, _frame: Any) -> None:
            nonlocal stop_requested
            stop_requested = True

        signal.signal(signal.SIGTERM, _handle_stop)
        signal.signal(signal.SIGINT, _handle_stop)

        pid = os.getpid()
        started_at = self._now()
        last_hb: datetime | None = None

        # Startup crash/reboot recovery: reconcile immediately if any hold/cleanup rows exist
        first_tick = True
        while not stop_requested:
            try:
                # On startup, force sync ONLY if there is at least one active hold or
                # pending marker cleanup row in SQLite (never touches Dyad when idle!).
                has_work = bool(self._preemption_store.list_holds(only_needing_sync=True))
                _, last_hb = self.run_keeper_tick(
                    pid=pid,
                    started_at=started_at,
                    last_heartbeat_at=last_hb,
                    heartbeat_interval_seconds=heartbeat_interval_seconds,
                    force_sync=(first_tick and has_work),
                )
                first_tick = False
            except Exception as exc:  # noqa: BLE001 — keeper must stay alive
                try:
                    self._preemption_store.update_keeper_heartbeat(
                        pid=pid,
                        started_at=started_at,
                        now_utc=self._now(),
                        last_sync_at=None,
                        last_error=f"keeper_tick_exception:{type(exc).__name__}",
                        active_hold_count=len(
                            self._preemption_store.list_holds(include_inactive=False)
                        ),
                        pending_cleanup_count=0,
                    )
                    last_hb = self._now()
                except Exception:
                    pass
                print(
                    f"[preempt-keeper] tick error: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

            if stop_requested:
                break
            self._sleep(float(poll_interval_seconds))
        return 0


def build_live_dyad_preemption_controller(
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
    broker_store: BrokerStore | None = None,
    refresh_interval_seconds: int = DEFAULT_REFRESH_INTERVAL_SECONDS,
) -> tuple[DyadPreemptionController, BrokerStore, PreemptionStore]:
    """Build live Ambrose Dyad preemption controller (probes ONLY `dyad`)."""
    own_broker_store = broker_store is None
    b_store = broker_store or BrokerStore(db_path)
    p_store = PreemptionStore(db_path)
    dyad_profile = default_fleet_profiles()[DYAD_HOST_ID]
    dyad_adapter = SparkTelemetryAdapter(dyad_profile, SparkSshProbe(DYAD_HOST_ID))
    marker_backend = DyadSshHoldMarkerBackend(host_alias=DYAD_HOST_ID)
    controller = DyadPreemptionController(
        broker_store=b_store,
        preemption_store=p_store,
        dyad_adapter=dyad_adapter,
        marker_backend=marker_backend,
        refresh_interval_seconds=refresh_interval_seconds,
    )
    # Mark ownership flag for callers that want to close stores cleanly
    controller._owns_broker_store = own_broker_store  # type: ignore[attr-defined]
    return controller, b_store, p_store


# ---------------------------------------------------------------------------
# Local Ambrose CLI (`dyad-preempt` & `preempt-keeper`)
# ---------------------------------------------------------------------------


def _emit_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    sys.stdout.flush()


def run_cli(
    argv: Sequence[str] | None = None,
    *,
    controller: DyadPreemptionController | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        prog="dyad-preempt",
        description=(
            "Ambrose-hosted Dyad In Frame GPU preemption controller "
            "(independent of Ducasse; GPU-only; bounded TTLs)."
        ),
    )
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help="Path to Ambrose broker SQLite ledger.",
    )
    parser.add_argument(
        "--caller",
        default="ambrose-cli",
        help="Caller principal recorded on holds (letters/digits/hyphen/underscore/dot).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_begin = sub.add_parser("begin", help="Begin a bounded Dyad In Frame preemption hold.")
    p_begin.add_argument(
        "--ttl",
        type=int,
        default=DEFAULT_TTL_SECONDS,
        help=f"Bounded TTL in seconds ({MIN_TTL_SECONDS}..{MAX_TTL_SECONDS}, default {DEFAULT_TTL_SECONDS}).",
    )
    p_begin.add_argument("--reason", default="", help="Short reason for the hold.")
    p_begin.add_argument(
        "--hold-id",
        default=None,
        help="Optional opaque hold ID (letters/digits/hyphen/underscore only, <=64 chars).",
    )
    p_begin.add_argument(
        "--wait",
        action="store_true",
        help="Wait until fresh Dyad telemetry verifies In Frame backfill cleared GPU & gpu.lock.",
    )
    p_begin.add_argument(
        "--wait-timeout",
        type=int,
        default=60,
        help="Max seconds to wait with --wait (1..300, default 60).",
    )
    p_begin.add_argument(
        "--poll-interval",
        type=float,
        default=2.0,
        help="Telemetry poll interval in seconds with --wait (default 2.0).",
    )
    p_begin.add_argument(
        "--allow-unrelated-gpu",
        action="store_true",
        help="Allow creating a co-resident backfill hold even if unrelated non-backfill GPU work is active.",
    )

    p_status = sub.add_parser("status", help="Read-only Dyad preemption and GPU clearance status.")
    p_status.add_argument("--hold-id", default=None, help="Optional specific hold ID to inspect.")

    p_renew = sub.add_parser("renew", help="Extend an active hold's bounded TTL.")
    p_renew.add_argument("--hold-id", required=True, help="Active hold ID to renew.")
    p_renew.add_argument(
        "--ttl",
        type=int,
        default=DEFAULT_TTL_SECONDS,
        help=f"New bounded TTL in seconds ({MIN_TTL_SECONDS}..{MAX_TTL_SECONDS}).",
    )

    p_end = sub.add_parser("end", help="End a preemption hold and remove its Dyad marker.")
    p_end.add_argument("--hold-id", default=None, help="Hold ID to release.")
    p_end.add_argument(
        "--all",
        action="store_true",
        help="End all active holds owned by --caller.",
    )
    p_end.add_argument(
        "--force-all",
        action="store_true",
        help="Local Ambrose operator cleanup: end ALL active holds regardless of caller.",
    )
    p_end.add_argument("--reason", default="", help="Optional release reason.")

    p_rec = sub.add_parser("reconcile", help="One-shot hold expiry & Dyad marker reconciliation.")
    p_rec.add_argument(
        "--force-sync",
        action="store_true",
        help="Sync with Dyad even if no local holds are pending.",
    )

    p_keep = sub.add_parser("keeper", help="Run the independent Ambrose marker refresh keeper loop.")
    p_keep.add_argument(
        "--poll-interval",
        type=float,
        default=DEFAULT_KEEPER_POLL_SECONDS,
        help="Local SQLite check interval in seconds (default 5).",
    )
    p_keep.add_argument(
        "--refresh-interval",
        type=int,
        default=DEFAULT_REFRESH_INTERVAL_SECONDS,
        help="Dyad marker refresh interval in seconds (5..30, default 20).",
    )

    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    caller = str(args.caller).strip()
    if not caller or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", caller):
        _emit_json({"ok": False, "error": {"code": "INVALID_ARGUMENT", "message": "invalid --caller"}})
        return 2

    # Local Ambrose operator CLI uses OWNER only for explicit --force-all / reconcile;
    # normal begin/status/renew/end operate as LEASE_HOLDER bound to --caller.
    use_owner_role = (args.command == "end" and bool(args.force_all)) or (
        args.command == "reconcile"
    )
    actor = Actor(
        principal=caller,
        role=ActorRole.OWNER if use_owner_role else ActorRole.LEASE_HOLDER,
    )

    owned_stores: tuple[BrokerStore, PreemptionStore] | None = None
    ctrl = controller
    if ctrl is None:
        refresh_s = (
            int(args.refresh_interval)
            if args.command == "keeper"
            else DEFAULT_REFRESH_INTERVAL_SECONDS
        )
        ctrl, b_store, p_store = build_live_dyad_preemption_controller(
            db_path=args.db,
            refresh_interval_seconds=refresh_s,
        )
        owned_stores = (b_store, p_store)

    try:
        if args.command == "keeper":
            return ctrl.run_keeper_forever(poll_interval_seconds=float(args.poll_interval))

        if args.command == "begin":
            res = ctrl.begin(
                actor,
                ttl_seconds=int(args.ttl),
                reason=str(args.reason),
                hold_id=args.hold_id,
                wait=bool(args.wait),
                wait_timeout_seconds=int(args.wait_timeout),
                poll_interval_seconds=float(args.poll_interval),
                allow_unrelated_gpu=bool(args.allow_unrelated_gpu),
            )
            _emit_json({"ok": not res["timed_out"], "result": res})
            return 1 if res["timed_out"] else 0

        if args.command == "status":
            res = ctrl.status(actor, hold_id=args.hold_id)
            _emit_json({"ok": True, "result": res})
            return 0

        if args.command == "renew":
            res = ctrl.renew(actor, hold_id=args.hold_id, ttl_seconds=int(args.ttl))
            _emit_json({"ok": bool(res["sync_ok"]), "result": res})
            return 0 if res["sync_ok"] else 1

        if args.command == "end":
            res = ctrl.end(
                actor,
                hold_id=args.hold_id,
                all_own=bool(args.all),
                force_all=bool(args.force_all),
                reason=str(args.reason),
            )
            _emit_json({"ok": bool(res["sync_ok"]), "result": res})
            return 0 if res["sync_ok"] else 1

        if args.command == "reconcile":
            res = ctrl.reconcile(force_sync=bool(args.force_sync))
            _emit_json({"ok": bool(res["sync_ok"]), "result": res})
            return 0 if res["sync_ok"] else 1

        return 2
    except HoldBlockedError as exc:
        _emit_json(
            {
                "ok": False,
                "error": {"code": exc.code, "message": str(exc), "details": exc.details},
            }
        )
        return 3
    except PreemptionError as exc:
        _emit_json(
            {
                "ok": False,
                "error": {"code": exc.code, "message": str(exc), "details": exc.details},
            }
        )
        return 1
    except AuthorizationError as exc:
        _emit_json(
            {
                "ok": False,
                "error": {"code": "UNAUTHORIZED", "message": str(exc), "details": {}},
            }
        )
        return 1
    except ValueError as exc:
        _emit_json(
            {
                "ok": False,
                "error": {"code": "INVALID_ARGUMENT", "message": str(exc), "details": {}},
            }
        )
        return 2
    finally:
        if owned_stores is not None:
            owned_stores[1].close()
            owned_stores[0].close()


if __name__ == "__main__":
    raise SystemExit(run_cli())
