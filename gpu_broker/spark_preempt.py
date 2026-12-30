"""Dual-Spark (Dyad + Monad) In Frame GPU preemption controller & multi-host keeper.

Extends Slice 5's Dyad preemption hold mechanism cleanly to both DGX Sparks
(`dyad` and `monad`) using the exact same SQLite `preemption_holds` ledger,
the same atomic `~/inframe-worker/.ambrose-holds/<hold_id>.hold` marker contract
(120s host-local mtime TTL), and zero SSH calls when idle.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from .backfill import evaluate_backfill_coordination
from .live_probes import SparkSshProbe
from .models import Actor, ActorRole, HostSnapshot, TelemetryConfidence, ensure_utc, iso_utc
from .preemption import (
    DEFAULT_KEEPER_HEARTBEAT_SECONDS,
    DEFAULT_KEEPER_POLL_SECONDS,
    DEFAULT_REFRESH_INTERVAL_SECONDS,
    DEFAULT_TTL_SECONDS as DEFAULT_HOLD_TTL_SECONDS,
    DYAD_MARKER_FRESH_WINDOW_SECONDS,
    MAX_TTL_SECONDS as MAX_HOLD_TTL_SECONDS,
    MIN_TTL_SECONDS as MIN_HOLD_TTL_SECONDS,
    HoldBlockedError,
    HoldMarkerBackend,
    HoldNotFoundError,
    HoldStateError,
    MarkerSyncResult,
    PreemptionHoldRecord,
    PreemptionStore,
    parse_marker_sync_output,
    validate_hold_id,
    validate_ttl_seconds,
)

DEFAULT_WAIT_TIMEOUT_SECONDS = 45.0
DEFAULT_WAIT_POLL_SECONDS = 1.5
from .store import BrokerStore
from .live_probes import default_fleet_profiles
from .telemetry import FleetTelemetryCollector, SparkTelemetryAdapter

SUPPORTED_SPARK_HOSTS: tuple[str, ...] = ("dyad", "monad")
SPARK_PREEMPTION_SCHEMA_VERSION = "gpu-broker.spark-preemption.v1"

SPARK_MARKER_SYNC_SCRIPT = r"""set -eu
PRUNE_SECS="${1:?missing prune_secs}"
ACTIVE_CSV="${2:-NONE}"
REMOVE_CSV="${3:-NONE}"
HOST_LABEL="${4:-spark}"

INFRAME_ROOT="$HOME/inframe-worker"
HOLD_DIR="$INFRAME_ROOT/.ambrose-holds"

if [ ! -d "$INFRAME_ROOT" ]; then
  echo "ERR=inframe_root_missing"
  exit 2
fi
if [ -L "$HOLD_DIR" ]; then
  echo "ERR=hold_dir_is_symlink"
  exit 3
fi

mkdir -p "$HOLD_DIR"
chmod 700 "$HOLD_DIR" 2>/dev/null || true

NOW_EPOCH=$(date +%s)

validate_id() {
  case "$1" in
    ''|*[!A-Za-z0-9_-]*) return 1 ;;
    *) return 0 ;;
  esac
}

if [ "$REMOVE_CSV" != "NONE" ] && [ -n "$REMOVE_CSV" ]; then
  OLD_IFS="$IFS"
  IFS=','
  for id in $REMOVE_CSV; do
    if validate_id "$id"; then
      target="$HOLD_DIR/${id}.hold"
      if [ -f "$target" ] && [ ! -L "$target" ]; then
        rm -f "$target"
      fi
    fi
  done
  IFS="$OLD_IFS"
fi

if [ "$ACTIVE_CSV" != "NONE" ] && [ -n "$ACTIVE_CSV" ]; then
  OLD_IFS="$IFS"
  IFS=','
  for id in $ACTIVE_CSV; do
    if validate_id "$id"; then
      target="$HOLD_DIR/${id}.hold"
      tmp="$HOLD_DIR/.${id}.tmp.$$"
      printf '{"hold_id":"%s","host_id":"%s","controller":"ambrose-gpu-broker"}\n' "$id" "$HOST_LABEL" > "$tmp"
      chmod 600 "$tmp" 2>/dev/null || true
      mv -f "$tmp" "$target"
    fi
  done
  IFS="$OLD_IFS"
fi

for f in "$HOLD_DIR"/*.hold; do
  [ -e "$f" ] || continue
  [ -L "$f" ] && continue
  [ -f "$f" ] || continue
  MTIME=$(stat -c %Y "$f" 2>/dev/null || echo 0)
  AGE=$((NOW_EPOCH - MTIME))
  if [ "$AGE" -ge "$PRUNE_SECS" ]; then
    rm -f "$f" 2>/dev/null || true
  fi
done

echo "OK=1"
echo "HOST_EPOCH=$NOW_EPOCH"
echo "===MARKERS==="
for f in "$HOLD_DIR"/*.hold; do
  [ -f "$f" ] || continue
  [ -L "$f" ] && continue
  bn=$(basename "$f" .hold)
  if validate_id "$bn"; then
    MTIME=$(stat -c %Y "$f" 2>/dev/null || echo 0)
    AGE=$((NOW_EPOCH - MTIME))
    if [ "$AGE" -lt 0 ]; then AGE=0; fi
    echo "${bn},${MTIME},${AGE}"
  fi
done
"""


def validate_spark_host(host_id: str) -> str:
    clean = str(host_id).strip().lower()
    if clean not in SUPPORTED_SPARK_HOSTS:
        raise ValueError(
            f"Unsupported Spark host_id {host_id!r}; expected one of {SUPPORTED_SPARK_HOSTS}"
        )
    return clean


class SparkSshHoldMarkerBackend:
    """SSH hold-marker backend locked strictly to supported DGX Sparks (`dyad`, `monad`)."""

    def __init__(self, host_alias: str, *, timeout_seconds: float = 10.0) -> None:
        self._host_alias = validate_spark_host(host_alias)
        self._timeout_seconds = float(timeout_seconds)

    @property
    def host_id(self) -> str:
        return self._host_alias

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
            self._host_alias,
        ]
        try:
            proc = subprocess.run(
                ssh_cmd,
                input=SPARK_MARKER_SYNC_SCRIPT,
                capture_output=True,
                text=True,
                timeout=self._timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return MarkerSyncResult(ok=False, error=f"ssh_timeout_to_{self._host_alias}")
        except OSError as exc:
            return MarkerSyncResult(ok=False, error=f"ssh_os_error:{exc.strerror or exc}")

        if proc.returncode != 0:
            stderr_clean = (proc.stderr or "").strip().splitlines()
            short_err = stderr_clean[-1][:160] if stderr_clean else f"rc={proc.returncode}"
            return MarkerSyncResult(ok=False, error=f"{self._host_alias}_ssh_failed:{short_err}")

        return parse_marker_sync_output(proc.stdout)


class SparkPreemptionStore:
    """Host-scoped view over the shared `preemption_holds` SQLite ledger."""

    def __init__(self, db_path: str | Path, host_id: str) -> None:
        self.host_id = validate_spark_host(host_id)
        self._base = PreemptionStore(db_path)
        self._conn = self._base._conn

    def close(self) -> None:
        self._base.close()

    def _row_to_record(self, row: sqlite3.Row) -> PreemptionHoldRecord:
        return self._base._row_to_hold(row)

    def get_hold(self, hold_id: str) -> PreemptionHoldRecord | None:
        row = self._conn.execute(
            "SELECT * FROM preemption_holds WHERE hold_id = ? AND host_id = ?;",
            (hold_id, self.host_id),
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_holds(
        self,
        *,
        include_inactive: bool = False,
        only_needing_sync: bool = False,
    ) -> list[PreemptionHoldRecord]:
        clauses = ["host_id = ?"]
        params: list[Any] = [self.host_id]
        if only_needing_sync:
            clauses.append("(state = 'active' OR marker_state = 'pending_remove')")
        elif not include_inactive:
            clauses.append("state = 'active'")
        sql = f"SELECT * FROM preemption_holds WHERE {' AND '.join(clauses)} ORDER BY created_at ASC;"
        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def active_hold_count(self, now_utc: datetime) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM preemption_holds "
            "WHERE host_id = ? AND state = 'active' AND expires_at > ?;",
            (self.host_id, iso_utc(now_utc)),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def create_hold(
        self,
        actor: Actor,
        *,
        reason: str,
        ttl_seconds: int = DEFAULT_HOLD_TTL_SECONDS,
        now_utc: datetime,
        hold_id: str | None = None,
    ) -> PreemptionHoldRecord:
        import uuid

        ttl = validate_ttl_seconds(ttl_seconds)
        clean_reason = str(reason or "").strip()
        if not clean_reason:
            raise ValueError("hold reason must be non-empty")
        hid = validate_hold_id(hold_id) if hold_id else f"hold_{self.host_id}_{uuid.uuid4().hex[:12]}"
        now_iso = iso_utc(now_utc)
        exp_iso = iso_utc(now_utc + timedelta(seconds=ttl))

        with self._base._write_transaction() as conn:
            conn.execute(
                """
                INSERT INTO preemption_holds (
                    hold_id, host_id, principal, state, reason, ttl_seconds,
                    created_at, updated_at, expires_at,
                    released_at, released_by, release_reason,
                    marker_state, last_marker_sync_at, last_marker_error, allow_unrelated_gpu
                ) VALUES (?, ?, ?, 'active', ?, ?, ?, ?, ?, NULL, NULL, NULL, 'pending_create', NULL, NULL, 0);
                """,
                (hid, self.host_id, actor.principal, clean_reason, ttl, now_iso, now_iso, exp_iso),
            )
            conn.execute(
                """
                INSERT INTO preemption_events (hold_id, event_type, actor, actor_role, occurred_at, detail)
                VALUES (?, 'hold_created', ?, ?, ?, ?);
                """,
                (
                    hid,
                    actor.principal,
                    actor.role.value,
                    now_iso,
                    json.dumps({"host_id": self.host_id, "ttl_seconds": ttl, "reason": clean_reason}),
                ),
            )
        rec = self.get_hold(hid)
        assert rec is not None
        return rec

    def renew_hold(
        self,
        actor: Actor,
        hold_id: str,
        *,
        ttl_seconds: int | None = None,
        now_utc: datetime,
    ) -> PreemptionHoldRecord:
        rec = self.get_hold(hold_id)
        if rec is None:
            raise HoldNotFoundError(f"Hold {hold_id!r} not found on {self.host_id}")
        if rec.state != "active":
            raise HoldStateError(f"Hold {hold_id!r} is {rec.state}, cannot renew")
        if actor.role != ActorRole.OWNER and rec.principal != actor.principal:
            raise HoldStateError(f"Actor {actor.principal!r} does not own hold {hold_id!r}")

        ttl = validate_ttl_seconds(ttl_seconds if ttl_seconds is not None else rec.ttl_seconds)
        now_iso = iso_utc(now_utc)
        exp_iso = iso_utc(now_utc + timedelta(seconds=ttl))
        with self._base._write_transaction() as conn:
            conn.execute(
                """
                UPDATE preemption_holds
                SET ttl_seconds = ?, updated_at = ?, expires_at = ?
                WHERE hold_id = ? AND host_id = ?;
                """,
                (ttl, now_iso, exp_iso, hold_id, self.host_id),
            )
        out = self.get_hold(hold_id)
        assert out is not None
        return out

    def release_hold(
        self,
        actor: Actor,
        hold_id: str,
        *,
        now_utc: datetime,
        reason: str = "caller_end",
        force: bool = False,
    ) -> PreemptionHoldRecord:
        rec = self.get_hold(hold_id)
        if rec is None:
            raise HoldNotFoundError(f"Hold {hold_id!r} not found on {self.host_id}")
        if not force and actor.role != ActorRole.OWNER and rec.principal != actor.principal:
            raise HoldStateError(f"Actor {actor.principal!r} does not own hold {hold_id!r}")
        if rec.state != "active":
            return rec
        now_iso = iso_utc(now_utc)
        with self._base._write_transaction() as conn:
            conn.execute(
                """
                UPDATE preemption_holds
                SET state = 'released', updated_at = ?, released_at = ?,
                    released_by = ?, release_reason = ?, marker_state = 'pending_remove'
                WHERE hold_id = ? AND host_id = ?;
                """,
                (now_iso, now_iso, actor.principal, reason, hold_id, self.host_id),
            )
            conn.execute(
                """
                INSERT INTO preemption_events (hold_id, event_type, actor, actor_role, occurred_at, detail)
                VALUES (?, 'hold_released', ?, ?, ?, ?);
                """,
                (
                    hold_id,
                    actor.principal,
                    actor.role.value,
                    now_iso,
                    json.dumps({"host_id": self.host_id, "reason": reason}),
                ),
            )
        out = self.get_hold(hold_id)
        assert out is not None
        return out

    def expire_due_holds(self, now_utc: datetime) -> list[PreemptionHoldRecord]:
        now_iso = iso_utc(now_utc)
        rows = self._conn.execute(
            "SELECT * FROM preemption_holds WHERE host_id = ? AND state = 'active' AND expires_at <= ?;",
            (self.host_id, now_iso),
        ).fetchall()
        expired: list[PreemptionHoldRecord] = []
        if not rows:
            return expired
        with self._base._write_transaction() as conn:
            for r in rows:
                hid = r["hold_id"]
                conn.execute(
                    """
                    UPDATE preemption_holds
                    SET state = 'expired', updated_at = ?, released_at = ?,
                        released_by = 'broker_expiry', release_reason = 'ttl_expired',
                        marker_state = 'pending_remove'
                    WHERE hold_id = ? AND host_id = ?;
                    """,
                    (now_iso, now_iso, hid, self.host_id),
                )
        for r in rows:
            rec = self.get_hold(r["hold_id"])
            if rec is not None:
                expired.append(rec)
        return expired

    def record_sync_result(
        self,
        *,
        active_ids: Sequence[str],
        remove_ids: Sequence[str],
        result: MarkerSyncResult,
        now_utc: datetime,
    ) -> None:
        now_iso = iso_utc(now_utc)
        present_set = set(result.present_markers)
        with self._base._write_transaction() as conn:
            if result.ok:
                for hid in active_ids:
                    conn.execute(
                        """
                        UPDATE preemption_holds
                        SET last_marker_sync_at = ?, last_marker_error = NULL,
                            marker_state = ?
                        WHERE hold_id = ? AND host_id = ?;
                        """,
                        (now_iso, "present" if hid in present_set else "pending_create", hid, self.host_id),
                    )
                for hid in remove_ids:
                    still_present = hid in present_set
                    conn.execute(
                        """
                        UPDATE preemption_holds
                        SET last_marker_sync_at = ?, last_marker_error = NULL,
                            marker_state = ?
                        WHERE hold_id = ? AND host_id = ?;
                        """,
                        (now_iso, "pending_remove" if still_present else "removed", hid, self.host_id),
                    )
            else:
                for hid in set(active_ids) | set(remove_ids):
                    conn.execute(
                        """
                        UPDATE preemption_holds
                        SET last_marker_error = ?
                        WHERE hold_id = ? AND host_id = ?;
                        """,
                        (result.error, hid, self.host_id),
                    )

    def get_keeper_state(self, now_utc: datetime) -> dict[str, Any]:
        return self._base.get_keeper_state(now_utc)

    def update_keeper_heartbeat(self, **kwargs: Any) -> None:
        self._base.update_keeper_heartbeat(**kwargs)


class SparkPreemptionController:
    """Host-scoped Spark In Frame GPU preemption controller (`dyad` or `monad`)."""

    def __init__(
        self,
        *,
        host_id: str,
        broker_store: BrokerStore,
        preemption_store: SparkPreemptionStore,
        spark_adapter: SparkTelemetryAdapter,
        marker_backend: HoldMarkerBackend,
        clock: Callable[[], datetime] | None = None,
        sleeper: Callable[[float], None] | None = None,
        refresh_interval_seconds: int = DEFAULT_REFRESH_INTERVAL_SECONDS,
    ) -> None:
        self.host_id = validate_spark_host(host_id)
        if spark_adapter.host_id != self.host_id:
            raise ValueError(
                f"SparkPreemptionController({self.host_id!r}) got adapter for {spark_adapter.host_id!r}"
            )
        self._broker_store = broker_store
        self._store = preemption_store
        self._adapter = spark_adapter
        self._collector = FleetTelemetryCollector([spark_adapter])
        self._backend = marker_backend
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._sleep = sleeper or time.sleep
        self._refresh_interval_seconds = int(refresh_interval_seconds)

    def _now(self) -> datetime:
        return ensure_utc(self._clock())

    def _collect(self, now_utc: datetime) -> tuple[HostSnapshot, dict[str, Any]]:
        report = self._collector.collect(now_utc)
        snap = next(s for s in report.snapshots if s.host_id == self.host_id)
        diag = report.diagnostics[self.host_id]
        return snap, diag.to_dict()

    def _needs_refresh(self, rec: PreemptionHoldRecord, now_utc: datetime) -> bool:
        if rec.last_marker_sync_at is None:
            return True
        return (now_utc - rec.last_marker_sync_at).total_seconds() >= float(
            self._refresh_interval_seconds
        )

    def reconcile(
        self,
        *,
        force_sync: bool = False,
        only_if_due: bool = False,
    ) -> dict[str, Any]:
        now_utc = self._now()
        expired = self._store.expire_due_holds(now_utc)
        active = self._store.list_holds(include_inactive=False)
        needing = self._store.list_holds(only_needing_sync=True)
        remove_ids = [r.hold_id for r in needing if r.state != "active" and (r.marker_state == 'pending_remove')]
        active_ids = [r.hold_id for r in active]

        should_sync = False
        if force_sync:
            should_sync = True
        elif remove_ids:
            should_sync = True
        elif active:
            if not only_if_due or any(self._needs_refresh(r, now_utc) for r in active):
                should_sync = True

        synced = False
        sync_ok = True
        sync_error: str | None = None
        present_markers: list[str] = []
        if should_sync:
            res = self._backend.sync(
                active_ids,
                remove_ids,
                prune_stale_seconds=DYAD_MARKER_FRESH_WINDOW_SECONDS,
            )
            synced = True
            sync_ok = res.ok
            sync_error = res.error
            present_markers = list(res.present_markers)
            self._store.record_sync_result(
                active_ids=active_ids,
                remove_ids=remove_ids,
                result=res,
                now_utc=now_utc,
            )

        remaining_cleanup = sum(
            1
            for r in self._store.list_holds(only_needing_sync=True)
            if r.state != "active" and (r.marker_state == 'pending_remove')
        )
        return {
            "host_id": self.host_id,
            "checked_at": iso_utc(now_utc),
            "expired_count": len(expired),
            "active_hold_count": len(active_ids),
            "pending_cleanup_count": remaining_cleanup,
            "synced_with_host": synced,
            "sync_ok": sync_ok,
            "sync_error": sync_error,
            "present_markers": present_markers,
        }

    def _build_host_status(
        self,
        *,
        actor: Actor,
        snapshot: HostSnapshot,
        diag_dict: dict[str, Any],
        now_utc: datetime,
    ) -> dict[str, Any]:
        active_holds = self._store.list_holds(include_inactive=False)
        pending_cleanup = sum(
            1
            for r in self._store.list_holds(only_needing_sync=True)
            if r.state != "active" and (r.marker_state == 'pending_remove')
        )
        active_res = self._broker_store.list_reservations(
            include_inactive=False, host_id=self.host_id
        )
        coord = evaluate_backfill_coordination(
            actor=actor,
            snapshot=snapshot,
            active_reservations=active_res,
            collected_at=now_utc,
            now_utc=now_utc,
            active_preemption_hold_count=len(active_holds),
        )
        clear_of_backfill = bool(coord["gpu_release_verification"]["gpu_actually_clear_of_backfill"])
        non_backfill_active = bool(coord["non_backfill_gpu_processes"]["active"])
        is_fresh = snapshot.telemetry_confidence == TelemetryConfidence.FRESH
        gpu_ready_for_caller = is_fresh and clear_of_backfill and (not non_backfill_active)

        return {
            "host_id": self.host_id,
            "observed_at": iso_utc(snapshot.observed_at),
            "telemetry_confidence": snapshot.telemetry_confidence.value,
            "telemetry_diagnostic": diag_dict,
            "active_hold_count": len(active_holds),
            "pending_cleanup_count": pending_cleanup,
            "host_markers_observed": [asdict(m) for m in snapshot.observed_hold_markers],
            "in_frame_backfill_cleared": clear_of_backfill,
            "gpu_ready_for_caller": gpu_ready_for_caller,
            "backfill_allowed_to_resume": bool(coord["safe_to_resume"]),
            "recommended_backfill_action": coord["recommended_action"],
            "blocking_reasons": list(coord["reasons"]),
            "headroom": coord["host_headroom"],
            "yieldable_backfill": coord["yieldable_backfill"],
            "non_backfill_gpu_processes": coord["non_backfill_gpu_processes"],
            "protected_services": coord["protected_services"],
        }

    def status(self, actor: Actor) -> dict[str, Any]:
        self.reconcile(force_sync=False, only_if_due=True)
        now_utc = self._now()
        snap, diag = self._collect(now_utc)
        host_status = self._build_host_status(
            actor=actor, snapshot=snap, diag_dict=diag, now_utc=now_utc
        )
        active_holds = [
            h.to_dict(actor=actor) for h in self._store.list_holds(include_inactive=False)
        ]
        return {
            "schema_version": SPARK_PREEMPTION_SCHEMA_VERSION,
            "action": "status",
            "host_id": self.host_id,
            "checked_at": iso_utc(now_utc),
            "active_holds": active_holds,
            "host": host_status,
            "keeper": self._store.get_keeper_state(now_utc),
        }

    def begin(
        self,
        actor: Actor,
        *,
        reason: str,
        ttl_seconds: int = DEFAULT_HOLD_TTL_SECONDS,
        wait_for_clear: bool = False,
        wait_timeout_seconds: float = DEFAULT_WAIT_TIMEOUT_SECONDS,
        wait_poll_seconds: float = DEFAULT_WAIT_POLL_SECONDS,
    ) -> dict[str, Any]:
        now_utc = self._now()
        snap, diag = self._collect(now_utc)
        host_before = self._build_host_status(
            actor=actor, snapshot=snap, diag_dict=diag, now_utc=now_utc
        )
        if host_before["non_backfill_gpu_processes"]["active"]:
            raise HoldBlockedError(
                f"Cannot begin preemption hold on {self.host_id}: non-backfill GPU process active"
            )

        rec = self._store.create_hold(
            actor, reason=reason, ttl_seconds=ttl_seconds, now_utc=now_utc
        )
        rec_out = self.reconcile(force_sync=True)

        waited_seconds = 0.0
        if wait_for_clear:
            deadline = time.monotonic() + float(wait_timeout_seconds)
            start = time.monotonic()
            while True:
                now_poll = self._now()
                snap, diag = self._collect(now_poll)
                host_after = self._build_host_status(
                    actor=actor, snapshot=snap, diag_dict=diag, now_utc=now_poll
                )
                if host_after["in_frame_backfill_cleared"]:
                    waited_seconds = round(time.monotonic() - start, 2)
                    break
                if time.monotonic() >= deadline:
                    waited_seconds = round(time.monotonic() - start, 2)
                    break
                self._sleep(float(wait_poll_seconds))
        else:
            now_after = self._now()
            snap, diag = self._collect(now_after)
            host_after = self._build_host_status(
                actor=actor, snapshot=snap, diag_dict=diag, now_utc=now_after
            )

        refreshed = self._store.get_hold(rec.hold_id) or rec
        return {
            "schema_version": SPARK_PREEMPTION_SCHEMA_VERSION,
            "action": "begin",
            "host_id": self.host_id,
            "hold": refreshed.to_dict(actor=actor),
            "sync_ok": rec_out["sync_ok"],
            "sync_error": rec_out["sync_error"],
            "waited_seconds": waited_seconds,
            "host": host_after,
            "keeper": self._store.get_keeper_state(self._now()),
        }

    def renew(
        self,
        actor: Actor,
        *,
        hold_id: str,
        ttl_seconds: int | None = None,
    ) -> dict[str, Any]:
        now_utc = self._now()
        rec = self._store.renew_hold(actor, hold_id, ttl_seconds=ttl_seconds, now_utc=now_utc)
        rec_out = self.reconcile(force_sync=True)
        now_after = self._now()
        snap, diag = self._collect(now_after)
        host_status = self._build_host_status(
            actor=actor, snapshot=snap, diag_dict=diag, now_utc=now_after
        )
        refreshed = self._store.get_hold(rec.hold_id) or rec
        return {
            "schema_version": SPARK_PREEMPTION_SCHEMA_VERSION,
            "action": "renew",
            "host_id": self.host_id,
            "hold": refreshed.to_dict(actor=actor),
            "sync_ok": rec_out["sync_ok"],
            "sync_error": rec_out["sync_error"],
            "host": host_status,
        }

    def end(
        self,
        actor: Actor,
        *,
        hold_id: str | None = None,
        reason: str = "caller_end",
        force_all: bool = False,
    ) -> dict[str, Any]:
        now_utc = self._now()
        released: list[PreemptionHoldRecord] = []
        if hold_id is not None:
            rec = self._store.release_hold(
                actor,
                hold_id,
                now_utc=now_utc,
                reason=reason,
                force=(actor.role == ActorRole.OWNER),
            )
            released.append(rec)
        else:
            for h in self._store.list_holds(include_inactive=False):
                if force_all or h.principal == actor.principal:
                    released.append(
                        self._store.release_hold(
                            actor,
                            h.hold_id,
                            now_utc=now_utc,
                            reason=reason,
                            force=force_all,
                        )
                    )

        rec_out = self.reconcile(force_sync=bool(released))
        now_after = self._now()
        snap, diag = self._collect(now_after)
        host_status = self._build_host_status(
            actor=actor, snapshot=snap, diag_dict=diag, now_utc=now_after
        )
        return {
            "schema_version": SPARK_PREEMPTION_SCHEMA_VERSION,
            "action": "end",
            "host_id": self.host_id,
            "released": True,
            "released_holds": [
                (self._store.get_hold(r.hold_id) or r).to_dict(actor=actor) for r in released
            ],
            "sync_ok": rec_out["sync_ok"],
            "sync_error": rec_out["sync_error"],
            "remaining_active_hold_count": host_status["active_hold_count"],
            "backfill_allowed_to_resume": host_status["backfill_allowed_to_resume"],
            "host": host_status,
        }


def build_live_spark_preemption_controller(
    host_id: str,
    *,
    db_path: str | Path | None = None,
    refresh_interval_seconds: int = DEFAULT_REFRESH_INTERVAL_SECONDS,
) -> tuple[SparkPreemptionController, BrokerStore, SparkPreemptionStore]:
    clean_host = validate_spark_host(host_id)
    default_db = Path(__file__).resolve().parent / "state" / "broker.sqlite3"
    resolved_db = Path(db_path) if db_path is not None else default_db
    b_store = BrokerStore(resolved_db)
    p_store = SparkPreemptionStore(resolved_db, clean_host)
    profile = default_fleet_profiles()[clean_host]
    adapter = SparkTelemetryAdapter(profile, SparkSshProbe(clean_host))
    backend = SparkSshHoldMarkerBackend(clean_host)
    ctrl = SparkPreemptionController(
        host_id=clean_host,
        broker_store=b_store,
        preemption_store=p_store,
        spark_adapter=adapter,
        marker_backend=backend,
        refresh_interval_seconds=refresh_interval_seconds,
    )
    return ctrl, b_store, p_store


class MultiSparkKeeper:
    """Single Ambrose background keeper servicing both `dyad` and `monad` holds.

    Makes ZERO SSH calls to either host when that host has no active holds and no
    pending marker cleanup rows in SQLite.
    """

    def __init__(
        self,
        controllers: dict[str, SparkPreemptionController],
        *,
        clock: Callable[[], datetime] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        self._controllers = dict(controllers)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._sleep = sleeper or time.sleep

    def tick(
        self,
        *,
        pid: int,
        started_at: datetime,
        last_heartbeat_at: datetime | None,
        heartbeat_interval_seconds: int = DEFAULT_KEEPER_HEARTBEAT_SECONDS,
        force_if_work: bool = False,
    ) -> tuple[dict[str, dict[str, Any]], datetime | None]:
        now_utc = ensure_utc(self._clock())
        results: dict[str, dict[str, Any]] = {}
        any_synced = False
        total_active = 0
        total_cleanup = 0
        errors: list[str] = []

        for host_id, ctrl in self._controllers.items():
            has_work = bool(ctrl._store.list_holds(only_needing_sync=True))
            if has_work:
                rec = ctrl.reconcile(force_sync=force_if_work, only_if_due=not force_if_work)
            else:
                rec = {
                    "host_id": host_id,
                    "checked_at": iso_utc(now_utc),
                    "expired_count": 0,
                    "active_hold_count": 0,
                    "pending_cleanup_count": 0,
                    "synced_with_host": False,
                    "sync_ok": True,
                    "sync_error": None,
                    "present_markers": [],
                }
            results[host_id] = rec
            if rec["synced_with_host"]:
                any_synced = True
            total_active += int(rec["active_hold_count"])
            total_cleanup += int(rec["pending_cleanup_count"])
            if rec["sync_error"]:
                errors.append(f"{host_id}:{rec['sync_error']}")

        should_hb = (
            any_synced
            or last_heartbeat_at is None
            or (now_utc - last_heartbeat_at).total_seconds() >= float(heartbeat_interval_seconds)
        )
        new_hb = last_heartbeat_at
        if should_hb and self._controllers:
            first_ctrl = next(iter(self._controllers.values()))
            first_ctrl._store.update_keeper_heartbeat(
                pid=pid,
                started_at=started_at,
                now_utc=now_utc,
                last_sync_at=now_utc if any_synced else None,
                last_error="; ".join(errors) if errors else None,
                active_hold_count=total_active,
                pending_cleanup_count=total_cleanup,
            )
            new_hb = now_utc
        return results, new_hb

    def run_forever(
        self,
        *,
        poll_interval_seconds: float = DEFAULT_KEEPER_POLL_SECONDS,
        heartbeat_interval_seconds: int = DEFAULT_KEEPER_HEARTBEAT_SECONDS,
    ) -> int:
        stop_requested = False

        def _handle_stop(_signum: int, _frame: Any) -> None:
            nonlocal stop_requested
            stop_requested = True

        signal.signal(signal.SIGTERM, _handle_stop)
        signal.signal(signal.SIGINT, _handle_stop)

        pid = os.getpid()
        started_at = ensure_utc(self._clock())
        last_hb: datetime | None = None
        first_tick = True
        while not stop_requested:
            try:
                _, last_hb = self.tick(
                    pid=pid,
                    started_at=started_at,
                    last_heartbeat_at=last_hb,
                    heartbeat_interval_seconds=heartbeat_interval_seconds,
                    force_if_work=first_tick,
                )
                first_tick = False
            except Exception as exc:
                now_utc = ensure_utc(self._clock())
                first_ctrl = next(iter(self._controllers.values()))
                first_ctrl._store.update_keeper_heartbeat(
                    pid=pid,
                    started_at=started_at,
                    now_utc=now_utc,
                    last_sync_at=None,
                    last_error=f"keeper_exception:{exc}",
                    active_hold_count=0,
                    pending_cleanup_count=0,
                )
            self._sleep(float(poll_interval_seconds))
        return 0


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="spark-preempt",
        description="Ambrose Dual-Spark (Dyad + Monad) In Frame GPU preemption controller.",
    )
    parser.add_argument("--db", default=None, help="Override broker SQLite DB path")
    parser.add_argument("--host", choices=list(SUPPORTED_SPARK_HOSTS), default="monad")
    parser.add_argument("--caller", default="owner")
    parser.add_argument("--role", choices=["owner", "lease_holder"], default="owner")

    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("reconcile")

    p_begin = sub.add_parser("begin")
    p_begin.add_argument("--reason", required=True)
    p_begin.add_argument("--ttl", type=int, default=DEFAULT_HOLD_TTL_SECONDS)
    p_begin.add_argument("--wait", action="store_true")
    p_begin.add_argument("--wait-timeout", type=float, default=DEFAULT_WAIT_TIMEOUT_SECONDS)

    p_renew = sub.add_parser("renew")
    p_renew.add_argument("--hold-id", required=True)
    p_renew.add_argument("--ttl", type=int, default=None)

    p_end = sub.add_parser("end")
    p_end.add_argument("--hold-id", default=None)
    p_end.add_argument("--reason", default="caller_end")
    p_end.add_argument("--all", action="store_true")

    p_keep = sub.add_parser("keeper")
    p_keep.add_argument("--poll-interval", type=float, default=DEFAULT_KEEPER_POLL_SECONDS)
    p_keep.add_argument("--refresh-interval", type=int, default=DEFAULT_REFRESH_INTERVAL_SECONDS)

    args = parser.parse_args(list(argv) if argv is not None else None)
    actor = Actor(
        principal=args.caller,
        role=ActorRole.OWNER if args.role == "owner" else ActorRole.LEASE_HOLDER,
    )

    if args.cmd == "keeper":
        ctrls: dict[str, SparkPreemptionController] = {}
        stores: list[Any] = []
        try:
            for h in SUPPORTED_SPARK_HOSTS:
                c, bs, ps = build_live_spark_preemption_controller(
                    h, db_path=args.db, refresh_interval_seconds=args.refresh_interval
                )
                ctrls[h] = c
                stores.extend([bs, ps])
            keeper = MultiSparkKeeper(ctrls)
            return keeper.run_forever(poll_interval_seconds=args.poll_interval)
        finally:
            for s in stores:
                s.close()

    ctrl, b_store, p_store = build_live_spark_preemption_controller(args.host, db_path=args.db)
    try:
        if args.cmd == "status":
            out = ctrl.status(actor)
        elif args.cmd == "reconcile":
            out = ctrl.reconcile(force_sync=True)
        elif args.cmd == "begin":
            out = ctrl.begin(
                actor,
                reason=args.reason,
                ttl_seconds=args.ttl,
                wait_for_clear=args.wait,
                wait_timeout_seconds=args.wait_timeout,
            )
        elif args.cmd == "renew":
            out = ctrl.renew(actor, hold_id=args.hold_id, ttl_seconds=args.ttl)
        elif args.cmd == "end":
            out = ctrl.end(actor, hold_id=args.hold_id, reason=args.reason, force_all=args.all)
        else:
            return 2
        print(json.dumps({"ok": True, "result": out}, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2, sort_keys=True))
        return 1
    finally:
        p_store.close()
        b_store.close()


if __name__ == "__main__":
    raise SystemExit(run_cli())
