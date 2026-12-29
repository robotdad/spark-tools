"""Persistent SQLite reservation & protection ledger for the Ambrose GPU Broker (Slice 2).

Stdlib-only (`sqlite3`, WAL mode, `BEGIN IMMEDIATE` serialized write transactions).
All lease and protection semantics delegate directly to `lifecycle.py` and
`scheduler.py` so persistence never diverges from scheduling or Shadow Cauldron
availability rules.
"""

from __future__ import annotations

import json
import random
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Iterator

from .lifecycle import (
    EffectiveReservation,
    evaluate_reservation,
    explicit_owner_release,
)
from .models import (
    Actor,
    ActorRole,
    DecisionKind,
    EtaSource,
    HostSnapshot,
    LeaseKind,
    LeaseState,
    PlacementDecision,
    PlacementRequest,
    ReservationRecord,
    WorkloadClass,
    ensure_utc,
    iso_utc,
    parse_iso_utc,
)
from .scheduler import SchedulerConfig, evaluate_placement

SCHEMA_VERSION = "2"

_UNSET = object()


class BrokerStoreError(Exception):
    """Base error for SQLite broker ledger failures."""


class AuthorizationError(BrokerStoreError):
    """Raised when an actor lacks permission for the requested ledger mutation."""


class ReservationNotFoundError(BrokerStoreError):
    """Raised when a reservation ID does not exist in the ledger."""


class ReservationStateError(BrokerStoreError):
    """Raised when an operation is invalid for the reservation's current state."""


@dataclass(frozen=True)
class AcquireResult:
    """Outcome of an atomic placement + reservation acquisition attempt."""

    acquired: bool
    reservation: ReservationRecord | None
    decision: PlacementDecision
    yielded_reservation_ids: tuple[str, ...] = ()


class BrokerStore:
    """Crash-safe, WAL-backed SQLite ledger for ordinary leases and protected runs.

    Uses `isolation_level=None` with explicit `BEGIN IMMEDIATE` write transactions
    so independent connections racing for the same GPU slot serialize cleanly and
    re-evaluate placement against committed state before inserting a reservation.
    """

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

        self._conn = sqlite3.connect(
            self._db_path,
            timeout=self._busy_timeout_ms / 1000.0,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._init_schema()

    def __enter__(self) -> BrokerStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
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
        """Acquire a serialized `BEGIN IMMEDIATE` write lock with bounded lock retry."""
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
                CREATE TABLE IF NOT EXISTS schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS reservations (
                    reservation_id TEXT PRIMARY KEY,
                    host_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    state TEXT NOT NULL,
                    requester TEXT NOT NULL,
                    workload_class TEXT NOT NULL,
                    est_vram_gib REAL NOT NULL,
                    requires_exclusive_gpu INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    lease_expires_at TEXT NOT NULL,
                    startup_grace_until TEXT,
                    job_instance_id TEXT,
                    anchor_process_name TEXT,
                    anchor_service_unit TEXT,
                    anchor_pids_json TEXT NOT NULL,
                    anchor_supervisor_pids_json TEXT NOT NULL,
                    estimated_available_at TEXT,
                    eta_source TEXT NOT NULL,
                    exit_first_observed_at TEXT,
                    exit_grace_seconds INTEGER NOT NULL,
                    max_exit_evidence_age_seconds INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    released_by TEXT,
                    release_reason TEXT,
                    version INTEGER NOT NULL DEFAULT 1
                );

                CREATE INDEX IF NOT EXISTS idx_reservations_host_state
                    ON reservations (host_id, state);

                CREATE INDEX IF NOT EXISTS idx_reservations_state
                    ON reservations (state);

                CREATE TABLE IF NOT EXISTS reservation_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reservation_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    from_state TEXT,
                    to_state TEXT,
                    detail TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_events_reservation
                    ON reservation_events (reservation_id, event_id);
                """
            )
            conn.execute(
                """
                INSERT INTO schema_meta (key, value)
                VALUES ('schema_version', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value;
                """,
                (SCHEMA_VERSION,),
            )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ReservationRecord:
        created_at = parse_iso_utc(row["created_at"])
        lease_expires_at = parse_iso_utc(row["lease_expires_at"])
        assert created_at is not None and lease_expires_at is not None
        return ReservationRecord(
            reservation_id=row["reservation_id"],
            host_id=row["host_id"],
            kind=LeaseKind(row["kind"]),
            state=LeaseState(row["state"]),
            requester=row["requester"],
            workload_class=WorkloadClass(row["workload_class"]),
            est_vram_gib=float(row["est_vram_gib"]),
            requires_exclusive_gpu=bool(row["requires_exclusive_gpu"]),
            created_at=created_at,
            lease_expires_at=lease_expires_at,
            startup_grace_until=parse_iso_utc(row["startup_grace_until"]),
            job_instance_id=row["job_instance_id"],
            anchor_process_name=row["anchor_process_name"],
            anchor_service_unit=row["anchor_service_unit"],
            anchor_pids=tuple(int(p) for p in json.loads(row["anchor_pids_json"])),
            anchor_supervisor_pids=tuple(
                int(p) for p in json.loads(row["anchor_supervisor_pids_json"])
            ),
            estimated_available_at=parse_iso_utc(row["estimated_available_at"]),
            eta_source=EtaSource(row["eta_source"]),
            exit_first_observed_at=parse_iso_utc(row["exit_first_observed_at"]),
            exit_grace_seconds=int(row["exit_grace_seconds"]),
            max_exit_evidence_age_seconds=int(row["max_exit_evidence_age_seconds"]),
            reason=row["reason"],
        )

    def _insert_record(
        self,
        conn: sqlite3.Connection,
        record: ReservationRecord,
        now_utc: datetime,
    ) -> None:
        now_iso = iso_utc(now_utc)
        assert now_iso is not None
        conn.execute(
            """
            INSERT INTO reservations (
                reservation_id,
                host_id,
                kind,
                state,
                requester,
                workload_class,
                est_vram_gib,
                requires_exclusive_gpu,
                created_at,
                updated_at,
                lease_expires_at,
                startup_grace_until,
                job_instance_id,
                anchor_process_name,
                anchor_service_unit,
                anchor_pids_json,
                anchor_supervisor_pids_json,
                estimated_available_at,
                eta_source,
                exit_first_observed_at,
                exit_grace_seconds,
                max_exit_evidence_age_seconds,
                reason,
                released_by,
                release_reason,
                version
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 1
            );
            """,
            (
                record.reservation_id,
                record.host_id,
                record.kind.value,
                record.state.value,
                record.requester,
                record.workload_class.value,
                float(record.est_vram_gib),
                1 if record.requires_exclusive_gpu else 0,
                iso_utc(record.created_at),
                now_iso,
                iso_utc(record.lease_expires_at),
                iso_utc(record.startup_grace_until),
                record.job_instance_id,
                record.anchor_process_name,
                record.anchor_service_unit,
                json.dumps(list(record.anchor_pids)),
                json.dumps(list(record.anchor_supervisor_pids)),
                iso_utc(record.estimated_available_at),
                record.eta_source.value,
                iso_utc(record.exit_first_observed_at),
                int(record.exit_grace_seconds),
                int(record.max_exit_evidence_age_seconds),
                record.reason,
            ),
        )

    def _update_record(
        self,
        conn: sqlite3.Connection,
        record: ReservationRecord,
        now_utc: datetime,
        *,
        released_by: str | None = None,
        release_reason: str | None = None,
    ) -> None:
        now_iso = iso_utc(now_utc)
        assert now_iso is not None
        conn.execute(
            """
            UPDATE reservations
            SET state = ?,
                updated_at = ?,
                lease_expires_at = ?,
                startup_grace_until = ?,
                job_instance_id = ?,
                anchor_process_name = ?,
                anchor_service_unit = ?,
                anchor_pids_json = ?,
                anchor_supervisor_pids_json = ?,
                estimated_available_at = ?,
                eta_source = ?,
                exit_first_observed_at = ?,
                reason = ?,
                released_by = COALESCE(?, released_by),
                release_reason = COALESCE(?, release_reason),
                version = version + 1
            WHERE reservation_id = ?;
            """,
            (
                record.state.value,
                now_iso,
                iso_utc(record.lease_expires_at),
                iso_utc(record.startup_grace_until),
                record.job_instance_id,
                record.anchor_process_name,
                record.anchor_service_unit,
                json.dumps(list(record.anchor_pids)),
                json.dumps(list(record.anchor_supervisor_pids)),
                iso_utc(record.estimated_available_at),
                record.eta_source.value,
                iso_utc(record.exit_first_observed_at),
                record.reason,
                released_by,
                release_reason,
                record.reservation_id,
            ),
        )

    def _append_event(
        self,
        conn: sqlite3.Connection,
        *,
        reservation_id: str,
        event_type: str,
        actor: Actor,
        occurred_at: datetime,
        from_state: LeaseState | None,
        to_state: LeaseState | None,
        detail: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO reservation_events (
                reservation_id,
                event_type,
                actor,
                actor_role,
                occurred_at,
                from_state,
                to_state,
                detail
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                reservation_id,
                event_type,
                actor.principal,
                actor.role.value,
                iso_utc(occurred_at),
                from_state.value if from_state is not None else None,
                to_state.value if to_state is not None else None,
                detail,
            ),
        )

    def _load_non_terminal_in_tx(self, conn: sqlite3.Connection) -> list[ReservationRecord]:
        rows = conn.execute(
            """
            SELECT * FROM reservations
            WHERE state NOT IN (?, ?)
            ORDER BY created_at ASC, reservation_id ASC;
            """,
            (LeaseState.RELEASED.value, LeaseState.EXPIRED.value),
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def _reconcile_in_tx(
        self,
        conn: sqlite3.Connection,
        host_map: dict[str, HostSnapshot],
        now_utc: datetime,
        actor: Actor,
    ) -> list[EffectiveReservation]:
        current_records = self._load_non_terminal_in_tx(conn)
        results: list[EffectiveReservation] = []
        for rec in current_records:
            eff = evaluate_reservation(rec, host_map.get(rec.host_id), now_utc)
            results.append(eff)
            changed = (
                eff.record.state != rec.state
                or eff.record.exit_first_observed_at != rec.exit_first_observed_at
            )
            if changed:
                if eff.record.state == LeaseState.EXPIRED:
                    ev_type = "expired"
                elif eff.record.state == LeaseState.RELEASED:
                    ev_type = "released"
                else:
                    ev_type = "reconciled"
                self._update_record(
                    conn,
                    eff.record,
                    now_utc,
                    released_by=(
                        "broker:reconciler"
                        if eff.record.state == LeaseState.RELEASED
                        else None
                    ),
                    release_reason=(
                        eff.transition_note
                        if eff.record.state in (LeaseState.RELEASED, LeaseState.EXPIRED)
                        else None
                    ),
                )
                self._append_event(
                    conn,
                    reservation_id=rec.reservation_id,
                    event_type=ev_type,
                    actor=actor,
                    occurred_at=now_utc,
                    from_state=rec.state,
                    to_state=eff.record.state,
                    detail=eff.transition_note or "state_reconciled",
                )
        return results

    # ------------------------------------------------------------------
    # Read-only queries
    # ------------------------------------------------------------------

    def get(self, reservation_id: str) -> ReservationRecord | None:
        """Fetch a single reservation by ID, or None if not found."""
        row = self._conn.execute(
            "SELECT * FROM reservations WHERE reservation_id = ?;",
            (reservation_id,),
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_reservations(
        self,
        *,
        include_inactive: bool = False,
        host_id: str | None = None,
    ) -> list[ReservationRecord]:
        """List stored reservations, optionally filtered by host or terminal state."""
        clauses: list[str] = []
        params: list[Any] = []
        if not include_inactive:
            clauses.append("state NOT IN (?, ?)")
            params.extend([LeaseState.RELEASED.value, LeaseState.EXPIRED.value])
        if host_id is not None:
            clauses.append("host_id = ?")
            params.append(host_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM reservations {where_sql} ORDER BY created_at ASC, reservation_id ASC;",
            params,
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def list_events(self, reservation_id: str | None = None) -> list[dict[str, Any]]:
        """Return append-only audit events, optionally filtered to one reservation."""
        if reservation_id is not None:
            rows = self._conn.execute(
                """
                SELECT * FROM reservation_events
                WHERE reservation_id = ?
                ORDER BY event_id ASC;
                """,
                (reservation_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM reservation_events ORDER BY event_id ASC;"
            ).fetchall()
        return [dict(r) for r in rows]

    def evaluate(
        self,
        request: PlacementRequest,
        hosts: Iterable[HostSnapshot],
        now: datetime,
        *,
        config: SchedulerConfig | None = None,
    ) -> PlacementDecision:
        """Read-only placement/availability evaluation against committed reservations."""
        now_utc = ensure_utc(now)
        active = self.list_reservations(include_inactive=False)
        return evaluate_placement(request, hosts, active, now_utc, config=config)

    # ------------------------------------------------------------------
    # Serialized atomic state transitions
    # ------------------------------------------------------------------

    def reconcile(
        self,
        hosts: Iterable[HostSnapshot],
        now: datetime,
        *,
        actor: Actor | None = None,
    ) -> list[EffectiveReservation]:
        """Atomically reconcile all non-terminal reservations against host snapshots."""
        now_utc = ensure_utc(now)
        host_map = {h.host_id: h for h in hosts}
        reconcile_actor = actor or Actor(principal="broker:reconciler", role=ActorRole.OWNER)
        with self._write_transaction() as conn:
            return self._reconcile_in_tx(conn, host_map, now_utc, reconcile_actor)

    def acquire(
        self,
        actor: Actor,
        request: PlacementRequest,
        hosts: Iterable[HostSnapshot],
        now: datetime,
        *,
        kind: LeaseKind = LeaseKind.ORDINARY,
        lease_ttl_seconds: int = 900,
        startup_grace_seconds: int = 120,
        job_instance_id: str | None = None,
        anchor_process_name: str | None = None,
        anchor_service_unit: str | None = None,
        anchor_pids: tuple[int, ...] = (),
        anchor_supervisor_pids: tuple[int, ...] = (),
        estimated_available_at: datetime | None = None,
        eta_source: EtaSource = EtaSource.UNKNOWN,
        exit_grace_seconds: int = 180,
        max_exit_evidence_age_seconds: int = 300,
        reason: str = "",
        reservation_id: str | None = None,
        confirm_yield_backfill: bool = False,
        config: SchedulerConfig | None = None,
    ) -> AcquireResult:
        """Atomically reconcile, evaluate placement, and acquire a reservation if eligible.

        Serialized under `BEGIN IMMEDIATE` so concurrent connections racing for one
        slot cannot double-book. Protected reservations require `ActorRole.OWNER`.
        """
        if actor.role == ActorRole.READ_ONLY:
            raise AuthorizationError("read_only actor cannot acquire reservations")

        effective_kind = (
            LeaseKind.PROTECTED
            if kind == LeaseKind.PROTECTED
            or request.workload_class == WorkloadClass.PROTECTED_NON_PREEMPTIBLE
            else LeaseKind.ORDINARY
        )
        if effective_kind == LeaseKind.PROTECTED and actor.role != ActorRole.OWNER:
            raise AuthorizationError(
                "only owner role may create protected non-preemptible reservations"
            )

        if lease_ttl_seconds <= 0:
            raise ValueError("lease_ttl_seconds must be > 0")
        if startup_grace_seconds < 0:
            raise ValueError("startup_grace_seconds must be >= 0")
        if exit_grace_seconds < 0:
            raise ValueError("exit_grace_seconds must be >= 0")
        if max_exit_evidence_age_seconds <= 0:
            raise ValueError("max_exit_evidence_age_seconds must be > 0")

        now_utc = ensure_utc(now)
        host_list = list(hosts)
        host_map = {h.host_id: h for h in host_list}

        with self._write_transaction() as conn:
            # 1. Reconcile existing committed reservations inside the write lock.
            reconciled = self._reconcile_in_tx(conn, host_map, now_utc, actor)
            blocking_records = [eff.record for eff in reconciled if eff.is_blocking]

            # 2. Serialized recheck of placement against reconciled committed state.
            decision = evaluate_placement(
                request,
                host_list,
                blocking_records,
                now_utc,
                config=config,
            )

            yielded_ids: tuple[str, ...] = ()
            if decision.decision == DecisionKind.PLACE_YIELD_BACKFILL:
                if not confirm_yield_backfill:
                    return AcquireResult(
                        acquired=False,
                        reservation=None,
                        decision=decision,
                    )
                # Double-check every yielded ID is strictly an ordinary yieldable backfill lease.
                for y_id in decision.yield_reservation_ids:
                    y_row = conn.execute(
                        "SELECT * FROM reservations WHERE reservation_id = ?;",
                        (y_id,),
                    ).fetchone()
                    if y_row is None:
                        continue
                    y_rec = self._row_to_record(y_row)
                    if (
                        y_rec.kind != LeaseKind.ORDINARY
                        or y_rec.workload_class != WorkloadClass.YIELDABLE_BACKFILL
                    ):
                        raise ReservationStateError(
                            f"refusing to yield non-backfill reservation {y_id}"
                        )
                    y_released = explicit_owner_release(y_rec)
                    self._update_record(
                        conn,
                        y_released,
                        now_utc,
                        released_by=actor.principal,
                        release_reason="yielded_for_higher_priority_workload",
                    )
                    self._append_event(
                        conn,
                        reservation_id=y_id,
                        event_type="yield_released",
                        actor=actor,
                        occurred_at=now_utc,
                        from_state=y_rec.state,
                        to_state=LeaseState.RELEASED,
                        detail=f"yielded to {request.requester} ({request.workload_class.value})",
                    )
                yielded_ids = decision.yield_reservation_ids
            elif decision.decision not in (DecisionKind.PLACE, DecisionKind.REUSE_WARM):
                return AcquireResult(
                    acquired=False,
                    reservation=None,
                    decision=decision,
                )

            assert decision.recommended_host is not None
            new_id = reservation_id or (
                f"{'prot' if effective_kind == LeaseKind.PROTECTED else 'res'}-{uuid.uuid4().hex[:12]}"
            )
            eff_job_instance_id = (
                job_instance_id
                if job_instance_id is not None
                else (f"job-{uuid.uuid4().hex}" if effective_kind == LeaseKind.PROTECTED else None)
            )
            is_warm_reuse = decision.decision == DecisionKind.REUSE_WARM
            startup_until = (
                None
                if is_warm_reuse or startup_grace_seconds == 0
                else now_utc + timedelta(seconds=startup_grace_seconds)
            )
            recorded_vram_gib = 0.0 if is_warm_reuse else float(request.est_vram_gib)

            record = ReservationRecord(
                reservation_id=new_id,
                host_id=decision.recommended_host,
                kind=effective_kind,
                state=LeaseState.ACTIVE,
                requester=request.requester,
                workload_class=request.workload_class,
                est_vram_gib=recorded_vram_gib,
                requires_exclusive_gpu=request.requires_exclusive_gpu,
                created_at=now_utc,
                lease_expires_at=now_utc + timedelta(seconds=lease_ttl_seconds),
                startup_grace_until=startup_until,
                job_instance_id=eff_job_instance_id,
                anchor_process_name=anchor_process_name,
                anchor_service_unit=anchor_service_unit,
                anchor_pids=tuple(anchor_pids),
                anchor_supervisor_pids=tuple(anchor_supervisor_pids),
                estimated_available_at=(
                    ensure_utc(estimated_available_at)
                    if estimated_available_at is not None
                    else None
                ),
                eta_source=eta_source,
                exit_first_observed_at=None,
                exit_grace_seconds=exit_grace_seconds,
                max_exit_evidence_age_seconds=max_exit_evidence_age_seconds,
                reason=reason or decision.reason,
            )
            self._insert_record(conn, record, now_utc)
            self._append_event(
                conn,
                reservation_id=record.reservation_id,
                event_type="acquired",
                actor=actor,
                occurred_at=now_utc,
                from_state=None,
                to_state=LeaseState.ACTIVE,
                detail=(
                    f"host={record.host_id} kind={record.kind.value} "
                    f"decision={decision.decision.value} est_vram_gib={record.est_vram_gib}"
                ),
            )
            return AcquireResult(
                acquired=True,
                reservation=record,
                decision=decision,
                yielded_reservation_ids=yielded_ids,
            )

    def renew(
        self,
        actor: Actor,
        reservation_id: str,
        now: datetime,
        *,
        lease_ttl_seconds: int = 900,
        estimated_available_at: Any = _UNSET,
        eta_source: Any = _UNSET,
        anchor_pids: Any = _UNSET,
        anchor_supervisor_pids: Any = _UNSET,
        anchor_process_name: Any = _UNSET,
        anchor_service_unit: Any = _UNSET,
    ) -> ReservationRecord:
        """Atomically renew a reservation heartbeat, optional credible ETA, or anchors."""
        if actor.role == ActorRole.READ_ONLY:
            raise AuthorizationError("read_only actor cannot renew reservations")
        if lease_ttl_seconds <= 0:
            raise ValueError("lease_ttl_seconds must be > 0")

        now_utc = ensure_utc(now)
        expired_error = False

        with self._write_transaction() as conn:
            row = conn.execute(
                "SELECT * FROM reservations WHERE reservation_id = ?;",
                (reservation_id,),
            ).fetchone()
            if row is None:
                raise ReservationNotFoundError(f"reservation not found: {reservation_id}")
            rec = self._row_to_record(row)

            if actor.role != ActorRole.OWNER and actor.principal != rec.requester:
                raise AuthorizationError(
                    f"principal {actor.principal!r} cannot renew reservation owned by {rec.requester!r}"
                )

            if rec.state in (LeaseState.RELEASED, LeaseState.EXPIRED):
                raise ReservationStateError(
                    f"cannot renew reservation {reservation_id} in terminal state {rec.state.value}"
                )

            if rec.kind == LeaseKind.ORDINARY and now_utc >= ensure_utc(rec.lease_expires_at):
                expired = replace(rec, state=LeaseState.EXPIRED, exit_first_observed_at=None)
                self._update_record(
                    conn,
                    expired,
                    now_utc,
                    release_reason="ordinary_lease_expired_before_renewal",
                )
                self._append_event(
                    conn,
                    reservation_id=rec.reservation_id,
                    event_type="expired",
                    actor=actor,
                    occurred_at=now_utc,
                    from_state=rec.state,
                    to_state=LeaseState.EXPIRED,
                    detail="ordinary_lease_expired_before_renewal",
                )
                expired_error = True
            else:
                next_state = (
                    LeaseState.ACTIVE
                    if rec.kind == LeaseKind.PROTECTED
                    and rec.state == LeaseState.PROTECTED_UNRENEWED
                    else rec.state
                )
                new_eta = (
                    rec.estimated_available_at
                    if estimated_available_at is _UNSET
                    else (
                        ensure_utc(estimated_available_at)
                        if estimated_available_at is not None
                        else None
                    )
                )
                new_eta_source = (
                    rec.eta_source if eta_source is _UNSET else EtaSource(eta_source)
                )
                new_pids = (
                    rec.anchor_pids
                    if anchor_pids is _UNSET
                    else tuple(int(p) for p in anchor_pids)
                )
                new_sup_pids = (
                    rec.anchor_supervisor_pids
                    if anchor_supervisor_pids is _UNSET
                    else tuple(int(p) for p in anchor_supervisor_pids)
                )
                new_proc_name = (
                    rec.anchor_process_name
                    if anchor_process_name is _UNSET
                    else anchor_process_name
                )
                new_unit = (
                    rec.anchor_service_unit
                    if anchor_service_unit is _UNSET
                    else anchor_service_unit
                )

                updated = replace(
                    rec,
                    state=next_state,
                    lease_expires_at=now_utc + timedelta(seconds=lease_ttl_seconds),
                    estimated_available_at=new_eta,
                    eta_source=new_eta_source,
                    anchor_pids=new_pids,
                    anchor_supervisor_pids=new_sup_pids,
                    anchor_process_name=new_proc_name,
                    anchor_service_unit=new_unit,
                )
                self._update_record(conn, updated, now_utc)
                self._append_event(
                    conn,
                    reservation_id=rec.reservation_id,
                    event_type="renewed",
                    actor=actor,
                    occurred_at=now_utc,
                    from_state=rec.state,
                    to_state=updated.state,
                    detail=f"lease_expires_at={iso_utc(updated.lease_expires_at)}",
                )
                return updated

        if expired_error:
            raise ReservationStateError(
                f"ordinary lease {reservation_id} expired before renewal"
            )
        raise AssertionError("unreachable")

    def release(
        self,
        actor: Actor,
        reservation_id: str,
        now: datetime,
        *,
        reason: str = "",
    ) -> ReservationRecord:
        """Atomically release a reservation with strict role & ownership enforcement.

        - `PROTECTED` reservations can ONLY be explicitly released by `ActorRole.OWNER`.
        - `ORDINARY` leases can be released by their owning `LEASE_HOLDER` or by `OWNER`.
        - `READ_ONLY` actors are always rejected.
        """
        if actor.role == ActorRole.READ_ONLY:
            raise AuthorizationError("read_only actor cannot release reservations")

        now_utc = ensure_utc(now)
        with self._write_transaction() as conn:
            row = conn.execute(
                "SELECT * FROM reservations WHERE reservation_id = ?;",
                (reservation_id,),
            ).fetchone()
            if row is None:
                raise ReservationNotFoundError(f"reservation not found: {reservation_id}")
            rec = self._row_to_record(row)

            if rec.kind == LeaseKind.PROTECTED:
                if actor.role != ActorRole.OWNER:
                    raise AuthorizationError(
                        "only owner role may explicitly release a protected reservation"
                    )
            else:
                if actor.role != ActorRole.OWNER and actor.principal != rec.requester:
                    raise AuthorizationError(
                        f"principal {actor.principal!r} cannot release ordinary lease owned by {rec.requester!r}"
                    )

            if rec.state in (LeaseState.RELEASED, LeaseState.EXPIRED):
                return rec

            released = explicit_owner_release(rec)
            is_override = actor.role == ActorRole.OWNER and (
                rec.kind == LeaseKind.PROTECTED or actor.principal != rec.requester
            )
            ev_type = "owner_override_released" if is_override else "released"
            eff_reason = reason or (
                "explicit_owner_release" if is_override else "holder_release"
            )
            self._update_record(
                conn,
                released,
                now_utc,
                released_by=actor.principal,
                release_reason=eff_reason,
            )
            self._append_event(
                conn,
                reservation_id=rec.reservation_id,
                event_type=ev_type,
                actor=actor,
                occurred_at=now_utc,
                from_state=rec.state,
                to_state=LeaseState.RELEASED,
                detail=eff_reason,
            )
            return released

    def owner_override_release(
        self,
        actor: Actor,
        reservation_id: str,
        now: datetime,
        *,
        reason: str,
    ) -> ReservationRecord:
        """Owner-only explicit override release requiring an audit reason."""
        if actor.role != ActorRole.OWNER:
            raise AuthorizationError("owner_override_release requires owner role")
        if not reason or not reason.strip():
            raise ValueError("owner_override_release requires a non-empty reason")
        return self.release(actor, reservation_id, now, reason=reason.strip())
