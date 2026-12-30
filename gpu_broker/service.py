"""Server-side GPU Broker service wiring SQLite ledger, telemetry, and role filtering (Slice 3).

Security & trust boundary enforced here:
- Caller identity (`Actor`) is accepted ONLY from trusted server/transport context.
- Current time comes ONLY from the server-side UTC clock.
- Host telemetry and job observations come ONLY from the server-side `FleetTelemetryCollector`.
- Returned payloads are filtered strictly according to `Actor.role` and reservation ownership.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from .backfill import evaluate_backfill_coordination, evaluate_backfill_pool
from .contracts import format_shadow_cauldron_response
from .lifecycle import credible_eta_for, evaluate_reservation
from .models import (
    Actor,
    ActorRole,
    EtaSource,
    HostSnapshot,
    LeaseKind,
    PlacementRequest,
    ReservationRecord,
    WorkloadClass,
    ensure_utc,
    iso_utc,
)
from .scheduler import SchedulerConfig
from .store import AuthorizationError, BrokerStore
from .telemetry import FleetTelemetryCollector, HostTelemetryDiagnostic

_UNSET = object()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def serialize_reservation_for_actor(
    record: ReservationRecord,
    actor: Actor,
    now_utc: datetime,
    *,
    effective_state: str | None = None,
    is_blocking: bool | None = None,
    transition_note: str | None = None,
) -> dict[str, Any]:
    """Serialize a reservation with strict role- and ownership-based field filtering.

    Never exposes `lease_expires_at`, raw PIDs, `job_instance_id`, or private
    reasons to `READ_ONLY` callers or to other `LEASE_HOLDER` principals.
    """
    cred_eta = credible_eta_for(record, now_utc)
    state_value = effective_state or record.state.value

    if actor.role == ActorRole.OWNER:
        payload: dict[str, Any] = {
            "reservation_id": record.reservation_id,
            "host_id": record.host_id,
            "kind": record.kind.value,
            "state": state_value,
            "stored_state": record.state.value,
            "requester": record.requester,
            "workload_class": record.workload_class.value,
            "est_vram_gib": round(record.est_vram_gib, 2),
            "requires_exclusive_gpu": record.requires_exclusive_gpu,
            "created_at": iso_utc(record.created_at),
            "lease_expires_at": iso_utc(record.lease_expires_at),
            "startup_grace_until": iso_utc(record.startup_grace_until),
            "job_instance_id": record.job_instance_id,
            "anchor_process_name": record.anchor_process_name,
            "anchor_service_unit": record.anchor_service_unit,
            "anchor_pids": list(record.anchor_pids),
            "anchor_supervisor_pids": list(record.anchor_supervisor_pids),
            "credible_eta": cred_eta.to_dict(),
            "exit_first_observed_at": iso_utc(record.exit_first_observed_at),
            "exit_grace_seconds": record.exit_grace_seconds,
            "max_exit_evidence_age_seconds": record.max_exit_evidence_age_seconds,
            "reason": record.reason,
        }
        if is_blocking is not None:
            payload["is_blocking"] = is_blocking
        if transition_note is not None:
            payload["transition_note"] = transition_note
        return payload

    is_self = actor.role == ActorRole.LEASE_HOLDER and actor.principal == record.requester
    if is_self:
        payload = {
            "reservation_id": record.reservation_id,
            "host_id": record.host_id,
            "kind": record.kind.value,
            "state": state_value,
            "requester": record.requester,
            "workload_class": record.workload_class.value,
            "est_vram_gib": round(record.est_vram_gib, 2),
            "requires_exclusive_gpu": record.requires_exclusive_gpu,
            "created_at": iso_utc(record.created_at),
            "lease_expires_at": iso_utc(record.lease_expires_at),
            "startup_grace_until": iso_utc(record.startup_grace_until),
            "anchor_process_name": record.anchor_process_name,
            "anchor_service_unit": record.anchor_service_unit,
            "anchor_pids": list(record.anchor_pids),
            "credible_eta": cred_eta.to_dict(),
            "reason": record.reason,
        }
        if is_blocking is not None:
            payload["is_blocking"] = is_blocking
        return payload

    # Redacted public operational view (READ_ONLY or another LEASE_HOLDER).
    payload = {
        "reservation_id": record.reservation_id,
        "host_id": record.host_id,
        "kind": record.kind.value,
        "state": state_value,
        "workload_class": record.workload_class.value,
        "est_vram_gib": round(record.est_vram_gib, 2),
        "requires_exclusive_gpu": record.requires_exclusive_gpu,
        "credible_eta": cred_eta.to_dict(),
    }
    if is_blocking is not None:
        payload["is_blocking"] = is_blocking
    return payload


def serialize_host_for_actor(
    snapshot: HostSnapshot,
    diagnostic: HostTelemetryDiagnostic | None,
    actor: Actor,
    active_reservations: list[ReservationRecord],
) -> dict[str, Any]:
    """Serialize a host telemetry snapshot with safe role-based filtering."""
    protected_services = sorted(
        {
            p.service_unit
            for p in snapshot.gpu_processes
            if p.protected_service and p.service_unit
        }
    )
    observed_gpu_vram_gib = round(
        sum(p.vram_mib for p in snapshot.gpu_processes) / 1024.0, 2
    )

    def _matches_any(pid: int, name: str, unit: str | None) -> bool:
        for r in active_reservations:
            if r.anchor_pids and pid in r.anchor_pids:
                return True
            if r.anchor_service_unit and unit == r.anchor_service_unit:
                return True
            if r.anchor_process_name and name == r.anchor_process_name:
                return True
        return False

    unmanaged_human_gpu = any(
        not p.protected_service
        and (p.owner_initiated or not _matches_any(p.pid, p.name, p.service_unit))
        for p in snapshot.gpu_processes
    )
    non_backfill_unmanaged_gpu = any(
        not p.protected_service
        and p.worker_class != "in_frame_backfill"
        and (p.owner_initiated or not _matches_any(p.pid, p.name, p.service_unit))
        for p in snapshot.gpu_processes
    )
    bf_workers = [w for w in snapshot.observed_workers if w.worker_class == "in_frame_backfill"]
    bf_gpu = [p for p in snapshot.gpu_processes if p.worker_class == "in_frame_backfill"]
    bf_summary: dict[str, Any] = {
        "worker_count": len(bf_workers),
        "roles": sorted({w.worker_role for w in bf_workers}),
        "active_on_gpu": bool(bf_gpu) or any(w.active_on_gpu for w in bf_workers),
        "gpu_vram_gib": round(sum(p.vram_mib for p in bf_gpu) / 1024.0, 2),
        "gpu_lock_held": any(w.gpu_lock_held for w in bf_workers),
    }

    host_payload: dict[str, Any] = {
        "host_id": snapshot.host_id,
        "os": snapshot.os,
        "gpu_model": snapshot.gpu_model,
        "total_vram_gib": round(snapshot.total_vram_gib, 2),
        "free_vram_gib": (
            round(snapshot.free_vram_gib, 2)
            if snapshot.free_vram_gib is not None
            else None
        ),
        "mem_available_gib": (
            round(snapshot.mem_available_gib, 2)
            if snapshot.mem_available_gib is not None
            else None
        ),
        "disk_free_gib": (
            round(snapshot.disk_free_gib, 2)
            if snapshot.disk_free_gib is not None
            else None
        ),
        "disk_used_pct": (
            round(snapshot.disk_used_pct, 2)
            if snapshot.disk_used_pct is not None
            else None
        ),
        "telemetry_confidence": snapshot.telemetry_confidence.value,
        "observed_at": iso_utc(snapshot.observed_at),
        "runtimes": sorted(snapshot.runtimes),
        "cached_models": sorted(snapshot.cached_models),
        "warm_models": sorted(snapshot.warm_models),
        "warm_endpoints": dict(snapshot.warm_endpoints),
        "active_locks": sorted(snapshot.active_locks),
        "shadow_guard_mode": snapshot.shadow_guard_mode.value,
        "allow_automatic_spillover": snapshot.allow_automatic_spillover,
        "is_workstation": snapshot.is_workstation,
        "human_desktop_active": snapshot.human_desktop_active,
        "unified_memory": snapshot.unified_memory,
        "max_usable_vram_gib": snapshot.max_usable_vram_gib,
        "min_disk_free_gib": snapshot.min_disk_free_gib,
        "active_gpu_process_count": len(snapshot.gpu_processes),
        "observed_gpu_vram_gib": observed_gpu_vram_gib,
        "protected_services_active": protected_services,
        "unmanaged_human_gpu_active": unmanaged_human_gpu,
        "non_backfill_unmanaged_gpu_active": non_backfill_unmanaged_gpu,
        "in_frame_backfill": bf_summary,
        "active_reservation_count": len(active_reservations),
    }

    if actor.role == ActorRole.OWNER:
        host_payload["desktop_vram_gib"] = round(snapshot.desktop_vram_gib, 2)
        host_payload["allowed_co_resident_services"] = sorted(
            snapshot.allowed_co_resident_services
        )
        host_payload["shadow_min_mem_available_gib"] = (
            snapshot.shadow_min_mem_available_gib
        )
        host_payload["gpu_processes"] = [
            {
                "pid": p.pid,
                "name": p.name,
                "vram_mib": round(p.vram_mib, 2),
                "service_unit": p.service_unit,
                "owner_initiated": p.owner_initiated,
                "protected_service": p.protected_service,
                "worker_class": p.worker_class,
            }
            for p in snapshot.gpu_processes
        ]
        host_payload["observed_workers"] = [
            {
                "worker_family": w.worker_family,
                "worker_class": w.worker_class,
                "worker_role": w.worker_role,
                "pid": w.pid,
                "yieldable": w.yieldable,
                "active_on_gpu": w.active_on_gpu,
                "gpu_vram_mib": round(w.gpu_vram_mib, 2),
                "gpu_lock_held": w.gpu_lock_held,
            }
            for w in snapshot.observed_workers
        ]
        host_payload["job_observations"] = [
            {
                "job_instance_id": o.job_instance_id,
                "reservation_id": o.reservation_id,
                "service_unit": o.service_unit,
                "state": o.state.value,
                "source": o.source.value,
                "confidence": o.confidence.value,
                "trustworthy": o.trustworthy,
                "supervisor_alive": o.supervisor_alive,
                "exit_code": o.exit_code,
                "observed_at": iso_utc(o.observed_at),
                "exited_at": iso_utc(o.exited_at),
            }
            for o in snapshot.job_observations
        ]
        if diagnostic is not None:
            host_payload["telemetry_diagnostic"] = diagnostic.to_dict()
    else:
        if diagnostic is not None:
            host_payload["telemetry_diagnostic"] = {
                "confidence": diagnostic.confidence.value,
                "observed_at": iso_utc(diagnostic.observed_at),
                "staleness_seconds": (
                    round(diagnostic.staleness_seconds, 2)
                    if diagnostic.staleness_seconds is not None
                    else None
                ),
                "timed_out": diagnostic.timed_out,
                "warning_count": len(diagnostic.warnings),
                "error_count": len(diagnostic.errors),
            }

    return host_payload


class BrokerService:
    """Server-side facade coordinating `BrokerStore`, `FleetTelemetryCollector`, and clock."""

    def __init__(
        self,
        store: BrokerStore,
        telemetry: FleetTelemetryCollector,
        *,
        clock: Callable[[], datetime] | None = None,
        scheduler_config: SchedulerConfig | None = None,
    ) -> None:
        self._store = store
        self._telemetry = telemetry
        self._clock = clock or _utc_now
        self._scheduler_config = scheduler_config or SchedulerConfig()

    def now(self) -> datetime:
        return ensure_utc(self._clock())

    # ------------------------------------------------------------------
    # Read-only operations (`READ_ONLY`, `LEASE_HOLDER`, `OWNER`)
    # ------------------------------------------------------------------

    def fleet_status(
        self,
        actor: Actor,
        *,
        host_id: str | None = None,
    ) -> dict[str, Any]:
        """Return strictly read-only fleet status (no DB mutation) filtered by actor role."""
        now_utc = self.now()
        report = self._telemetry.collect(now_utc)
        snap_map = report.snapshot_map()
        stored_active = self._store.list_reservations(include_inactive=False)

        # Evaluate effective state in memory without mutating SQLite.
        effective_by_host: dict[str, list[ReservationRecord]] = {}
        serialized_reservations: list[dict[str, Any]] = []
        for rec in stored_active:
            if host_id is not None and rec.host_id != host_id:
                continue
            eff = evaluate_reservation(rec, snap_map.get(rec.host_id), now_utc)
            if eff.is_blocking:
                effective_by_host.setdefault(rec.host_id, []).append(eff.record)
            serialized_reservations.append(
                serialize_reservation_for_actor(
                    rec,
                    actor,
                    now_utc,
                    effective_state=eff.record.state.value,
                    is_blocking=eff.is_blocking,
                    transition_note=eff.transition_note,
                )
            )

        hosts_out: list[dict[str, Any]] = []
        for snap in report.snapshots:
            if host_id is not None and snap.host_id != host_id:
                continue
            hosts_out.append(
                serialize_host_for_actor(
                    snap,
                    report.diagnostics.get(snap.host_id),
                    actor,
                    effective_by_host.get(snap.host_id, []),
                )
            )

        return {
            "collected_at": iso_utc(report.collected_at),
            "hosts": hosts_out,
            "reservations": serialized_reservations,
        }

    def advise_placement(
        self,
        actor: Actor,
        request: PlacementRequest,
        *,
        response_format: str = "standard",
    ) -> dict[str, Any]:
        """Evaluate read-only placement advice using server-side clock and telemetry."""
        if response_format not in ("standard", "shadow_cauldron"):
            raise ValueError(f"unsupported response_format: {response_format!r}")

        now_utc = self.now()
        report = self._telemetry.collect(now_utc)
        decision = self._store.evaluate(
            request,
            report.snapshots,
            now_utc,
            config=self._scheduler_config,
        )
        if response_format == "shadow_cauldron":
            return format_shadow_cauldron_response(decision)
        return decision.to_dict()

    def backfill_coordination(
        self,
        actor: Actor,
        *,
        host_id: str,
        worker_family: str = "in_frame",
    ) -> dict[str, Any]:
        now_utc = self.now()
        report = self._telemetry.collect(now_utc)
        snap = report.snapshot_map().get(host_id)
        if snap is None:
            raise ValueError(f"unknown host_id: {host_id!r}")
        active = self._store.list_reservations(include_inactive=False, host_id=host_id)
        active_preempt_holds = 0
        if host_id:
            try:
                now_iso = iso_utc(now_utc)
                row = self._store._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM preemption_holds "
                    "WHERE host_id = ? AND state = 'active' AND expires_at > ?;",
                    (host_id, now_iso),
                ).fetchone()
                if row is not None:
                    active_preempt_holds = int(row["cnt"])
            except Exception:
                active_preempt_holds = 0
        return evaluate_backfill_coordination(
            actor=actor,
            snapshot=snap,
            active_reservations=active,
            collected_at=report.collected_at,
            now_utc=now_utc,
            worker_family=worker_family,
            active_preemption_hold_count=active_preempt_holds,
        )

    def backfill_pool(
        self,
        actor: Actor,
        *,
        worker_family: str = "in_frame",
    ) -> dict[str, Any]:
        """Discover all policy-eligible backfill hosts and live coordination state."""
        now_utc = self.now()
        report = self._telemetry.collect(now_utc)
        active = self._store.list_reservations(include_inactive=False)
        holds_by_host: dict[str, int] = {}
        try:
            now_iso = iso_utc(now_utc)
            rows = self._store._conn.execute(
                "SELECT host_id, COUNT(*) AS cnt FROM preemption_holds "
                "WHERE state = 'active' AND expires_at > ? GROUP BY host_id;",
                (now_iso,),
            ).fetchall()
            for row in rows:
                holds_by_host[str(row["host_id"])] = int(row["cnt"])
        except Exception:
            holds_by_host = {}
        return evaluate_backfill_pool(
            actor=actor,
            snapshots=report.snapshots,
            active_reservations=active,
            active_preemption_holds_by_host=holds_by_host,
            collected_at=report.collected_at,
            now_utc=now_utc,
            worker_family=worker_family,
        )

    def list_reservations(
        self,
        actor: Actor,
        *,
        include_inactive: bool = False,
        host_id: str | None = None,
    ) -> dict[str, Any]:
        """List reservations with strict role- and ownership-based filtering."""
        now_utc = self.now()
        records = self._store.list_reservations(
            include_inactive=include_inactive,
            host_id=host_id,
        )
        return {
            "evaluated_at": iso_utc(now_utc),
            "reservations": [
                serialize_reservation_for_actor(rec, actor, now_utc)
                for rec in records
            ],
        }

    # ------------------------------------------------------------------
    # Ordinary lease mutations (`LEASE_HOLDER`, `OWNER`)
    # ------------------------------------------------------------------

    def acquire_lease(
        self,
        actor: Actor,
        request: PlacementRequest,
        *,
        lease_ttl_seconds: int = 900,
        startup_grace_seconds: int = 120,
        anchor_process_name: str | None = None,
        anchor_service_unit: str | None = None,
        anchor_pids: tuple[int, ...] = (),
        estimated_available_at: datetime | None = None,
        eta_source: EtaSource = EtaSource.UNKNOWN,
        reason: str = "",
        confirm_yield_backfill: bool = False,
    ) -> dict[str, Any]:
        """Atomically acquire an ordinary soft lease (`LEASE_HOLDER` or `OWNER`)."""
        if actor.role == ActorRole.READ_ONLY:
            raise AuthorizationError("read_only actor cannot acquire leases")
        if request.workload_class == WorkloadClass.PROTECTED_NON_PREEMPTIBLE:
            raise AuthorizationError(
                "protected_non_preemptible reservations require owner tool gpu_acquire_protected_run"
            )

        now_utc = self.now()
        report = self._telemetry.collect(now_utc)
        result = self._store.acquire(
            actor,
            request,
            report.snapshots,
            now_utc,
            kind=LeaseKind.ORDINARY,
            lease_ttl_seconds=lease_ttl_seconds,
            startup_grace_seconds=startup_grace_seconds,
            anchor_process_name=anchor_process_name,
            anchor_service_unit=anchor_service_unit,
            anchor_pids=anchor_pids,
            estimated_available_at=estimated_available_at,
            eta_source=eta_source,
            reason=reason,
            confirm_yield_backfill=confirm_yield_backfill,
            config=self._scheduler_config,
        )
        return {
            "acquired": result.acquired,
            "reservation": (
                serialize_reservation_for_actor(result.reservation, actor, now_utc)
                if result.reservation is not None
                else None
            ),
            "decision": result.decision.to_dict(),
            "yielded_reservation_ids": list(result.yielded_reservation_ids),
        }

    def renew_lease(
        self,
        actor: Actor,
        reservation_id: str,
        *,
        lease_ttl_seconds: int = 900,
        estimated_available_at: Any = _UNSET,
        eta_source: Any = _UNSET,
        anchor_pids: Any = _UNSET,
        anchor_supervisor_pids: Any = _UNSET,
        anchor_process_name: Any = _UNSET,
        anchor_service_unit: Any = _UNSET,
    ) -> dict[str, Any]:
        """Renew an active reservation heartbeat, optional credible ETA, or anchors."""
        if actor.role == ActorRole.READ_ONLY:
            raise AuthorizationError("read_only actor cannot renew reservations")
        now_utc = self.now()
        renew_kwargs: dict[str, Any] = {"lease_ttl_seconds": lease_ttl_seconds}
        if estimated_available_at is not _UNSET:
            renew_kwargs["estimated_available_at"] = estimated_available_at
        if eta_source is not _UNSET:
            renew_kwargs["eta_source"] = eta_source
        if anchor_pids is not _UNSET:
            renew_kwargs["anchor_pids"] = anchor_pids
        if anchor_supervisor_pids is not _UNSET:
            renew_kwargs["anchor_supervisor_pids"] = anchor_supervisor_pids
        if anchor_process_name is not _UNSET:
            renew_kwargs["anchor_process_name"] = anchor_process_name
        if anchor_service_unit is not _UNSET:
            renew_kwargs["anchor_service_unit"] = anchor_service_unit

        updated = self._store.renew(
            actor,
            reservation_id,
            now_utc,
            **renew_kwargs,
        )
        return {
            "renewed": True,
            "reservation": serialize_reservation_for_actor(updated, actor, now_utc),
        }

    def release_lease(
        self,
        actor: Actor,
        reservation_id: str,
        *,
        reason: str = "",
    ) -> dict[str, Any]:
        """Release an ordinary lease (self or owner) or protected run (owner only)."""
        if actor.role == ActorRole.READ_ONLY:
            raise AuthorizationError("read_only actor cannot release reservations")
        now_utc = self.now()
        released = self._store.release(
            actor,
            reservation_id,
            now_utc,
            reason=reason,
        )
        return {
            "released": True,
            "reservation": serialize_reservation_for_actor(released, actor, now_utc),
        }

    # ------------------------------------------------------------------
    # Owner-only operations (`OWNER`)
    # ------------------------------------------------------------------

    def acquire_protected_run(
        self,
        actor: Actor,
        request: PlacementRequest,
        *,
        lease_ttl_seconds: int = 1800,
        startup_grace_seconds: int = 180,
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
        confirm_yield_backfill: bool = False,
    ) -> dict[str, Any]:
        """Atomically acquire a `PROTECTED` non-preemptible run (`OWNER` only)."""
        if actor.role != ActorRole.OWNER:
            raise AuthorizationError(
                "only owner role may acquire protected non-preemptible runs"
            )
        now_utc = self.now()
        report = self._telemetry.collect(now_utc)
        result = self._store.acquire(
            actor,
            request,
            report.snapshots,
            now_utc,
            kind=LeaseKind.PROTECTED,
            lease_ttl_seconds=lease_ttl_seconds,
            startup_grace_seconds=startup_grace_seconds,
            job_instance_id=job_instance_id,
            anchor_process_name=anchor_process_name,
            anchor_service_unit=anchor_service_unit,
            anchor_pids=anchor_pids,
            anchor_supervisor_pids=anchor_supervisor_pids,
            estimated_available_at=estimated_available_at,
            eta_source=eta_source,
            exit_grace_seconds=exit_grace_seconds,
            max_exit_evidence_age_seconds=max_exit_evidence_age_seconds,
            reason=reason,
            confirm_yield_backfill=confirm_yield_backfill,
            config=self._scheduler_config,
        )
        return {
            "acquired": result.acquired,
            "reservation": (
                serialize_reservation_for_actor(result.reservation, actor, now_utc)
                if result.reservation is not None
                else None
            ),
            "decision": result.decision.to_dict(),
            "yielded_reservation_ids": list(result.yielded_reservation_ids),
        }

    def owner_override_release(
        self,
        actor: Actor,
        reservation_id: str,
        *,
        reason: str,
    ) -> dict[str, Any]:
        """Owner-only explicit override release requiring a non-empty audit reason."""
        if actor.role != ActorRole.OWNER:
            raise AuthorizationError("owner_override_release requires owner role")
        now_utc = self.now()
        released = self._store.owner_override_release(
            actor,
            reservation_id,
            now_utc,
            reason=reason,
        )
        return {
            "released": True,
            "override": True,
            "reservation": serialize_reservation_for_actor(released, actor, now_utc),
        }

    def reconcile_fleet(self, actor: Actor) -> dict[str, Any]:
        """Owner-only reconciliation persisting lifecycle transitions against fresh telemetry."""
        if actor.role != ActorRole.OWNER:
            raise AuthorizationError("reconcile_fleet requires owner role")
        now_utc = self.now()
        report = self._telemetry.collect(now_utc)
        reconciled = self._store.reconcile(report.snapshots, now_utc, actor=actor)
        return {
            "reconciled_at": iso_utc(now_utc),
            "reconciled_count": len(reconciled),
            "reservations": [
                serialize_reservation_for_actor(
                    eff.record,
                    actor,
                    now_utc,
                    effective_state=eff.record.state.value,
                    is_blocking=eff.is_blocking,
                    transition_note=eff.transition_note,
                )
                for eff in reconciled
            ],
            "telemetry_diagnostics": {
                hid: diag.to_dict() for hid, diag in report.diagnostics.items()
            },
        }

    def list_events(
        self,
        actor: Actor,
        *,
        reservation_id: str | None = None,
    ) -> dict[str, Any]:
        """Owner-only audit log inspection."""
        if actor.role != ActorRole.OWNER:
            raise AuthorizationError("list_events requires owner role")
        events = self._store.list_events(reservation_id=reservation_id)
        return {
            "events": events,
            "count": len(events),
        }
