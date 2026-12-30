"""Host-scoped read-only coordination pathway for yieldable backfill workers.

Design invariants:
- Strictly READ-ONLY: evaluates live host telemetry + SQLite ledger without
  mutating reservations or signaling any worker process.
- Separates protected services (e.g. Telltale `prose-detector.service`),
  non-backfill / interactive GPU processes (e.g. Marc's jobs, Shadow Cauldron),
  and yieldable backfill workers (e.g. In Frame under `~/inframe-worker`).
- NEVER treats a ledger yield or lease release as proof of GPU release:
  `gpu_actually_clear_of_backfill` is true ONLY when fresh live telemetry
  confirms zero backfill GPU processes AND zero backfill `gpu.lock` holders.
- Fails closed whenever telemetry is not `fresh`.
- Privacy-minimal: omits raw PIDs for `READ_ONLY` and `LEASE_HOLDER` callers.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable

from .lifecycle import evaluate_reservation
from .models import (
    Actor,
    ActorRole,
    HostSnapshot,
    ReservationRecord,
    TelemetryConfidence,
    WorkloadClass,
    iso_utc,
)

BACKFILL_COORDINATION_SCHEMA_VERSION = "gpu-broker.backfill-coordination.v1"
BACKFILL_POOL_SCHEMA_VERSION = "gpu-broker.backfill-pool.v1"


def evaluate_backfill_coordination(
    *,
    actor: Actor,
    snapshot: HostSnapshot,
    active_reservations: Iterable[ReservationRecord],
    collected_at: datetime,
    now_utc: datetime,
    worker_family: str = "in_frame",
    active_preemption_hold_count: int = 0,
) -> dict[str, Any]:
    """Compute host-scoped yield/resume coordination guidance from live telemetry + ledger."""
    if worker_family != "in_frame":
        raise ValueError(f"unsupported worker_family: {worker_family!r}")

    host_id = snapshot.host_id
    higher_priority_classes: set[str] = set()
    backfill_states: list[str] = []
    for rec in active_reservations:
        if rec.host_id != host_id:
            continue
        eff = evaluate_reservation(rec, snapshot, now_utc)
        if not eff.is_blocking:
            continue
        if rec.workload_class == WorkloadClass.YIELDABLE_BACKFILL:
            backfill_states.append(eff.record.state.value)
        else:
            higher_priority_classes.add(rec.workload_class.value)

    protected_procs = [p for p in snapshot.gpu_processes if p.protected_service]
    backfill_procs = [
        p
        for p in snapshot.gpu_processes
        if not p.protected_service and p.worker_class == "in_frame_backfill"
    ]
    non_backfill_procs = [
        p
        for p in snapshot.gpu_processes
        if not p.protected_service and p.worker_class != "in_frame_backfill"
    ]
    backfill_workers = [
        w
        for w in snapshot.observed_workers
        if w.worker_family == worker_family and w.yieldable
    ]

    backfill_active_on_gpu = bool(backfill_procs) or any(
        w.active_on_gpu for w in backfill_workers
    )
    backfill_lock_held = any(w.gpu_lock_held for w in backfill_workers)
    backfill_vram_gib = round(
        sum(p.vram_mib for p in backfill_procs) / 1024.0, 2
    )
    non_backfill_vram_gib = round(
        sum(p.vram_mib for p in non_backfill_procs) / 1024.0, 2
    )
    protected_vram_gib = round(
        sum(p.vram_mib for p in protected_procs) / 1024.0, 2
    )

    is_fresh = snapshot.telemetry_confidence == TelemetryConfidence.FRESH
    gpu_actually_clear_of_backfill = (
        is_fresh and (not backfill_active_on_gpu) and (not backfill_lock_held)
    )

    reasons: list[str] = []
    if snapshot.os == "macos" or (
        snapshot.runtimes
        and "in-frame" not in snapshot.runtimes
        and "cuda" not in snapshot.runtimes
    ):
        reasons.append("backfill_not_permitted_by_host_policy")
    if not is_fresh:
        reasons.append(f"telemetry_{snapshot.telemetry_confidence.value}")
    if higher_priority_classes:
        for wc in sorted(higher_priority_classes):
            reasons.append(f"ledger_{wc}_reservation_active")
    if non_backfill_procs:
        reasons.append("non_backfill_gpu_process_active")
    if snapshot.human_desktop_active:
        reasons.append("human_desktop_active")
    if (
        snapshot.shadow_min_mem_available_gib is not None
        and snapshot.mem_available_gib is not None
        and snapshot.mem_available_gib < snapshot.shadow_min_mem_available_gib
    ):
        reasons.append("mem_available_below_guard_floor")
    if (
        snapshot.min_disk_free_gib > 0.0
        and snapshot.disk_free_gib is not None
        and snapshot.disk_free_gib < snapshot.min_disk_free_gib
    ):
        reasons.append("disk_free_below_floor")
    if ("comfyui-worker/gpu.lock" in snapshot.active_locks) and not backfill_lock_held:
        reasons.append("gpu_lock_held_by_non_backfill")
    fresh_hold_markers = [
        m for m in snapshot.observed_hold_markers if m.fresh_within_window
    ]
    if active_preemption_hold_count > 0 or fresh_hold_markers:
        reasons.append("ambrose_preemption_hold_active")

    # Co-resident warm vLLM endpoints (e.g. dyad vllm-qwen4 / vllm-inkling):
    # - Protected services (never yielded or signaled by backfill).
    # - Fail closed if any vLLM service is active on GPU without a fresh metrics probe.
    # - Yield/hold whenever any endpoint has running/waiting requests or is within cooldown.
    ep_by_service = {ep.service_name: ep for ep in snapshot.co_resident_endpoints}
    vllm_gpu_services = sorted(
        {
            p.service_unit
            for p in protected_procs
            if p.service_unit and p.service_unit.startswith("vllm-")
        }
    )
    vllm_metrics_unavailable = False
    vllm_active = False
    vllm_cooldown = False
    for svc in vllm_gpu_services:
        ep = ep_by_service.get(svc)
        if ep is None or not ep.probe_ok:
            vllm_metrics_unavailable = True
    for ep in snapshot.co_resident_endpoints:
        if not ep.probe_ok:
            vllm_metrics_unavailable = True
        elif ep.requests_running > 0 or ep.requests_waiting > 0:
            vllm_active = True
        elif ep.cooldown_active or (
            ep.last_activity_age_seconds is not None
            and -5.0 <= ep.last_activity_age_seconds < snapshot.co_resident_cooldown_seconds
        ):
            vllm_cooldown = True
    if vllm_metrics_unavailable:
        reasons.append("co_resident_vllm_metrics_unavailable")
    if vllm_active:
        reasons.append("co_resident_vllm_active")
    if vllm_cooldown:
        reasons.append("co_resident_vllm_cooldown")

    must_yield = bool(reasons)
    protected_unit_list = sorted(
        {p.service_unit for p in protected_procs if p.service_unit}
    )

    if not must_yield:
        recommended_action = "safe_to_run"
        safe_to_resume = True
        coordination_steps = [
            f"Host {host_id!r} telemetry is fresh with no higher-priority ledger demand or non-backfill GPU contention.",
            f"In Frame backfill on {host_id!r} may run or resume while respecting ~/.cache/comfyui-worker/gpu.lock and polling gpu_backfill_coordination(host_id={host_id!r}) before starting each episode.",
            f"Leave protected services ({', '.join(protected_unit_list) or 'none active'}) and all other hosts untouched.",
        ]
    elif backfill_active_on_gpu or backfill_lock_held:
        recommended_action = "yield_required"
        safe_to_resume = False
        coordination_steps = [
            f"Pause or drain ONLY the In Frame backfill worker on {host_id!r}; never signal other hosts, protected services, or non-backfill GPU processes.",
            "Do NOT treat a ledger yield or lease release as proof that the GPU is free.",
            f"Re-poll gpu_backfill_coordination(host_id={host_id!r}) until gpu_release_verification.gpu_actually_clear_of_backfill is true.",
        ]
    else:
        recommended_action = "hold_yield"
        safe_to_resume = False
        coordination_steps = [
            f"Keep ONLY the In Frame backfill worker on {host_id!r} paused; never affect other hosts, protected services, or non-backfill GPU jobs.",
            f"Re-poll gpu_backfill_coordination(host_id={host_id!r}) until recommended_action is 'safe_to_run' with fresh telemetry before resuming.",
        ]

    yieldable_payload: dict[str, Any] = {
        "worker_count": len(backfill_workers),
        "roles": sorted({w.worker_role for w in backfill_workers}),
        "active_on_gpu": backfill_active_on_gpu,
        "gpu_vram_gib": backfill_vram_gib,
        "gpu_lock_held": backfill_lock_held,
    }
    if actor.role == ActorRole.OWNER:
        yieldable_payload["pids"] = sorted(
            {w.pid for w in backfill_workers} | {p.pid for p in backfill_procs}
        )

    return {
        "schema_version": BACKFILL_COORDINATION_SCHEMA_VERSION,
        "collected_at": iso_utc(collected_at),
        "host_id": host_id,
        "worker_family": worker_family,
        "telemetry_confidence": snapshot.telemetry_confidence.value,
        "observed_at": iso_utc(snapshot.observed_at),
        "recommended_action": recommended_action,
        "safe_to_resume": safe_to_resume,
        "reasons": reasons,
        "host_headroom": {
            "mem_available_gib": (
                round(snapshot.mem_available_gib, 2)
                if snapshot.mem_available_gib is not None
                else None
            ),
            "free_vram_gib": (
                round(snapshot.free_vram_gib, 2)
                if snapshot.free_vram_gib is not None
                else None
            ),
            "disk_free_gib": (
                round(snapshot.disk_free_gib, 2)
                if snapshot.disk_free_gib is not None
                else None
            ),
            "min_mem_available_gib": snapshot.shadow_min_mem_available_gib,
            "min_disk_free_gib": snapshot.min_disk_free_gib,
        },
        "protected_services": {
            "units": protected_unit_list,
            "active_on_gpu": bool(protected_procs),
            "vram_gib": protected_vram_gib,
            "never_yield": True,
        },
        "co_resident_endpoints": [
            {
                "service_name": ep.service_name,
                "port": ep.port,
                "probe_ok": ep.probe_ok,
                "requests_running": ep.requests_running,
                "requests_waiting": ep.requests_waiting,
                "requests_total": ep.requests_total,
                "last_activity_age_seconds": (
                    round(ep.last_activity_age_seconds, 1)
                    if ep.last_activity_age_seconds is not None
                    else None
                ),
                "cooldown_active": bool(
                    ep.cooldown_active
                    or (
                        ep.last_activity_age_seconds is not None
                        and -5.0
                        <= ep.last_activity_age_seconds
                        < snapshot.co_resident_cooldown_seconds
                    )
                ),
                "model_name": ep.model_name,
            }
            for ep in snapshot.co_resident_endpoints
        ],
        "co_resident_cooldown_seconds": snapshot.co_resident_cooldown_seconds,
        "yieldable_backfill": yieldable_payload,
        "non_backfill_gpu_processes": {
            "active": bool(non_backfill_procs),
            "count": len(non_backfill_procs),
            "vram_gib": non_backfill_vram_gib,
            "never_yield": True,
        },
        "ledger_state": {
            "higher_priority_demand_active": bool(higher_priority_classes),
            "higher_priority_classes": sorted(higher_priority_classes),
            "backfill_reservation_states": sorted(backfill_states),
            "active_preemption_hold_count": int(active_preemption_hold_count),
            "fresh_host_hold_marker_count": len(fresh_hold_markers),
            "ledger_yield_is_not_gpu_release": True,
        },
        "gpu_release_verification": {
            "gpu_actually_clear_of_backfill": gpu_actually_clear_of_backfill,
            "verified_from_live_telemetry": is_fresh,
            "active_locks": sorted(snapshot.active_locks),
        },
        "scope_isolation_note": (
            f"Decision applies strictly to host_id={host_id!r}. Never pause or stop "
            "workers on other hosts, protected services (e.g. prose-detector.service), "
            "or non-backfill / interactive GPU jobs."
        ),
        "coordination_steps": coordination_steps,
    }


def _worker_profile_for_host(snapshot: HostSnapshot) -> str:
    if snapshot.os == "windows":
        return "windows_cuda_single"
    if snapshot.host_id == "dyad":
        return "linux_spark_pipeline"
    return "linux_spark_single"


def evaluate_backfill_pool(
    *,
    actor: Actor,
    snapshots: Iterable[HostSnapshot],
    active_reservations: Iterable[ReservationRecord],
    active_preemption_holds_by_host: dict[str, int],
    collected_at: datetime,
    now_utc: datetime,
    worker_family: str = "in_frame",
) -> dict[str, Any]:
    """Return broker-owned backfill eligibility & coordination across the entire fleet.

    Eligible hosts must explicitly advertise the `in-frame` runtime capability
    (e.g. `dyad`, `monad`, `ducasse`). Non-eligible hosts (e.g. `machen`, macOS/MLX)
    are excluded by policy and reported under `excluded_hosts`.
    """
    if worker_family != "in_frame":
        raise ValueError(f"unsupported worker_family: {worker_family!r}")

    res_list = list(active_reservations)
    eligible_hosts: list[dict[str, Any]] = []
    excluded_hosts: list[dict[str, Any]] = []
    ready_host_ids: list[str] = []

    for snap in snapshots:
        if "in-frame" not in snap.runtimes:
            excluded_hosts.append(
                {
                    "host_id": snap.host_id,
                    "os": snap.os,
                    "gpu_model": snap.gpu_model,
                    "eligible": False,
                    "excluded_reason": "host_backfill_policy",
                }
            )
            continue

        coord = evaluate_backfill_coordination(
            actor=actor,
            snapshot=snap,
            active_reservations=res_list,
            collected_at=collected_at,
            now_utc=now_utc,
            worker_family=worker_family,
            active_preemption_hold_count=int(
                active_preemption_holds_by_host.get(snap.host_id, 0)
            ),
        )
        entry = {
            "host_id": snap.host_id,
            "os": snap.os,
            "gpu_model": snap.gpu_model,
            "is_workstation": snap.is_workstation,
            "eligible": True,
            "worker_profile": _worker_profile_for_host(snap),
            "telemetry_confidence": coord["telemetry_confidence"],
            "recommended_action": coord["recommended_action"],
            "safe_to_resume": coord["safe_to_resume"],
            "reasons": coord["reasons"],
            "host_headroom": coord["host_headroom"],
            "gpu_release_verification": coord["gpu_release_verification"],
            "coordination": coord,
        }
        eligible_hosts.append(entry)
        if coord["recommended_action"] == "safe_to_run" and coord["safe_to_resume"]:
            ready_host_ids.append(snap.host_id)

    # Prefer dedicated compute nodes over interactive workstations when ordering ready hosts.
    eligible_hosts.sort(key=lambda h: (bool(h["is_workstation"]), h["host_id"]))
    ready_order = [
        h["host_id"]
        for h in eligible_hosts
        if h["host_id"] in ready_host_ids
    ]

    return {
        "schema_version": BACKFILL_POOL_SCHEMA_VERSION,
        "collected_at": iso_utc(collected_at),
        "worker_family": worker_family,
        "ready_host_ids": ready_order,
        "eligible_hosts": eligible_hosts,
        "excluded_hosts": excluded_hosts,
    }
