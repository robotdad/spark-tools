"""Capability-based GPU scheduling and availability engine (Slice 1, offline)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from .lifecycle import (
    EffectiveReservation,
    evaluate_reservation,
    unmaterialized_vram_gib,
)
from .models import (
    AvailabilityEstimate,
    DecisionKind,
    EtaSource,
    GpuProcess,
    GuardMode,
    HostEvaluation,
    HostSnapshot,
    LeaseKind,
    PlacementDecision,
    PlacementRequest,
    ReservationRecord,
    TelemetryConfidence,
    WorkloadClass,
    ensure_utc,
)


@dataclass(frozen=True)
class SchedulerConfig:
    """Bounded operational defaults for retry guidance (policy ceilings stay on HostSnapshot)."""

    retry_after_protected_seconds: int = 600
    retry_after_protected_soon_seconds: int = 300
    retry_after_busy_seconds: int = 60
    retry_after_uncertain_seconds: int = 120
    retry_after_min_seconds: int = 30
    retry_after_max_seconds: int = 1800
    desktop_vram_busy_threshold_gib: float = 2.5
    interactive_desktop_vram_heavy_gib: float = 5.0
    interactive_desktop_vram_reserve_gib: float = 2.0


def _matches_any_reservation(proc: GpuProcess, reservations: Iterable[ReservationRecord]) -> bool:
    for res in reservations:
        if res.anchor_pids and proc.pid in res.anchor_pids:
            return True
        if res.anchor_service_unit and proc.service_unit == res.anchor_service_unit:
            return True
        if res.anchor_process_name and proc.name == res.anchor_process_name:
            return True
    return False


def _can_yield_backfill(request: PlacementRequest) -> bool:
    return request.workload_class in (
        WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
        WorkloadClass.INTERACTIVE,
        WorkloadClass.PRIORITY_BACKGROUND,
    )


def _compute_effective_free_vram(
    host: HostSnapshot,
    blocking_non_yield: list[EffectiveReservation],
    yielded_procs: list[GpuProcess],
    now: datetime,
) -> float | None:
    if host.free_vram_gib is None:
        return None

    free_gib = host.free_vram_gib
    if host.max_usable_vram_gib is not None:
        observed_used_gib = max(0.0, host.total_vram_gib - host.free_vram_gib)
        capped_free = max(0.0, host.max_usable_vram_gib - observed_used_gib)
        free_gib = min(free_gib, capped_free)

    # Add back VRAM currently held only by yieldable backfill processes when evaluating post-yield fit.
    if yielded_procs:
        free_gib += sum(p.vram_mib for p in yielded_procs) / 1024.0
        if host.max_usable_vram_gib is not None:
            free_gib = min(free_gib, host.max_usable_vram_gib)

    # Subtract unmaterialized startup VRAM for concurrent non-yield reservations.
    for eff in blocking_non_yield:
        free_gib -= unmaterialized_vram_gib(eff.record, host, now)

    return max(0.0, free_gib)


def _host_credible_eta(
    blocking_reservations: list[EffectiveReservation],
    non_reservation_blockers: list[str],
) -> AvailabilityEstimate:
    """Compute a single host's credible availability ETA.

    If any blocker on this host is non-reservation (e.g. unreachable telemetry,
    unmanaged human process, unmanaged Shadow guard conflict) or any active
    reservation on this host has an unknown/overrun ETA, this host's availability
    ETA is UNKNOWN. Otherwise return the latest credible ETA among this host's
    blocking reservations.
    """
    if non_reservation_blockers or not blocking_reservations:
        return AvailabilityEstimate(None, EtaSource.UNKNOWN)

    latest_dt: datetime | None = None
    latest_source = EtaSource.UNKNOWN
    for eff in blocking_reservations:
        eta = eff.credible_eta
        if eta.estimated_available_at is None or eta.eta_source == EtaSource.UNKNOWN:
            return AvailabilityEstimate(None, EtaSource.UNKNOWN)
        if latest_dt is None or eta.estimated_available_at > latest_dt:
            latest_dt = eta.estimated_available_at
            latest_source = eta.eta_source

    return AvailabilityEstimate(latest_dt, latest_source)


def _earliest_fleet_eta(host_etas: list[AvailabilityEstimate]) -> AvailabilityEstimate:
    """Across compatible busy hosts, return the earliest credible availability ETA."""
    best: AvailabilityEstimate | None = None
    for eta in host_etas:
        if eta.estimated_available_at is None or eta.eta_source == EtaSource.UNKNOWN:
            continue
        if best is None or eta.estimated_available_at < best.estimated_available_at:
            best = eta
    return best if best is not None else AvailabilityEstimate(None, EtaSource.UNKNOWN)


def _select_retry_after(
    request: PlacementRequest,
    blocking_reasons: set[str],
    availability: AvailabilityEstimate,
    now: datetime,
    config: SchedulerConfig,
) -> int:
    if request.retry_after_seconds_hint is not None:
        return max(
            config.retry_after_min_seconds,
            min(config.retry_after_max_seconds, int(request.retry_after_seconds_hint)),
        )

    if "protected_workload_active" in blocking_reasons:
        if availability.estimated_available_at is not None:
            delta_s = (availability.estimated_available_at - now).total_seconds()
            if 0 < delta_s <= 1800:
                return config.retry_after_protected_soon_seconds
        return config.retry_after_protected_seconds

    if any(
        r in blocking_reasons
        for r in (
            "telemetry_unreachable",
            "telemetry_stale",
            "readiness_unproven_liveness_only",
        )
    ):
        return config.retry_after_uncertain_seconds

    return config.retry_after_busy_seconds


def evaluate_placement(
    request: PlacementRequest,
    hosts: Iterable[HostSnapshot],
    reservations: Iterable[ReservationRecord],
    now: datetime,
    config: SchedulerConfig | None = None,
) -> PlacementDecision:
    """Evaluate all fleet hosts and produce a deterministic placement/availability decision."""
    cfg = config or SchedulerConfig()
    now_utc = ensure_utc(now)
    host_list = list(hosts)
    res_list = list(reservations)

    # Index reservations by host and reconcile each against current host telemetry.
    host_map = {h.host_id: h for h in host_list}
    effective_by_host: dict[str, list[EffectiveReservation]] = {h.host_id: [] for h in host_list}
    for res in res_list:
        if res.host_id in effective_by_host:
            eff = evaluate_reservation(res, host_map[res.host_id], now_utc)
            if eff.is_blocking:
                effective_by_host[res.host_id].append(eff)

    evaluations: list[HostEvaluation] = []
    eligible_direct: list[tuple[HostEvaluation, HostSnapshot, bool]] = []
    eligible_after_yield: list[tuple[HostEvaluation, HostSnapshot]] = []
    compatible_busy_etas: list[AvailabilityEstimate] = []
    compatible_blocking_reasons: set[str] = set()
    checked_hosts: list[str] = []
    caveats: list[str] = []

    for host in host_list:
        checked_hosts.append(host.host_id)
        blockers: list[str] = []
        notes: list[str] = []

        # --- 1. Structural compatibility ---
        structural_fail: list[str] = []
        if request.target_host is not None and host.host_id != request.target_host:
            structural_fail.append("not_requested_target_host")
        if request.required_os is not None and host.os != request.required_os:
            structural_fail.append(f"os_mismatch:{host.os}")
        if request.runtime != "any" and request.runtime not in host.runtimes:
            structural_fail.append(f"runtime_unsupported:{request.runtime}")

        capacity_ceiling = (
            host.max_usable_vram_gib
            if host.max_usable_vram_gib is not None
            else host.total_vram_gib
        )
        if request.est_vram_gib > capacity_ceiling:
            structural_fail.append("exceeds_host_vram_capacity")

        # Automatic spillover policy (e.g. machen stays off until readiness + policy proven).
        is_deliberate_target = request.target_host == host.host_id
        if not is_deliberate_target:
            if not host.allow_automatic_spillover:
                structural_fail.append("automatic_spillover_disabled")
            elif host.is_workstation and not request.allow_overflow_hosts:
                structural_fail.append("overflow_not_requested")

        warm_match = (
            request.allow_warm_reuse
            and request.model_id is not None
            and request.model_id in host.warm_models
        )
        cached_match = request.model_id is not None and (
            request.model_id in host.cached_models or request.model_id in host.warm_models
        )

        if structural_fail:
            evaluations.append(
                HostEvaluation(
                    host_id=host.host_id,
                    structurally_compatible=False,
                    eligible_now=False,
                    effective_free_gib=host.free_vram_gib,
                    warm_match=warm_match,
                    cached_match=cached_match,
                    blocking_reasons=tuple(structural_fail),
                    notes=tuple(notes),
                )
            )
            continue

        # --- 2. Telemetry / readiness gate ---
        if host.telemetry_confidence == TelemetryConfidence.LIVENESS_ONLY:
            blockers.append("readiness_unproven_liveness_only")
        elif host.telemetry_confidence == TelemetryConfidence.UNREACHABLE:
            blockers.append("telemetry_unreachable")
        elif host.telemetry_confidence == TelemetryConfidence.STALE:
            blockers.append("telemetry_stale")
        elif host.free_vram_gib is None:
            blockers.append("missing_vram_telemetry")

        host_blocking_res = effective_by_host[host.host_id]
        if blockers:
            compatible_blocking_reasons.update(blockers)
            compatible_busy_etas.append(_host_credible_eta(host_blocking_res, blockers))
            evaluations.append(
                HostEvaluation(
                    host_id=host.host_id,
                    structurally_compatible=True,
                    eligible_now=False,
                    effective_free_gib=None,
                    warm_match=warm_match,
                    cached_match=cached_match,
                    blocking_reasons=tuple(blockers),
                    notes=tuple(notes),
                )
            )
            continue

        # --- 3. Partition reservations on this host ---
        protected_res = [
            e
            for e in host_blocking_res
            if e.record.kind == LeaseKind.PROTECTED
            or e.record.workload_class == WorkloadClass.PROTECTED_NON_PREEMPTIBLE
        ]
        yieldable_res = [
            e
            for e in host_blocking_res
            if e.record.kind == LeaseKind.ORDINARY
            and e.record.workload_class == WorkloadClass.YIELDABLE_BACKFILL
        ]
        non_yield_ordinary_res = [
            e
            for e in host_blocking_res
            if e not in protected_res and e not in yieldable_res
        ]
        non_yield_res = protected_res + non_yield_ordinary_res

        yieldable_records = [e.record for e in yieldable_res]
        all_active_records = [e.record for e in host_blocking_res]

        yieldable_procs = [
            p for p in host.gpu_processes if _matches_any_reservation(p, yieldable_records)
        ]
        non_yield_procs = [p for p in host.gpu_processes if p not in yieldable_procs]

        # Track whether blockers are purely reservation-driven or also host/human/guard-driven.
        non_res_blockers: list[str] = []

        # --- 4. Protected non-preemptible runs always win ---
        for p_eff in protected_res:
            if (
                p_eff.record.requires_exclusive_gpu
                or request.requires_exclusive_gpu
                or request.workload_class != WorkloadClass.INTERACTIVE
                or not warm_match
            ):
                blockers.append("protected_workload_active")
                break

        # --- 5. Active exclusive non-yield ordinary leases (e.g. active render) ---
        for o_eff in non_yield_ordinary_res:
            if o_eff.record.requires_exclusive_gpu or request.requires_exclusive_gpu:
                if o_eff.record.workload_class == WorkloadClass.INTERACTIVE:
                    blockers.append("interactive_render_active")
                else:
                    blockers.append("exclusive_lease_active")
                break

        # --- 6. Direct human work & desktop sensitivity ---
        unmanaged_human_procs = [
            p
            for p in non_yield_procs
            if not p.protected_service
            and (p.owner_initiated or not _matches_any_reservation(p, all_active_records))
        ]
        desktop_interactive_reserve_gib = 0.0
        if host.human_desktop_active:
            if (
                request.workload_class
                in (WorkloadClass.PRIORITY_BACKGROUND, WorkloadClass.YIELDABLE_BACKFILL)
                or request.requires_exclusive_gpu
                or host.desktop_vram_gib >= cfg.interactive_desktop_vram_heavy_gib
            ):
                non_res_blockers.append("human_desktop_active")
            elif request.workload_class == WorkloadClass.INTERACTIVE:
                desktop_interactive_reserve_gib = cfg.interactive_desktop_vram_reserve_gib
                notes.append(
                    f"interactive_non_idle_desktop_reserve_gib:{desktop_interactive_reserve_gib:.1f}"
                )

        if unmanaged_human_procs and (
            request.requires_exclusive_gpu
            or request.workload_class
            in (WorkloadClass.PRIORITY_BACKGROUND, WorkloadClass.YIELDABLE_BACKFILL)
        ):
            non_res_blockers.append("direct_human_gpu_work_active")

        # --- 7. Shadow / ComfyUI guard compatibility (respects prose-detector & guard mismatch) ---
        if request.shadow_guard_sensitive:
            if host.shadow_min_mem_available_gib is not None:
                required_mem_gib = host.shadow_min_mem_available_gib
                if host.unified_memory and request.est_vram_gib > 0.0:
                    required_mem_gib = host.shadow_min_mem_available_gib + request.est_vram_gib
                if host.mem_available_gib is None or host.mem_available_gib < required_mem_gib:
                    # If memory is below floor solely due to active reservations, treat as reservation-driven.
                    res_mem_gib = sum(
                        p.vram_mib / 1024.0
                        for p in non_yield_procs
                        if _matches_any_reservation(p, all_active_records)
                    )
                    if (
                        host.mem_available_gib is not None
                        and host.unified_memory
                        and (host.mem_available_gib + res_mem_gib) >= required_mem_gib
                    ):
                        blockers.append("shadow_mem_available_below_guard_floor")
                    else:
                        non_res_blockers.append("shadow_mem_available_below_guard_floor")

            unmanaged_non_yield_procs = [
                p for p in non_yield_procs if not _matches_any_reservation(p, all_active_records)
            ]
            managed_non_yield_procs = [
                p for p in non_yield_procs if _matches_any_reservation(p, all_active_records)
            ]

            if host.shadow_guard_mode == GuardMode.ZERO_FOREIGN_PID:
                if unmanaged_non_yield_procs:
                    non_res_blockers.append("shadow_guard_zero_foreign_pid_conflict")
                elif managed_non_yield_procs:
                    blockers.append("shadow_guard_zero_foreign_pid_conflict")
            elif host.shadow_guard_mode == GuardMode.CO_RESIDENT_ALLOWLIST:
                disallowed_unmanaged = [
                    p
                    for p in unmanaged_non_yield_procs
                    if p.service_unit not in host.allowed_co_resident_services
                ]
                disallowed_managed = [
                    p
                    for p in managed_non_yield_procs
                    if p.service_unit not in host.allowed_co_resident_services
                ]
                if disallowed_unmanaged:
                    non_res_blockers.append("shadow_guard_foreign_pid_conflict")
                elif disallowed_managed:
                    blockers.append("shadow_guard_foreign_pid_conflict")

        # --- 8. Exclusive GPU lock state ---
        if request.requires_exclusive_gpu or request.shadow_guard_sensitive:
            if "gpu.lock" in host.active_locks:
                if not (yieldable_res and _can_yield_backfill(request) and not non_yield_res):
                    if non_yield_res:
                        blockers.append("gpu_lock_held")
                    else:
                        non_res_blockers.append("gpu_lock_held_unmanaged")

        # --- 9. Disk headroom (only required for uncached model / explicit disk need) ---
        disk_needed = 0.0 if cached_match else request.requires_disk_gib
        if disk_needed > 0.0 or (not cached_match and host.min_disk_free_gib > 0.0 and request.model_id):
            if host.disk_free_gib is None:
                non_res_blockers.append("disk_telemetry_missing")
            elif (host.disk_free_gib - disk_needed) < host.min_disk_free_gib:
                non_res_blockers.append("insufficient_disk_headroom")

        # --- 10. Check direct placement vs. yielding temporary backfill ---
        all_hard_blockers = list(dict.fromkeys(blockers + non_res_blockers))

        direct_free_gib = _compute_effective_free_vram(
            host=host,
            blocking_non_yield=host_blocking_res,
            yielded_procs=[],
            now=now_utc,
        )
        if direct_free_gib is not None and desktop_interactive_reserve_gib > 0.0:
            direct_free_gib = round(max(0.0, direct_free_gib - desktop_interactive_reserve_gib), 2)
        vram_needed_direct = 0.0 if warm_match else request.est_vram_gib

        direct_blockers = list(all_hard_blockers)
        if yieldable_res and (
            request.requires_exclusive_gpu
            or request.shadow_guard_sensitive
            or (direct_free_gib is not None and direct_free_gib < vram_needed_direct)
        ):
            direct_blockers.append("yieldable_backfill_active")
        elif direct_free_gib is None or direct_free_gib < vram_needed_direct:
            if host_blocking_res:
                direct_blockers.append("insufficient_vram_while_busy")
            else:
                direct_blockers.append("insufficient_vram_headroom")
                non_res_blockers.append("insufficient_vram_headroom")

        if not direct_blockers:
            score = _score_host(
                host=host,
                effective_free_gib=direct_free_gib or 0.0,
                warm_match=warm_match,
                cached_match=cached_match,
                needs_yield=False,
                is_deliberate_target=is_deliberate_target,
            )
            ev = HostEvaluation(
                host_id=host.host_id,
                structurally_compatible=True,
                eligible_now=True,
                effective_free_gib=direct_free_gib,
                warm_match=warm_match,
                cached_match=cached_match,
                blocking_reasons=(),
                notes=tuple(notes),
                score=score,
            )
            evaluations.append(ev)
            eligible_direct.append((ev, host, warm_match))
            continue

        # Try post-yield path if ONLY temporary yieldable backfill stands in the way.
        if not all_hard_blockers and yieldable_res and _can_yield_backfill(request):
            post_yield_free_gib = _compute_effective_free_vram(
                host=host,
                blocking_non_yield=non_yield_res,
                yielded_procs=yieldable_procs,
                now=now_utc,
            )
            if post_yield_free_gib is not None and desktop_interactive_reserve_gib > 0.0:
                post_yield_free_gib = round(
                    max(0.0, post_yield_free_gib - desktop_interactive_reserve_gib), 2
                )
            vram_needed = 0.0 if warm_match else request.est_vram_gib
            if post_yield_free_gib is not None and post_yield_free_gib >= vram_needed:
                y_ids = tuple(e.record.reservation_id for e in yieldable_res)
                score = _score_host(
                    host=host,
                    effective_free_gib=post_yield_free_gib,
                    warm_match=warm_match,
                    cached_match=cached_match,
                    needs_yield=True,
                    is_deliberate_target=is_deliberate_target,
                )
                ev = HostEvaluation(
                    host_id=host.host_id,
                    structurally_compatible=True,
                    eligible_now=True,
                    effective_free_gib=post_yield_free_gib,
                    warm_match=warm_match,
                    cached_match=cached_match,
                    yieldable_reservation_ids=y_ids,
                    blocking_reasons=(),
                    notes=("requires_yielding_temporary_backfill",),
                    score=score,
                )
                evaluations.append(ev)
                eligible_after_yield.append((ev, host))
                continue

        dedup_reasons = tuple(dict.fromkeys(direct_blockers))
        compatible_blocking_reasons.update(dedup_reasons)
        compatible_busy_etas.append(_host_credible_eta(host_blocking_res, non_res_blockers))
        evaluations.append(
            HostEvaluation(
                host_id=host.host_id,
                structurally_compatible=True,
                eligible_now=False,
                effective_free_gib=direct_free_gib,
                warm_match=warm_match,
                cached_match=cached_match,
                blocking_reasons=dedup_reasons,
                notes=tuple(notes),
            )
        )

    # --- 11. Choose the best placement or structured unavailable/queue outcome ---
    if eligible_direct:
        eligible_direct.sort(key=lambda item: (-item[0].score, item[0].host_id))
        best_ev, best_host, best_warm = eligible_direct[0]
        fallbacks = tuple(
            ev.host_id for ev, _, _ in eligible_direct[1:]
        ) + tuple(ev.host_id for ev, _ in eligible_after_yield)
        endpoint = (
            best_host.warm_endpoints.get(request.model_id)
            if best_warm and request.model_id is not None
            else None
        )
        return PlacementDecision(
            decision=DecisionKind.REUSE_WARM if best_warm else DecisionKind.PLACE,
            reason="warm_model_available" if best_warm else "compatible_capacity_available",
            evaluated_at=now_utc,
            recommended_host=best_host.host_id,
            recommended_endpoint=endpoint,
            fallback_hosts=fallbacks,
            checked_hosts=tuple(checked_hosts),
            evaluations=tuple(evaluations),
            caveats=tuple(caveats),
        )

    if eligible_after_yield:
        eligible_after_yield.sort(key=lambda item: (-item[0].score, item[0].host_id))
        best_ev, best_host = eligible_after_yield[0]
        fallbacks = tuple(ev.host_id for ev, _ in eligible_after_yield[1:])
        return PlacementDecision(
            decision=DecisionKind.PLACE_YIELD_BACKFILL,
            reason="yield_temporary_backfill_for_higher_priority_work",
            evaluated_at=now_utc,
            recommended_host=best_host.host_id,
            yield_reservation_ids=best_ev.yieldable_reservation_ids,
            fallback_hosts=fallbacks,
            checked_hosts=tuple(checked_hosts),
            evaluations=tuple(evaluations),
            caveats=(
                "Temporary bulk backfill can yield and retry its interrupted item later.",
            ),
        )

    any_structurally_compatible = any(e.structurally_compatible for e in evaluations)
    if not any_structurally_compatible:
        return PlacementDecision(
            decision=DecisionKind.NO_COMPATIBLE_HOST,
            reason="no_structurally_compatible_host",
            evaluated_at=now_utc,
            checked_hosts=tuple(checked_hosts),
            evaluations=tuple(evaluations),
            caveats=tuple(caveats),
        )

    availability = _earliest_fleet_eta(compatible_busy_etas)
    retry_after = _select_retry_after(
        request=request,
        blocking_reasons=compatible_blocking_reasons,
        availability=availability,
        now=now_utc,
        config=cfg,
    )
    primary_reason = _primary_busy_reason(compatible_blocking_reasons)

    if request.workload_class in (
        WorkloadClass.PRIORITY_BACKGROUND,
        WorkloadClass.YIELDABLE_BACKFILL,
    ):
        queue_note = (
            "Queued ahead of bulk backfill; will not interrupt active renders or protected runs."
            if request.workload_class == WorkloadClass.PRIORITY_BACKGROUND
            else "Queued as temporary yieldable backfill until compatible capacity is idle."
        )
        return PlacementDecision(
            decision=DecisionKind.QUEUE,
            reason=primary_reason,
            evaluated_at=now_utc,
            retry_after_seconds=retry_after,
            availability=availability,
            checked_hosts=tuple(checked_hosts),
            evaluations=tuple(evaluations),
            caveats=(queue_note,),
        )

    if request.workload_class == WorkloadClass.INTERACTIVE and not request.interactive_no_silent_queue:
        return PlacementDecision(
            decision=DecisionKind.QUEUE,
            reason=primary_reason,
            evaluated_at=now_utc,
            retry_after_seconds=retry_after,
            availability=availability,
            checked_hosts=tuple(checked_hosts),
            evaluations=tuple(evaluations),
            caveats=tuple(caveats),
        )

    return PlacementDecision(
        decision=DecisionKind.TEMPORARILY_UNAVAILABLE,
        reason=primary_reason,
        evaluated_at=now_utc,
        retry_after_seconds=retry_after,
        availability=availability,
        checked_hosts=tuple(checked_hosts),
        evaluations=tuple(evaluations),
        caveats=(
            "All compatible GPU hosts are temporarily busy or protected; no silent queue created.",
        ),
    )


def _score_host(
    host: HostSnapshot,
    effective_free_gib: float,
    warm_match: bool,
    cached_match: bool,
    needs_yield: bool,
    is_deliberate_target: bool,
) -> float:
    """Objective peer-symmetric score with zero hardcoded host-name bias."""
    score = 0.0
    if warm_match:
        score += 1000.0
    if not needs_yield:
        score += 200.0
    if cached_match:
        score += 100.0
    if host.is_workstation and not is_deliberate_target:
        # Keep overflow workstations below primary peers even when overflow is enabled.
        score -= 150.0
    if host.human_desktop_active and not is_deliberate_target:
        # Prefer an idle workstation over a non-idle desktop when both are eligible.
        score -= 25.0
    score += min(effective_free_gib, 128.0) * 0.5
    if host.disk_free_gib is not None:
        score += min(host.disk_free_gib, 2000.0) * 0.01
    return score


def _primary_busy_reason(reasons: set[str]) -> str:
    priority_order = (
        "protected_workload_active",
        "interactive_render_active",
        "exclusive_lease_active",
        "direct_human_gpu_work_active",
        "human_desktop_active",
        "shadow_guard_zero_foreign_pid_conflict",
        "shadow_guard_foreign_pid_conflict",
        "shadow_mem_available_below_guard_floor",
        "gpu_lock_held",
        "gpu_lock_held_unmanaged",
        "insufficient_disk_headroom",
        "insufficient_vram_while_busy",
        "insufficient_vram_headroom",
        "readiness_unproven_liveness_only",
        "telemetry_stale",
        "telemetry_unreachable",
    )
    for code in priority_order:
        if code in reasons:
            return code
    return "all_compatible_hosts_unavailable"
