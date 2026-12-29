"""Slice 6: Empirical co-residency ledger, priority tiers, operator overrides,
and pure control-plane capability discovery for the Fleet GPU Broker.

Design principles:
- Pure control plane: callers resolve *where* to connect and talk directly to
  local model endpoints (no L7 data-path proxy for LAN inference).
- Empirical memory budgets: record observed idle and peak memory, startup time,
  and token throughput per (workload_id, host_arch); schedule against observed
  peak/p95 memory rather than guessing from on-disk weight sizes.
- Priority lattice:
    P0   (0)  Protected / Operator Reserve / host-pinned critical daemons
    P0.5 (5)  Always-Available Migratable Fleet Baseline (e.g. default local LLM)
    P1   (10) Interactive foreground (live chat/agents, interactive renders)
    P2   (20) Batch / background (batch image/video generation, offline evals)
    P3   (30) Opportunistic backfill (In Frame workers)
- Central managed hosted tier: when a capability targets a hosted model or all
  local capacity is locked in P0 training, resolve to a central managed hosted
  endpoint referencing a scoped per-app token (never raw master provider keys).

Stdlib-only (Python 3.12+), crash-safe WAL SQLite storage.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import enum
import json
import math
import os
import sqlite3
import statistics
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

SCHEMA_VERSION_CORESIDENCY = "gpu-broker.coresidency.v1"
DEFAULT_SPARK_OS_RESERVE_GIB = 16.0
DEFAULT_NON_SPARK_OS_RESERVE_GIB = 2.0


class PriorityTier(enum.IntEnum):
    """Fleet scheduling priority lattice (lower numeric value = higher priority)."""

    P0_PROTECTED = 0
    P05_BASELINE = 5
    P1_INTERACTIVE = 10
    P2_BATCH = 20
    P3_BACKFILL = 30

    @classmethod
    def parse(cls, raw: str | int) -> "PriorityTier":
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, int):
            return cls(raw)
        key = str(raw).strip().upper().replace(".", "").replace("-", "_")
        mapping = {
            "P0": cls.P0_PROTECTED,
            "P0_PROTECTED": cls.P0_PROTECTED,
            "PROTECTED": cls.P0_PROTECTED,
            "P05": cls.P05_BASELINE,
            "P0_5": cls.P05_BASELINE,
            "P05_BASELINE": cls.P05_BASELINE,
            "BASELINE": cls.P05_BASELINE,
            "P1": cls.P1_INTERACTIVE,
            "P1_INTERACTIVE": cls.P1_INTERACTIVE,
            "INTERACTIVE": cls.P1_INTERACTIVE,
            "P2": cls.P2_BATCH,
            "P2_BATCH": cls.P2_BATCH,
            "BATCH": cls.P2_BATCH,
            "P3": cls.P3_BACKFILL,
            "P3_BACKFILL": cls.P3_BACKFILL,
            "BACKFILL": cls.P3_BACKFILL,
        }
        if key not in mapping:
            raise ValueError(f"Unknown priority tier: {raw!r}")
        return mapping[key]


class ComputeClass(str, enum.Enum):
    LIGHT = "light"
    LLM_INTERACTIVE = "llm-interactive"
    DIFFUSION_BURST = "diffusion-burst"
    TRAINING_EXCLUSIVE = "training-exclusive"


class ResidentState(str, enum.Enum):
    ACTIVE = "active"
    IDLE_RESIDENT = "idle_resident"
    DRAINING = "draining"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def _p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return float(ordered[0])
    idx = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return float(ordered[idx])


@dataclass(frozen=True)
class WorkloadProfile:
    workload_id: str
    host_arch: str
    workload_kind: str
    compute_class: ComputeClass
    exclusive_compute: bool
    seed_peak_gib: float
    observed_idle_gib: float | None = None
    observed_peak_gib: float | None = None
    p95_peak_gib: float | None = None
    median_startup_seconds: float | None = None
    median_tokens_per_sec: float | None = None
    sample_count: int = 0
    last_observed_at: str | None = None

    def effective_memory_budget_gib(self, safety_margin_gib: float = 0.0) -> float:
        """Use measured peak/p95 once real observations exist; seed otherwise."""
        if self.sample_count > 0 and self.observed_peak_gib is not None:
            base = max(self.observed_peak_gib, self.p95_peak_gib or 0.0)
        else:
            base = self.seed_peak_gib
        return round(max(0.0, base + safety_margin_gib), 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload_id": self.workload_id,
            "host_arch": self.host_arch,
            "workload_kind": self.workload_kind,
            "compute_class": self.compute_class.value,
            "exclusive_compute": self.exclusive_compute,
            "seed_peak_gib": self.seed_peak_gib,
            "observed_idle_gib": self.observed_idle_gib,
            "observed_peak_gib": self.observed_peak_gib,
            "p95_peak_gib": self.p95_peak_gib,
            "effective_budget_gib": self.effective_memory_budget_gib(),
            "median_startup_seconds": self.median_startup_seconds,
            "median_tokens_per_sec": self.median_tokens_per_sec,
            "sample_count": self.sample_count,
            "last_observed_at": self.last_observed_at,
        }


@dataclass(frozen=True)
class ResidentAllocation:
    allocation_id: str
    host_id: str
    workload_id: str
    model_id: str
    endpoint_url: str | None
    priority: PriorityTier
    state: ResidentState
    memory_gib: float
    exclusive_compute: bool = False
    migratable: bool = False
    idle_since: str | None = None
    updated_at: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allocation_id": self.allocation_id,
            "host_id": self.host_id,
            "workload_id": self.workload_id,
            "model_id": self.model_id,
            "endpoint_url": self.endpoint_url,
            "priority": self.priority.name,
            "priority_value": int(self.priority),
            "state": self.state.value,
            "memory_gib": self.memory_gib,
            "exclusive_compute": self.exclusive_compute,
            "migratable": self.migratable,
            "idle_since": self.idle_since,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class OperatorOverride:
    override_id: str
    host_id: str
    kind: str  # "reserve_host" | "drain_host" | "reserve_memory"
    reason: str
    owner: str
    reserve_gib: float | None  # None means whole-host exclusive P0 reservation
    created_at: str
    expires_at: str | None = None
    active: bool = True

    def blocks_entire_host(self) -> bool:
        return self.active and (self.kind in {"reserve_host", "drain_host"} or self.reserve_gib is None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "override_id": self.override_id,
            "host_id": self.host_id,
            "kind": self.kind,
            "reason": self.reason,
            "owner": self.owner,
            "reserve_gib": self.reserve_gib,
            "blocks_entire_host": self.blocks_entire_host(),
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "active": self.active,
        }


@dataclass(frozen=True)
class HostCapacityState:
    host_id: str
    host_arch: str  # "spark-gb10" | "windows-rtx" | "apple-mlx"
    total_usable_gib: float
    os_reserve_gib: float = DEFAULT_SPARK_OS_RESERVE_GIB
    capabilities: frozenset[str] = field(default_factory=frozenset)
    reachable: bool = True
    desktop_busy: bool = False
    residents: tuple[ResidentAllocation, ...] = ()
    overrides: tuple[OperatorOverride, ...] = ()

    @property
    def schedulable_gib(self) -> float:
        return round(max(0.0, self.total_usable_gib - self.os_reserve_gib), 2)

    def override_reserved_gib(self) -> float:
        if any(o.blocks_entire_host() for o in self.overrides if o.active):
            return self.schedulable_gib
        return round(sum(o.reserve_gib or 0.0 for o in self.overrides if o.active), 2)

    def host_blocked_by_override(self) -> bool:
        return any(o.blocks_entire_host() for o in self.overrides if o.active)

    def used_resident_gib(self) -> float:
        return round(sum(r.memory_gib for r in self.residents), 2)

    def free_schedulable_gib(self) -> float:
        return round(
            max(0.0, self.schedulable_gib - self.override_reserved_gib() - self.used_resident_gib()),
            2,
        )


@dataclass(frozen=True)
class CoResidentRequest:
    workload_id: str
    model_id: str
    priority: PriorityTier
    required_capabilities: frozenset[str] = field(default_factory=frozenset)
    fallback_memory_gib: float = 24.0
    exclusive_compute: bool = False
    allow_eviction: bool = True
    preferred_host_id: str | None = None


@dataclass(frozen=True)
class PlacementPlan:
    action: str  # "reuse_warm" | "launch_coresident" | "evict_and_launch" | "unavailable"
    host_id: str | None
    endpoint_url: str | None
    required_memory_gib: float
    projected_free_gib: float | None
    evict_allocations: tuple[ResidentAllocation, ...] = ()
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "host_id": self.host_id,
            "endpoint_url": self.endpoint_url,
            "required_memory_gib": self.required_memory_gib,
            "projected_free_gib": self.projected_free_gib,
            "evict_allocations": [a.to_dict() for a in self.evict_allocations],
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class CapabilityBinding:
    capability: str  # e.g. "llm:tools-fast", "llm:frontier", "image:ltx-2.5"
    local_workload_id: str | None
    local_model_id: str | None
    default_priority: PriorityTier = PriorityTier.P1_INTERACTIVE
    required_capabilities: frozenset[str] = field(default_factory=frozenset)
    allow_hosted_fallback: bool = False
    hosted_gateway_url: str | None = None
    hosted_model_id: str | None = None
    hosted_token_scope: str | None = None  # opaque scope ref; never a raw API key


@dataclass(frozen=True)
class CapabilityResolution:
    capability: str
    mode: str  # "direct" | "launch_required" | "managed_hosted" | "unavailable"
    host_id: str | None
    base_url: str | None
    model_id: str | None
    workload_id: str | None
    priority: PriorityTier
    fallback_used: bool
    scoped_token_ref: str | None = None
    evict_allocations: tuple[ResidentAllocation, ...] = ()
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION_CORESIDENCY,
            "capability": self.capability,
            "mode": self.mode,
            "host_id": self.host_id,
            "base_url": self.base_url,
            "model_id": self.model_id,
            "workload_id": self.workload_id,
            "priority": self.priority.name,
            "fallback_used": self.fallback_used,
            "scoped_token_ref": self.scoped_token_ref,
            "evict_allocations": [a.to_dict() for a in self.evict_allocations],
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class BaselineMigrationStep:
    allocation: ResidentAllocation
    source_host_id: str
    target_host_id: str | None
    feasible: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "allocation": self.allocation.to_dict(),
            "source_host_id": self.source_host_id,
            "target_host_id": self.target_host_id,
            "feasible": self.feasible,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class OperatorReservePlan:
    override: OperatorOverride
    baseline_migrations: tuple[BaselineMigrationStep, ...]
    evict_allocations: tuple[ResidentAllocation, ...]
    blocked_by_protected: tuple[ResidentAllocation, ...]

    @property
    def ready_to_drain(self) -> bool:
        return not self.blocked_by_protected and all(m.feasible for m in self.baseline_migrations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "override": self.override.to_dict(),
            "ready_to_drain": self.ready_to_drain,
            "baseline_migrations": [m.to_dict() for m in self.baseline_migrations],
            "evict_allocations": [a.to_dict() for a in self.evict_allocations],
            "blocked_by_protected": [a.to_dict() for a in self.blocked_by_protected],
        }


def _profile_budget_for_host(
    profiles: dict[tuple[str, str], WorkloadProfile],
    workload_id: str,
    host_arch: str,
    fallback_gib: float,
) -> tuple[float, bool]:
    prof = profiles.get((workload_id, host_arch))
    if prof is not None:
        return prof.effective_memory_budget_gib(), prof.exclusive_compute
    return round(fallback_gib, 2), False


def _can_evict(resident: ResidentAllocation, request_priority: PriorityTier) -> bool:
    """P0 is never auto-evicted; P0.5 baseline is never auto-evicted by ordinary
    requests (only migrated during explicit operator overrides)."""
    if resident.priority in {PriorityTier.P0_PROTECTED, PriorityTier.P05_BASELINE}:
        return False
    if resident.state == ResidentState.IDLE_RESIDENT:
        return True
    return resident.priority > request_priority


def plan_coresident_placement(
    request: CoResidentRequest,
    hosts: Sequence[HostCapacityState],
    profiles: dict[tuple[str, str], WorkloadProfile],
) -> PlacementPlan:
    """Choose the best placement across heterogeneous hosts using measured
    memory budgets, co-residency rules, and priority-tiered idle eviction."""
    reasons: list[str] = []

    # 1. Warm reuse first: if already running or idle-resident on a healthy,
    # unblocked host, connect directly with zero reload latency.
    warm_candidates: list[tuple[int, float, HostCapacityState, ResidentAllocation]] = []
    for host in hosts:
        if not host.reachable or host.host_blocked_by_override():
            continue
        if host.desktop_busy and request.priority >= PriorityTier.P2_BATCH:
            continue
        for res in host.residents:
            if res.workload_id == request.workload_id and res.state != ResidentState.DRAINING:
                pref_rank = 0 if host.host_id == request.preferred_host_id else 1
                state_rank = 0 if res.state == ResidentState.ACTIVE else 1
                warm_candidates.append((pref_rank * 2 + state_rank, -host.free_schedulable_gib(), host, res))

    if warm_candidates:
        warm_candidates.sort(key=lambda item: (item[0], item[1], item[2].host_id))
        _, _, chosen_host, chosen_res = warm_candidates[0]
        return PlacementPlan(
            action="reuse_warm",
            host_id=chosen_host.host_id,
            endpoint_url=chosen_res.endpoint_url,
            required_memory_gib=chosen_res.memory_gib,
            projected_free_gib=chosen_host.free_schedulable_gib(),
            evict_allocations=(),
            reasons=(f"warm resident {chosen_res.allocation_id} ({chosen_res.state.value}) on {chosen_host.host_id}",),
        )

    # 2. Evaluate direct co-resident fit vs. eviction fit on each eligible host.
    direct_fits: list[tuple[int, float, HostCapacityState, float]] = []
    evict_fits: list[tuple[int, int, float, HostCapacityState, float, tuple[ResidentAllocation, ...], float]] = []

    for host in hosts:
        if not host.reachable:
            reasons.append(f"{host.host_id}: unreachable")
            continue
        if host.host_blocked_by_override():
            reasons.append(f"{host.host_id}: blocked by active P0 operator override")
            continue
        if not request.required_capabilities.issubset(host.capabilities):
            missing = sorted(request.required_capabilities - host.capabilities)
            reasons.append(f"{host.host_id}: missing capabilities {missing}")
            continue
        if host.desktop_busy and request.priority >= PriorityTier.P2_BATCH:
            reasons.append(f"{host.host_id}: desktop GPU busy (skipping {request.priority.name})")
            continue

        req_gib, prof_exclusive = _profile_budget_for_host(
            profiles, request.workload_id, host.host_arch, request.fallback_memory_gib
        )
        needs_exclusive = request.exclusive_compute or prof_exclusive
        available_after_override = round(host.schedulable_gib - host.override_reserved_gib(), 2)
        if req_gib > available_after_override:
            reasons.append(
                f"{host.host_id}: requires {req_gib} GiB > {available_after_override} GiB schedulable"
            )
            continue

        pref_rank = 0 if host.host_id == request.preferred_host_id else 1
        exclusive_clash = any(r.exclusive_compute for r in host.residents) or (
            needs_exclusive and len(host.residents) > 0
        )

        # Direct co-resident fit (zero evictions)
        if not exclusive_clash and host.free_schedulable_gib() >= req_gib:
            projected_free = round(host.free_schedulable_gib() - req_gib, 2)
            # Prefer preferred host, then most headroom remaining (spreads load evenly across Sparks)
            direct_fits.append((pref_rank, -projected_free, host, req_gib))
            continue

        if not request.allow_eviction:
            reasons.append(f"{host.host_id}: insufficient free memory ({host.free_schedulable_gib()} GiB) and eviction disabled")
            continue

        # Build minimal eviction plan: idle residents first, then lowest priority (highest IntEnum value)
        evictable = [r for r in host.residents if _can_evict(r, request.priority)]
        non_evictable = [r for r in host.residents if not _can_evict(r, request.priority)]

        if needs_exclusive and non_evictable:
            reasons.append(f"{host.host_id}: exclusive workload blocked by non-evictable resident(s)")
            continue
        if any(r.exclusive_compute for r in non_evictable):
            reasons.append(f"{host.host_id}: non-evictable exclusive resident active")
            continue

        # Must evict any evictable exclusive resident; if we need exclusive, evict all evictable.
        must_evict = [
            r for r in evictable if r.exclusive_compute or needs_exclusive
        ]
        remaining_evictable = [r for r in evictable if r not in must_evict]
        remaining_evictable.sort(
            key=lambda r: (
                0 if r.state == ResidentState.IDLE_RESIDENT else 1,
                -int(r.priority),  # P3 (30) before P2 (20) before P1 (10)
                -r.memory_gib,
                r.allocation_id,
            )
        )

        chosen_evictions: list[ResidentAllocation] = list(must_evict)
        freed = sum(r.memory_gib for r in chosen_evictions)
        for cand in remaining_evictable:
            if round(host.free_schedulable_gib() + freed, 2) >= req_gib:
                break
            chosen_evictions.append(cand)
            freed += cand.memory_gib

        projected_free = round(host.free_schedulable_gib() + freed - req_gib, 2)
        if projected_free >= 0.0:
            active_evicted_count = sum(1 for r in chosen_evictions if r.state == ResidentState.ACTIVE)
            evict_fits.append((
                pref_rank,
                active_evicted_count,  # Strongly prefer evicting idle residents over active lower-tier jobs
                len(chosen_evictions),
                host,
                req_gib,
                tuple(chosen_evictions),
                projected_free,
            ))
        else:
            reasons.append(
                f"{host.host_id}: even after evicting {len(evictable)} candidate(s), {round(host.free_schedulable_gib() + freed, 2)} GiB < {req_gib} GiB"
            )

    if direct_fits:
        direct_fits.sort(key=lambda item: (item[0], item[1], item[2].host_id))
        _, neg_free, host, req_gib = direct_fits[0]
        return PlacementPlan(
            action="launch_coresident",
            host_id=host.host_id,
            endpoint_url=None,
            required_memory_gib=req_gib,
            projected_free_gib=round(-neg_free, 2),
            evict_allocations=(),
            reasons=(f"fits co-resident on {host.host_id} ({req_gib} GiB needed, {round(-neg_free, 2)} GiB free after)",),
        )

    if evict_fits:
        evict_fits.sort(key=lambda item: (item[0], item[1], item[2], -item[6], item[3].host_id))
        _, _, _, host, req_gib, evictions, projected_free = evict_fits[0]
        evict_names = ", ".join(f"{r.workload_id}({r.state.value}/{r.priority.name})" for r in evictions)
        return PlacementPlan(
            action="evict_and_launch",
            host_id=host.host_id,
            endpoint_url=None,
            required_memory_gib=req_gib,
            projected_free_gib=projected_free,
            evict_allocations=evictions,
            reasons=(f"fits on {host.host_id} after evicting: {evict_names}",),
        )

    return PlacementPlan(
        action="unavailable",
        host_id=None,
        endpoint_url=None,
        required_memory_gib=request.fallback_memory_gib,
        projected_free_gib=None,
        evict_allocations=(),
        reasons=tuple(reasons) or ("no eligible hosts",),
    )


def plan_operator_reserve(
    override: OperatorOverride,
    hosts: Sequence[HostCapacityState],
    profiles: dict[tuple[str, str], WorkloadProfile],
) -> OperatorReservePlan:
    """Compute drain & P0.5 baseline live-migration plan for an operator
    reservation (e.g. 'reserve monad for training prep')."""
    target_host = next((h for h in hosts if h.host_id == override.host_id), None)
    if target_host is None:
        return OperatorReservePlan(
            override=override,
            baseline_migrations=(),
            evict_allocations=(),
            blocked_by_protected=(),
        )

    peer_hosts = [h for h in hosts if h.host_id != override.host_id]
    blocked_protected: list[ResidentAllocation] = []
    migrations: list[BaselineMigrationStep] = []
    evictions: list[ResidentAllocation] = []

    whole_host = override.blocks_entire_host()
    deficit = 0.0
    if not whole_host and override.reserve_gib is not None:
        deficit = round(max(0.0, override.reserve_gib - target_host.free_schedulable_gib()), 2)

    for res in target_host.residents:
        if not whole_host and deficit <= 0.0:
            break
        if res.priority == PriorityTier.P0_PROTECTED:
            if whole_host:
                blocked_protected.append(res)
            continue
        if res.priority == PriorityTier.P05_BASELINE:
            if not res.migratable:
                blocked_protected.append(res)
                continue
            # Plan zero-downtime migration to a healthy peer before draining target_host
            mig_req = CoResidentRequest(
                workload_id=res.workload_id,
                model_id=res.model_id,
                priority=PriorityTier.P05_BASELINE,
                fallback_memory_gib=res.memory_gib,
                exclusive_compute=res.exclusive_compute,
                allow_eviction=True,
            )
            peer_plan = plan_coresident_placement(mig_req, peer_hosts, profiles)
            feasible = peer_plan.action in {"reuse_warm", "launch_coresident", "evict_and_launch"}
            migrations.append(
                BaselineMigrationStep(
                    allocation=res,
                    source_host_id=target_host.host_id,
                    target_host_id=peer_plan.host_id,
                    feasible=feasible,
                    reason="; ".join(peer_plan.reasons),
                )
            )
            deficit = round(max(0.0, deficit - res.memory_gib), 2)
            continue

        evictions.append(res)
        deficit = round(max(0.0, deficit - res.memory_gib), 2)

    return OperatorReservePlan(
        override=override,
        baseline_migrations=tuple(migrations),
        evict_allocations=tuple(evictions),
        blocked_by_protected=tuple(blocked_protected),
    )


def resolve_capability(
    binding: CapabilityBinding,
    hosts: Sequence[HostCapacityState],
    profiles: dict[tuple[str, str], WorkloadProfile],
    *,
    preferred_host_id: str | None = None,
    priority_override: PriorityTier | None = None,
) -> CapabilityResolution:
    """Pure control-plane capability resolver.

    - Hosted-only capability (local_workload_id is None): immediately resolves
      to the central managed hosted gateway + scoped token reference.
    - Local capability: runs co-residency placement. If warm -> direct LAN URL;
      if launchable -> launch_required with target host + eviction list;
      if all local hosts are saturated/reserved and allow_hosted_fallback is
      True -> resolves cleanly to managed_hosted fallback.
    """
    priority = priority_override or binding.default_priority

    if binding.local_workload_id is None:
        if binding.hosted_gateway_url and binding.hosted_model_id:
            return CapabilityResolution(
                capability=binding.capability,
                mode="managed_hosted",
                host_id=None,
                base_url=binding.hosted_gateway_url,
                model_id=binding.hosted_model_id,
                workload_id=None,
                priority=priority,
                fallback_used=False,
                scoped_token_ref=binding.hosted_token_scope,
                reasons=("capability configured for central managed hosted tier",),
            )
        return CapabilityResolution(
            capability=binding.capability,
            mode="unavailable",
            host_id=None,
            base_url=None,
            model_id=None,
            workload_id=None,
            priority=priority,
            fallback_used=False,
            reasons=("no local workload or managed hosted binding configured",),
        )

    req = CoResidentRequest(
        workload_id=binding.local_workload_id,
        model_id=binding.local_model_id or binding.local_workload_id,
        priority=priority,
        required_capabilities=binding.required_capabilities,
        preferred_host_id=preferred_host_id,
    )
    plan = plan_coresident_placement(req, hosts, profiles)

    if plan.action == "reuse_warm":
        return CapabilityResolution(
            capability=binding.capability,
            mode="direct",
            host_id=plan.host_id,
            base_url=plan.endpoint_url,
            model_id=binding.local_model_id or binding.local_workload_id,
            workload_id=binding.local_workload_id,
            priority=priority,
            fallback_used=False,
            reasons=plan.reasons,
        )

    if plan.action in {"launch_coresident", "evict_and_launch"}:
        return CapabilityResolution(
            capability=binding.capability,
            mode="launch_required",
            host_id=plan.host_id,
            base_url=None,
            model_id=binding.local_model_id or binding.local_workload_id,
            workload_id=binding.local_workload_id,
            priority=priority,
            fallback_used=False,
            evict_allocations=plan.evict_allocations,
            reasons=plan.reasons,
        )

    if binding.allow_hosted_fallback and binding.hosted_gateway_url and binding.hosted_model_id:
        return CapabilityResolution(
            capability=binding.capability,
            mode="managed_hosted",
            host_id=None,
            base_url=binding.hosted_gateway_url,
            model_id=binding.hosted_model_id,
            workload_id=binding.local_workload_id,
            priority=priority,
            fallback_used=True,
            scoped_token_ref=binding.hosted_token_scope,
            reasons=("local fleet unavailable; falling back to central managed hosted tier",) + plan.reasons,
        )

    return CapabilityResolution(
        capability=binding.capability,
        mode="unavailable",
        host_id=None,
        base_url=None,
        model_id=binding.local_model_id or binding.local_workload_id,
        workload_id=binding.local_workload_id,
        priority=priority,
        fallback_used=False,
        reasons=plan.reasons,
    )


class CoResidencyStore:
    """Crash-safe WAL SQLite store for empirical workload profiles, active
    residents, operator overrides, and capability bindings."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workload_profiles (
                    workload_id TEXT NOT NULL,
                    host_arch TEXT NOT NULL,
                    workload_kind TEXT NOT NULL,
                    compute_class TEXT NOT NULL,
                    exclusive_compute INTEGER NOT NULL DEFAULT 0,
                    seed_peak_gib REAL NOT NULL,
                    observed_idle_gib REAL,
                    observed_peak_gib REAL,
                    p95_peak_gib REAL,
                    median_startup_seconds REAL,
                    median_tokens_per_sec REAL,
                    sample_count INTEGER NOT NULL DEFAULT 0,
                    last_observed_at TEXT,
                    PRIMARY KEY (workload_id, host_arch)
                );

                CREATE TABLE IF NOT EXISTS workload_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workload_id TEXT NOT NULL,
                    host_id TEXT NOT NULL,
                    host_arch TEXT NOT NULL,
                    observed_at TEXT NOT NULL,
                    idle_gib REAL,
                    peak_gib REAL NOT NULL,
                    startup_seconds REAL,
                    tokens_per_sec REAL,
                    notes TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_workload_samples_lookup
                    ON workload_samples (workload_id, host_arch, observed_at);

                CREATE TABLE IF NOT EXISTS resident_allocations (
                    allocation_id TEXT PRIMARY KEY,
                    host_id TEXT NOT NULL,
                    workload_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    endpoint_url TEXT,
                    priority INTEGER NOT NULL,
                    state TEXT NOT NULL,
                    memory_gib REAL NOT NULL,
                    exclusive_compute INTEGER NOT NULL DEFAULT 0,
                    migratable INTEGER NOT NULL DEFAULT 0,
                    idle_since TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS operator_overrides (
                    override_id TEXT PRIMARY KEY,
                    host_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    reserve_gib REAL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT,
                    active INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS capability_bindings (
                    capability TEXT PRIMARY KEY,
                    local_workload_id TEXT,
                    local_model_id TEXT,
                    default_priority INTEGER NOT NULL,
                    required_capabilities_json TEXT NOT NULL DEFAULT '[]',
                    allow_hosted_fallback INTEGER NOT NULL DEFAULT 0,
                    hosted_gateway_url TEXT,
                    hosted_model_id TEXT,
                    hosted_token_scope TEXT
                );
                """
            )

    def upsert_profile_seed(
        self,
        *,
        workload_id: str,
        host_arch: str,
        workload_kind: str,
        compute_class: ComputeClass,
        seed_peak_gib: float,
        exclusive_compute: bool = False,
    ) -> WorkloadProfile:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workload_profiles (
                    workload_id, host_arch, workload_kind, compute_class,
                    exclusive_compute, seed_peak_gib
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(workload_id, host_arch) DO UPDATE SET
                    workload_kind=excluded.workload_kind,
                    compute_class=excluded.compute_class,
                    exclusive_compute=excluded.exclusive_compute,
                    seed_peak_gib=excluded.seed_peak_gib
                """,
                (
                    workload_id,
                    host_arch,
                    workload_kind,
                    compute_class.value,
                    1 if exclusive_compute else 0,
                    float(seed_peak_gib),
                ),
            )
        return self.get_profile(workload_id, host_arch)  # type: ignore[return-value]

    def record_sample(
        self,
        *,
        workload_id: str,
        host_id: str,
        host_arch: str,
        peak_gib: float,
        idle_gib: float | None = None,
        startup_seconds: float | None = None,
        tokens_per_sec: float | None = None,
        workload_kind: str = "llm",
        compute_class: ComputeClass = ComputeClass.LLM_INTERACTIVE,
        exclusive_compute: bool = False,
        notes: str = "",
        observed_at: str | None = None,
    ) -> WorkloadProfile:
        ts = observed_at or _utc_now()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                INSERT OR IGNORE INTO workload_profiles (
                    workload_id, host_arch, workload_kind, compute_class,
                    exclusive_compute, seed_peak_gib
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    workload_id,
                    host_arch,
                    workload_kind,
                    compute_class.value,
                    1 if exclusive_compute else 0,
                    float(peak_gib),
                ),
            )
            conn.execute(
                """
                INSERT INTO workload_samples (
                    workload_id, host_id, host_arch, observed_at,
                    idle_gib, peak_gib, startup_seconds, tokens_per_sec, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    workload_id,
                    host_id,
                    host_arch,
                    ts,
                    idle_gib,
                    float(peak_gib),
                    startup_seconds,
                    tokens_per_sec,
                    notes,
                ),
            )
            rows = conn.execute(
                """
                SELECT idle_gib, peak_gib, startup_seconds, tokens_per_sec, observed_at
                FROM workload_samples
                WHERE workload_id = ? AND host_arch = ?
                ORDER BY id ASC
                """,
                (workload_id, host_arch),
            ).fetchall()

            peaks = [float(r["peak_gib"]) for r in rows]
            idles = [float(r["idle_gib"]) for r in rows if r["idle_gib"] is not None]
            startups = [float(r["startup_seconds"]) for r in rows if r["startup_seconds"] is not None]
            tps_vals = [float(r["tokens_per_sec"]) for r in rows if r["tokens_per_sec"] is not None]

            conn.execute(
                """
                UPDATE workload_profiles SET
                    observed_idle_gib = ?,
                    observed_peak_gib = ?,
                    p95_peak_gib = ?,
                    median_startup_seconds = ?,
                    median_tokens_per_sec = ?,
                    sample_count = ?,
                    last_observed_at = ?
                WHERE workload_id = ? AND host_arch = ?
                """,
                (
                    round(statistics.median(idles), 2) if idles else None,
                    round(max(peaks), 2),
                    round(_p95(peaks), 2),
                    round(statistics.median(startups), 2) if startups else None,
                    round(statistics.median(tps_vals), 2) if tps_vals else None,
                    len(rows),
                    rows[-1]["observed_at"],
                    workload_id,
                    host_arch,
                ),
            )
        return self.get_profile(workload_id, host_arch)  # type: ignore[return-value]

    def get_profile(self, workload_id: str, host_arch: str) -> WorkloadProfile | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM workload_profiles WHERE workload_id = ? AND host_arch = ?",
                (workload_id, host_arch),
            ).fetchone()
        return self._row_to_profile(row) if row else None

    def list_profiles(self) -> dict[tuple[str, str], WorkloadProfile]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM workload_profiles ORDER BY workload_id, host_arch"
            ).fetchall()
        return {
            (r["workload_id"], r["host_arch"]): self._row_to_profile(r)
            for r in rows
        }

    @staticmethod
    def _row_to_profile(row: sqlite3.Row) -> WorkloadProfile:
        return WorkloadProfile(
            workload_id=row["workload_id"],
            host_arch=row["host_arch"],
            workload_kind=row["workload_kind"],
            compute_class=ComputeClass(row["compute_class"]),
            exclusive_compute=bool(row["exclusive_compute"]),
            seed_peak_gib=float(row["seed_peak_gib"]),
            observed_idle_gib=float(row["observed_idle_gib"]) if row["observed_idle_gib"] is not None else None,
            observed_peak_gib=float(row["observed_peak_gib"]) if row["observed_peak_gib"] is not None else None,
            p95_peak_gib=float(row["p95_peak_gib"]) if row["p95_peak_gib"] is not None else None,
            median_startup_seconds=float(row["median_startup_seconds"]) if row["median_startup_seconds"] is not None else None,
            median_tokens_per_sec=float(row["median_tokens_per_sec"]) if row["median_tokens_per_sec"] is not None else None,
            sample_count=int(row["sample_count"]),
            last_observed_at=row["last_observed_at"],
        )

    def upsert_resident(self, alloc: ResidentAllocation) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO resident_allocations (
                    allocation_id, host_id, workload_id, model_id, endpoint_url,
                    priority, state, memory_gib, exclusive_compute, migratable,
                    idle_since, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(allocation_id) DO UPDATE SET
                    host_id=excluded.host_id,
                    workload_id=excluded.workload_id,
                    model_id=excluded.model_id,
                    endpoint_url=excluded.endpoint_url,
                    priority=excluded.priority,
                    state=excluded.state,
                    memory_gib=excluded.memory_gib,
                    exclusive_compute=excluded.exclusive_compute,
                    migratable=excluded.migratable,
                    idle_since=excluded.idle_since,
                    updated_at=excluded.updated_at
                """,
                (
                    alloc.allocation_id,
                    alloc.host_id,
                    alloc.workload_id,
                    alloc.model_id,
                    alloc.endpoint_url,
                    int(alloc.priority),
                    alloc.state.value,
                    float(alloc.memory_gib),
                    1 if alloc.exclusive_compute else 0,
                    1 if alloc.migratable else 0,
                    alloc.idle_since,
                    alloc.updated_at,
                ),
            )

    def remove_resident(self, allocation_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM resident_allocations WHERE allocation_id = ?",
                (allocation_id,),
            )
            return cur.rowcount > 0

    def list_residents(self, host_id: str | None = None) -> list[ResidentAllocation]:
        with self._connect() as conn:
            if host_id:
                rows = conn.execute(
                    "SELECT * FROM resident_allocations WHERE host_id = ? ORDER BY priority, allocation_id",
                    (host_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM resident_allocations ORDER BY host_id, priority, allocation_id"
                ).fetchall()
        return [
            ResidentAllocation(
                allocation_id=r["allocation_id"],
                host_id=r["host_id"],
                workload_id=r["workload_id"],
                model_id=r["model_id"],
                endpoint_url=r["endpoint_url"],
                priority=PriorityTier(int(r["priority"])),
                state=ResidentState(r["state"]),
                memory_gib=float(r["memory_gib"]),
                exclusive_compute=bool(r["exclusive_compute"]),
                migratable=bool(r["migratable"]),
                idle_since=r["idle_since"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def create_override(
        self,
        *,
        host_id: str,
        kind: str,
        reason: str,
        owner: str,
        reserve_gib: float | None = None,
        expires_at: str | None = None,
    ) -> OperatorOverride:
        if kind not in {"reserve_host", "drain_host", "reserve_memory"}:
            raise ValueError(f"Unsupported override kind: {kind!r}")
        ov = OperatorOverride(
            override_id=f"ov-{uuid.uuid4().hex[:12]}",
            host_id=host_id,
            kind=kind,
            reason=reason,
            owner=owner,
            reserve_gib=float(reserve_gib) if reserve_gib is not None else None,
            created_at=_utc_now(),
            expires_at=expires_at,
            active=True,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO operator_overrides (
                    override_id, host_id, kind, reason, owner,
                    reserve_gib, created_at, expires_at, active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    ov.override_id,
                    ov.host_id,
                    ov.kind,
                    ov.reason,
                    ov.owner,
                    ov.reserve_gib,
                    ov.created_at,
                    ov.expires_at,
                ),
            )
        return ov

    def release_override(self, override_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE operator_overrides SET active = 0 WHERE override_id = ? AND active = 1",
                (override_id,),
            )
            return cur.rowcount > 0

    def list_active_overrides(self, host_id: str | None = None) -> list[OperatorOverride]:
        with self._connect() as conn:
            if host_id:
                rows = conn.execute(
                    "SELECT * FROM operator_overrides WHERE active = 1 AND host_id = ? ORDER BY created_at",
                    (host_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM operator_overrides WHERE active = 1 ORDER BY host_id, created_at"
                ).fetchall()
        return [
            OperatorOverride(
                override_id=r["override_id"],
                host_id=r["host_id"],
                kind=r["kind"],
                reason=r["reason"],
                owner=r["owner"],
                reserve_gib=float(r["reserve_gib"]) if r["reserve_gib"] is not None else None,
                created_at=r["created_at"],
                expires_at=r["expires_at"],
                active=bool(r["active"]),
            )
            for r in rows
        ]

    def upsert_capability(self, binding: CapabilityBinding) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO capability_bindings (
                    capability, local_workload_id, local_model_id, default_priority,
                    required_capabilities_json, allow_hosted_fallback,
                    hosted_gateway_url, hosted_model_id, hosted_token_scope
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(capability) DO UPDATE SET
                    local_workload_id=excluded.local_workload_id,
                    local_model_id=excluded.local_model_id,
                    default_priority=excluded.default_priority,
                    required_capabilities_json=excluded.required_capabilities_json,
                    allow_hosted_fallback=excluded.allow_hosted_fallback,
                    hosted_gateway_url=excluded.hosted_gateway_url,
                    hosted_model_id=excluded.hosted_model_id,
                    hosted_token_scope=excluded.hosted_token_scope
                """,
                (
                    binding.capability,
                    binding.local_workload_id,
                    binding.local_model_id,
                    int(binding.default_priority),
                    json.dumps(sorted(binding.required_capabilities)),
                    1 if binding.allow_hosted_fallback else 0,
                    binding.hosted_gateway_url,
                    binding.hosted_model_id,
                    binding.hosted_token_scope,
                ),
            )

    def get_capability(self, capability: str) -> CapabilityBinding | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM capability_bindings WHERE capability = ?",
                (capability,),
            ).fetchone()
        if not row:
            return None
        return CapabilityBinding(
            capability=row["capability"],
            local_workload_id=row["local_workload_id"],
            local_model_id=row["local_model_id"],
            default_priority=PriorityTier(int(row["default_priority"])),
            required_capabilities=frozenset(json.loads(row["required_capabilities_json"])),
            allow_hosted_fallback=bool(row["allow_hosted_fallback"]),
            hosted_gateway_url=row["hosted_gateway_url"],
            hosted_model_id=row["hosted_model_id"],
            hosted_token_scope=row["hosted_token_scope"],
        )



def flush_model_page_cache(paths: Iterable[str | Path]) -> dict[str, int]:
    """Unprivileged GB10 unified-memory co-residency helper.

    On DGX Spark GB10 unified memory, loading large model checkpoints fills
    Linux file page cache (Cached / buff/cache) and drives MemFree low. The
    CUDA driver (cuDevicePrimaryCtxRetain) can fail with CUDA_ERROR_OUT_OF_MEMORY
    even when MemAvailable is high if MemFree is starved behind un-evicted
    checkpoint page cache. Advising POSIX_FADV_DONTNEED on owned model files
    reclaims tens of GiB back to MemFree in <1s without root privileges.
    """
    advised_files = 0
    advised_bytes = 0
    fadv = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadv is None or dontneed is None:
        return {"advised_files": 0, "advised_bytes": 0}
    for root in paths:
        root_path = Path(root)
        if not root_path.exists():
            continue
        candidates: Iterable[Path] = [root_path] if root_path.is_file() else root_path.rglob("*")
        for item in candidates:
            if item.is_symlink() or not item.is_file():
                continue
            try:
                size = item.stat().st_size
                fd = os.open(str(item), os.O_RDONLY)
                try:
                    fadv(fd, 0, 0, dontneed)
                    advised_files += 1
                    advised_bytes += size
                finally:
                    os.close(fd)
            except OSError:
                continue
    return {"advised_files": advised_files, "advised_bytes": advised_bytes}


def _default_db_path() -> Path:
    state_dir = os.environ.get("GPU_BROKER_STATE_DIR")
    if state_dir:
        return Path(state_dir) / "broker.sqlite3"
    return Path(__file__).resolve().parent / "state" / "broker.sqlite3"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fleet-broker",
        description="Fleet GPU empirical profile ledger, operator overrides, and capability resolver.",
    )
    parser.add_argument("--db", default=str(_default_db_path()), help="Path to SQLite broker DB")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record-sample", help="Record an empirical memory/throughput sample")
    p_rec.add_argument("--workload", required=True)
    p_rec.add_argument("--host", required=True)
    p_rec.add_argument("--arch", default="spark-gb10")
    p_rec.add_argument("--peak-gib", type=float, required=True)
    p_rec.add_argument("--idle-gib", type=float)
    p_rec.add_argument("--startup-s", type=float)
    p_rec.add_argument("--tps", type=float)
    p_rec.add_argument("--kind", default="llm")
    p_rec.add_argument("--notes", default="")

    sub.add_parser("profiles", help="List empirical workload profiles as JSON")

    p_ov = sub.add_parser("reserve", help="Create a P0 operator reservation on a host")
    p_ov.add_argument("--host", required=True)
    p_ov.add_argument("--reason", required=True)
    p_ov.add_argument("--owner", default="owner")
    p_ov.add_argument("--gib", type=float, default=None, help="Omit to reserve entire host")

    p_rel = sub.add_parser("release-override", help="Release an active operator override")
    p_rel.add_argument("--id", required=True)

    sub.add_parser("overrides", help="List active operator overrides")

    args = parser.parse_args(list(argv) if argv is not None else None)
    store = CoResidencyStore(args.db)

    if args.cmd == "record-sample":
        prof = store.record_sample(
            workload_id=args.workload,
            host_id=args.host,
            host_arch=args.arch,
            peak_gib=args.peak_gib,
            idle_gib=args.idle_gib,
            startup_seconds=args.startup_s,
            tokens_per_sec=args.tps,
            workload_kind=args.kind,
            notes=args.notes,
        )
        print(json.dumps(prof.to_dict(), indent=2))
        return 0

    if args.cmd == "profiles":
        profs = [p.to_dict() for p in store.list_profiles().values()]
        print(json.dumps(profs, indent=2))
        return 0

    if args.cmd == "reserve":
        kind = "reserve_memory" if args.gib is not None else "reserve_host"
        ov = store.create_override(
            host_id=args.host,
            kind=kind,
            reason=args.reason,
            owner=args.owner,
            reserve_gib=args.gib,
        )
        print(json.dumps(ov.to_dict(), indent=2))
        return 0

    if args.cmd == "release-override":
        ok = store.release_override(args.id)
        print(json.dumps({"override_id": args.id, "released": ok}, indent=2))
        return 0 if ok else 1

    if args.cmd == "overrides":
        print(json.dumps([o.to_dict() for o in store.list_active_overrides()], indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
