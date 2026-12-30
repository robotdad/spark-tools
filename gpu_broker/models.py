"""Domain models for the Ambrose GPU Broker (stdlib-only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def ensure_utc(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def iso_utc(dt: datetime | None) -> str | None:
    """Format a UTC datetime as RFC 3339 Z string, or None."""
    if dt is None:
        return None
    return ensure_utc(dt).isoformat().replace("+00:00", "Z")


def parse_iso_utc(value: str | None) -> datetime | None:
    """Parse an RFC 3339 / ISO-8601 UTC string back into a UTC datetime."""
    if value is None:
        return None
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    return ensure_utc(datetime.fromisoformat(normalized))


class WorkloadClass(str, Enum):
    """Scheduling priority and preemption semantics."""

    PROTECTED_NON_PREEMPTIBLE = "protected_non_preemptible"
    INTERACTIVE = "interactive"
    PRIORITY_BACKGROUND = "priority_background"
    YIELDABLE_BACKFILL = "yieldable_backfill"


class WorkloadType(str, Enum):
    """High-level compute workload category."""

    LLM_SERVE = "llm_serve"
    LLM_INFERENCE = "llm_inference"
    IMAGE_GEN = "image_gen"
    VIDEO_GEN = "video_gen"
    TRAINING = "training"
    MEDIA_ANALYSIS = "media_analysis"
    CUSTOM = "custom"


class TelemetryConfidence(str, Enum):
    """Quality of the latest host telemetry observation."""

    FRESH = "fresh"
    STALE = "stale"
    LIVENESS_ONLY = "liveness_only"
    UNREACHABLE = "unreachable"


class GuardMode(str, Enum):
    """Host-side ComfyUI/Shadow admission guard behavior."""

    ZERO_FOREIGN_PID = "zero_foreign_pid"
    CO_RESIDENT_ALLOWLIST = "co_resident_allowlist"
    NONE = "none"


class LeaseKind(str, Enum):
    """Distinguishes ordinary soft leases from protected multi-hour/day runs."""

    ORDINARY = "ordinary"
    PROTECTED = "protected"


class LeaseState(str, Enum):
    """Lifecycle state of a broker reservation record."""

    ACTIVE = "active"
    PROTECTED_UNRENEWED = "protected_unrenewed"
    EXITING_GRACE = "exiting_grace"
    RELEASED = "released"
    EXPIRED = "expired"


class JobLifecycleState(str, Enum):
    """Job- or supervisor-level lifecycle state independent of GPU occupancy."""

    RUNNING = "running"
    CHECKPOINTING = "checkpointing"
    EXITED = "exited"
    COMPLETED = "completed"
    FAILED = "failed"
    UNKNOWN = "unknown"


class JobEvidenceSource(str, Enum):
    """Provenance of a job-level lifecycle observation."""

    SUPERVISOR = "supervisor"
    SYSTEMD_UNIT = "systemd_unit"
    PROCESS_TABLE = "process_table"
    JOB_COMPLETION_RECORD = "job_completion_record"
    UNTRUSTED = "untrusted"


class ActorRole(str, Enum):
    """Authorization scope for broker ledger operations."""

    READ_ONLY = "read_only"
    LEASE_HOLDER = "lease_holder"
    OWNER = "owner"


@dataclass(frozen=True)
class Actor:
    """Authenticated caller identity and role for ledger operations."""

    principal: str
    role: ActorRole


class EtaSource(str, Enum):
    """Provenance of an optional availability estimate."""

    OWNER_ESTIMATE = "owner_estimate"
    JOB_PROGRESS = "job_progress"
    UNKNOWN = "unknown"


class DecisionKind(str, Enum):
    """Broker scheduling outcome."""

    REUSE_WARM = "reuse_warm"
    PLACE = "place"
    PLACE_YIELD_BACKFILL = "place_yield_backfill"
    QUEUE = "queue"
    TEMPORARILY_UNAVAILABLE = "temporarily_unavailable"
    NO_COMPATIBLE_HOST = "no_compatible_host"


@dataclass(frozen=True)
class GpuProcess:
    """An observed GPU compute process on a host."""

    pid: int
    name: str
    vram_mib: float
    service_unit: str | None = None
    owner_initiated: bool = False
    protected_service: bool = False
    worker_class: str | None = None


@dataclass(frozen=True)
class ObservedHoldMarker:
    """Read-only observation of an Ambrose hold marker file on a host (host local clock)."""

    hold_id: str
    age_seconds: float
    fresh_within_window: bool


@dataclass(frozen=True)
class ObservedCoResidentEndpoint:
    """Read-only observation of a co-resident warm inference endpoint (e.g. vLLM)."""

    service_name: str
    port: int
    probe_ok: bool
    requests_running: int = 0
    requests_waiting: int = 0
    requests_total: int | None = None
    last_activity_age_seconds: float | None = None
    cooldown_active: bool = False
    model_name: str | None = None


@dataclass(frozen=True)
class ObservedWorker:
    """Privacy-minimal observation of a known background/backfill worker process.

    Carries only worker family/role classification and GPU/lock occupancy state —
    never media titles, file paths, or raw command-line arguments.
    """

    worker_family: str
    worker_class: str
    worker_role: str
    pid: int
    yieldable: bool = True
    active_on_gpu: bool = False
    gpu_vram_mib: float = 0.0
    gpu_lock_held: bool = False


@dataclass(frozen=True)
class JobObservation:
    """Fresh, instance-bound job or supervisor lifecycle observation on a host.

    Absent GPU activity alone is never sufficient to prove a protected job exited
    (e.g. during long CPU checkpoints or worker handoffs). Releasing a protected
    run without explicit owner release requires fresh, trustworthy job-level
    completion or process/supervisor exit evidence tied to the exact job instance.
    """

    job_instance_id: str
    state: JobLifecycleState
    observed_at: datetime
    source: JobEvidenceSource = JobEvidenceSource.SUPERVISOR
    confidence: TelemetryConfidence = TelemetryConfidence.FRESH
    trustworthy: bool = True
    reservation_id: str | None = None
    service_unit: str | None = None
    supervisor_alive: bool | None = None
    exit_code: int | None = None
    exited_at: datetime | None = None


@dataclass(frozen=True)
class HostSnapshot:
    """Point-in-time telemetry and capability view of one GPU host.

    Note: Memory caps, runtimes, and overflow flags are passed as data so policy
    remains configurable and no unapproved numerical ceilings are hardcoded.
    """

    host_id: str
    os: str
    gpu_model: str
    total_vram_gib: float
    free_vram_gib: float | None
    mem_available_gib: float | None
    disk_free_gib: float | None
    disk_used_pct: float | None
    telemetry_confidence: TelemetryConfidence
    observed_at: datetime
    runtimes: frozenset[str] = field(default_factory=frozenset)
    cached_models: frozenset[str] = field(default_factory=frozenset)
    warm_models: frozenset[str] = field(default_factory=frozenset)
    warm_endpoints: dict[str, str] = field(default_factory=dict)
    gpu_processes: tuple[GpuProcess, ...] = ()
    observed_workers: tuple[ObservedWorker, ...] = ()
    observed_hold_markers: tuple[ObservedHoldMarker, ...] = ()
    co_resident_endpoints: tuple[ObservedCoResidentEndpoint, ...] = ()
    co_resident_cooldown_seconds: float = 45.0
    job_observations: tuple[JobObservation, ...] = ()
    active_locks: frozenset[str] = field(default_factory=frozenset)
    shadow_guard_mode: GuardMode = GuardMode.NONE
    allowed_co_resident_services: frozenset[str] = field(default_factory=frozenset)
    shadow_min_mem_available_gib: float | None = None
    allow_automatic_spillover: bool = True
    is_workstation: bool = False
    human_desktop_active: bool = False
    desktop_vram_gib: float = 0.0
    max_usable_vram_gib: float | None = None
    min_disk_free_gib: float = 0.0
    unified_memory: bool = False


@dataclass(frozen=True)
class ReservationRecord:
    """A soft lease or protected non-preemptible reservation held in the broker."""

    reservation_id: str
    host_id: str
    kind: LeaseKind
    state: LeaseState
    requester: str
    workload_class: WorkloadClass
    est_vram_gib: float
    created_at: datetime
    lease_expires_at: datetime
    requires_exclusive_gpu: bool = False
    startup_grace_until: datetime | None = None
    job_instance_id: str | None = None
    anchor_process_name: str | None = None
    anchor_service_unit: str | None = None
    anchor_pids: tuple[int, ...] = ()
    anchor_supervisor_pids: tuple[int, ...] = ()
    estimated_available_at: datetime | None = None
    eta_source: EtaSource = EtaSource.UNKNOWN
    exit_first_observed_at: datetime | None = None
    exit_grace_seconds: int = 180
    max_exit_evidence_age_seconds: int = 300
    reason: str = ""


@dataclass(frozen=True)
class PlacementRequest:
    """An agent or service request for GPU placement or availability guidance."""

    requester: str
    workload_class: WorkloadClass
    workload_type: WorkloadType
    runtime: str
    est_vram_gib: float
    model_id: str | None = None
    requires_disk_gib: float = 0.0
    requires_exclusive_gpu: bool = False
    shadow_guard_sensitive: bool = False
    allow_warm_reuse: bool = True
    target_host: str | None = None
    allow_overflow_hosts: bool = False
    interactive_no_silent_queue: bool = True
    retry_after_seconds_hint: int | None = None
    required_os: str | None = None


@dataclass(frozen=True)
class AvailabilityEstimate:
    """Optional credible availability ETA, strictly separated from retry guidance."""

    estimated_available_at: datetime | None
    eta_source: EtaSource

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimated_available_at": iso_utc(self.estimated_available_at),
            "eta_source": self.eta_source.value,
        }


@dataclass(frozen=True)
class HostEvaluation:
    """Transparent per-host evaluation emitted for auditability and debugging."""

    host_id: str
    structurally_compatible: bool
    eligible_now: bool
    effective_free_gib: float | None
    warm_match: bool
    cached_match: bool
    yieldable_reservation_ids: tuple[str, ...] = ()
    blocking_reasons: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_id": self.host_id,
            "structurally_compatible": self.structurally_compatible,
            "eligible_now": self.eligible_now,
            "effective_free_gib": (
                round(self.effective_free_gib, 2)
                if self.effective_free_gib is not None
                else None
            ),
            "warm_match": self.warm_match,
            "cached_match": self.cached_match,
            "yieldable_reservation_ids": list(self.yieldable_reservation_ids),
            "blocking_reasons": list(self.blocking_reasons),
            "notes": list(self.notes),
            "score": round(self.score, 2),
        }


@dataclass(frozen=True)
class PlacementDecision:
    """Structured broker decision returned to callers and app adapters."""

    decision: DecisionKind
    reason: str
    evaluated_at: datetime
    recommended_host: str | None = None
    recommended_endpoint: str | None = None
    yield_reservation_ids: tuple[str, ...] = ()
    retry_after_seconds: int | None = None
    availability: AvailabilityEstimate | None = None
    fallback_hosts: tuple[str, ...] = ()
    checked_hosts: tuple[str, ...] = ()
    evaluations: tuple[HostEvaluation, ...] = ()
    caveats: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "decision": self.decision.value,
            "reason": self.reason,
            "evaluated_at": iso_utc(self.evaluated_at),
            "recommended_host": self.recommended_host,
            "recommended_endpoint": self.recommended_endpoint,
            "yield_reservation_ids": list(self.yield_reservation_ids),
            "retry_after_seconds": self.retry_after_seconds,
            "availability": (
                self.availability.to_dict() if self.availability is not None else None
            ),
            "fallback_hosts": list(self.fallback_hosts),
            "checked_hosts": list(self.checked_hosts),
            "evaluations": [e.to_dict() for e in self.evaluations],
            "caveats": list(self.caveats),
        }
        return payload
