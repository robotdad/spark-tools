"""Reservation & protection lifecycle rules for ordinary leases and protected runs.

Pure deterministic transitions shared directly by the SQLite ledger (`store.py`)
so persistence never diverges from scheduling or safety invariants.

Key invariant for protected runs:
- Absent GPU activity alone is ALWAYS inconclusive (training runs can checkpoint,
  run CPU-only phases, or transition between worker processes far longer than
  `exit_grace_seconds`, even after a lost client heartbeat).
- Releasing a protected run without explicit authorized owner release requires
  fresh, trustworthy job-level completion or process/supervisor exit evidence
  bound to the exact job instance, with no contradictory live GPU or job/supervisor
  evidence, sustained continuously across `exit_grace_seconds`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime

from .models import (
    AvailabilityEstimate,
    EtaSource,
    GpuProcess,
    HostSnapshot,
    JobEvidenceSource,
    JobLifecycleState,
    JobObservation,
    LeaseKind,
    LeaseState,
    ReservationRecord,
    TelemetryConfidence,
    ensure_utc,
)

_TERMINAL_JOB_STATES = frozenset(
    {
        JobLifecycleState.EXITED,
        JobLifecycleState.COMPLETED,
        JobLifecycleState.FAILED,
    }
)
_ALIVE_JOB_STATES = frozenset(
    {
        JobLifecycleState.RUNNING,
        JobLifecycleState.CHECKPOINTING,
    }
)
_FUTURE_SKEW_TOLERANCE_SECONDS = 5.0


@dataclass(frozen=True)
class EffectiveReservation:
    """Result of reconciling a stored reservation with live/fixture host telemetry."""

    record: ReservationRecord
    is_blocking: bool
    anchor_observed: bool | None
    credible_eta: AvailabilityEstimate
    transition_note: str | None = None


def _matches_anchor(record: ReservationRecord, proc: GpuProcess) -> bool:
    """Return True if an observed GPU process matches this reservation's host anchor."""
    if record.anchor_pids and proc.pid in record.anchor_pids:
        return True
    if record.anchor_service_unit and proc.service_unit == record.anchor_service_unit:
        return True
    if record.anchor_process_name and proc.name == record.anchor_process_name:
        return True
    return False


def _has_explicit_gpu_anchor(record: ReservationRecord) -> bool:
    return bool(
        record.anchor_pids or record.anchor_service_unit or record.anchor_process_name
    )


def _anchor_status(
    record: ReservationRecord,
    host: HostSnapshot | None,
) -> tuple[bool | None, float]:
    """Inspect host telemetry for this reservation's GPU workload anchor.

    Returns (anchor_observed, observed_anchor_vram_gib).
    anchor_observed is None when host telemetry cannot be trusted.
    """
    if host is None or host.telemetry_confidence != TelemetryConfidence.FRESH:
        return None, 0.0

    if _has_explicit_gpu_anchor(record):
        matched = [p for p in host.gpu_processes if _matches_anchor(record, p)]
        if matched:
            return True, sum(p.vram_mib for p in matched) / 1024.0
        return False, 0.0

    # Fallback when no GPU process anchor was supplied: treat any non-protected active GPU
    # compute process as evidence the workload may still be running (fail closed).
    non_protected = [p for p in host.gpu_processes if not p.protected_service]
    if non_protected:
        return True, sum(p.vram_mib for p in non_protected) / 1024.0
    return False, 0.0


def _explicit_anchor_vram_gib(record: ReservationRecord, host: HostSnapshot | None) -> float:
    """Return observed GPU VRAM (GiB) attributable specifically to this record's anchor."""
    if host is None or host.telemetry_confidence != TelemetryConfidence.FRESH:
        return 0.0
    if not _has_explicit_gpu_anchor(record):
        return 0.0
    matched = [p for p in host.gpu_processes if _matches_anchor(record, p)]
    return sum(p.vram_mib for p in matched) / 1024.0


def _observation_conflicts_on_reservation_id(
    record: ReservationRecord,
    obs: JobObservation,
) -> bool:
    """Detect an observation targeting this reservation with conflicting instance/unit identity."""
    if obs.reservation_id != record.reservation_id:
        return False
    if record.job_instance_id is not None and obs.job_instance_id != record.job_instance_id:
        return True
    if (
        record.anchor_service_unit is not None
        and obs.service_unit is not None
        and obs.service_unit != record.anchor_service_unit
    ):
        return True
    return False


def _matches_job_instance(record: ReservationRecord, obs: JobObservation) -> bool:
    """Strict instance-binding check for job/supervisor lifecycle observations."""
    if not obs.job_instance_id:
        return False
    if record.job_instance_id is not None:
        if obs.job_instance_id != record.job_instance_id:
            return False
        if obs.reservation_id is not None and obs.reservation_id != record.reservation_id:
            return False
    else:
        # Without an explicit job_instance_id on the reservation, require explicit reservation_id binding.
        if obs.reservation_id != record.reservation_id:
            return False
    if (
        record.anchor_service_unit is not None
        and obs.service_unit is not None
        and obs.service_unit != record.anchor_service_unit
    ):
        return False
    return True


def _is_fresh_trustworthy_exit_evidence(
    record: ReservationRecord,
    obs: JobObservation,
    now_utc: datetime,
) -> bool:
    """Return True iff `obs` is fresh, trustworthy terminal exit evidence for this reservation."""
    if obs.state not in _TERMINAL_JOB_STATES:
        return False
    if not obs.trustworthy or obs.source == JobEvidenceSource.UNTRUSTED:
        return False
    if obs.confidence != TelemetryConfidence.FRESH:
        return False
    if obs.supervisor_alive is True:
        return False

    created_utc = ensure_utc(record.created_at)
    obs_utc = ensure_utc(obs.observed_at)
    if obs_utc < created_utc:
        return False
    if obs.exited_at is not None:
        exited_utc = ensure_utc(obs.exited_at)
        if exited_utc < created_utc:
            return False
        if (exited_utc - now_utc).total_seconds() > _FUTURE_SKEW_TOLERANCE_SECONDS:
            return False
        if (exited_utc - obs_utc).total_seconds() > 5.0:
            return False

    age_seconds = (now_utc - obs_utc).total_seconds()
    if age_seconds > record.max_exit_evidence_age_seconds:
        return False
    if (obs_utc - now_utc).total_seconds() > _FUTURE_SKEW_TOLERANCE_SECONDS:
        return False

    return True


def _evaluate_protected_exit_evidence(
    record: ReservationRecord,
    host: HostSnapshot,
    now_utc: datetime,
) -> tuple[bool, str]:
    """Determine whether fresh, trustworthy, non-contradictory job exit evidence exists.

    Returns (exit_confirmed, note). Missing, stale, untrustworthy, or contradictory
    evidence ALWAYS returns (False, reason) to preserve protection.
    """
    if any(_observation_conflicts_on_reservation_id(record, o) for o in host.job_observations):
        return False, "protected_preserved_contradictory_job_instance"

    matched = [o for o in host.job_observations if _matches_job_instance(record, o)]
    if not matched:
        return False, "protected_preserved_absent_gpu_inconclusive"

    has_terminal = any(o.state in _TERMINAL_JOB_STATES for o in matched)
    has_alive = any(
        o.state in _ALIVE_JOB_STATES or o.supervisor_alive is True for o in matched
    )
    has_unknown = any(o.state == JobLifecycleState.UNKNOWN for o in matched)

    if has_alive:
        if has_terminal:
            return False, "protected_preserved_contradictory_exit_evidence"
        return False, "protected_preserved_job_or_supervisor_alive"

    if has_unknown:
        if has_terminal:
            return False, "protected_preserved_contradictory_exit_evidence"
        return False, "protected_preserved_job_state_unknown"

    fresh_valid_exits = [
        o for o in matched if _is_fresh_trustworthy_exit_evidence(record, o, now_utc)
    ]
    if not fresh_valid_exits:
        return False, "protected_preserved_stale_or_untrusted_exit_evidence"

    return True, "protected_confirmed_job_exit_evidence"


def credible_eta_for(record: ReservationRecord, now: datetime) -> AvailabilityEstimate:
    """Extract a credible availability ETA, strictly NEVER using lease_expires_at.

    - Only OWNER_ESTIMATE or JOB_PROGRESS are credible sources.
    - If estimated_available_at is missing or already in the past (overrun/stale),
      degrade cleanly to (None, EtaSource.UNKNOWN).
    """
    now_utc = ensure_utc(now)
    if record.eta_source not in (EtaSource.OWNER_ESTIMATE, EtaSource.JOB_PROGRESS):
        return AvailabilityEstimate(None, EtaSource.UNKNOWN)
    if record.estimated_available_at is None:
        return AvailabilityEstimate(None, EtaSource.UNKNOWN)

    eta_utc = ensure_utc(record.estimated_available_at)
    if eta_utc <= now_utc:
        # Overrun or stale ETA: never return negative/stale times or fall back to lease expiry.
        return AvailabilityEstimate(None, EtaSource.UNKNOWN)
    return AvailabilityEstimate(eta_utc, record.eta_source)


def explicit_owner_release(record: ReservationRecord) -> ReservationRecord:
    """Explicit authorized release immediately clears an ordinary or protected record."""
    return replace(
        record,
        state=LeaseState.RELEASED,
        exit_first_observed_at=None,
    )


def unmaterialized_vram_gib(
    record: ReservationRecord,
    host: HostSnapshot | None,
    now: datetime,
) -> float:
    """Compute remaining unmaterialized VRAM during startup grace or protected GPU dips.

    - Ordinary leases: active only during `startup_grace_until` so concurrent
      allocations cannot double-book before weights load, without double-counting
      VRAM already materialized by this reservation's explicit anchor.
    - Protected runs: preserved while the protected reservation is active/unrenewed
      so a non-exclusive protected run cannot lose its VRAM budget during a CPU
      checkpoint dip; materialized anchor VRAM is subtracted to avoid double-counting.
    """
    now_utc = ensure_utc(now)
    in_startup_grace = (
        record.startup_grace_until is not None
        and now_utc <= ensure_utc(record.startup_grace_until)
    )
    is_protected_active = (
        record.kind == LeaseKind.PROTECTED
        and record.state not in (LeaseState.RELEASED, LeaseState.EXPIRED)
    )
    if not in_startup_grace and not is_protected_active:
        return 0.0

    observed_anchor_gib = _explicit_anchor_vram_gib(record, host)
    return max(0.0, record.est_vram_gib - observed_anchor_gib)


def evaluate_reservation(
    record: ReservationRecord,
    host: HostSnapshot | None,
    now: datetime,
) -> EffectiveReservation:
    """Reconcile a reservation against current time and host telemetry."""
    now_utc = ensure_utc(now)

    if record.state in (LeaseState.RELEASED, LeaseState.EXPIRED):
        return EffectiveReservation(
            record=record,
            is_blocking=False,
            anchor_observed=None,
            credible_eta=AvailabilityEstimate(None, EtaSource.UNKNOWN),
            transition_note="already_inactive",
        )

    anchor_observed, _ = _anchor_status(record, host)

    # --- Ordinary soft lease ---
    if record.kind == LeaseKind.ORDINARY:
        if now_utc >= ensure_utc(record.lease_expires_at):
            expired = replace(record, state=LeaseState.EXPIRED, exit_first_observed_at=None)
            return EffectiveReservation(
                record=expired,
                is_blocking=False,
                anchor_observed=anchor_observed,
                credible_eta=AvailabilityEstimate(None, EtaSource.UNKNOWN),
                transition_note="ordinary_lease_expired",
            )

        return EffectiveReservation(
            record=record,
            is_blocking=True,
            anchor_observed=anchor_observed,
            credible_eta=credible_eta_for(record, now_utc),
            transition_note=None,
        )

    # --- Protected non-preemptible run (hours or days) ---
    base_state = (
        LeaseState.PROTECTED_UNRENEWED
        if now_utc >= ensure_utc(record.lease_expires_at)
        else LeaseState.ACTIVE
    )

    # 1. Fail closed on uncertain, stale, liveness-only, or unreachable host telemetry.
    if anchor_observed is None or host is None:
        updated = replace(record, state=base_state, exit_first_observed_at=None)
        return EffectiveReservation(
            record=updated,
            is_blocking=True,
            anchor_observed=None,
            credible_eta=credible_eta_for(updated, now_utc),
            transition_note="protected_preserved_uncertain_telemetry",
        )

    # 2. GPU workload still observed on host -> stays protected even if heartbeat lapsed,
    #    ETA overran, or a contradictory job observation claims exit.
    if anchor_observed is True:
        contradictory_claim = any(
            _matches_job_instance(record, o) and o.state in _TERMINAL_JOB_STATES
            for o in host.job_observations
        )
        if contradictory_claim:
            note: str | None = "protected_preserved_contradictory_gpu_still_active"
        elif base_state == LeaseState.PROTECTED_UNRENEWED:
            note = "protected_unrenewed_but_active_on_host"
        else:
            note = None
        updated = replace(record, state=base_state, exit_first_observed_at=None)
        return EffectiveReservation(
            record=updated,
            is_blocking=True,
            anchor_observed=True,
            credible_eta=credible_eta_for(updated, now_utc),
            transition_note=note,
        )

    # 3. Host telemetry is FRESH and GPU anchor is NOT observed.
    #    During startup grace window, never treat a launching job as exited.
    if record.startup_grace_until is not None and now_utc <= ensure_utc(record.startup_grace_until):
        updated = replace(record, state=base_state, exit_first_observed_at=None)
        return EffectiveReservation(
            record=updated,
            is_blocking=True,
            anchor_observed=False,
            credible_eta=credible_eta_for(updated, now_utc),
            transition_note="protected_within_startup_grace",
        )

    # 4. Absent GPU activity alone is INCONCLUSIVE (e.g. long CPU checkpoint or worker handoff).
    #    Require fresh, trustworthy, non-contradictory job/supervisor exit evidence tied to
    #    the exact job instance before entering or advancing exit grace.
    exit_confirmed, evidence_note = _evaluate_protected_exit_evidence(record, host, now_utc)
    if not exit_confirmed:
        updated = replace(record, state=base_state, exit_first_observed_at=None)
        return EffectiveReservation(
            record=updated,
            is_blocking=True,
            anchor_observed=False,
            credible_eta=credible_eta_for(updated, now_utc),
            transition_note=evidence_note,
        )

    # 5. Confirmed exit evidence + absent GPU -> apply exit grace window before release.
    first_absent = (
        ensure_utc(record.exit_first_observed_at)
        if record.exit_first_observed_at is not None
        else now_utc
    )
    absent_seconds = (now_utc - first_absent).total_seconds()
    if absent_seconds >= record.exit_grace_seconds:
        released = replace(
            record,
            state=LeaseState.RELEASED,
            exit_first_observed_at=first_absent,
        )
        return EffectiveReservation(
            record=released,
            is_blocking=False,
            anchor_observed=False,
            credible_eta=AvailabilityEstimate(None, EtaSource.UNKNOWN),
            transition_note="protected_released_after_confirmed_exit_grace",
        )

    exiting = replace(
        record,
        state=LeaseState.EXITING_GRACE,
        exit_first_observed_at=first_absent,
    )
    return EffectiveReservation(
        record=exiting,
        is_blocking=True,
        anchor_observed=False,
        credible_eta=credible_eta_for(exiting, now_utc),
        transition_note="protected_exit_grace_pending",
    )
