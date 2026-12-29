"""Machine-readable response contracts preserving the broker <-> app boundary.

The broker produces structured placement/availability responses; app owners (such
as Shadow Cauldron on ducasse) remain solely responsible for UI messaging, HTTP
status mapping, and app-side retry UX.
"""

from __future__ import annotations

from typing import Any

from .models import DecisionKind, EtaSource, PlacementDecision, iso_utc

SCHEMA_VERSION = "gpu-broker.availability.v1"


def format_shadow_cauldron_response(decision: PlacementDecision) -> dict[str, Any]:
    """Serialize a PlacementDecision into the Shadow Cauldron integration contract.

    Key guarantees for `temporarily_unavailable`:
    - Explicit `silent_queue: false` (caller must tell the user to try again later).
    - `estimated_available_at` is strictly optional (`null` when unknown, stale, or
      overrun) and NEVER derived from lease renewal expiry.
    - `retry_after_seconds` is always separated from `estimated_available_at`.
    """
    if decision.decision == DecisionKind.TEMPORARILY_UNAVAILABLE:
        avail = decision.availability
        eta_iso = (
            iso_utc(avail.estimated_available_at)
            if avail is not None and avail.eta_source != EtaSource.UNKNOWN
            else None
        )
        eta_source = (
            avail.eta_source.value
            if avail is not None and eta_iso is not None
            else EtaSource.UNKNOWN.value
        )
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "temporarily_unavailable",
            "reason": decision.reason,
            "silent_queue": False,
            "retry_after_seconds": decision.retry_after_seconds,
            "estimated_available_at": eta_iso,
            "eta_source": eta_source,
            "checked_hosts": list(decision.checked_hosts),
            "evaluated_at": iso_utc(decision.evaluated_at),
            "host_summaries": [
                {
                    "host_id": ev.host_id,
                    "compatible": ev.structurally_compatible,
                    "blocking_reasons": list(ev.blocking_reasons),
                }
                for ev in decision.evaluations
            ],
        }

    if decision.decision == DecisionKind.NO_COMPATIBLE_HOST:
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "no_compatible_host",
            "reason": decision.reason,
            "silent_queue": False,
            "checked_hosts": list(decision.checked_hosts),
            "evaluated_at": iso_utc(decision.evaluated_at),
            "host_summaries": [
                {
                    "host_id": ev.host_id,
                    "compatible": ev.structurally_compatible,
                    "blocking_reasons": list(ev.blocking_reasons),
                }
                for ev in decision.evaluations
            ],
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "status": decision.decision.value,
        "reason": decision.reason,
        "recommended_host": decision.recommended_host,
        "recommended_endpoint": decision.recommended_endpoint,
        "yield_reservation_ids": list(decision.yield_reservation_ids),
        "fallback_hosts": list(decision.fallback_hosts),
        "checked_hosts": list(decision.checked_hosts),
        "evaluated_at": iso_utc(decision.evaluated_at),
    }
