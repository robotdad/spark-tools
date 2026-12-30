"""Transport-agnostic scoped MCP tool server & JSON-RPC 2.0 dispatcher (Slice 3).

Provides real callable MCP tools wired directly to `BrokerService`, `BrokerStore`,
and `FleetTelemetryCollector` — zero stubs and zero live network listeners.

Security invariants enforced at the MCP boundary:
1. Trusted caller identity (`Actor`) is supplied ONLY by the server/transport auth
   context (`actor` parameter to `list_tools`/`call_tool`/`handle_jsonrpc`), NEVER
   parsed from tool arguments.
2. Time and host/job telemetry come ONLY from server-side `BrokerService` context.
3. `tools/list` advertises only tools authorized for `actor.role`, AND `tools/call`
   independently re-verifies role authorization on dispatch.
4. Every tool input is strictly validated against its discoverable JSON Schema
   (`additionalProperties: false`), explicitly rejecting spoofed identity, role,
   clock, or host-observation fields.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

from .models import (
    Actor,
    ActorRole,
    EtaSource,
    PlacementRequest,
    WorkloadClass,
    WorkloadType,
    parse_iso_utc,
)
from .preemption import (
    DEFAULT_TTL_SECONDS,
    MAX_TTL_SECONDS,
    MIN_TTL_SECONDS,
    DyadPreemptionController,
    PreemptionError,
)
from .service import BrokerService, _UNSET
from .store import (
    AuthorizationError,
    ReservationNotFoundError,
    ReservationStateError,
)

MCP_PROTOCOL_VERSION = "2025-03-26"
SUPPORTED_MCP_PROTOCOL_VERSIONS = frozenset({"2024-11-05", "2025-03-26", "2025-06-18"})

# Fields that MUST NEVER be supplied by callers (always server-side context).
FORBIDDEN_CONTEXT_ARGUMENTS = frozenset(
    {
        "actor",
        "actor_role",
        "collected_at",
        "evaluated_at",
        "host_snapshots",
        "hosts",
        "job_observations",
        "now",
        "principal",
        "requester",
        "role",
        "snapshots",
        "telemetry",
        "timestamp",
    }
)

_ORDINARY_WORKLOAD_CLASSES = [
    WorkloadClass.INTERACTIVE.value,
    WorkloadClass.PRIORITY_BACKGROUND.value,
    WorkloadClass.YIELDABLE_BACKFILL.value,
]
_ALL_WORKLOAD_CLASSES = [wc.value for wc in WorkloadClass]
_ALL_WORKLOAD_TYPES = [wt.value for wt in WorkloadType]
_ALL_ETA_SOURCES = [es.value for es in EtaSource]


class SchemaValidationError(Exception):
    """Raised when MCP tool arguments violate the tool's JSON Schema."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "INVALID_ARGUMENT",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


def _validate_value(value: Any, schema: dict[str, Any], path: str) -> None:
    expected_type = schema.get("type")
    if expected_type is not None:
        allowed_types = (
            expected_type if isinstance(expected_type, list) else [expected_type]
        )
        matched = False
        for t in allowed_types:
            if t == "null" and value is None:
                matched = True
            elif t == "boolean" and isinstance(value, bool):
                matched = True
            elif t == "integer" and _is_int(value):
                matched = True
            elif t == "number" and _is_number(value):
                matched = True
            elif t == "string" and isinstance(value, str):
                matched = True
            elif t == "array" and isinstance(value, list):
                matched = True
            elif t == "object" and isinstance(value, dict):
                matched = True
        if not matched:
            raise SchemaValidationError(
                f"invalid type at {path}: expected {expected_type}, got {type(value).__name__}",
                details={"path": path},
            )

    if value is None:
        return

    if "enum" in schema and value not in schema["enum"]:
        raise SchemaValidationError(
            f"invalid value at {path}: {value!r} not in {schema['enum']}",
            details={"path": path, "allowed": list(schema["enum"])},
        )

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise SchemaValidationError(
                f"string at {path} shorter than minLength {schema['minLength']}",
                details={"path": path},
            )
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise SchemaValidationError(
                f"string at {path} exceeds maxLength {schema['maxLength']}",
                details={"path": path},
            )
        if schema.get("format") == "date-time":
            try:
                parsed = parse_iso_utc(value)
                if parsed is None:
                    raise ValueError("empty timestamp")
            except ValueError as exc:
                raise SchemaValidationError(
                    f"invalid ISO-8601 date-time at {path}: {value!r}",
                    details={"path": path, "reason": str(exc)},
                ) from exc

    if _is_number(value):
        num = float(value)
        if "minimum" in schema and num < float(schema["minimum"]):
            raise SchemaValidationError(
                f"value at {path} ({num}) < minimum ({schema['minimum']})",
                details={"path": path},
            )
        if "exclusiveMinimum" in schema and num <= float(schema["exclusiveMinimum"]):
            raise SchemaValidationError(
                f"value at {path} ({num}) <= exclusiveMinimum ({schema['exclusiveMinimum']})",
                details={"path": path},
            )
        if "maximum" in schema and num > float(schema["maximum"]):
            raise SchemaValidationError(
                f"value at {path} ({num}) > maximum ({schema['maximum']})",
                details={"path": path},
            )

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise SchemaValidationError(
                f"array at {path} has fewer than {schema['minItems']} items",
                details={"path": path},
            )
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise SchemaValidationError(
                f"array at {path} exceeds {schema['maxItems']} items",
                details={"path": path},
            )
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                _validate_value(item, item_schema, f"{path}[{idx}]")

    if isinstance(value, dict):
        properties = schema.get("properties", {})
        required = schema.get("required", [])

        # Explicitly reject spoofed identity, role, clock, or telemetry keys first.
        forbidden = sorted(
            k for k in value if k in FORBIDDEN_CONTEXT_ARGUMENTS and k not in properties
        )
        if forbidden:
            raise SchemaValidationError(
                f"caller-supplied server-context field(s) forbidden: {', '.join(forbidden)}",
                code="FORBIDDEN_ARGUMENT",
                details={"forbidden_keys": forbidden},
            )

        if schema.get("additionalProperties") is False:
            unknown = sorted(k for k in value if k not in properties)
            if unknown:
                raise SchemaValidationError(
                    f"unknown argument(s) at {path}: {', '.join(unknown)}",
                    details={"unknown_keys": unknown},
                )

        for req_key in required:
            if req_key not in value:
                raise SchemaValidationError(
                    f"missing required argument: {req_key}",
                    details={"missing_key": req_key},
                )

        for k, v in value.items():
            if k in properties:
                _validate_value(v, properties[k], f"{path}.{k}")


def validate_against_schema(arguments: Any, schema: dict[str, Any]) -> dict[str, Any]:
    """Validate an MCP tool argument object against its JSON Schema."""
    if not isinstance(arguments, dict):
        raise SchemaValidationError("tool arguments must be a JSON object")
    _validate_value(arguments, schema, "arguments")
    return arguments


@dataclass(frozen=True)
class McpToolResult:
    """Structured MCP tool execution outcome."""

    ok: bool
    data: dict[str, Any] | None = None
    error: dict[str, Any] | None = None

    def to_mcp_result(self) -> dict[str, Any]:
        payload = (
            {"ok": True, "result": self.data}
            if self.ok
            else {"ok": False, "error": self.error}
        )
        return {
            "isError": not self.ok,
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(payload, sort_keys=True),
                }
            ],
            "structuredContent": payload,
        }


@dataclass(frozen=True)
class ToolSpec:
    """Discoverable MCP tool metadata, role scope, schema, and callable handler."""

    name: str
    description: str
    allowed_roles: frozenset[ActorRole]
    input_schema: dict[str, Any]
    read_only_hint: bool
    destructive_hint: bool
    idempotent_hint: bool
    handler: Callable[[Actor, dict[str, Any]], dict[str, Any]]

    def to_mcp_definition(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
            "annotations": {
                "readOnlyHint": self.read_only_hint,
                "destructiveHint": self.destructive_hint,
                "idempotentHint": self.idempotent_hint,
                "allowedRoles": sorted(r.value for r in self.allowed_roles),
            },
        }


def _placement_request_properties(*, allowed_workload_classes: list[str]) -> dict[str, Any]:
    return {
        "workload_class": {"type": "string", "enum": allowed_workload_classes},
        "workload_type": {"type": "string", "enum": _ALL_WORKLOAD_TYPES},
        "runtime": {"type": "string", "minLength": 1, "maxLength": 64},
        "est_vram_gib": {"type": "number", "minimum": 0.0, "maximum": 1024.0},
        "model_id": {"type": ["string", "null"], "minLength": 1, "maxLength": 256},
        "requires_disk_gib": {"type": "number", "minimum": 0.0, "maximum": 100000.0},
        "requires_exclusive_gpu": {"type": "boolean"},
        "shadow_guard_sensitive": {"type": "boolean"},
        "allow_warm_reuse": {"type": "boolean"},
        "target_host": {"type": ["string", "null"], "minLength": 1, "maxLength": 64},
        "allow_overflow_hosts": {"type": "boolean"},
        "interactive_no_silent_queue": {"type": "boolean"},
        "retry_after_seconds_hint": {
            "type": ["integer", "null"],
            "minimum": 1,
            "maximum": 86400,
        },
        "required_os": {
            "type": ["string", "null"],
            "enum": ["linux", "windows", "macos", None],
        },
    }


def _build_placement_request(
    actor: Actor,
    args: dict[str, Any],
    *,
    forced_workload_class: WorkloadClass | None = None,
) -> PlacementRequest:
    wc = (
        forced_workload_class
        if forced_workload_class is not None
        else WorkloadClass(args["workload_class"])
    )
    return PlacementRequest(
        requester=actor.principal,  # Strictly bound to authenticated caller identity.
        workload_class=wc,
        workload_type=WorkloadType(args["workload_type"]),
        runtime=args["runtime"],
        est_vram_gib=float(args["est_vram_gib"]),
        model_id=args.get("model_id"),
        requires_disk_gib=float(args.get("requires_disk_gib", 0.0)),
        requires_exclusive_gpu=bool(args.get("requires_exclusive_gpu", False)),
        shadow_guard_sensitive=bool(args.get("shadow_guard_sensitive", False)),
        allow_warm_reuse=bool(args.get("allow_warm_reuse", True)),
        target_host=args.get("target_host"),
        allow_overflow_hosts=bool(args.get("allow_overflow_hosts", False)),
        interactive_no_silent_queue=bool(
            args.get("interactive_no_silent_queue", True)
        ),
        retry_after_seconds_hint=args.get("retry_after_seconds_hint"),
        required_os=args.get("required_os"),
    )


def _parse_eta_args(
    args: dict[str, Any],
    *,
    allow_unset: bool = False,
) -> tuple[Any, Any]:
    """Validate optional credible ETA arguments (`estimated_available_at` + `eta_source`)."""
    has_eta = "estimated_available_at" in args
    has_src = "eta_source" in args

    if not has_eta and not has_src:
        return (_UNSET, _UNSET) if allow_unset else (None, EtaSource.UNKNOWN)

    eta_raw = args.get("estimated_available_at")
    src_raw = args.get("eta_source")

    if eta_raw is None:
        if has_src and src_raw not in (None, EtaSource.UNKNOWN.value):
            raise SchemaValidationError(
                "eta_source must be 'unknown' when estimated_available_at is null/omitted"
            )
        return None, EtaSource.UNKNOWN

    eta_dt = parse_iso_utc(eta_raw)
    assert eta_dt is not None
    if not has_src or src_raw not in (
        EtaSource.OWNER_ESTIMATE.value,
        EtaSource.JOB_PROGRESS.value,
    ):
        raise SchemaValidationError(
            "estimated_available_at requires eta_source of 'owner_estimate' or 'job_progress'"
        )
    return eta_dt, EtaSource(src_raw)


class BrokerMcpServer:
    """Transport-agnostic scoped MCP tool server backed by `BrokerService`."""

    def __init__(
        self,
        service: BrokerService,
        *,
        preemption_controller: DyadPreemptionController | None = None,
        model_locator: Any = None,
        server_name: str = "ambrose-gpu-broker",
        server_version: str = "0.8.0",
    ) -> None:
        self._service = service
        self._preemption = preemption_controller
        self._model_locator = model_locator
        self._server_name = server_name
        self._server_version = server_version
        self._tools: dict[str, ToolSpec] = {
            spec.name: spec for spec in self._build_tool_specs()
        }

    def _build_tool_specs(self) -> list[ToolSpec]:
        read_all = frozenset(
            {ActorRole.READ_ONLY, ActorRole.LEASE_HOLDER, ActorRole.OWNER}
        )
        lease_and_owner = frozenset({ActorRole.LEASE_HOLDER, ActorRole.OWNER})
        owner_only = frozenset({ActorRole.OWNER})

        # --- Read-only tools ---
        fleet_status_spec = ToolSpec(
            name="gpu_fleet_status",
            description=(
                "Read-only fleet GPU readiness, normalized host telemetry, and active "
                "reservations filtered for the authenticated caller's scope."
            ),
            allowed_roles=read_all,
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            input_schema={
                "type": "object",
                "properties": {
                    "host_id": {
                        "type": ["string", "null"],
                        "minLength": 1,
                        "maxLength": 64,
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=self._handle_fleet_status,
        )

        advise_props = _placement_request_properties(
            allowed_workload_classes=_ALL_WORKLOAD_CLASSES
        )
        advise_props["response_format"] = {
            "type": "string",
            "enum": ["standard", "shadow_cauldron"],
        }
        advise_placement_spec = ToolSpec(
            name="gpu_advise_placement",
            description=(
                "Read-only GPU placement advice and availability guidance using fresh "
                "server-side telemetry. Supports 'standard' and 'shadow_cauldron' "
                "(gpu-broker.availability.v1) output formats."
            ),
            allowed_roles=read_all,
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            input_schema={
                "type": "object",
                "properties": advise_props,
                "required": [
                    "workload_class",
                    "workload_type",
                    "runtime",
                    "est_vram_gib",
                ],
                "additionalProperties": False,
            },
            handler=self._handle_advise_placement,
        )

        list_reservations_spec = ToolSpec(
            name="gpu_list_reservations",
            description=(
                "List broker reservations filtered safely by caller role and ownership "
                "(never leaks lease_expires_at or raw PIDs to read-only or peer callers)."
            ),
            allowed_roles=read_all,
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            input_schema={
                "type": "object",
                "properties": {
                    "include_inactive": {"type": "boolean"},
                    "host_id": {
                        "type": ["string", "null"],
                        "minLength": 1,
                        "maxLength": 64,
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=self._handle_list_reservations,
        )

        backfill_coordination_spec = ToolSpec(
            name="gpu_backfill_coordination",
            description=(
                "Read-only host-scoped lookup/decision pathway for yieldable In Frame backfill. "
                "Distinguishes protected services (e.g. Telltale prose-detector.service) and "
                "non-backfill/interactive GPU processes from yieldable backfill, and verifies "
                "GPU+lock release strictly from fresh live telemetry."
            ),
            allowed_roles=read_all,
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            input_schema={
                "type": "object",
                "properties": {
                    "host_id": {"type": "string", "minLength": 1, "maxLength": 64},
                    "worker_family": {"type": "string", "enum": ["in_frame"]},
                },
                "required": ["host_id"],
                "additionalProperties": False,
            },
            handler=self._handle_backfill_coordination,
        )
        backfill_pool_spec = ToolSpec(
            name="gpu_backfill_pool",
            description=(
                "Read-only fleet-wide backfill pool discovery for yieldable In Frame workers. "
                "Returns all broker-policy-eligible hosts with live coordination state and "
                "worker profiles, while explicitly excluding non-eligible hosts (e.g. machen)."
            ),
            allowed_roles=read_all,
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            input_schema={
                "type": "object",
                "properties": {
                    "worker_family": {"type": "string", "enum": ["in_frame"]},
                },
                "additionalProperties": False,
            },
            handler=self._handle_backfill_pool,
        )

        # --- Ordinary lease lifecycle tools (`LEASE_HOLDER`, `OWNER`) ---
        acquire_lease_props = _placement_request_properties(
            allowed_workload_classes=_ORDINARY_WORKLOAD_CLASSES
        )
        acquire_lease_props.update(
            {
                "lease_ttl_seconds": {
                    "type": "integer",
                    "minimum": 30,
                    "maximum": 86400,
                },
                "startup_grace_seconds": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 3600,
                },
                "anchor_process_name": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "maxLength": 128,
                },
                "anchor_service_unit": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "maxLength": 128,
                },
                "anchor_pids": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 1},
                    "maxItems": 64,
                },
                "estimated_available_at": {
                    "type": ["string", "null"],
                    "format": "date-time",
                },
                "eta_source": {"type": "string", "enum": _ALL_ETA_SOURCES},
                "reason": {"type": "string", "maxLength": 256},
                "confirm_yield_backfill": {"type": "boolean"},
            }
        )
        acquire_lease_spec = ToolSpec(
            name="gpu_acquire_lease",
            description=(
                "Atomically acquire an ordinary soft GPU lease (interactive, "
                "priority_background, or yieldable_backfill) against fresh server-side "
                "telemetry. Protected runs require the owner-only tool."
            ),
            allowed_roles=lease_and_owner,
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            input_schema={
                "type": "object",
                "properties": acquire_lease_props,
                "required": [
                    "workload_class",
                    "workload_type",
                    "runtime",
                    "est_vram_gib",
                ],
                "additionalProperties": False,
            },
            handler=self._handle_acquire_lease,
        )

        renew_lease_spec = ToolSpec(
            name="gpu_renew_lease",
            description=(
                "Renew an active GPU reservation heartbeat TTL, optional credible ETA, "
                "or process/service anchors. Lease holders may renew only their own leases."
            ),
            allowed_roles=lease_and_owner,
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            input_schema={
                "type": "object",
                "properties": {
                    "reservation_id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 128,
                    },
                    "lease_ttl_seconds": {
                        "type": "integer",
                        "minimum": 30,
                        "maximum": 86400,
                    },
                    "estimated_available_at": {
                        "type": ["string", "null"],
                        "format": "date-time",
                    },
                    "eta_source": {"type": "string", "enum": _ALL_ETA_SOURCES},
                    "anchor_pids": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 1},
                        "maxItems": 64,
                    },
                    "anchor_supervisor_pids": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 1},
                        "maxItems": 64,
                    },
                    "anchor_process_name": {
                        "type": ["string", "null"],
                        "minLength": 1,
                        "maxLength": 128,
                    },
                    "anchor_service_unit": {
                        "type": ["string", "null"],
                        "minLength": 1,
                        "maxLength": 128,
                    },
                },
                "required": ["reservation_id"],
                "additionalProperties": False,
            },
            handler=self._handle_renew_lease,
        )

        release_lease_spec = ToolSpec(
            name="gpu_release_lease",
            description=(
                "Explicitly release an active ordinary GPU lease owned by the caller "
                "(or any reservation when invoked by owner). Never lets lease holders "
                "release protected runs or another principal's lease."
            ),
            allowed_roles=lease_and_owner,
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=True,
            input_schema={
                "type": "object",
                "properties": {
                    "reservation_id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 128,
                    },
                    "reason": {"type": "string", "maxLength": 256},
                },
                "required": ["reservation_id"],
                "additionalProperties": False,
            },
            handler=self._handle_release_lease,
        )

        # --- Owner-only tools (`OWNER`) ---
        prot_props = _placement_request_properties(
            allowed_workload_classes=[WorkloadClass.PROTECTED_NON_PREEMPTIBLE.value]
        )
        del prot_props["workload_class"]
        prot_props.update(
            {
                "lease_ttl_seconds": {
                    "type": "integer",
                    "minimum": 60,
                    "maximum": 604800,
                },
                "startup_grace_seconds": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 3600,
                },
                "job_instance_id": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "maxLength": 128,
                },
                "anchor_process_name": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "maxLength": 128,
                },
                "anchor_service_unit": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "maxLength": 128,
                },
                "anchor_pids": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 1},
                    "maxItems": 64,
                },
                "anchor_supervisor_pids": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 1},
                    "maxItems": 64,
                },
                "estimated_available_at": {
                    "type": ["string", "null"],
                    "format": "date-time",
                },
                "eta_source": {"type": "string", "enum": _ALL_ETA_SOURCES},
                "exit_grace_seconds": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 7200,
                },
                "max_exit_evidence_age_seconds": {
                    "type": "integer",
                    "minimum": 10,
                    "maximum": 3600,
                },
                "reason": {"type": "string", "maxLength": 256},
                "confirm_yield_backfill": {"type": "boolean"},
            }
        )
        acquire_protected_spec = ToolSpec(
            name="gpu_acquire_protected_run",
            description=(
                "Owner-only: atomically acquire a protected non-preemptible multi-hour/day "
                "GPU reservation with checkpoint protection."
            ),
            allowed_roles=owner_only,
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            input_schema={
                "type": "object",
                "properties": prot_props,
                "required": ["workload_type", "runtime", "est_vram_gib"],
                "additionalProperties": False,
            },
            handler=self._handle_acquire_protected_run,
        )

        owner_override_spec = ToolSpec(
            name="gpu_owner_override_release",
            description=(
                "Owner-only: explicitly release any ordinary or protected reservation "
                "with a mandatory non-empty audit reason."
            ),
            allowed_roles=owner_only,
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=True,
            input_schema={
                "type": "object",
                "properties": {
                    "reservation_id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 128,
                    },
                    "reason": {"type": "string", "minLength": 1, "maxLength": 512},
                },
                "required": ["reservation_id", "reason"],
                "additionalProperties": False,
            },
            handler=self._handle_owner_override_release,
        )

        reconcile_spec = ToolSpec(
            name="gpu_reconcile_fleet",
            description=(
                "Owner-only: reconcile all active SQLite reservations against fresh "
                "server-side fleet telemetry and job/supervisor evidence."
            ),
            allowed_roles=owner_only,
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            input_schema={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=self._handle_reconcile_fleet,
        )

        list_events_spec = ToolSpec(
            name="gpu_list_events",
            description="Owner-only: inspect append-only SQLite reservation audit events.",
            allowed_roles=owner_only,
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            input_schema={
                "type": "object",
                "properties": {
                    "reservation_id": {
                        "type": ["string", "null"],
                        "minLength": 1,
                        "maxLength": 128,
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
            handler=self._handle_list_events,
        )

        specs = [
            fleet_status_spec,
            advise_placement_spec,
            list_reservations_spec,
            backfill_coordination_spec,
            backfill_pool_spec,
            acquire_lease_spec,
            renew_lease_spec,
            release_lease_spec,
            acquire_protected_spec,
            owner_override_spec,
            reconcile_spec,
            list_events_spec,
        ]
        if self._preemption is not None:
            specs.extend(self._build_preemption_tool_specs(read_all, lease_and_owner))
        if self._model_locator is not None:
            specs.append(self._build_model_locator_tool_spec(read_all))
        return specs

    def _build_model_locator_tool_spec(
        self, read_all: frozenset[ActorRole]
    ) -> ToolSpec:
        return ToolSpec(
            name="gpu_locate_model",
            description=(
                "Read-only Fleet Model Locator: resolve a concrete model (e.g. qwen4-35b, "
                "inkling-2-mini) or capability alias (e.g. fleet/qwen, fleet/fast, "
                "fleet/reasoning) to the healthiest live LAN endpoint without hardcoding hosts."
            ),
            allowed_roles=read_all,
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            input_schema={
                "type": "object",
                "properties": {
                    "model": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 128,
                    },
                    "caller_host": {
                        "type": ["string", "null"],
                        "minLength": 1,
                        "maxLength": 64,
                    },
                    "force_refresh": {
                        "type": "boolean",
                    },
                },
                "required": ["model"],
                "additionalProperties": False,
            },
            handler=self._handle_locate_model,
        )

    def _build_preemption_tool_specs(
        self,
        read_all: frozenset[ActorRole],
        lease_and_owner: frozenset[ActorRole],
    ) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="gpu_preempt_status",
                description=(
                    "Read-only Ambrose Dyad In Frame preemption status: active holds, "
                    "Dyad-local marker ages, verified GPU release, protected/unrelated "
                    "work, and background keeper health. Never polls Ducasse."
                ),
                allowed_roles=read_all,
                read_only_hint=True,
                destructive_hint=False,
                idempotent_hint=True,
                input_schema={
                    "type": "object",
                    "properties": {
                        "host_id": {"type": "string", "enum": ["dyad"]},
                        "hold_id": {"type": ["string", "null"], "minLength": 1, "maxLength": 64},
                    },
                    "required": [],
                    "additionalProperties": False,
                },
                handler=self._handle_preempt_status,
            ),
            ToolSpec(
                name="gpu_preempt_begin",
                description=(
                    "Begin a bounded-TTL Ambrose preemption hold for Dyad In Frame backfill "
                    "under ~/inframe-worker/.ambrose-holds/<id>.hold and optionally wait for "
                    "verified true GPU release via fresh Dyad telemetry."
                ),
                allowed_roles=lease_and_owner,
                read_only_hint=False,
                destructive_hint=False,
                idempotent_hint=False,
                input_schema={
                    "type": "object",
                    "properties": {
                        "host_id": {"type": "string", "enum": ["dyad"]},
                        "ttl_seconds": {"type": "integer", "minimum": MIN_TTL_SECONDS, "maximum": MAX_TTL_SECONDS},
                        "reason": {"type": "string", "maxLength": 256},
                        "hold_id": {"type": ["string", "null"], "minLength": 1, "maxLength": 64},
                        "wait": {"type": "boolean"},
                        "wait_timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                        "poll_interval_seconds": {"type": "number", "minimum": 0.5, "maximum": 30.0},
                        "allow_unrelated_gpu": {"type": "boolean"},
                    },
                    "required": [],
                    "additionalProperties": False,
                },
                handler=self._handle_preempt_begin,
            ),
            ToolSpec(
                name="gpu_preempt_renew",
                description="Extend the bounded TTL of your own active Dyad preemption hold.",
                allowed_roles=lease_and_owner,
                read_only_hint=False,
                destructive_hint=False,
                idempotent_hint=True,
                input_schema={
                    "type": "object",
                    "properties": {
                        "host_id": {"type": "string", "enum": ["dyad"]},
                        "hold_id": {"type": "string", "minLength": 1, "maxLength": 64},
                        "ttl_seconds": {"type": "integer", "minimum": MIN_TTL_SECONDS, "maximum": MAX_TTL_SECONDS},
                    },
                    "required": ["hold_id"],
                    "additionalProperties": False,
                },
                handler=self._handle_preempt_renew,
            ),
            ToolSpec(
                name="gpu_preempt_end",
                description=(
                    "Release your own active Dyad preemption hold, remove its Dyad marker, "
                    "and report whether backfill may resume."
                ),
                allowed_roles=lease_and_owner,
                read_only_hint=False,
                destructive_hint=False,
                idempotent_hint=True,
                input_schema={
                    "type": "object",
                    "properties": {
                        "host_id": {"type": "string", "enum": ["dyad"]},
                        "hold_id": {"type": ["string", "null"], "minLength": 1, "maxLength": 64},
                        "all_own": {"type": "boolean"},
                        "reason": {"type": "string", "maxLength": 256},
                    },
                    "required": [],
                    "additionalProperties": False,
                },
                handler=self._handle_preempt_end,
            ),
        ]

    # ------------------------------------------------------------------
    # Tool handlers (real BrokerService calls)
    # ------------------------------------------------------------------

    def _handle_fleet_status(
        self, actor: Actor, args: dict[str, Any]
    ) -> dict[str, Any]:
        return self._service.fleet_status(actor, host_id=args.get("host_id"))

    def _handle_locate_model(
        self, actor: Actor, args: dict[str, Any]
    ) -> dict[str, Any]:
        assert self._model_locator is not None
        res = self._model_locator.locate(
            str(args["model"]),
            caller_host=args.get("caller_host"),
            force_refresh=bool(args.get("force_refresh", False)),
        )
        return res.to_dict()

    def _handle_advise_placement(
        self, actor: Actor, args: dict[str, Any]
    ) -> dict[str, Any]:
        req = _build_placement_request(actor, args)
        response_format = args.get("response_format", "standard")
        return self._service.advise_placement(
            actor, req, response_format=response_format
        )

    def _handle_backfill_coordination(
        self, actor: Actor, args: dict[str, Any]
    ) -> dict[str, Any]:
        return self._service.backfill_coordination(
            actor,
            host_id=args["host_id"],
            worker_family=args.get("worker_family", "in_frame"),
        )

    def _handle_backfill_pool(
        self, actor: Actor, args: dict[str, Any]
    ) -> dict[str, Any]:
        return self._service.backfill_pool(
            actor,
            worker_family=args.get("worker_family", "in_frame"),
        )

    def _handle_list_reservations(
        self, actor: Actor, args: dict[str, Any]
    ) -> dict[str, Any]:
        return self._service.list_reservations(
            actor,
            include_inactive=bool(args.get("include_inactive", False)),
            host_id=args.get("host_id"),
        )

    def _handle_acquire_lease(
        self, actor: Actor, args: dict[str, Any]
    ) -> dict[str, Any]:
        req = _build_placement_request(actor, args)
        eta_dt, eta_src = _parse_eta_args(args, allow_unset=False)
        return self._service.acquire_lease(
            actor,
            req,
            lease_ttl_seconds=int(args.get("lease_ttl_seconds", 900)),
            startup_grace_seconds=int(args.get("startup_grace_seconds", 120)),
            anchor_process_name=args.get("anchor_process_name"),
            anchor_service_unit=args.get("anchor_service_unit"),
            anchor_pids=tuple(int(p) for p in args.get("anchor_pids", ())),
            estimated_available_at=eta_dt,
            eta_source=eta_src,
            reason=str(args.get("reason", "")),
            confirm_yield_backfill=bool(args.get("confirm_yield_backfill", False)),
        )

    def _handle_renew_lease(
        self, actor: Actor, args: dict[str, Any]
    ) -> dict[str, Any]:
        if "anchor_supervisor_pids" in args and actor.role != ActorRole.OWNER:
            raise AuthorizationError(
                "only owner role may update anchor_supervisor_pids"
            )
        eta_dt, eta_src = _parse_eta_args(args, allow_unset=True)
        return self._service.renew_lease(
            actor,
            args["reservation_id"],
            lease_ttl_seconds=int(args.get("lease_ttl_seconds", 900)),
            estimated_available_at=eta_dt,
            eta_source=eta_src,
            anchor_pids=(
                tuple(int(p) for p in args["anchor_pids"])
                if "anchor_pids" in args
                else _UNSET
            ),
            anchor_supervisor_pids=(
                tuple(int(p) for p in args["anchor_supervisor_pids"])
                if "anchor_supervisor_pids" in args
                else _UNSET
            ),
            anchor_process_name=(
                args["anchor_process_name"]
                if "anchor_process_name" in args
                else _UNSET
            ),
            anchor_service_unit=(
                args["anchor_service_unit"]
                if "anchor_service_unit" in args
                else _UNSET
            ),
        )

    def _handle_release_lease(
        self, actor: Actor, args: dict[str, Any]
    ) -> dict[str, Any]:
        return self._service.release_lease(
            actor,
            args["reservation_id"],
            reason=str(args.get("reason", "")),
        )

    def _handle_acquire_protected_run(
        self, actor: Actor, args: dict[str, Any]
    ) -> dict[str, Any]:
        req = _build_placement_request(
            actor,
            args,
            forced_workload_class=WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
        )
        eta_dt, eta_src = _parse_eta_args(args, allow_unset=False)
        return self._service.acquire_protected_run(
            actor,
            req,
            lease_ttl_seconds=int(args.get("lease_ttl_seconds", 1800)),
            startup_grace_seconds=int(args.get("startup_grace_seconds", 180)),
            job_instance_id=args.get("job_instance_id"),
            anchor_process_name=args.get("anchor_process_name"),
            anchor_service_unit=args.get("anchor_service_unit"),
            anchor_pids=tuple(int(p) for p in args.get("anchor_pids", ())),
            anchor_supervisor_pids=tuple(
                int(p) for p in args.get("anchor_supervisor_pids", ())
            ),
            estimated_available_at=eta_dt,
            eta_source=eta_src,
            exit_grace_seconds=int(args.get("exit_grace_seconds", 180)),
            max_exit_evidence_age_seconds=int(
                args.get("max_exit_evidence_age_seconds", 300)
            ),
            reason=str(args.get("reason", "")),
            confirm_yield_backfill=bool(args.get("confirm_yield_backfill", False)),
        )

    def _handle_owner_override_release(
        self, actor: Actor, args: dict[str, Any]
    ) -> dict[str, Any]:
        return self._service.owner_override_release(
            actor,
            args["reservation_id"],
            reason=str(args["reason"]),
        )

    def _handle_reconcile_fleet(
        self, actor: Actor, args: dict[str, Any]
    ) -> dict[str, Any]:
        return self._service.reconcile_fleet(actor)

    def _handle_list_events(
        self, actor: Actor, args: dict[str, Any]
    ) -> dict[str, Any]:
        return self._service.list_events(
            actor, reservation_id=args.get("reservation_id")
        )

    def _handle_preempt_status(self, actor: Actor, args: dict[str, Any]) -> dict[str, Any]:
        assert self._preemption is not None
        return self._preemption.status(actor, hold_id=args.get("hold_id"))

    def _handle_preempt_begin(self, actor: Actor, args: dict[str, Any]) -> dict[str, Any]:
        assert self._preemption is not None
        return self._preemption.begin(
            actor,
            ttl_seconds=int(args.get("ttl_seconds", DEFAULT_TTL_SECONDS)),
            reason=str(args.get("reason", "")),
            hold_id=args.get("hold_id"),
            wait=bool(args.get("wait", False)),
            wait_timeout_seconds=int(args.get("wait_timeout_seconds", 60)),
            poll_interval_seconds=float(args.get("poll_interval_seconds", 2.0)),
            allow_unrelated_gpu=bool(args.get("allow_unrelated_gpu", False)),
        )

    def _handle_preempt_renew(self, actor: Actor, args: dict[str, Any]) -> dict[str, Any]:
        assert self._preemption is not None
        return self._preemption.renew(
            actor,
            hold_id=args["hold_id"],
            ttl_seconds=int(args.get("ttl_seconds", DEFAULT_TTL_SECONDS)),
        )

    def _handle_preempt_end(self, actor: Actor, args: dict[str, Any]) -> dict[str, Any]:
        assert self._preemption is not None
        return self._preemption.end(
            actor,
            hold_id=args.get("hold_id"),
            all_own=bool(args.get("all_own", False)),
            force_all=False,
            reason=str(args.get("reason", "")),
        )

    # ------------------------------------------------------------------
    # Public discovery & dispatch API
    # ------------------------------------------------------------------

    def list_tools(self, actor: Actor) -> list[dict[str, Any]]:
        """Return MCP tool definitions visible to the authenticated `actor`."""
        return [
            spec.to_mcp_definition()
            for spec in self._tools.values()
            if actor.role in spec.allowed_roles
        ]

    def call_tool(
        self,
        actor: Actor,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> McpToolResult:
        """Authorize, validate, and invoke a scoped MCP tool with structured errors."""
        spec = self._tools.get(name)
        if spec is None:
            return McpToolResult(
                ok=False,
                error={
                    "code": "UNKNOWN_TOOL",
                    "message": f"unknown tool: {name}",
                    "details": {"tool": name},
                },
            )

        if actor.role not in spec.allowed_roles:
            return McpToolResult(
                ok=False,
                error={
                    "code": "UNAUTHORIZED",
                    "message": (
                        f"role '{actor.role.value}' is not authorized to invoke tool '{name}'"
                    ),
                    "details": {
                        "tool": name,
                        "actor_role": actor.role.value,
                    },
                },
            )

        raw_args = {} if arguments is None else arguments
        try:
            validated = validate_against_schema(raw_args, spec.input_schema)
            result = spec.handler(actor, validated)
            return McpToolResult(ok=True, data=result)
        except SchemaValidationError as exc:
            return McpToolResult(
                ok=False,
                error={
                    "code": exc.code,
                    "message": str(exc),
                    "details": exc.details,
                },
            )
        except AuthorizationError as exc:
            return McpToolResult(
                ok=False,
                error={
                    "code": "UNAUTHORIZED",
                    "message": str(exc),
                    "details": {"tool": name},
                },
            )
        except ReservationNotFoundError as exc:
            return McpToolResult(
                ok=False,
                error={
                    "code": "NOT_FOUND",
                    "message": str(exc),
                    "details": {"tool": name},
                },
            )
        except ReservationStateError as exc:
            return McpToolResult(
                ok=False,
                error={
                    "code": "STATE_CONFLICT",
                    "message": str(exc),
                    "details": {"tool": name},
                },
            )
        except PreemptionError as exc:
            details = dict(exc.details)
            details.setdefault("tool", name)
            return McpToolResult(
                ok=False,
                error={
                    "code": exc.code,
                    "message": str(exc),
                    "details": details,
                },
            )
        except ValueError as exc:
            return McpToolResult(
                ok=False,
                error={
                    "code": "INVALID_ARGUMENT",
                    "message": str(exc),
                    "details": {"tool": name},
                },
            )
        except Exception as exc:  # noqa: BLE001 — return structured error cleanly
            return McpToolResult(
                ok=False,
                error={
                    "code": "INTERNAL_ERROR",
                    "message": f"unexpected broker error: {type(exc).__name__}",
                    "details": {"tool": name},
                },
            )

    # ------------------------------------------------------------------
    # Transport-agnostic in-memory JSON-RPC 2.0 MCP handler
    # ------------------------------------------------------------------

    @staticmethod
    def _rpc_error(
        req_id: Any, code: int, message: str, data: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        err: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    def handle_jsonrpc(
        self,
        request: dict[str, Any],
        *,
        actor: Actor,
    ) -> dict[str, Any] | None:
        """Handle a single MCP JSON-RPC 2.0 message in memory under a trusted `Actor`."""
        if not isinstance(request, dict):
            return self._rpc_error(None, -32600, "Invalid Request: expected JSON object")

        req_id = request.get("id")
        is_notification = "id" not in request

        if request.get("jsonrpc") != "2.0":
            return self._rpc_error(
                req_id, -32600, "Invalid Request: jsonrpc must be '2.0'"
            )

        method = request.get("method")
        if not isinstance(method, str) or not method:
            return self._rpc_error(req_id, -32600, "Invalid Request: missing method")

        params = request.get("params")
        if params is not None and not isinstance(params, dict):
            return self._rpc_error(
                req_id, -32602, "Invalid params: expected JSON object"
            )
        params_dict = params or {}

        if method == "notifications/initialized":
            return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "initialize":
            req_ver = params_dict.get("protocolVersion")
            negotiated_ver = (
                req_ver
                if isinstance(req_ver, str) and req_ver in SUPPORTED_MCP_PROTOCOL_VERSIONS
                else MCP_PROTOCOL_VERSION
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": negotiated_ver,
                    "serverInfo": {
                        "name": self._server_name,
                        "version": self._server_version,
                    },
                    "capabilities": {
                        "tools": {"listChanged": False},
                    },
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": self.list_tools(actor),
                },
            }

        if method == "tools/call":
            tool_name = params_dict.get("name")
            if not isinstance(tool_name, str) or not tool_name:
                return self._rpc_error(
                    req_id, -32602, "Invalid params: tools/call requires string 'name'"
                )
            arguments = params_dict.get("arguments", {})
            if arguments is not None and not isinstance(arguments, dict):
                return self._rpc_error(
                    req_id,
                    -32602,
                    "Invalid params: tools/call 'arguments' must be a JSON object",
                )
            tool_result = self.call_tool(actor, tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": tool_result.to_mcp_result(),
            }

        if is_notification:
            return None
        return self._rpc_error(req_id, -32601, f"Method not found: {method}")

    def handle_jsonrpc_raw(
        self,
        raw_payload: str,
        *,
        actor: Actor,
    ) -> str | None:
        """Parse raw JSON-RPC text, dispatch in memory, and return serialized JSON response."""
        try:
            parsed = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            return json.dumps(
                self._rpc_error(None, -32700, f"Parse error: {exc.msg}"),
                sort_keys=True,
            )
        response = self.handle_jsonrpc(parsed, actor=actor)
        if response is None:
            return None
        return json.dumps(response, sort_keys=True)
