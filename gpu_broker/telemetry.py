"""Read-only telemetry adapters, concrete parsers, and fail-safe fleet collector (Slice 3).

Strictly offline and stdlib-only: all raw host probes are supplied via injectable
sources/callables so zero live SSH, HTTP, Reach, or subprocess calls are executed.

Supported fleet targets:
- Spark pair (`monad`, `dyad`): `nvidia-smi` GPU & compute-apps CSV (including GB10
  unified memory `[N/A]` fallback via `/proc/meminfo`), `df`, lock state, local
  model/runtime state, and systemd/supervisor `JobObservation` evidence.
- Native Windows (`ducasse`): dedicated RTX 4080 `nvidia-smi` CSV, desktop vs.
  compute GPU attribution, Windows CIM/PowerShell memory/disk JSON, Ollama tags/ps
  JSON, and supervisor `JobObservation` evidence.
- Zero-SSH macOS (`machen`): strictly zero SSH dependency; Amplifier Reach liveness
  alone MUST emit `TelemetryConfidence.LIVENESS_ONLY` with `free_vram_gib=None`
  (never sufficient for placement). Freshness requires a valid, non-contradictory
  non-SSH readiness payload.
"""

from __future__ import annotations

import csv
import io
import json
import math
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Mapping, Sequence

from .models import (
    GpuProcess,
    GuardMode,
    HostSnapshot,
    JobEvidenceSource,
    JobLifecycleState,
    JobObservation,
    ObservedCoResidentEndpoint,
    ObservedHoldMarker,
    ObservedWorker,
    TelemetryConfidence,
    ensure_utc,
    iso_utc,
    parse_iso_utc,
)

_FUTURE_SKEW_TOLERANCE_SECONDS = 30.0
_DEFAULT_DESKTOP_PROCESS_NAMES = frozenset(
    {
        "dwm.exe",
        "csrss.exe",
        "explorer.exe",
        "msedge.exe",
        "chrome.exe",
        "firefox.exe",
        "brave.exe",
        "shellexperiencehost.exe",
        "searchhost.exe",
        "applicationframehost.exe",
        "textinputhost.exe",
        "windowserver",
    }
)


@dataclass(frozen=True)
class HostProfile:
    """Static fleet host capability and policy configuration (no unapproved hardcoded caps)."""

    host_id: str
    os: str
    gpu_model: str
    total_vram_gib: float
    unified_memory: bool = False
    runtimes: frozenset[str] = field(default_factory=frozenset)
    shadow_guard_mode: GuardMode = GuardMode.NONE
    allowed_co_resident_services: frozenset[str] = field(default_factory=frozenset)
    protected_service_units: frozenset[str] = field(default_factory=frozenset)
    co_resident_vllm_services: frozenset[str] = field(default_factory=frozenset)
    co_resident_cooldown_seconds: float = 45.0
    shadow_min_mem_available_gib: float | None = None
    allow_automatic_spillover: bool = True
    is_workstation: bool = False
    max_usable_vram_gib: float | None = None
    min_disk_free_gib: float = 0.0
    max_age_seconds: float = 90.0
    timeout_seconds: float = 5.0
    desktop_vram_busy_threshold_gib: float = 2.5


@dataclass(frozen=True)
class HostTelemetryDiagnostic:
    """Audit and troubleshooting record for a single host collection pass."""

    host_id: str
    adapter: str
    confidence: TelemetryConfidence
    observed_at: datetime
    staleness_seconds: float | None
    latency_ms: float
    timed_out: bool = False
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_id": self.host_id,
            "adapter": self.adapter,
            "confidence": self.confidence.value,
            "observed_at": iso_utc(self.observed_at),
            "staleness_seconds": (
                round(self.staleness_seconds, 2)
                if self.staleness_seconds is not None
                else None
            ),
            "latency_ms": round(self.latency_ms, 2),
            "timed_out": self.timed_out,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


@dataclass(frozen=True)
class FleetTelemetryReport:
    """Normalized fleet snapshots paired with per-host collection diagnostics."""

    collected_at: datetime
    snapshots: tuple[HostSnapshot, ...]
    diagnostics: Mapping[str, HostTelemetryDiagnostic]

    def snapshot_map(self) -> dict[str, HostSnapshot]:
        return {s.host_id: s for s in self.snapshots}


# ---------------------------------------------------------------------------
# Raw injectable probe payloads (pure data; produced by mock/offline or future
# read-only collectors)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SparkRawPayload:
    """Raw read-only command/file outputs from a Linux DGX Spark (`monad`/`dyad`)."""

    observed_at: datetime | str | None
    nvidia_smi_gpu_csv: str | None = None
    nvidia_smi_apps_csv: str | None = None
    proc_meminfo: str | None = None
    df_output: str | None = None
    active_locks: tuple[str, ...] = ()
    lock_probe_ok: bool = True
    process_probe_ok: bool = True
    pid_service_units: Mapping[int, str] = field(default_factory=dict)
    pid_worker_classes: Mapping[int, str] = field(default_factory=dict)
    observed_workers: tuple[ObservedWorker, ...] = ()
    observed_hold_markers: tuple[ObservedHoldMarker, ...] = ()
    co_resident_endpoints: tuple[ObservedCoResidentEndpoint, ...] = ()
    owner_initiated_pids: frozenset[int] = field(default_factory=frozenset)
    cached_models: frozenset[str] = field(default_factory=frozenset)
    warm_models: frozenset[str] = field(default_factory=frozenset)
    warm_endpoints: Mapping[str, str] = field(default_factory=dict)
    systemd_units: Sequence[Mapping[str, Any]] = ()
    supervisor_records: Sequence[Mapping[str, Any] | str] = ()


@dataclass(frozen=True)
class DucasseRawPayload:
    """Raw read-only telemetry from native Windows RTX 4080 (`ducasse`)."""

    observed_at: datetime | str | None
    nvidia_smi_gpu_csv: str | None = None
    nvidia_smi_apps_csv: str | None = None
    desktop_gpu_processes: Sequence[Mapping[str, Any]] = ()
    windows_memory_json: str | Mapping[str, Any] | None = None
    windows_disk_json: str | Mapping[str, Any] | None = None
    ollama_tags_json: str | Mapping[str, Any] | None = None
    ollama_ps_json: str | Mapping[str, Any] | None = None
    ollama_endpoint: str = "http://127.0.0.1:11434"
    cached_models: frozenset[str] = field(default_factory=frozenset)
    warm_models: frozenset[str] = field(default_factory=frozenset)
    warm_endpoints: Mapping[str, str] = field(default_factory=dict)
    active_locks: tuple[str, ...] = ()
    process_probe_ok: bool = True
    desktop_active_override: bool | None = None
    pid_worker_classes: Mapping[int, str] = field(default_factory=dict)
    observed_workers: tuple[ObservedWorker, ...] = ()
    owner_initiated_pids: frozenset[int] = field(default_factory=frozenset)
    supervisor_records: Sequence[Mapping[str, Any] | str] = ()


@dataclass(frozen=True)
class MachenRawPayload:
    """Raw zero-SSH telemetry from Apple M4 Max (`machen`).

    SSH is explicitly prohibited for `machen`. Reach liveness alone without a
    fresh, valid non-SSH readiness payload MUST yield `LIVENESS_ONLY`.
    """

    observed_at: datetime | str | None = None
    reach_liveness_ok: bool = False
    reach_version: str | None = None
    readiness_payload_json: str | Mapping[str, Any] | None = None
    ollama_tags_json: str | Mapping[str, Any] | None = None
    ollama_ps_json: str | Mapping[str, Any] | None = None
    ollama_endpoint: str = "http://127.0.0.1:11434"
    mlx_cached_models: frozenset[str] = field(default_factory=frozenset)
    mlx_warm_models: frozenset[str] = field(default_factory=frozenset)
    mlx_warm_endpoints: Mapping[str, str] = field(default_factory=dict)
    supervisor_records: Sequence[Mapping[str, Any] | str] = ()
    ssh_probe_attempted: bool = False


# ---------------------------------------------------------------------------
# Concrete stdlib-only parsers
# ---------------------------------------------------------------------------


def _parse_optional_float(token: str) -> float | None:
    cleaned = token.strip()
    if not cleaned:
        return None
    upper = cleaned.upper()
    if upper in ("[N/A]", "N/A", "NOT SUPPORTED", "[NOT SUPPORTED]", "NONE", "NULL"):
        return None
    # Strip trailing units such as "MiB" or "%" if present.
    for suffix in ("MIB", "GIB", "MB", "GB", "%"):
        if upper.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].strip()
            break
    val = float(cleaned)
    if not math.isfinite(val):
        raise ValueError(f"non-finite float token: {token!r}")
    return val


def _parse_timestamp(value: datetime | str | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return ensure_utc(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if ":" not in text:
            raise ValueError(f"timestamp missing time component: {value!r}")
        return parse_iso_utc(text)
    raise ValueError(f"unsupported timestamp type: {type(value).__name__}")


def _parse_strict_bool(value: Any) -> tuple[bool | None, bool]:
    """Parse a strict bool or documented boolean string ('true'/'false'/'yes'/'no').

    Never falls back to Python truthiness (e.g. bool('false') -> True is forbidden).
    Returns (parsed_bool, is_valid).
    """
    if isinstance(value, bool):
        return value, True
    if isinstance(value, str):
        token = value.strip().lower()
        if token in ("true", "yes"):
            return True, True
        if token in ("false", "no"):
            return False, True
    return None, False


def _parse_non_negative_int(value: Any) -> tuple[int | None, bool]:
    """Parse a strict non-negative int or unsigned base-10 digit string (e.g. '1234', '0').

    Rejects bools, floats, negative integers, empty strings, and non-digit tokens.
    Returns (parsed_int, is_valid).
    """
    if isinstance(value, bool):
        return None, False
    if isinstance(value, int):
        return (value, True) if value >= 0 else (None, False)
    if isinstance(value, str):
        token = value.strip()
        if token and token.isascii() and token.isdigit():
            return int(token), True
    return None, False


def _parse_optional_int(value: Any) -> tuple[int | None, bool]:
    """Parse a strict int or signed base-10 integer string (e.g. '0', '1', '-9').

    Rejects bools, floats, empty strings, and malformed strings.
    Returns (parsed_int, is_valid).
    """
    if isinstance(value, bool):
        return None, False
    if isinstance(value, int):
        return value, True
    if isinstance(value, str):
        token = value.strip()
        if token:
            unsigned = token[1:] if token[0] in ("+", "-") else token
            if unsigned and unsigned.isascii() and unsigned.isdigit():
                return int(token), True
    return None, False


def _parse_supplied_exit_timestamp(
    payload: Mapping[str, Any],
    *,
    now_utc: datetime,
    obs_dt: datetime | None,
    warn_prefix: str,
) -> tuple[datetime | None, bool, list[str]]:
    """Strictly parse and sanity-check an optional 'exited_at' field.

    Returns (exited_at, is_invalid, warnings).
    - Omitted or None -> (None, False, [])
    - Empty string, non-ISO string, wrong type, future skew, or after observed_at ->
      (None, True, [warning]) so malformed exit timestamps never produce credible exit evidence.
    """
    if "exited_at" not in payload or payload["exited_at"] is None:
        return None, False, []

    raw_val = payload["exited_at"]
    if isinstance(raw_val, str) and not raw_val.strip():
        return None, True, [f"{warn_prefix}_invalid_exited_at"]

    try:
        parsed = _parse_timestamp(raw_val)
    except ValueError:
        return None, True, [f"{warn_prefix}_invalid_exited_at"]

    if parsed is None:
        return None, True, [f"{warn_prefix}_invalid_exited_at"]

    if (parsed - now_utc).total_seconds() > _FUTURE_SKEW_TOLERANCE_SECONDS:
        return None, True, [f"{warn_prefix}_future_exited_at"]

    if obs_dt is not None and (parsed - obs_dt).total_seconds() > 5.0:
        return None, True, [f"{warn_prefix}_exited_after_observed_at"]

    return parsed, False, []


def _load_json_object(
    raw: str | Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    if raw is None:
        return None, None
    if isinstance(raw, Mapping):
        return dict(raw), None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None, "empty_json_payload"
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            return None, f"invalid_json:{exc.msg}"
        if not isinstance(parsed, dict):
            return None, "json_payload_not_object"
        return parsed, None
    return None, f"unsupported_json_type:{type(raw).__name__}"


@dataclass(frozen=True)
class NvidiaGpuMetrics:
    gpu_name: str
    total_vram_gib: float | None
    used_vram_gib: float | None
    free_vram_gib: float | None
    gpu_util_pct: float | None


def parse_nvidia_smi_gpu_csv(raw_csv: str) -> NvidiaGpuMetrics:
    """Parse `nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits`.

    Handles both discrete GPUs (RTX 4080) and GB10 unified-memory `[N/A]` fields.
    """
    lines = [line.strip() for line in raw_csv.splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty nvidia-smi gpu output")
    row = next(csv.reader([lines[0]]))
    if len(row) < 4:
        raise ValueError(f"expected >=4 columns in nvidia-smi gpu csv, got {len(row)}")

    gpu_name = row[0].strip()
    if not gpu_name:
        raise ValueError("missing gpu name in nvidia-smi gpu csv")

    total_mib = _parse_optional_float(row[1])
    used_mib = _parse_optional_float(row[2])
    free_mib = _parse_optional_float(row[3])
    util_pct = _parse_optional_float(row[4]) if len(row) >= 5 else None

    if util_pct is not None and not (0.0 <= util_pct <= 100.0):
        raise ValueError(f"gpu utilization out of range: {util_pct}")

    return NvidiaGpuMetrics(
        gpu_name=gpu_name,
        total_vram_gib=(total_mib / 1024.0) if total_mib is not None else None,
        used_vram_gib=(used_mib / 1024.0) if used_mib is not None else None,
        free_vram_gib=(free_mib / 1024.0) if free_mib is not None else None,
        gpu_util_pct=util_pct,
    )


def parse_nvidia_smi_compute_apps_csv(
    raw_csv: str,
    *,
    pid_service_units: Mapping[int, str] | None = None,
    pid_worker_classes: Mapping[int, str] | None = None,
    protected_service_units: frozenset[str] = frozenset(),
    owner_initiated_pids: frozenset[int] = frozenset(),
) -> tuple[GpuProcess, ...]:
    """Parse `nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits`."""
    unit_map = pid_service_units or {}
    worker_map = pid_worker_classes or {}
    processes: list[GpuProcess] = []
    for raw_line in raw_csv.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.lower().startswith("no running processes found"):
            continue
        row = next(csv.reader([line]))
        if len(row) < 3:
            raise ValueError(f"malformed nvidia-smi compute app row: {line!r}")
        pid = int(row[0].strip())
        if pid <= 0:
            raise ValueError(f"invalid pid in compute app row: {pid}")
        proc_name = row[1].strip()
        if not proc_name:
            raise ValueError(f"empty process name for pid {pid}")
        # Normalize path-like process names to basename while keeping clarity.
        short_name = proc_name.replace("\\", "/").rsplit("/", 1)[-1]
        vram_mib = _parse_optional_float(row[2])
        if vram_mib is not None and vram_mib < 0.0:
            raise ValueError(f"negative vram_mib for pid {pid}: {vram_mib}")
        unit = unit_map.get(pid)
        processes.append(
            GpuProcess(
                pid=pid,
                name=short_name,
                vram_mib=vram_mib if vram_mib is not None else 0.0,
                service_unit=unit,
                owner_initiated=pid in owner_initiated_pids,
                protected_service=(unit in protected_service_units) if unit else False,
                worker_class=worker_map.get(pid),
            )
        )
    return tuple(processes)


def parse_proc_meminfo(raw_meminfo: str) -> tuple[float | None, float | None]:
    """Parse `/proc/meminfo` and return `(mem_total_gib, mem_available_gib)`."""
    values_kib: dict[str, float] = {}
    for line in raw_meminfo.splitlines():
        stripped = line.strip()
        if not stripped or ":" not in stripped:
            continue
        key, rest = stripped.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            val = float(parts[0])
        except ValueError as exc:
            raise ValueError(f"invalid /proc/meminfo value for {key}: {rest!r}") from exc
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"invalid /proc/meminfo number for {key}: {val}")
        values_kib[key.strip()] = val

    total_gib = (
        values_kib["MemTotal"] / (1024.0 * 1024.0) if "MemTotal" in values_kib else None
    )
    avail_gib = (
        values_kib["MemAvailable"] / (1024.0 * 1024.0)
        if "MemAvailable" in values_kib
        else None
    )
    return total_gib, avail_gib


def parse_df_output(raw_df: str) -> tuple[float, float]:
    """Parse `df -B1 /` (or `df -P -B1 /`) output into `(disk_free_gib, disk_used_pct)`."""
    lines = [line.strip() for line in raw_df.splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty df output")
    data_lines = [
        line for line in lines if not line.lower().startswith("filesystem")
    ]
    if not data_lines:
        raise ValueError("df output has header only")

    parts = data_lines[-1].split()
    if len(parts) < 5:
        raise ValueError(f"malformed df row: {data_lines[-1]!r}")

    total_bytes = float(parts[1])
    avail_bytes = float(parts[3])
    pct_str = parts[4].rstrip("%")
    used_pct = float(pct_str)

    if not (math.isfinite(total_bytes) and math.isfinite(avail_bytes) and math.isfinite(used_pct)):
        raise ValueError("non-finite values in df output")
    if total_bytes <= 0.0 or avail_bytes < 0.0 or avail_bytes > total_bytes * 1.05:
        raise ValueError("contradictory byte counts in df output")
    if not (0.0 <= used_pct <= 100.0):
        raise ValueError(f"df used_pct out of range: {used_pct}")

    return avail_bytes / (1024.0**3), used_pct


def parse_windows_memory_json(
    raw: str | Mapping[str, Any],
) -> tuple[float, float]:
    """Parse Windows CIM `Win32_OperatingSystem` JSON (`TotalVisibleMemorySize`, `FreePhysicalMemory` in KiB)."""
    data, err = _load_json_object(raw)
    if err or data is None:
        raise ValueError(err or "missing windows memory json")
    if "TotalVisibleMemorySize" not in data or "FreePhysicalMemory" not in data:
        raise ValueError("missing required Windows memory fields")
    total_kib = float(data["TotalVisibleMemorySize"])
    free_kib = float(data["FreePhysicalMemory"])
    if not (math.isfinite(total_kib) and math.isfinite(free_kib)):
        raise ValueError("non-finite Windows memory values")
    if total_kib <= 0.0 or free_kib < 0.0 or free_kib > total_kib * 1.05:
        raise ValueError("contradictory Windows memory values")
    return total_kib / (1024.0 * 1024.0), free_kib / (1024.0 * 1024.0)


def parse_windows_disk_json(
    raw: str | Mapping[str, Any],
) -> tuple[float, float]:
    """Parse Windows drive JSON (`Free`, `Size` in bytes, or `FreeSpace`/`Size`)."""
    data, err = _load_json_object(raw)
    if err or data is None:
        raise ValueError(err or "missing windows disk json")
    free_key = "Free" if "Free" in data else "FreeSpace"
    if free_key not in data or "Size" not in data:
        raise ValueError("missing required Windows disk fields")
    free_bytes = float(data[free_key])
    size_bytes = float(data["Size"])
    if not (math.isfinite(free_bytes) and math.isfinite(size_bytes)):
        raise ValueError("non-finite Windows disk values")
    if size_bytes <= 0.0 or free_bytes < 0.0 or free_bytes > size_bytes * 1.05:
        raise ValueError("contradictory Windows disk values")
    used_pct = max(0.0, min(100.0, ((size_bytes - free_bytes) / size_bytes) * 100.0))
    return free_bytes / (1024.0**3), used_pct


def parse_ollama_tags_json(raw: str | Mapping[str, Any]) -> frozenset[str]:
    """Parse Ollama `/api/tags` payload into cached model names."""
    data, err = _load_json_object(raw)
    if err or data is None:
        raise ValueError(err or "missing ollama tags json")
    models = data.get("models", [])
    if not isinstance(models, list):
        raise ValueError("ollama tags 'models' is not a list")
    names: set[str] = set()
    for item in models:
        if isinstance(item, Mapping):
            name = item.get("name") or item.get("model")
            if isinstance(name, str) and name.strip():
                names.add(name.strip())
    return frozenset(names)


def parse_ollama_ps_json(
    raw: str | Mapping[str, Any],
    *,
    endpoint: str,
) -> tuple[frozenset[str], dict[str, str]]:
    """Parse Ollama `/api/ps` payload into `(warm_models, warm_endpoints)`."""
    data, err = _load_json_object(raw)
    if err or data is None:
        raise ValueError(err or "missing ollama ps json")
    models = data.get("models", [])
    if not isinstance(models, list):
        raise ValueError("ollama ps 'models' is not a list")
    warm: set[str] = set()
    endpoints: dict[str, str] = {}
    for item in models:
        if isinstance(item, Mapping):
            name = item.get("name") or item.get("model")
            if isinstance(name, str) and name.strip():
                cleaned = name.strip()
                warm.add(cleaned)
                endpoints[cleaned] = endpoint
    return frozenset(warm), endpoints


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


def parse_systemd_unit_observation(
    unit_payload: Mapping[str, Any],
    *,
    now_utc: datetime,
    max_age_seconds: float,
) -> tuple[JobObservation | None, list[str]]:
    """Normalize a read-only systemd unit status dict into a `JobObservation`.

    Fails closed:
    - Never applies Python truthiness (`bool("false") -> True` is forbidden).
    - Safely parses documented string formats (`main_pid="1234"`, `exec_main_status="0"`,
      `trustworthy="false"`), and rejects malformed values without inferring PID absence.
    - Preserves known-live signals (active unit state or positive MainPID) even when
      paired with malformed/contradictory fields.
    - Rejects ambiguous `inactive/dead` records (missing/malformed PID or missing exit
      status / exit timestamp) and invalid supplied exit timestamps so protected runs are
      never prematurely released.
    """
    warnings: list[str] = []
    if not isinstance(unit_payload, Mapping):
        warnings.append("systemd_observation_malformed_payload")
        return None, warnings

    raw_job_id = unit_payload.get("job_instance_id")
    if raw_job_id is not None and not isinstance(raw_job_id, str):
        warnings.append("systemd_observation_invalid_job_instance_id")
        job_instance_id = ""
    else:
        job_instance_id = (raw_job_id or "").strip()

    raw_res_id = unit_payload.get("reservation_id")
    if raw_res_id is not None and not isinstance(raw_res_id, str):
        warnings.append("systemd_observation_invalid_reservation_id")
        reservation_id = None
    else:
        reservation_id = (raw_res_id or "").strip() or None

    raw_unit = (
        unit_payload.get("unit")
        if "unit" in unit_payload and unit_payload.get("unit") is not None
        else unit_payload.get("service_unit")
    )
    if raw_unit is not None and not isinstance(raw_unit, str):
        warnings.append("systemd_observation_invalid_service_unit")
        service_unit = None
    else:
        service_unit = (raw_unit or "").strip() or None

    if not job_instance_id and not reservation_id:
        warnings.append("systemd_observation_missing_identity")
        return None, warnings

    raw_obs = unit_payload.get("observed_at")
    obs_dt_valid = False
    try:
        obs_dt = _parse_timestamp(raw_obs)
        obs_dt_valid = obs_dt is not None
    except ValueError:
        obs_dt = None

    confidence = TelemetryConfidence.FRESH
    if obs_dt is None:
        warnings.append(
            f"systemd_observation_missing_or_invalid_timestamp:{job_instance_id or reservation_id}"
        )
        obs_dt = now_utc
        confidence = TelemetryConfidence.STALE
    else:
        age = (now_utc - obs_dt).total_seconds()
        if age > max_age_seconds or age < -_FUTURE_SKEW_TOLERANCE_SECONDS:
            confidence = TelemetryConfidence.STALE

    raw_active_state = unit_payload.get("active_state")
    raw_sub_state = unit_payload.get("sub_state")
    malformed_exit_evidence = False
    if raw_active_state is not None and not isinstance(raw_active_state, str):
        warnings.append("systemd_invalid_active_state_type")
        active_state = ""
        malformed_exit_evidence = True
    else:
        active_state = (raw_active_state or "").strip().lower()

    if raw_sub_state is not None and not isinstance(raw_sub_state, str):
        warnings.append("systemd_invalid_sub_state_type")
        sub_state = ""
        malformed_exit_evidence = True
    else:
        sub_state = (raw_sub_state or "").strip().lower()

    # MainPID: NEVER coerce missing or malformed values to 0.
    main_pid: int | None = None
    if "main_pid" in unit_payload and unit_payload["main_pid"] is not None:
        parsed_pid, pid_ok = _parse_non_negative_int(unit_payload["main_pid"])
        if pid_ok:
            main_pid = parsed_pid
        else:
            warnings.append("systemd_invalid_main_pid")
            malformed_exit_evidence = True

    # ExecMainStatus: strict int or signed base-10 digit string.
    exit_code: int | None = None
    if "exec_main_status" in unit_payload and unit_payload["exec_main_status"] is not None:
        parsed_code, code_ok = _parse_optional_int(unit_payload["exec_main_status"])
        if code_ok:
            exit_code = parsed_code
        else:
            warnings.append("systemd_invalid_exec_main_status")
            malformed_exit_evidence = True

    # exited_at: reject invalid, empty, future, or post-observation timestamps.
    exited_at, exited_at_invalid, exited_warns = _parse_supplied_exit_timestamp(
        unit_payload,
        now_utc=now_utc,
        obs_dt=obs_dt if obs_dt_valid else None,
        warn_prefix="systemd",
    )
    warnings.extend(exited_warns)
    if exited_at_invalid:
        malformed_exit_evidence = True

    # trustworthy: strict bool or documented string ('true'/'false'/'yes'/'no').
    if "trustworthy" not in unit_payload:
        trustworthy = True
    else:
        parsed_trust, trust_ok = _parse_strict_bool(unit_payload["trustworthy"])
        if trust_ok and parsed_trust is not None:
            trustworthy = parsed_trust
        else:
            trustworthy = False
            malformed_exit_evidence = True
            warnings.append("systemd_invalid_trustworthy")

    has_live_pid = main_pid is not None and main_pid > 0

    if active_state in ("active", "activating", "reloading", "deactivating"):
        # Known-live unit: always preserve RUNNING + supervisor_alive=True.
        state = JobLifecycleState.RUNNING
        supervisor_alive: bool | None = True
        if malformed_exit_evidence:
            trustworthy = False
    elif active_state == "failed":
        if has_live_pid:
            # Contradictory: failed unit still reports a live MainPID -> preserve live signal.
            state = JobLifecycleState.UNKNOWN
            supervisor_alive = True
            trustworthy = False
            warnings.append("systemd_contradictory_failed_with_main_pid")
        elif main_pid is None:
            # Never infer PID absence from a missing or malformed MainPID.
            state = JobLifecycleState.UNKNOWN
            supervisor_alive = None
            trustworthy = False
            warnings.append("systemd_failed_missing_or_invalid_main_pid")
        elif malformed_exit_evidence:
            state = JobLifecycleState.UNKNOWN
            supervisor_alive = None
            trustworthy = False
        else:
            state = JobLifecycleState.FAILED
            supervisor_alive = False
    elif active_state == "inactive" and sub_state == "dead":
        if has_live_pid:
            # Contradictory: dead unit still reports a live MainPID -> fail closed & preserve live signal.
            state = JobLifecycleState.UNKNOWN
            supervisor_alive = True
            trustworthy = False
            warnings.append("systemd_contradictory_dead_with_main_pid")
        elif main_pid is None:
            # Never infer absence from a missing or malformed MainPID.
            state = JobLifecycleState.UNKNOWN
            supervisor_alive = None
            trustworthy = False
            warnings.append("systemd_dead_missing_or_invalid_main_pid")
        elif malformed_exit_evidence:
            state = JobLifecycleState.UNKNOWN
            supervisor_alive = None
            trustworthy = False
        elif exit_code is None or exited_at is None:
            # Ambiguous inactive/dead record (e.g., dormant/unstarted/reset unit lacking
            # confirmed exit status and exit timestamp) -> never infer confirmed exit.
            state = JobLifecycleState.UNKNOWN
            supervisor_alive = None
            trustworthy = False
            warnings.append("systemd_ambiguous_inactive_dead_missing_exit_metadata")
        elif exit_code == 0:
            state = JobLifecycleState.COMPLETED
            supervisor_alive = False
        else:
            state = JobLifecycleState.FAILED
            supervisor_alive = False
    else:
        state = JobLifecycleState.UNKNOWN
        supervisor_alive = True if has_live_pid else None
        trustworthy = False
        warnings.append(f"systemd_unrecognized_state:{active_state}/{sub_state}")

    return (
        JobObservation(
            job_instance_id=job_instance_id or f"unit:{service_unit or 'unknown'}",
            state=state,
            observed_at=obs_dt,
            source=JobEvidenceSource.SYSTEMD_UNIT,
            confidence=confidence,
            trustworthy=trustworthy,
            reservation_id=reservation_id,
            service_unit=service_unit,
            supervisor_alive=supervisor_alive,
            exit_code=exit_code,
            exited_at=exited_at,
        ),
        warnings,
    )


def parse_supervisor_records(
    records: Sequence[Mapping[str, Any] | str],
    *,
    now_utc: datetime,
    max_age_seconds: float,
) -> tuple[tuple[JobObservation, ...], list[str]]:
    """Parse structured supervisor / job-completion records into `JobObservation` tuples.

    Fails closed on malformed, ambiguous, or contradictory fields while preserving
    any known-live signals (`RUNNING`, `CHECKPOINTING`, `supervisor_alive=True`, or
    positive `main_pid`).
    """
    observations: list[JobObservation] = []
    warnings: list[str] = []

    for idx, raw_rec in enumerate(records):
        data, err = _load_json_object(raw_rec)
        if err or data is None:
            warnings.append(f"supervisor_record_{idx}_malformed:{err}")
            continue

        raw_job_id = data.get("job_instance_id")
        if raw_job_id is not None and not isinstance(raw_job_id, str):
            warnings.append(f"supervisor_record_{idx}_invalid_job_instance_id")
            job_instance_id = ""
        else:
            job_instance_id = (raw_job_id or "").strip()

        raw_res_id = data.get("reservation_id")
        if raw_res_id is not None and not isinstance(raw_res_id, str):
            warnings.append(f"supervisor_record_{idx}_invalid_reservation_id")
            reservation_id = None
        else:
            reservation_id = (raw_res_id or "").strip() or None

        if not job_instance_id and not reservation_id:
            warnings.append(f"supervisor_record_{idx}_missing_identity")
            continue

        malformed_fields: list[str] = []

        raw_state_val = data.get("state")
        if not isinstance(raw_state_val, str):
            state = JobLifecycleState.UNKNOWN
            malformed_fields.append("state")
            warnings.append(f"supervisor_record_{idx}_invalid_state_type")
        else:
            raw_state = raw_state_val.strip().lower()
            try:
                state = JobLifecycleState(raw_state)
            except ValueError:
                state = JobLifecycleState.UNKNOWN
                malformed_fields.append("state")
                warnings.append(f"supervisor_record_{idx}_unknown_state:{raw_state}")

        raw_source_val = data.get("source")
        if raw_source_val is None:
            source = JobEvidenceSource.SUPERVISOR
        elif isinstance(raw_source_val, str):
            raw_source = raw_source_val.strip().lower()
            try:
                source = JobEvidenceSource(raw_source)
            except ValueError:
                source = JobEvidenceSource.UNTRUSTED
                malformed_fields.append("source")
                warnings.append(f"supervisor_record_{idx}_unknown_source:{raw_source}")
        else:
            source = JobEvidenceSource.UNTRUSTED
            malformed_fields.append("source")
            warnings.append(f"supervisor_record_{idx}_invalid_source_type")

        obs_dt_valid = False
        try:
            obs_dt = _parse_timestamp(data.get("observed_at"))
            obs_dt_valid = obs_dt is not None
        except ValueError:
            obs_dt = None

        confidence = TelemetryConfidence.FRESH
        if obs_dt is None:
            obs_dt = now_utc
            confidence = TelemetryConfidence.STALE
            warnings.append(f"supervisor_record_{idx}_missing_or_invalid_observed_at")
        else:
            age = (now_utc - obs_dt).total_seconds()
            if age > max_age_seconds or age < -_FUTURE_SKEW_TOLERANCE_SECONDS:
                confidence = TelemetryConfidence.STALE

        if "confidence" in data and data["confidence"] is not None:
            raw_conf = data["confidence"]
            if not isinstance(raw_conf, str):
                confidence = TelemetryConfidence.STALE
                malformed_fields.append("confidence")
                warnings.append(f"supervisor_record_{idx}_invalid_confidence")
            else:
                try:
                    declared_conf = TelemetryConfidence(raw_conf.strip().lower())
                    if declared_conf != TelemetryConfidence.FRESH:
                        confidence = declared_conf
                except ValueError:
                    confidence = TelemetryConfidence.STALE
                    malformed_fields.append("confidence")
                    warnings.append(f"supervisor_record_{idx}_invalid_confidence")

        exited_at, exited_at_invalid, exited_warns = _parse_supplied_exit_timestamp(
            data,
            now_utc=now_utc,
            obs_dt=obs_dt if obs_dt_valid else None,
            warn_prefix=f"supervisor_record_{idx}",
        )
        warnings.extend(exited_warns)
        if exited_at_invalid:
            malformed_fields.append("exited_at")

        # supervisor_alive: strict bool or documented string ('true'/'false'/'yes'/'no').
        supervisor_alive: bool | None = None
        if "supervisor_alive" in data and data["supervisor_alive"] is not None:
            parsed_alive, alive_ok = _parse_strict_bool(data["supervisor_alive"])
            if alive_ok:
                supervisor_alive = parsed_alive
            else:
                malformed_fields.append("supervisor_alive")
                warnings.append(f"supervisor_record_{idx}_invalid_supervisor_alive")

        # Optional main_pid if supplied by a supervisor record: positive PID is a live signal.
        if "main_pid" in data and data["main_pid"] is not None:
            parsed_pid, pid_ok = _parse_non_negative_int(data["main_pid"])
            if not pid_ok:
                malformed_fields.append("main_pid")
                warnings.append(f"supervisor_record_{idx}_invalid_main_pid")
            elif parsed_pid is not None and parsed_pid > 0:
                if supervisor_alive is False or state in _TERMINAL_JOB_STATES:
                    malformed_fields.append("contradictory_main_pid")
                    warnings.append(f"supervisor_record_{idx}_contradictory_live_main_pid")
                supervisor_alive = True

        # exit_code: strict int or signed base-10 integer string.
        exit_code: int | None = None
        if "exit_code" in data and data["exit_code"] is not None:
            parsed_code, code_ok = _parse_optional_int(data["exit_code"])
            if code_ok:
                exit_code = parsed_code
            else:
                malformed_fields.append("exit_code")
                warnings.append(f"supervisor_record_{idx}_invalid_exit_code")

        raw_unit = data.get("service_unit")
        if raw_unit is not None and not isinstance(raw_unit, str):
            malformed_fields.append("service_unit")
            warnings.append(f"supervisor_record_{idx}_invalid_service_unit")
            service_unit = None
        else:
            service_unit = (raw_unit or "").strip() or None

        # trustworthy: strict bool or documented string; never bool("false") -> True.
        if "trustworthy" not in data:
            trustworthy = source != JobEvidenceSource.UNTRUSTED
        else:
            parsed_trust, trust_ok = _parse_strict_bool(data["trustworthy"])
            if trust_ok and parsed_trust is not None:
                trustworthy = parsed_trust
                if source == JobEvidenceSource.UNTRUSTED and trustworthy:
                    trustworthy = False
                    malformed_fields.append("untrusted_source_contradiction")
                    warnings.append(f"supervisor_record_{idx}_contradictory_untrusted_source")
            else:
                trustworthy = False
                malformed_fields.append("trustworthy")
                warnings.append(f"supervisor_record_{idx}_invalid_trustworthy")

        # Contradiction & fail-closed checks (preserving known-live signals).
        if state in _TERMINAL_JOB_STATES and supervisor_alive is True:
            state = JobLifecycleState.UNKNOWN
            trustworthy = False
            warnings.append(f"supervisor_record_{idx}_contradictory_terminal_with_supervisor_alive")
        elif state in _ALIVE_JOB_STATES and supervisor_alive is False:
            # Preserve known-live job state so protection is never weakened by contradiction.
            trustworthy = False
            warnings.append(f"supervisor_record_{idx}_contradictory_alive_with_supervisor_dead")
        elif state in _ALIVE_JOB_STATES and (exited_at is not None or exit_code is not None):
            trustworthy = False
            warnings.append(f"supervisor_record_{idx}_contradictory_alive_with_exit_metadata")
        elif state == JobLifecycleState.COMPLETED and exit_code is not None and exit_code != 0:
            state = JobLifecycleState.UNKNOWN
            trustworthy = False
            warnings.append(f"supervisor_record_{idx}_contradictory_completed_nonzero_exit_code")

        if malformed_fields:
            trustworthy = False
            if state in _TERMINAL_JOB_STATES:
                state = JobLifecycleState.UNKNOWN

        observations.append(
            JobObservation(
                job_instance_id=job_instance_id or f"res:{reservation_id}",
                state=state,
                observed_at=obs_dt,
                source=source,
                confidence=confidence,
                trustworthy=trustworthy,
                reservation_id=reservation_id,
                service_unit=service_unit,
                supervisor_alive=supervisor_alive,
                exit_code=exit_code,
                exited_at=exited_at,
            )
        )

    return tuple(observations), warnings


# ---------------------------------------------------------------------------
# Injectable Host Telemetry Adapters
# ---------------------------------------------------------------------------


def _make_degraded_snapshot(
    profile: HostProfile,
    *,
    confidence: TelemetryConfidence,
    observed_at: datetime,
    cached_models: frozenset[str] = frozenset(),
    warm_models: frozenset[str] = frozenset(),
    warm_endpoints: Mapping[str, str] | None = None,
    job_observations: tuple[JobObservation, ...] = (),
) -> HostSnapshot:
    return HostSnapshot(
        host_id=profile.host_id,
        os=profile.os,
        gpu_model=profile.gpu_model,
        total_vram_gib=profile.total_vram_gib,
        free_vram_gib=None,
        mem_available_gib=None,
        disk_free_gib=None,
        disk_used_pct=None,
        telemetry_confidence=confidence,
        observed_at=observed_at,
        runtimes=profile.runtimes,
        cached_models=cached_models,
        warm_models=warm_models,
        warm_endpoints=dict(warm_endpoints or {}),
        gpu_processes=(),
        job_observations=job_observations,
        active_locks=frozenset(),
        shadow_guard_mode=profile.shadow_guard_mode,
        allowed_co_resident_services=profile.allowed_co_resident_services,
        shadow_min_mem_available_gib=profile.shadow_min_mem_available_gib,
        allow_automatic_spillover=profile.allow_automatic_spillover,
        is_workstation=profile.is_workstation,
        human_desktop_active=False,
        desktop_vram_gib=0.0,
        max_usable_vram_gib=profile.max_usable_vram_gib,
        min_disk_free_gib=profile.min_disk_free_gib,
        unified_memory=profile.unified_memory,
    )


def _check_freshness(
    observed_at: datetime | None,
    now_utc: datetime,
    max_age_seconds: float,
) -> tuple[datetime, float | None, bool, str | None]:
    """Validate observation timestamp against server clock."""
    if observed_at is None:
        return now_utc, None, False, "missing_observed_at"
    obs_utc = ensure_utc(observed_at)
    age_s = (now_utc - obs_utc).total_seconds()
    if age_s > max_age_seconds:
        return obs_utc, age_s, False, "telemetry_stale"
    if age_s < -_FUTURE_SKEW_TOLERANCE_SECONDS:
        return obs_utc, age_s, False, "telemetry_clock_skew_future"
    return obs_utc, max(0.0, age_s), True, None


class HostTelemetryAdapter(ABC):
    """Base read-only adapter mapping one injectable host source to a `HostSnapshot`."""

    def __init__(self, profile: HostProfile) -> None:
        self.profile = profile

    @property
    def host_id(self) -> str:
        return self.profile.host_id

    @property
    @abstractmethod
    def adapter_name(self) -> str:
        """Short identifier for diagnostics."""

    @abstractmethod
    def collect_host(
        self,
        now_utc: datetime,
    ) -> tuple[HostSnapshot, HostTelemetryDiagnostic]:
        """Collect and normalize one host snapshot synchronously (called under timeout)."""


class SparkTelemetryAdapter(HostTelemetryAdapter):
    """Read-only adapter for DGX Spark peers (`monad` and `dyad`)."""

    def __init__(
        self,
        profile: HostProfile,
        source: Callable[[], SparkRawPayload | None],
    ) -> None:
        super().__init__(profile)
        self._source = source

    @property
    def adapter_name(self) -> str:
        return "spark_linux"

    def collect_host(
        self,
        now_utc: datetime,
    ) -> tuple[HostSnapshot, HostTelemetryDiagnostic]:
        t0 = time.monotonic()
        warnings: list[str] = []
        errors: list[str] = []

        raw = self._source()
        latency_ms = (time.monotonic() - t0) * 1000.0
        if raw is None:
            errors.append("empty_probe_result")
            snap = _make_degraded_snapshot(
                self.profile,
                confidence=TelemetryConfidence.UNREACHABLE,
                observed_at=now_utc,
            )
            return snap, HostTelemetryDiagnostic(
                host_id=self.host_id,
                adapter=self.adapter_name,
                confidence=TelemetryConfidence.UNREACHABLE,
                observed_at=now_utc,
                staleness_seconds=None,
                latency_ms=latency_ms,
                errors=tuple(errors),
            )

        try:
            obs_parsed = _parse_timestamp(raw.observed_at)
        except ValueError as exc:
            obs_parsed = None
            warnings.append(f"invalid_observed_at:{exc}")

        obs_utc, staleness_s, is_fresh, freshness_warn = _check_freshness(
            obs_parsed, now_utc, self.profile.max_age_seconds
        )
        if freshness_warn:
            warnings.append(freshness_warn)

        # Parse job/supervisor evidence regardless of VRAM outcome (stale/unknown preserved).
        job_obs_list: list[JobObservation] = []
        for unit_dict in raw.systemd_units:
            obs, u_warns = parse_systemd_unit_observation(
                unit_dict,
                now_utc=now_utc,
                max_age_seconds=self.profile.max_age_seconds,
            )
            warnings.extend(u_warns)
            if obs is not None:
                job_obs_list.append(obs)
        sup_obs, sup_warns = parse_supervisor_records(
            raw.supervisor_records,
            now_utc=now_utc,
            max_age_seconds=self.profile.max_age_seconds,
        )
        warnings.extend(sup_warns)
        job_obs_list.extend(sup_obs)
        job_observations = tuple(job_obs_list)

        degraded_to_stale = not is_fresh

        # 1. /proc/meminfo
        mem_total_gib: float | None = None
        mem_available_gib: float | None = None
        if raw.proc_meminfo is not None:
            try:
                mem_total_gib, mem_available_gib = parse_proc_meminfo(raw.proc_meminfo)
                if (
                    mem_total_gib is not None
                    and mem_available_gib is not None
                    and mem_available_gib > mem_total_gib * 1.02
                ):
                    warnings.append("contradictory_proc_meminfo")
                    mem_available_gib = None
                    degraded_to_stale = True
            except ValueError as exc:
                warnings.append(f"invalid_proc_meminfo:{exc}")
                degraded_to_stale = True
        elif self.profile.unified_memory:
            warnings.append("missing_proc_meminfo_on_unified_host")
            degraded_to_stale = True

        # 2. nvidia-smi GPU query
        gpu_model = self.profile.gpu_model
        total_vram_gib = self.profile.total_vram_gib
        free_vram_gib: float | None = None
        if raw.nvidia_smi_gpu_csv is None:
            warnings.append("missing_nvidia_smi_gpu")
            degraded_to_stale = True
        else:
            try:
                gpu_metrics = parse_nvidia_smi_gpu_csv(raw.nvidia_smi_gpu_csv)
                gpu_model = gpu_metrics.gpu_name
                if gpu_metrics.total_vram_gib is not None:
                    if gpu_metrics.total_vram_gib <= 0.0:
                        warnings.append("contradictory_vram_total")
                        degraded_to_stale = True
                    else:
                        total_vram_gib = gpu_metrics.total_vram_gib

                if gpu_metrics.free_vram_gib is not None:
                    if (
                        gpu_metrics.free_vram_gib < 0.0
                        or gpu_metrics.free_vram_gib > total_vram_gib + 0.5
                    ):
                        warnings.append("contradictory_vram_reading")
                        degraded_to_stale = True
                    elif (
                        gpu_metrics.used_vram_gib is not None
                        and not self.profile.unified_memory
                        and abs(
                            (gpu_metrics.used_vram_gib + gpu_metrics.free_vram_gib)
                            - total_vram_gib
                        )
                        > max(2.0, 0.15 * total_vram_gib)
                    ):
                        warnings.append("contradictory_vram_accounting")
                        degraded_to_stale = True
                    else:
                        free_vram_gib = gpu_metrics.free_vram_gib
                elif self.profile.unified_memory and mem_available_gib is not None:
                    # GB10 unified memory reports [N/A] in nvidia-smi; use /proc/meminfo MemAvailable.
                    if mem_total_gib is not None:
                        total_vram_gib = round(mem_total_gib, 2)
                    free_vram_gib = min(mem_available_gib, total_vram_gib)
                else:
                    warnings.append("missing_vram_free_reading")
                    degraded_to_stale = True
            except ValueError as exc:
                warnings.append(f"invalid_nvidia_smi_gpu:{exc}")
                degraded_to_stale = True

        # 3. nvidia-smi compute apps (fail closed if process probe failed!)
        gpu_processes: tuple[GpuProcess, ...] = ()
        if not raw.process_probe_ok or raw.nvidia_smi_apps_csv is None:
            warnings.append("process_probe_missing_or_failed")
            degraded_to_stale = True
        else:
            try:
                gpu_processes = parse_nvidia_smi_compute_apps_csv(
                    raw.nvidia_smi_apps_csv,
                    pid_service_units=raw.pid_service_units,
                    pid_worker_classes=raw.pid_worker_classes,
                    protected_service_units=self.profile.protected_service_units,
                    owner_initiated_pids=raw.owner_initiated_pids,
                )
            except ValueError as exc:
                warnings.append(f"invalid_nvidia_smi_apps:{exc}")
                degraded_to_stale = True

        # 4. Lock probe (on guarded hosts, missing lock probe fails closed)
        if not raw.lock_probe_ok:
            warnings.append("lock_probe_failed")
            if self.profile.shadow_guard_mode != GuardMode.NONE:
                degraded_to_stale = True

        # 5. Disk headroom (`df -B1 /`)
        disk_free_gib: float | None = None
        disk_used_pct: float | None = None
        if raw.df_output is not None:
            try:
                disk_free_gib, disk_used_pct = parse_df_output(raw.df_output)
            except ValueError as exc:
                warnings.append(f"invalid_df_output:{exc}")
        else:
            warnings.append("missing_df_output")

        confidence = (
            TelemetryConfidence.STALE if degraded_to_stale else TelemetryConfidence.FRESH
        )
        if confidence != TelemetryConfidence.FRESH and "contradictory_vram_reading" in warnings:
            free_vram_gib = None

        snap = HostSnapshot(
            host_id=self.host_id,
            os=self.profile.os,
            gpu_model=gpu_model,
            total_vram_gib=round(total_vram_gib, 2),
            free_vram_gib=round(free_vram_gib, 2) if free_vram_gib is not None else None,
            mem_available_gib=(
                round(mem_available_gib, 2) if mem_available_gib is not None else None
            ),
            disk_free_gib=round(disk_free_gib, 2) if disk_free_gib is not None else None,
            disk_used_pct=round(disk_used_pct, 2) if disk_used_pct is not None else None,
            telemetry_confidence=confidence,
            observed_at=obs_utc,
            runtimes=self.profile.runtimes,
            cached_models=raw.cached_models,
            warm_models=raw.warm_models,
            warm_endpoints=dict(raw.warm_endpoints),
            gpu_processes=gpu_processes,
            observed_workers=tuple(raw.observed_workers),
            observed_hold_markers=tuple(raw.observed_hold_markers),
            co_resident_endpoints=tuple(raw.co_resident_endpoints),
            co_resident_cooldown_seconds=self.profile.co_resident_cooldown_seconds,
            job_observations=job_observations,
            active_locks=frozenset(raw.active_locks),
            shadow_guard_mode=self.profile.shadow_guard_mode,
            allowed_co_resident_services=self.profile.allowed_co_resident_services,
            shadow_min_mem_available_gib=self.profile.shadow_min_mem_available_gib,
            allow_automatic_spillover=self.profile.allow_automatic_spillover,
            is_workstation=self.profile.is_workstation,
            human_desktop_active=False,
            desktop_vram_gib=0.0,
            max_usable_vram_gib=self.profile.max_usable_vram_gib,
            min_disk_free_gib=self.profile.min_disk_free_gib,
            unified_memory=self.profile.unified_memory,
        )
        diag = HostTelemetryDiagnostic(
            host_id=self.host_id,
            adapter=self.adapter_name,
            confidence=confidence,
            observed_at=obs_utc,
            staleness_seconds=staleness_s,
            latency_ms=latency_ms,
            warnings=tuple(warnings),
            errors=tuple(errors),
        )
        return snap, diag


class DucasseTelemetryAdapter(HostTelemetryAdapter):
    """Read-only adapter for native Windows RTX 4080 (`ducasse`)."""

    def __init__(
        self,
        profile: HostProfile,
        source: Callable[[], DucasseRawPayload | None],
    ) -> None:
        super().__init__(profile)
        self._source = source

    @property
    def adapter_name(self) -> str:
        return "windows_native_nvidia"

    def collect_host(
        self,
        now_utc: datetime,
    ) -> tuple[HostSnapshot, HostTelemetryDiagnostic]:
        t0 = time.monotonic()
        warnings: list[str] = []
        errors: list[str] = []

        raw = self._source()
        latency_ms = (time.monotonic() - t0) * 1000.0
        if raw is None:
            errors.append("empty_probe_result")
            snap = _make_degraded_snapshot(
                self.profile,
                confidence=TelemetryConfidence.UNREACHABLE,
                observed_at=now_utc,
            )
            return snap, HostTelemetryDiagnostic(
                host_id=self.host_id,
                adapter=self.adapter_name,
                confidence=TelemetryConfidence.UNREACHABLE,
                observed_at=now_utc,
                staleness_seconds=None,
                latency_ms=latency_ms,
                errors=tuple(errors),
            )

        try:
            obs_parsed = _parse_timestamp(raw.observed_at)
        except ValueError as exc:
            obs_parsed = None
            warnings.append(f"invalid_observed_at:{exc}")

        obs_utc, staleness_s, is_fresh, freshness_warn = _check_freshness(
            obs_parsed, now_utc, self.profile.max_age_seconds
        )
        if freshness_warn:
            warnings.append(freshness_warn)

        job_observations, sup_warns = parse_supervisor_records(
            raw.supervisor_records,
            now_utc=now_utc,
            max_age_seconds=self.profile.max_age_seconds,
        )
        warnings.extend(sup_warns)

        degraded_to_stale = not is_fresh

        # 1. Dedicated RTX 4080 nvidia-smi
        gpu_model = self.profile.gpu_model
        total_vram_gib = self.profile.total_vram_gib
        free_vram_gib: float | None = None
        if raw.nvidia_smi_gpu_csv is None:
            warnings.append("missing_nvidia_smi_gpu")
            degraded_to_stale = True
        else:
            try:
                gpu_metrics = parse_nvidia_smi_gpu_csv(raw.nvidia_smi_gpu_csv)
                gpu_model = gpu_metrics.gpu_name
                if gpu_metrics.total_vram_gib is None or gpu_metrics.free_vram_gib is None:
                    warnings.append("missing_dedicated_vram_fields")
                    degraded_to_stale = True
                else:
                    total_vram_gib = gpu_metrics.total_vram_gib
                    if (
                        total_vram_gib <= 0.0
                        or gpu_metrics.free_vram_gib < 0.0
                        or gpu_metrics.free_vram_gib > total_vram_gib + 0.5
                    ):
                        warnings.append("contradictory_vram_reading")
                        degraded_to_stale = True
                    elif (
                        gpu_metrics.used_vram_gib is not None
                        and abs(
                            (gpu_metrics.used_vram_gib + gpu_metrics.free_vram_gib)
                            - total_vram_gib
                        )
                        > max(1.5, 0.15 * total_vram_gib)
                    ):
                        warnings.append("contradictory_vram_accounting")
                        degraded_to_stale = True
                    else:
                        free_vram_gib = gpu_metrics.free_vram_gib
            except ValueError as exc:
                warnings.append(f"invalid_nvidia_smi_gpu:{exc}")
                degraded_to_stale = True

        # 2. Compute apps + desktop GPU attribution
        gpu_processes: tuple[GpuProcess, ...] = ()
        if not raw.process_probe_ok or raw.nvidia_smi_apps_csv is None:
            warnings.append("process_probe_missing_or_failed")
            degraded_to_stale = True
        else:
            try:
                gpu_processes = parse_nvidia_smi_compute_apps_csv(
                    raw.nvidia_smi_apps_csv,
                    pid_worker_classes=raw.pid_worker_classes,
                    protected_service_units=self.profile.protected_service_units,
                    owner_initiated_pids=raw.owner_initiated_pids,
                )
            except ValueError as exc:
                warnings.append(f"invalid_nvidia_smi_apps:{exc}")
                degraded_to_stale = True

        desktop_vram_mib = 0.0
        interactive_non_shell_desktop = False
        for dproc in raw.desktop_gpu_processes:
            try:
                d_vram = float(dproc.get("vram_mib", 0.0))
                if not math.isfinite(d_vram) or d_vram < 0.0:
                    raise ValueError("negative desktop vram")
                desktop_vram_mib += d_vram
                d_name = str(dproc.get("name") or "").strip().lower()
                if d_name and d_name not in _DEFAULT_DESKTOP_PROCESS_NAMES and d_vram >= 512.0:
                    interactive_non_shell_desktop = True
            except (TypeError, ValueError):
                warnings.append("malformed_desktop_gpu_process")

        desktop_vram_gib = desktop_vram_mib / 1024.0
        if raw.desktop_active_override is not None:
            human_desktop_active = bool(raw.desktop_active_override)
        else:
            human_desktop_active = (
                interactive_non_shell_desktop
                or desktop_vram_gib >= self.profile.desktop_vram_busy_threshold_gib
            )

        # 3. Windows host RAM & C: disk
        mem_available_gib: float | None = None
        if raw.windows_memory_json is not None:
            try:
                _, mem_available_gib = parse_windows_memory_json(raw.windows_memory_json)
            except ValueError as exc:
                warnings.append(f"invalid_windows_memory:{exc}")

        disk_free_gib: float | None = None
        disk_used_pct: float | None = None
        if raw.windows_disk_json is not None:
            try:
                disk_free_gib, disk_used_pct = parse_windows_disk_json(raw.windows_disk_json)
            except ValueError as exc:
                warnings.append(f"invalid_windows_disk:{exc}")
        else:
            warnings.append("missing_windows_disk")

        # 4. Native Windows Ollama models (strictly from supplied JSON)
        cached_models = set(raw.cached_models)
        warm_models = set(raw.warm_models)
        warm_endpoints = dict(raw.warm_endpoints)
        if raw.ollama_tags_json is not None:
            try:
                cached_models.update(parse_ollama_tags_json(raw.ollama_tags_json))
            except ValueError as exc:
                warnings.append(f"invalid_ollama_tags:{exc}")
        if raw.ollama_ps_json is not None:
            try:
                o_warm, o_ep = parse_ollama_ps_json(
                    raw.ollama_ps_json, endpoint=raw.ollama_endpoint
                )
                warm_models.update(o_warm)
                warm_endpoints.update(o_ep)
            except ValueError as exc:
                warnings.append(f"invalid_ollama_ps:{exc}")

        confidence = (
            TelemetryConfidence.STALE if degraded_to_stale else TelemetryConfidence.FRESH
        )

        snap = HostSnapshot(
            host_id=self.host_id,
            os=self.profile.os,
            gpu_model=gpu_model,
            total_vram_gib=round(total_vram_gib, 2),
            free_vram_gib=round(free_vram_gib, 2) if free_vram_gib is not None else None,
            mem_available_gib=(
                round(mem_available_gib, 2) if mem_available_gib is not None else None
            ),
            disk_free_gib=round(disk_free_gib, 2) if disk_free_gib is not None else None,
            disk_used_pct=round(disk_used_pct, 2) if disk_used_pct is not None else None,
            telemetry_confidence=confidence,
            observed_at=obs_utc,
            runtimes=self.profile.runtimes,
            cached_models=frozenset(cached_models),
            warm_models=frozenset(warm_models),
            warm_endpoints=warm_endpoints,
            gpu_processes=gpu_processes,
            observed_workers=tuple(raw.observed_workers),
            job_observations=job_observations,
            active_locks=frozenset(raw.active_locks),
            shadow_guard_mode=self.profile.shadow_guard_mode,
            allowed_co_resident_services=self.profile.allowed_co_resident_services,
            shadow_min_mem_available_gib=self.profile.shadow_min_mem_available_gib,
            allow_automatic_spillover=self.profile.allow_automatic_spillover,
            is_workstation=self.profile.is_workstation,
            human_desktop_active=human_desktop_active,
            desktop_vram_gib=round(desktop_vram_gib, 2),
            max_usable_vram_gib=self.profile.max_usable_vram_gib,
            min_disk_free_gib=self.profile.min_disk_free_gib,
            unified_memory=self.profile.unified_memory,
        )
        diag = HostTelemetryDiagnostic(
            host_id=self.host_id,
            adapter=self.adapter_name,
            confidence=confidence,
            observed_at=obs_utc,
            staleness_seconds=staleness_s,
            latency_ms=latency_ms,
            warnings=tuple(warnings),
            errors=tuple(errors),
        )
        return snap, diag


class MachenTelemetryAdapter(HostTelemetryAdapter):
    """Zero-SSH read-only adapter for Apple M4 Max (`machen`).

    Enforces two hard invariants:
    1. Zero SSH dependency: refuses any payload flagged as an SSH probe.
    2. Amplifier Reach liveness alone NEVER upgrades confidence above `LIVENESS_ONLY`
       and NEVER populates `free_vram_gib`.
    """

    def __init__(
        self,
        profile: HostProfile,
        source: Callable[[], MachenRawPayload | None],
    ) -> None:
        super().__init__(profile)
        self._source = source

    @property
    def adapter_name(self) -> str:
        return "macos_zero_ssh"

    def collect_host(
        self,
        now_utc: datetime,
    ) -> tuple[HostSnapshot, HostTelemetryDiagnostic]:
        t0 = time.monotonic()
        warnings: list[str] = []
        errors: list[str] = []

        raw = self._source()
        latency_ms = (time.monotonic() - t0) * 1000.0
        if raw is None:
            errors.append("empty_probe_result")
            snap = _make_degraded_snapshot(
                self.profile,
                confidence=TelemetryConfidence.UNREACHABLE,
                observed_at=now_utc,
            )
            return snap, HostTelemetryDiagnostic(
                host_id=self.host_id,
                adapter=self.adapter_name,
                confidence=TelemetryConfidence.UNREACHABLE,
                observed_at=now_utc,
                staleness_seconds=None,
                latency_ms=latency_ms,
                errors=tuple(errors),
            )

        if raw.ssh_probe_attempted:
            errors.append("zero_ssh_policy_violation")
            snap = _make_degraded_snapshot(
                self.profile,
                confidence=TelemetryConfidence.UNREACHABLE,
                observed_at=now_utc,
            )
            return snap, HostTelemetryDiagnostic(
                host_id=self.host_id,
                adapter=self.adapter_name,
                confidence=TelemetryConfidence.UNREACHABLE,
                observed_at=now_utc,
                staleness_seconds=None,
                latency_ms=latency_ms,
                errors=tuple(errors),
            )

        job_observations, sup_warns = parse_supervisor_records(
            raw.supervisor_records,
            now_utc=now_utc,
            max_age_seconds=self.profile.max_age_seconds,
        )
        warnings.extend(sup_warns)

        # Optional Ollama / MLX model metadata (never substitutes for memory readiness).
        cached_models = set(raw.mlx_cached_models)
        warm_models = set(raw.mlx_warm_models)
        warm_endpoints = dict(raw.mlx_warm_endpoints)
        if raw.ollama_tags_json is not None:
            try:
                cached_models.update(parse_ollama_tags_json(raw.ollama_tags_json))
            except ValueError as exc:
                warnings.append(f"invalid_ollama_tags:{exc}")
        if raw.ollama_ps_json is not None:
            try:
                o_warm, o_ep = parse_ollama_ps_json(
                    raw.ollama_ps_json, endpoint=raw.ollama_endpoint
                )
                warm_models.update(o_warm)
                warm_endpoints.update(o_ep)
            except ValueError as exc:
                warnings.append(f"invalid_ollama_ps:{exc}")

        # Case 1: No non-SSH readiness payload -> Reach liveness alone is strictly LIVENESS_ONLY.
        if raw.readiness_payload_json is None:
            try:
                obs_parsed = _parse_timestamp(raw.observed_at)
            except ValueError:
                obs_parsed = None
            obs_utc = obs_parsed or now_utc
            staleness_s = max(0.0, (now_utc - obs_utc).total_seconds()) if obs_parsed else None

            if raw.reach_liveness_ok:
                warnings.append("reach_liveness_only_insufficient_for_placement")
                confidence = TelemetryConfidence.LIVENESS_ONLY
            else:
                errors.append("machen_unreachable_no_reach_or_readiness")
                confidence = TelemetryConfidence.UNREACHABLE

            snap = _make_degraded_snapshot(
                self.profile,
                confidence=confidence,
                observed_at=obs_utc,
                cached_models=frozenset(cached_models),
                warm_models=frozenset(warm_models),
                warm_endpoints=warm_endpoints,
                job_observations=job_observations,
            )
            return snap, HostTelemetryDiagnostic(
                host_id=self.host_id,
                adapter=self.adapter_name,
                confidence=confidence,
                observed_at=obs_utc,
                staleness_seconds=staleness_s,
                latency_ms=latency_ms,
                warnings=tuple(warnings),
                errors=tuple(errors),
            )

        # Case 2: Non-SSH readiness payload supplied -> strictly validate memory, freshness, and consistency.
        data, err = _load_json_object(raw.readiness_payload_json)
        if err or data is None:
            warnings.append(f"invalid_readiness_payload:{err}")
            confidence = (
                TelemetryConfidence.LIVENESS_ONLY
                if raw.reach_liveness_ok
                else TelemetryConfidence.UNREACHABLE
            )
            snap = _make_degraded_snapshot(
                self.profile,
                confidence=confidence,
                observed_at=now_utc,
                cached_models=frozenset(cached_models),
                warm_models=frozenset(warm_models),
                warm_endpoints=warm_endpoints,
                job_observations=job_observations,
            )
            return snap, HostTelemetryDiagnostic(
                host_id=self.host_id,
                adapter=self.adapter_name,
                confidence=confidence,
                observed_at=now_utc,
                staleness_seconds=None,
                latency_ms=latency_ms,
                warnings=tuple(warnings),
                errors=tuple(errors),
            )

        # Explicitly reject liveness-only probes disguised as a readiness JSON payload.
        probe_kind = str(data.get("probe_kind") or "").strip().lower()
        if probe_kind in ("reach_liveness", "liveness_only", "ping"):
            warnings.append("reach_liveness_only_insufficient_for_placement")
            snap = _make_degraded_snapshot(
                self.profile,
                confidence=TelemetryConfidence.LIVENESS_ONLY,
                observed_at=now_utc,
                cached_models=frozenset(cached_models),
                warm_models=frozenset(warm_models),
                warm_endpoints=warm_endpoints,
                job_observations=job_observations,
            )
            return snap, HostTelemetryDiagnostic(
                host_id=self.host_id,
                adapter=self.adapter_name,
                confidence=TelemetryConfidence.LIVENESS_ONLY,
                observed_at=now_utc,
                staleness_seconds=None,
                latency_ms=latency_ms,
                warnings=tuple(warnings),
                errors=tuple(errors),
            )

        raw_ts = data.get("observed_at", raw.observed_at)
        try:
            obs_parsed = _parse_timestamp(raw_ts)
        except ValueError as exc:
            obs_parsed = None
            warnings.append(f"invalid_observed_at:{exc}")

        obs_utc, staleness_s, is_fresh, freshness_warn = _check_freshness(
            obs_parsed, now_utc, self.profile.max_age_seconds
        )
        if freshness_warn:
            warnings.append(freshness_warn)

        mem_avail_raw = data.get("mem_available_gib", data.get("free_unified_memory_gib"))
        total_mem_raw = data.get("total_memory_gib", self.profile.total_vram_gib)
        pressure = str(data.get("memory_pressure") or "").strip().lower()

        if mem_avail_raw is None:
            warnings.append("readiness_payload_missing_memory_metrics")
            confidence = (
                TelemetryConfidence.LIVENESS_ONLY
                if raw.reach_liveness_ok
                else TelemetryConfidence.STALE
            )
            snap = _make_degraded_snapshot(
                self.profile,
                confidence=confidence,
                observed_at=obs_utc,
                cached_models=frozenset(cached_models),
                warm_models=frozenset(warm_models),
                warm_endpoints=warm_endpoints,
                job_observations=job_observations,
            )
            return snap, HostTelemetryDiagnostic(
                host_id=self.host_id,
                adapter=self.adapter_name,
                confidence=confidence,
                observed_at=obs_utc,
                staleness_seconds=staleness_s,
                latency_ms=latency_ms,
                warnings=tuple(warnings),
                errors=tuple(errors),
            )

        degraded_to_stale = not is_fresh
        free_vram_gib: float | None = None
        mem_available_gib: float | None = None
        total_vram_gib = self.profile.total_vram_gib
        try:
            total_mem_val = float(total_mem_raw)
            mem_avail_val = float(mem_avail_raw)
            if not (math.isfinite(total_mem_val) and math.isfinite(mem_avail_val)):
                raise ValueError("non-finite unified memory values")
            if total_mem_val <= 0.0 or mem_avail_val < 0.0 or mem_avail_val > total_mem_val + 0.5:
                raise ValueError("contradictory unified memory reading")
            total_vram_gib = total_mem_val
            mem_available_gib = mem_avail_val
            free_vram_gib = mem_avail_val
        except (TypeError, ValueError) as exc:
            warnings.append(f"contradictory_macos_memory:{exc}")
            degraded_to_stale = True

        if pressure not in ("normal", "nominal", "warn", "critical"):
            warnings.append(f"missing_or_invalid_memory_pressure:{pressure or 'missing'}")
            degraded_to_stale = True
        elif pressure == "critical":
            warnings.append("macos_memory_pressure_critical")
            if free_vram_gib is not None:
                free_vram_gib = 0.0

        # Optional MLX model metadata inside the zero-SSH readiness payload.
        if isinstance(data.get("mlx_cached_models"), list):
            for m in data["mlx_cached_models"]:
                if isinstance(m, str) and m.strip():
                    cached_models.add(m.strip())
        if isinstance(data.get("mlx_warm_models"), list):
            for m in data["mlx_warm_models"]:
                if isinstance(m, str) and m.strip():
                    warm_models.add(m.strip())
        if isinstance(data.get("mlx_warm_endpoints"), dict):
            for k, v in data["mlx_warm_endpoints"].items():
                if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                    warm_endpoints[k.strip()] = v.strip()

        # Optional power-source / battery guardrails for work-laptop protection.
        power_source = str(data.get("power_source") or "").strip().lower()
        battery_pct_raw = data.get("battery_pct")
        battery_pct: float | None = None
        if battery_pct_raw is not None:
            try:
                bval = float(battery_pct_raw)
                if math.isfinite(bval) and 0.0 <= bval <= 100.0:
                    battery_pct = bval
            except (TypeError, ValueError):
                warnings.append("invalid_macos_battery_pct")
        if power_source == "battery":
            warnings.append("macos_on_battery")
            if battery_pct is not None and battery_pct < 25.0:
                warnings.append("macos_low_battery_clamp")
                if free_vram_gib is not None:
                    free_vram_gib = 0.0

        disk_free_gib: float | None = None
        disk_used_pct: float | None = None
        if "disk_free_gib" in data and data["disk_free_gib"] is not None:
            try:
                d_free = float(data["disk_free_gib"])
                if not math.isfinite(d_free) or d_free < 0.0:
                    raise ValueError("negative disk_free_gib")
                disk_free_gib = d_free
            except (TypeError, ValueError):
                warnings.append("invalid_macos_disk_free_gib")
        if "disk_used_pct" in data and data["disk_used_pct"] is not None:
            try:
                d_pct = float(data["disk_used_pct"])
                if not math.isfinite(d_pct) or not (0.0 <= d_pct <= 100.0):
                    raise ValueError("disk_used_pct out of range")
                disk_used_pct = d_pct
            except (TypeError, ValueError):
                warnings.append("invalid_macos_disk_used_pct")

        # Parse active GPU processes reported by the non-SSH readiness probe (if any).
        gpu_processes: list[GpuProcess] = []
        raw_procs = data.get("gpu_processes", [])
        if raw_procs is not None:
            if not isinstance(raw_procs, list):
                warnings.append("invalid_macos_gpu_processes")
                degraded_to_stale = True
            else:
                for p in raw_procs:
                    if not isinstance(p, Mapping):
                        warnings.append("malformed_macos_gpu_process")
                        degraded_to_stale = True
                        continue
                    try:
                        pid = int(p["pid"])
                        name = str(p["name"]).strip()
                        vram_mib = float(p.get("vram_mib", 0.0))
                        if pid <= 0 or not name or not math.isfinite(vram_mib) or vram_mib < 0.0:
                            raise ValueError("invalid macos gpu process fields")
                        unit = p.get("service_unit")
                        owner_init, owner_ok = (
                            _parse_strict_bool(p["owner_initiated"])
                            if "owner_initiated" in p and p["owner_initiated"] is not None
                            else (False, True)
                        )
                        prot_svc, prot_ok = (
                            _parse_strict_bool(p["protected_service"])
                            if "protected_service" in p and p["protected_service"] is not None
                            else (False, True)
                        )
                        if not (owner_ok and prot_ok):
                            raise ValueError("invalid macos gpu process boolean flag")
                        gpu_processes.append(
                            GpuProcess(
                                pid=pid,
                                name=name,
                                vram_mib=vram_mib,
                                service_unit=str(unit) if unit is not None else None,
                                owner_initiated=bool(owner_init),
                                protected_service=bool(prot_svc),
                            )
                        )
                    except (KeyError, TypeError, ValueError):
                        warnings.append("malformed_macos_gpu_process")
                        degraded_to_stale = True

        if "human_desktop_active" in data and data["human_desktop_active"] is not None:
            parsed_desktop, desktop_ok = _parse_strict_bool(data["human_desktop_active"])
            if desktop_ok and parsed_desktop is not None:
                human_desktop_active = parsed_desktop
            else:
                # Fail closed on workstation desktop activity flag if malformed.
                human_desktop_active = True
                warnings.append("invalid_macos_human_desktop_active")
                degraded_to_stale = True
        else:
            human_desktop_active = False
        confidence = (
            TelemetryConfidence.STALE if degraded_to_stale else TelemetryConfidence.FRESH
        )

        snap = HostSnapshot(
            host_id=self.host_id,
            os=self.profile.os,
            gpu_model=str(data.get("gpu_model") or self.profile.gpu_model),
            total_vram_gib=round(total_vram_gib, 2),
            free_vram_gib=round(free_vram_gib, 2) if free_vram_gib is not None else None,
            mem_available_gib=(
                round(mem_available_gib, 2) if mem_available_gib is not None else None
            ),
            disk_free_gib=round(disk_free_gib, 2) if disk_free_gib is not None else None,
            disk_used_pct=round(disk_used_pct, 2) if disk_used_pct is not None else None,
            telemetry_confidence=confidence,
            observed_at=obs_utc,
            runtimes=self.profile.runtimes,
            cached_models=frozenset(cached_models),
            warm_models=frozenset(warm_models),
            warm_endpoints=warm_endpoints,
            gpu_processes=tuple(gpu_processes),
            job_observations=job_observations,
            active_locks=frozenset(),
            shadow_guard_mode=self.profile.shadow_guard_mode,
            allowed_co_resident_services=self.profile.allowed_co_resident_services,
            shadow_min_mem_available_gib=self.profile.shadow_min_mem_available_gib,
            allow_automatic_spillover=self.profile.allow_automatic_spillover,
            is_workstation=self.profile.is_workstation,
            human_desktop_active=human_desktop_active,
            desktop_vram_gib=0.0,
            max_usable_vram_gib=self.profile.max_usable_vram_gib,
            min_disk_free_gib=self.profile.min_disk_free_gib,
            unified_memory=self.profile.unified_memory,
        )
        diag = HostTelemetryDiagnostic(
            host_id=self.host_id,
            adapter=self.adapter_name,
            confidence=confidence,
            observed_at=obs_utc,
            staleness_seconds=staleness_s,
            latency_ms=latency_ms,
            warnings=tuple(warnings),
            errors=tuple(errors),
        )
        return snap, diag


# ---------------------------------------------------------------------------
# Fail-safe fleet telemetry collector with isolated per-host timeouts
# ---------------------------------------------------------------------------


class FleetTelemetryCollector:
    """Collects normalized `HostSnapshot`s across fleet adapters with per-host fault isolation.

    Any per-host timeout or collector exception degrades ONLY that host to
    `TelemetryConfidence.UNREACHABLE` so healthy peers remain schedulable and
    protected runs on the degraded host fail closed.
    """

    def __init__(
        self,
        adapters: Sequence[HostTelemetryAdapter],
        *,
        default_timeout_seconds: float | None = None,
    ) -> None:
        self._adapters = tuple(adapters)
        self._default_timeout_seconds = default_timeout_seconds

    @property
    def host_ids(self) -> tuple[str, ...]:
        return tuple(a.host_id for a in self._adapters)

    def collect(self, now: datetime) -> FleetTelemetryReport:
        now_utc = ensure_utc(now)
        if not self._adapters:
            return FleetTelemetryReport(
                collected_at=now_utc,
                snapshots=(),
                diagnostics={},
            )

        snapshots: list[HostSnapshot] = []
        diagnostics: dict[str, HostTelemetryDiagnostic] = {}

        # Run adapters concurrently in a bounded pool; never block on timed-out threads.
        pool = ThreadPoolExecutor(max_workers=max(1, len(self._adapters)))
        futures = [
            (adapter, time.monotonic(), pool.submit(adapter.collect_host, now_utc))
            for adapter in self._adapters
        ]
        try:
            for adapter, started_at, future in futures:
                timeout_s = (
                    self._default_timeout_seconds
                    if self._default_timeout_seconds is not None
                    else adapter.profile.timeout_seconds
                )
                remaining = max(0.001, timeout_s - (time.monotonic() - started_at))
                try:
                    snap, diag = future.result(timeout=remaining)
                except (FutureTimeoutError, TimeoutError):
                    future.cancel()
                    latency_ms = (time.monotonic() - started_at) * 1000.0
                    snap = _make_degraded_snapshot(
                        adapter.profile,
                        confidence=TelemetryConfidence.UNREACHABLE,
                        observed_at=now_utc,
                    )
                    diag = HostTelemetryDiagnostic(
                        host_id=adapter.host_id,
                        adapter=adapter.adapter_name,
                        confidence=TelemetryConfidence.UNREACHABLE,
                        observed_at=now_utc,
                        staleness_seconds=None,
                        latency_ms=latency_ms,
                        timed_out=True,
                        errors=(f"host_probe_timeout:{timeout_s}s",),
                    )
                except Exception as exc:  # noqa: BLE001 — fault-isolate per host
                    latency_ms = (time.monotonic() - started_at) * 1000.0
                    snap = _make_degraded_snapshot(
                        adapter.profile,
                        confidence=TelemetryConfidence.UNREACHABLE,
                        observed_at=now_utc,
                    )
                    diag = HostTelemetryDiagnostic(
                        host_id=adapter.host_id,
                        adapter=adapter.adapter_name,
                        confidence=TelemetryConfidence.UNREACHABLE,
                        observed_at=now_utc,
                        staleness_seconds=None,
                        latency_ms=latency_ms,
                        errors=(f"host_probe_exception:{type(exc).__name__}",),
                    )
                snapshots.append(snap)
                diagnostics[adapter.host_id] = diag
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        return FleetTelemetryReport(
            collected_at=now_utc,
            snapshots=tuple(snapshots),
            diagnostics=diagnostics,
        )
