"""P0.5 Always-Available Baseline Reconciler & Desired-State Lifecycle Controller.

Ensures the fleet's always-available P0.5 local LLM baseline (`qwen4-35b` and
`inkling-2-mini`) stays warm and reachable on its primary Spark anchor (`dyad`),
automatically fails over to the secondary Spark (`monad`) when `dyad` is held or
reserved for higher-priority work (`P0` training, preemption holds, operator
overrides, or heavy unrelated GPU jobs), and performs zero-downtime blue/green
failback once `dyad` is clear again.

Design invariants:
- Steady-state zero SSH: when every desired baseline endpoint answers HTTP 200
  on LAN `/v1/models` on its primary host and no failover container is active,
  reconciliation performs zero SSH calls.
- Respects all preemption holds, protected reservations, operator overrides, and
  explicit pause markers (`gpu_broker/state/reconciler.pause`).
- Acquires a bounded In Frame startup hold before starting vLLM on a Spark so
  `inframe` yields cleanly during weight load/CUDA graph capture, and ALWAYS
  releases that startup hold afterward so idle-vLLM co-residency can resume.
- Exponential backoff circuit breaker prevents thrash loops on broken containers.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from typing import Iterator
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from .coresidency import (
    CoResidencyStore,
    ComputeClass,
    OperatorOverride,
    PriorityTier,
    ResidentAllocation,
    ResidentState,
)
from .models import Actor, ActorRole, WorkloadClass, iso_utc
from .preemption import PreemptionStore
from .spark_preempt import SparkPreemptionStore, build_live_spark_preemption_controller
from .store import BrokerStore

RECONCILER_SCHEMA_VERSION = "gpu-broker.baseline-reconciler.v1"
DEFAULT_POLL_INTERVAL_SECONDS = 30.0
DEFAULT_FAILBACK_COOLDOWN_SECONDS = 180.0
DEFAULT_STARTUP_HOLD_TTL_SECONDS = 480
DEFAULT_BACKOFF_SCHEDULE_SECONDS: tuple[int, ...] = (60, 180, 600)
DEFAULT_SAFETY_MARGIN_GIB = 8.0
DEFAULT_HEAVY_GPU_RSS_THRESHOLD_GIB = 12.0

HOST_LAN_NAMES: dict[str, str] = {
    "dyad": os.environ.get("GPU_BROKER_DYAD_HOST", "dyad.home.lan"),
    "monad": os.environ.get("GPU_BROKER_MONAD_HOST", "monad.home.lan"),
}

VLLM_IMAGE_DEFAULT = os.environ.get("GPU_BROKER_VLLM_IMAGE", "vllm/vllm-openai:nightly")

# Non-blocking background/system processes that never block a Spark from hosting P0.5
_BENIGN_PROCESS_MARKERS = (
    "inframe",
    "monad_space.py",
    "monad_receive.py",
    "pipeline_space.py",
    "prose_detector",
    "fleet-telemetry-exporter",
)

# Heavy conflicting workloads on a Spark (media / training / ComfyUI)
_CONFLICTING_WORKLOAD_MARKERS = (
    "comfy",
    "ideogram",
    "ltx",
    "minimax",
    "h3_worker",
    "diffusers",
    "torchrun",
    "deepspeed",
    "accelerate",
    "spark-train",
    "vllm-nemochonk",
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _default_state_dir() -> Path:
    return Path(__file__).resolve().parent / "state"


def _default_db_path() -> Path:
    return _default_state_dir() / "broker.sqlite3"


def _default_pause_path() -> Path:
    return _default_state_dir() / "reconciler.pause"


@dataclass(frozen=True)
class BaselineWorkloadSpec:
    workload_id: str
    served_model_name: str
    container_name: str
    port: int
    primary_host: str = "dyad"
    failover_hosts: tuple[str, ...] = ("monad",)
    required_memory_gib: float = 40.0
    startup_timeout_s: float = 240.0
    image: str = VLLM_IMAGE_DEFAULT
    vllm_args: tuple[str, ...] = ()
    volume_binds: tuple[str, ...] = (
        "/home/robotdad/.cache/huggingface:/root/.cache/huggingface",
        "/home/robotdad/.cache/flashinfer:/root/.cache/flashinfer",
        "/home/robotdad/.cache/vllm:/root/.cache/vllm",
    )
    allow_failover: bool = True

    def endpoint_url(self, host_id: str) -> str:
        host = HOST_LAN_NAMES.get(host_id, f"{host_id}.home.lan")
        return f"http://{host}:{self.port}/v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload_id": self.workload_id,
            "served_model_name": self.served_model_name,
            "container_name": self.container_name,
            "port": self.port,
            "primary_host": self.primary_host,
            "failover_hosts": list(self.failover_hosts),
            "required_memory_gib": self.required_memory_gib,
            "startup_timeout_s": self.startup_timeout_s,
            "image": self.image,
            "allow_failover": self.allow_failover,
        }


DEFAULT_BASELINE_SPECS: tuple[BaselineWorkloadSpec, ...] = (
    BaselineWorkloadSpec(
        workload_id="qwen4-35b",
        served_model_name="qwen4-35b",
        container_name="vllm-qwen4",
        port=8001,
        primary_host="dyad",
        failover_hosts=("monad",),
        required_memory_gib=60.0,
        startup_timeout_s=300.0,
        vllm_args=(
            "RedHatAI/Qwen4-35B-A3B-NVFP4",
            "--served-model-name",
            "qwen4-35b",
            "--host",
            "0.0.0.0",
            "--port",
            "8001",
            "--trust-remote-code",
            "--max-model-len",
            "65536",
            "--gpu-memory-utilization",
            "0.48",
            "--kv-cache-dtype",
            "nvfp4",
            "--compilation-config",
            '{"max_prefill_cudagraph_capture_tokens":2048}',
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen4",
            "--reasoning-parser",
            "qwen4",
            "--speculative-config",
            '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}',
        ),
    ),
    BaselineWorkloadSpec(
        workload_id="inkling-2-mini",
        served_model_name="inkling-2-mini",
        container_name="vllm-inkling",
        port=8002,
        primary_host="dyad",
        failover_hosts=("monad",),
        required_memory_gib=34.0,
        startup_timeout_s=300.0,
        vllm_args=(
            "thinkingmachines/Inkling-2-Mini",
            "--served-model-name",
            "inkling-2-mini",
            "--host",
            "0.0.0.0",
            "--port",
            "8002",
            "--max-model-len",
            "65536",
            "--gpu-memory-utilization",
            "0.25",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "inkling",
            "--reasoning-parser",
            "inkling",
        ),
    ),
)


@dataclass(frozen=True)
class EndpointHealth:
    host_id: str
    workload_id: str
    container_name: str
    url: str
    http_ok: bool
    served_models: tuple[str, ...] = ()
    requests_running: int = 0
    requests_waiting: int = 0
    error: str | None = None

    @property
    def serves_expected(self) -> bool:
        return self.http_ok and (
            not self.served_models or self.workload_id in self.served_models
        )


@dataclass(frozen=True)
class SparkHostObservation:
    host_id: str
    reachable: bool
    mem_available_gib: float = 0.0
    mem_total_gib: float = 121.7
    active_holds: tuple[str, ...] = ()
    protected_reservations: tuple[str, ...] = ()
    operator_overrides: tuple[OperatorOverride, ...] = ()
    conflicting_processes: tuple[str, ...] = ()
    container_states: dict[str, str] = field(default_factory=dict)  # name -> running|exited|missing
    endpoints: dict[str, EndpointHealth] = field(default_factory=dict)  # workload_id -> EndpointHealth
    probe_error: str | None = None

    def is_blocked_for_baseline(self) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        if not self.reachable:
            reasons.append(f"host_unreachable:{self.probe_error or 'unknown'}")
        if self.active_holds:
            reasons.append(f"active_preemption_holds:{','.join(self.active_holds)}")
        if self.protected_reservations:
            reasons.append(f"protected_reservations:{','.join(self.protected_reservations)}")
        for ov in self.operator_overrides:
            if ov.blocks_entire_host():
                reasons.append(f"operator_override:{ov.override_id}")
        if self.conflicting_processes:
            reasons.append(f"conflicting_gpu_work:{','.join(self.conflicting_processes[:3])}")
        return bool(reasons), reasons

    def override_reserved_gib(self) -> float:
        return sum(
            ov.reserve_gib
            for ov in self.operator_overrides
            if ov.reserve_gib is not None
        )


@dataclass(frozen=True)
class BackoffState:
    consecutive_failures: int = 0
    next_retry_at: datetime | None = None
    last_error: str | None = None


@dataclass(frozen=True)
class ReconcileAction:
    workload_id: str
    action: str  # noop | start_on_primary | failover_to_secondary | failback_to_primary | stop_failover | defer
    target_host: str | None
    secondary_host: str | None = None
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload_id": self.workload_id,
            "action": self.action,
            "target_host": self.target_host,
            "secondary_host": self.secondary_host,
            "reasons": list(self.reasons),
        }


def plan_baseline_reconciliation(
    specs: Sequence[BaselineWorkloadSpec],
    hosts: dict[str, SparkHostObservation],
    *,
    now: datetime,
    paused: bool = False,
    backoffs: dict[str, BackoffState] | None = None,
    primary_clear_since: dict[str, datetime] | None = None,
    failback_cooldown_s: float = DEFAULT_FAILBACK_COOLDOWN_SECONDS,
    safety_margin_gib: float = DEFAULT_SAFETY_MARGIN_GIB,
) -> list[ReconcileAction]:
    """Pure, deterministic desired-state reconciliation planner for P0.5 workloads."""
    backoff_map = backoffs or {}
    clear_since_map = primary_clear_since or {}
    actions: list[ReconcileAction] = []

    # Track planned memory commitments per host within a single pass so two
    # workloads don't simultaneously oversubscribe the same failover Spark.
    planned_add_gib: dict[str, float] = {}

    for spec in specs:
        primary = hosts.get(spec.primary_host)
        primary_ep = primary.endpoints.get(spec.workload_id) if primary else None
        primary_healthy = bool(primary_ep and primary_ep.serves_expected)

        active_failover_host: str | None = None
        active_failover_ep: EndpointHealth | None = None
        for fh in spec.failover_hosts:
            obs = hosts.get(fh)
            if obs is None:
                continue
            ep = obs.endpoints.get(spec.workload_id)
            cstate = obs.container_states.get(spec.container_name, "missing")
            if (ep and ep.serves_expected) or cstate == "running":
                active_failover_host = fh
                active_failover_ep = ep
                break

        if paused:
            actions.append(
                ReconcileAction(
                    workload_id=spec.workload_id,
                    action="defer",
                    target_host=None,
                    reasons=("reconciler_paused",),
                )
            )
            continue

        # Case 1: Primary is healthy and no leftover failover container is running.
        if primary_healthy and active_failover_host is None:
            actions.append(
                ReconcileAction(
                    workload_id=spec.workload_id,
                    action="noop",
                    target_host=spec.primary_host,
                    reasons=("primary_healthy",),
                )
            )
            continue

        # Case 2: Both primary and failover are running -> stop idle failover cleanly.
        if primary_healthy and active_failover_host is not None:
            in_flight = (
                (active_failover_ep.requests_running + active_failover_ep.requests_waiting)
                if active_failover_ep
                else 0
            )
            if in_flight > 0:
                actions.append(
                    ReconcileAction(
                        workload_id=spec.workload_id,
                        action="defer",
                        target_host=active_failover_host,
                        reasons=(
                            f"primary_healthy_waiting_failover_drain:{in_flight}_active",
                        ),
                    )
                )
            else:
                actions.append(
                    ReconcileAction(
                        workload_id=spec.workload_id,
                        action="stop_failover",
                        target_host=spec.primary_host,
                        secondary_host=active_failover_host,
                        reasons=("primary_healthy_cleanup_idle_failover",),
                    )
                )
            continue

        # Check circuit-breaker backoff before taking any launch/failover action.
        bstate = backoff_map.get(spec.workload_id)
        if bstate and bstate.next_retry_at and now < bstate.next_retry_at:
            remaining = int((bstate.next_retry_at - now).total_seconds())
            actions.append(
                ReconcileAction(
                    workload_id=spec.workload_id,
                    action="defer",
                    target_host=None,
                    reasons=(
                        f"backoff_active:{remaining}s_remaining",
                        f"failures:{bstate.consecutive_failures}",
                    ),
                )
            )
            continue

        # Evaluate whether primary host can host this workload right now.
        primary_blocked, primary_reasons = (
            primary.is_blocked_for_baseline()
            if primary is not None
            else (True, ["primary_missing_from_snapshot"])
        )
        primary_free = (
            (primary.mem_available_gib - primary.override_reserved_gib() - planned_add_gib.get(spec.primary_host, 0.0))
            if primary is not None
            else 0.0
        )
        primary_has_headroom = primary is not None and primary_free >= (
            spec.required_memory_gib + safety_margin_gib
        )

        # Case 3: Running on failover host, primary is now clear -> blue/green failback after cooldown.
        if active_failover_host is not None:
            if not primary_blocked and primary_has_headroom:
                clear_since = clear_since_map.get(spec.primary_host)
                elapsed = (now - clear_since).total_seconds() if clear_since else 0.0
                if elapsed >= failback_cooldown_s:
                    planned_add_gib[spec.primary_host] = (
                        planned_add_gib.get(spec.primary_host, 0.0) + spec.required_memory_gib
                    )
                    actions.append(
                        ReconcileAction(
                            workload_id=spec.workload_id,
                            action="failback_to_primary",
                            target_host=spec.primary_host,
                            secondary_host=active_failover_host,
                            reasons=(
                                f"primary_clear_for_{int(elapsed)}s",
                                "blue_green_start_primary_before_stopping_failover",
                            ),
                        )
                    )
                else:
                    actions.append(
                        ReconcileAction(
                            workload_id=spec.workload_id,
                            action="noop",
                            target_host=active_failover_host,
                            reasons=(
                                f"failover_healthy_awaiting_primary_cooldown:{int(elapsed)}s/{int(failback_cooldown_s)}s",
                            ),
                        )
                    )
            else:
                reasons = ["failover_active"] + list(primary_reasons)
                if not primary_blocked and not primary_has_headroom:
                    reasons.append(f"primary_low_mem:{primary_free:.1f}GiB")
                actions.append(
                    ReconcileAction(
                        workload_id=spec.workload_id,
                        action="noop",
                        target_host=active_failover_host,
                        reasons=tuple(reasons),
                    )
                )
            continue

        # Case 4: Neither primary nor failover is healthy -> try primary first if clear & has headroom.
        if not primary_blocked and primary_has_headroom:
            planned_add_gib[spec.primary_host] = (
                planned_add_gib.get(spec.primary_host, 0.0) + spec.required_memory_gib
            )
            cstate = primary.container_states.get(spec.container_name, "missing") if primary else "missing"
            actions.append(
                ReconcileAction(
                    workload_id=spec.workload_id,
                    action="start_on_primary",
                    target_host=spec.primary_host,
                    reasons=(
                        f"primary_down_container_{cstate}",
                        f"primary_free_{primary_free:.1f}GiB",
                    ),
                )
            )
            continue

        # Case 5: Primary is blocked or low memory -> try failover host if allowed.
        failover_reasons: list[str] = list(primary_reasons)
        if not primary_blocked and not primary_has_headroom:
            failover_reasons.append(
                f"primary_low_mem:{primary_free:.1f}GiB<{spec.required_memory_gib + safety_margin_gib:.1f}GiB"
            )

        chosen_failover: str | None = None
        if spec.allow_failover:
            for fh in spec.failover_hosts:
                fobs = hosts.get(fh)
                if fobs is None:
                    failover_reasons.append(f"{fh}:missing")
                    continue
                fblocked, freasons = fobs.is_blocked_for_baseline()
                if fblocked:
                    failover_reasons.extend(f"{fh}:{r}" for r in freasons)
                    continue
                ffree = (
                    fobs.mem_available_gib
                    - fobs.override_reserved_gib()
                    - planned_add_gib.get(fh, 0.0)
                )
                if ffree < spec.required_memory_gib + safety_margin_gib:
                    failover_reasons.append(
                        f"{fh}:low_mem:{ffree:.1f}GiB<{spec.required_memory_gib + safety_margin_gib:.1f}GiB"
                    )
                    continue
                chosen_failover = fh
                planned_add_gib[fh] = planned_add_gib.get(fh, 0.0) + spec.required_memory_gib
                break

        if chosen_failover is not None:
            actions.append(
                ReconcileAction(
                    workload_id=spec.workload_id,
                    action="failover_to_secondary",
                    target_host=chosen_failover,
                    secondary_host=spec.primary_host,
                    reasons=tuple(failover_reasons),
                )
            )
        else:
            actions.append(
                ReconcileAction(
                    workload_id=spec.workload_id,
                    action="defer",
                    target_host=None,
                    reasons=tuple(failover_reasons or ["no_eligible_host"]),
                )
            )

    return actions


# ---------------------------------------------------------------------------
# Backends (HTTP health probe + Spark SSH Docker control + Hold coordinator)
# ---------------------------------------------------------------------------


def probe_openai_endpoint(
    host_id: str,
    spec: BaselineWorkloadSpec,
    *,
    timeout: float = 2.0,
) -> EndpointHealth:
    """Fast, zero-SSH LAN HTTP check of a vLLM `/v1/models` and `/metrics` endpoint."""
    base_url = spec.endpoint_url(host_id)
    models_url = f"{base_url}/models"
    try:
        req = urllib.request.Request(models_url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return EndpointHealth(
                    host_id=host_id,
                    workload_id=spec.workload_id,
                    container_name=spec.container_name,
                    url=base_url,
                    http_ok=False,
                    error=f"http_{resp.status}",
                )
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        data = payload.get("data") or []
        served = tuple(
            str(item.get("id")) for item in data if isinstance(item, dict) and item.get("id")
        )
    except Exception as exc:
        return EndpointHealth(
            host_id=host_id,
            workload_id=spec.workload_id,
            container_name=spec.container_name,
            url=base_url,
            http_ok=False,
            error=f"{type(exc).__name__}:{exc}",
        )

    running = 0
    waiting = 0
    metrics_url = f"http://{HOST_LAN_NAMES.get(host_id, f'{host_id}.home.lan')}:{spec.port}/metrics"
    try:
        with urllib.request.urlopen(metrics_url, timeout=1.2) as mresp:
            if mresp.status == 200:
                text = mresp.read().decode("utf-8", errors="replace")
                for line in text.splitlines():
                    if line.startswith("#") or not line.strip():
                        continue
                    if line.startswith("vllm:num_requests_running"):
                        try:
                            running += int(float(line.rsplit(None, 1)[-1]))
                        except ValueError:
                            pass
                    elif line.startswith("vllm:num_requests_waiting"):
                        try:
                            waiting += int(float(line.rsplit(None, 1)[-1]))
                        except ValueError:
                            pass
    except Exception:
        pass

    return EndpointHealth(
        host_id=host_id,
        workload_id=spec.workload_id,
        container_name=spec.container_name,
        url=base_url,
        http_ok=True,
        served_models=served,
        requests_running=running,
        requests_waiting=waiting,
    )


class SparkRuntimeBackend(Protocol):
    def probe_endpoint(self, host_id: str, spec: BaselineWorkloadSpec) -> EndpointHealth: ...
    def inspect_host(
        self, host_id: str, specs: Sequence[BaselineWorkloadSpec]
    ) -> dict[str, Any]: ...
    def ensure_started(self, host_id: str, spec: BaselineWorkloadSpec) -> tuple[bool, str]: ...
    def stop_container(self, host_id: str, spec: BaselineWorkloadSpec) -> tuple[bool, str]: ...


class HoldCoordinator(Protocol):
    def acquire_startup_hold(self, host_id: str, reason: str, ttl_seconds: int) -> str | None: ...
    def release_startup_hold(self, host_id: str, hold_id: str, reason: str) -> None: ...


class SparkPreemptionHoldCoordinator:
    """Wraps SparkPreemptionController to yield `inframe` cleanly during vLLM startup."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._actor = Actor(
            principal="fleet-baseline-reconciler",
            role=ActorRole.LEASE_HOLDER,
        )

    def acquire_startup_hold(self, host_id: str, reason: str, ttl_seconds: int) -> str | None:
        b_store = p_store = None
        try:
            ctrl, b_store, p_store = build_live_spark_preemption_controller(
                host_id, db_path=self._db_path
            )
            result = ctrl.acquire_hold(
                self._actor,
                ttl_seconds=ttl_seconds,
                reason=reason,
                wait=True,
                wait_timeout_seconds=25.0,
                allow_unrelated_gpu=True,
            )
            hold = result.get("hold") or {}
            return str(hold.get("hold_id")) if hold.get("hold_id") else None
        except Exception:
            # Startup hold is best-effort yield assistance; never fatally block recovery.
            return None
        finally:
            if b_store is not None:
                b_store.close()
            if p_store is not None:
                p_store.close()

    def release_startup_hold(self, host_id: str, hold_id: str, reason: str) -> None:
        if not hold_id:
            return
        b_store = p_store = None
        try:
            ctrl, b_store, p_store = build_live_spark_preemption_controller(
                host_id, db_path=self._db_path
            )
            ctrl.release_hold(
                self._actor,
                hold_id=hold_id,
                reason=reason,
            )
        except Exception:
            pass
        finally:
            if b_store is not None:
                b_store.close()
            if p_store is not None:
                p_store.close()


_SPARK_INSPECT_SCRIPT = r"""set -u
awk '/^MemTotal:/{t=$2}/^MemAvailable:/{a=$2} END{printf "MEM %.2f %.2f\n", a/1048576.0, t/1048576.0}' /proc/meminfo
docker ps -a --format 'CTR {{.Names}}|{{.State}}' 2>/dev/null || true
ps -eo pid=,rss=,args= 2>/dev/null | awk '$2 > 2097152 {print "PROC " $1 " " int($2/1024) " " substr($0, index($0,$3))}' | head -n 40
"""


class SshSparkDockerBackend:
    """Real LAN-first Spark backend using HTTP probes + SSH Docker lifecycle control."""

    def __init__(
        self,
        *,
        ssh_timeout_s: float = 20.0,
        http_timeout_s: float = 2.0,
    ) -> None:
        self._ssh_timeout_s = ssh_timeout_s
        self._http_timeout_s = http_timeout_s

    def _ssh(self, host_id: str, command: str, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=5",
                host_id,
                command,
            ],
            capture_output=True,
            text=True,
            timeout=timeout or self._ssh_timeout_s,
            check=False,
        )

    def probe_endpoint(self, host_id: str, spec: BaselineWorkloadSpec) -> EndpointHealth:
        return probe_openai_endpoint(host_id, spec, timeout=self._http_timeout_s)

    def inspect_host(
        self, host_id: str, specs: Sequence[BaselineWorkloadSpec]
    ) -> dict[str, Any]:
        proc = self._ssh(host_id, _SPARK_INSPECT_SCRIPT)
        if proc.returncode != 0:
            return {
                "reachable": False,
                "probe_error": (proc.stderr or f"ssh_rc_{proc.returncode}").strip()[:200],
            }

        mem_avail = 0.0
        mem_total = 121.7
        containers: dict[str, str] = {}
        conflicting: list[str] = []
        known_baseline_containers = {s.container_name for s in specs}

        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("MEM "):
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        mem_avail = float(parts[1])
                        mem_total = float(parts[2])
                    except ValueError:
                        pass
            elif line.startswith("CTR "):
                rest = line[4:]
                if "|" in rest:
                    name, state = rest.split("|", 1)
                    containers[name.strip()] = state.strip().lower()
            elif line.startswith("PROC "):
                parts = line.split(None, 3)
                if len(parts) < 4:
                    continue
                rss_mib = int(parts[2])
                cmd = parts[3]
                low = cmd.lower()
                # Ignore our own baseline vLLM processes & benign system/backfill workers
                if any(m in low for m in _BENIGN_PROCESS_MARKERS):
                    continue
                if "vllm" in low and any(s.served_model_name.lower() in low for s in specs):
                    continue
                if any(m in low for m in _CONFLICTING_WORKLOAD_MARKERS):
                    conflicting.append(cmd[:80])
                elif rss_mib >= int(DEFAULT_HEAVY_GPU_RSS_THRESHOLD_GIB * 1024) and (
                    "python" in low or "cuda" in low or "vllm" in low or "llama" in low
                ):
                    conflicting.append(f"{cmd[:60]}({rss_mib // 1024}GiB)")

        # Also check running non-baseline vLLM / training containers directly
        for cname, cstate in containers.items():
            if cstate == "running" and cname not in known_baseline_containers:
                low = cname.lower()
                if any(m in low for m in _CONFLICTING_WORKLOAD_MARKERS):
                    conflicting.append(f"container:{cname}")

        return {
            "reachable": True,
            "mem_available_gib": mem_avail,
            "mem_total_gib": mem_total,
            "container_states": containers,
            "conflicting_processes": conflicting,
        }

    def ensure_started(self, host_id: str, spec: BaselineWorkloadSpec) -> tuple[bool, str]:
        # Check if container already exists; if so, prefer `docker start` to preserve exact host tuning.
        check = self._ssh(
            host_id,
            f"docker inspect -f '{{{{.State.Status}}}}' {spec.container_name} 2>/dev/null || echo MISSING",
        )
        if check.returncode != 0:
            return False, f"ssh_inspect_failed:{check.stderr.strip()[:160]}"
        status = check.stdout.strip().splitlines()[-1].strip() if check.stdout.strip() else "MISSING"
        if status == "running":
            return True, "already_running"
        if status != "MISSING":
            res = self._ssh(host_id, f"docker start {spec.container_name}", timeout=45.0)
            if res.returncode == 0:
                return True, f"docker_started_existing:{spec.container_name}"
            return False, f"docker_start_failed:{res.stderr.strip()[:180]}"

        # Create fresh container from canonical P0.5 spec (e.g. failover onto monad).
        import shlex

        cmd_parts = [
            "docker",
            "run",
            "-d",
            "--name",
            spec.container_name,
            "--gpus",
            "all",
            "--ipc=host",
            "--network=host",
            "-e",
            "HF_HUB_OFFLINE=1",
        ]
        for bind in spec.volume_binds:
            cmd_parts.extend(["-v", bind])
        cmd_parts.append(spec.image)
        cmd_parts.extend(spec.vllm_args)
        shell_cmd = " ".join(shlex.quote(p) for p in cmd_parts)
        res = self._ssh(host_id, shell_cmd, timeout=60.0)
        if res.returncode == 0:
            return True, f"docker_run_created:{spec.container_name}"
        return False, f"docker_run_failed:{res.stderr.strip()[:180]}"

    def stop_container(self, host_id: str, spec: BaselineWorkloadSpec) -> tuple[bool, str]:
        res = self._ssh(host_id, f"docker stop -t 20 {spec.container_name}", timeout=45.0)
        if res.returncode == 0:
            return True, f"docker_stopped:{spec.container_name}"
        if "No such container" in (res.stderr or ""):
            return True, "already_absent"
        return False, f"docker_stop_failed:{res.stderr.strip()[:180]}"


# ---------------------------------------------------------------------------
# SQLite State & Audit Store
# ---------------------------------------------------------------------------


class ReconcilerStore:
    """Crash-safe SQLite persistence for baseline reconciler status, backoff, and events."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=10000")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS baseline_reconciler_state (
                    workload_id TEXT PRIMARY KEY,
                    active_host TEXT,
                    endpoint_url TEXT,
                    status TEXT NOT NULL,
                    consecutive_failures INTEGER NOT NULL DEFAULT 0,
                    next_retry_at TEXT,
                    last_error TEXT,
                    last_action TEXT,
                    last_reasons_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS baseline_reconciler_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS baseline_reconciler_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    workload_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_host TEXT,
                    outcome TEXT NOT NULL,
                    detail TEXT NOT NULL
                );
                """
            )

    def get_backoffs(self) -> dict[str, BackoffState]:
        result: dict[str, BackoffState] = {}
        with self._connect() as conn:
            for row in conn.execute("SELECT * FROM baseline_reconciler_state"):
                nxt = None
                if row["next_retry_at"]:
                    try:
                        nxt = datetime.fromisoformat(row["next_retry_at"].replace("Z", "+00:00"))
                    except ValueError:
                        nxt = None
                result[str(row["workload_id"])] = BackoffState(
                    consecutive_failures=int(row["consecutive_failures"] or 0),
                    next_retry_at=nxt,
                    last_error=row["last_error"],
                )
        return result

    def save_workload_state(
        self,
        *,
        workload_id: str,
        active_host: str | None,
        endpoint_url: str | None,
        status: str,
        consecutive_failures: int,
        next_retry_at: datetime | None,
        last_error: str | None,
        last_action: str,
        reasons: Sequence[str],
        now: datetime,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO baseline_reconciler_state (
                    workload_id, active_host, endpoint_url, status,
                    consecutive_failures, next_retry_at, last_error,
                    last_action, last_reasons_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(workload_id) DO UPDATE SET
                    active_host=excluded.active_host,
                    endpoint_url=excluded.endpoint_url,
                    status=excluded.status,
                    consecutive_failures=excluded.consecutive_failures,
                    next_retry_at=excluded.next_retry_at,
                    last_error=excluded.last_error,
                    last_action=excluded.last_action,
                    last_reasons_json=excluded.last_reasons_json,
                    updated_at=excluded.updated_at
                """,
                (
                    workload_id,
                    active_host,
                    endpoint_url,
                    status,
                    consecutive_failures,
                    iso_utc(next_retry_at) if next_retry_at else None,
                    last_error,
                    last_action,
                    json.dumps(list(reasons)),
                    iso_utc(now),
                ),
            )

    def record_event(
        self,
        *,
        workload_id: str,
        action: str,
        target_host: str | None,
        outcome: str,
        detail: str,
        now: datetime,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO baseline_reconciler_events (
                    recorded_at, workload_id, action, target_host, outcome, detail
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (iso_utc(now), workload_id, action, target_host, outcome, detail[:500]),
            )
            # Keep audit table bounded to most recent 500 entries
            conn.execute(
                """
                DELETE FROM baseline_reconciler_events
                WHERE id NOT IN (
                    SELECT id FROM baseline_reconciler_events ORDER BY id DESC LIMIT 500
                )
                """
            )

    def get_meta(self, key: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM baseline_reconciler_meta WHERE key = ?", (key,)
            ).fetchone()
            return str(row["value"]) if row else None

    def set_meta(self, key: str, value: str, now: datetime) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO baseline_reconciler_meta (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (key, value, iso_utc(now)),
            )

    def clear_meta(self, key: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM baseline_reconciler_meta WHERE key = ?", (key,))

    def read_status(self, event_limit: int = 20) -> dict[str, Any]:
        with self._connect() as conn:
            states = []
            for row in conn.execute(
                "SELECT * FROM baseline_reconciler_state ORDER BY workload_id"
            ):
                states.append(
                    {
                        "workload_id": row["workload_id"],
                        "active_host": row["active_host"],
                        "endpoint_url": row["endpoint_url"],
                        "status": row["status"],
                        "consecutive_failures": row["consecutive_failures"],
                        "next_retry_at": row["next_retry_at"],
                        "last_error": row["last_error"],
                        "last_action": row["last_action"],
                        "reasons": json.loads(row["last_reasons_json"] or "[]"),
                        "updated_at": row["updated_at"],
                    }
                )
            meta = {
                str(r["key"]): {"value": str(r["value"]), "updated_at": str(r["updated_at"])}
                for r in conn.execute("SELECT key, value, updated_at FROM baseline_reconciler_meta")
            }
            events = [
                dict(r)
                for r in conn.execute(
                    "SELECT id, recorded_at, workload_id, action, target_host, outcome, detail "
                    "FROM baseline_reconciler_events ORDER BY id DESC LIMIT ?",
                    (event_limit,),
                )
            ]
        return {
            "schema_version": RECONCILER_SCHEMA_VERSION,
            "workloads": states,
            "meta": meta,
            "recent_events": events,
        }


# ---------------------------------------------------------------------------
# Baseline Reconciler Controller
# ---------------------------------------------------------------------------


class BaselineReconciler:
    """Desired-state controller for P0.5 always-available local LLM baselines."""

    def __init__(
        self,
        *,
        db_path: Path | None = None,
        pause_path: Path | None = None,
        specs: Sequence[BaselineWorkloadSpec] = DEFAULT_BASELINE_SPECS,
        backend: SparkRuntimeBackend | None = None,
        holds: HoldCoordinator | None = None,
        clock: Callable[[], datetime] = _utc_now,
        sleeper: Callable[[float], None] = time.sleep,
        failback_cooldown_s: float = DEFAULT_FAILBACK_COOLDOWN_SECONDS,
        backoff_schedule_s: Sequence[int] = DEFAULT_BACKOFF_SCHEDULE_SECONDS,
    ) -> None:
        self.db_path = db_path or _default_db_path()
        self.pause_path = pause_path or _default_pause_path()
        self.specs = tuple(specs)
        self.backend: SparkRuntimeBackend = backend or SshSparkDockerBackend()
        self.holds: HoldCoordinator = holds or SparkPreemptionHoldCoordinator(self.db_path)
        self.clock = clock
        self.sleeper = sleeper
        self.failback_cooldown_s = failback_cooldown_s
        self.backoff_schedule_s = tuple(backoff_schedule_s) or (60, 180, 600)
        self.store = ReconcilerStore(self.db_path)
        self.coresidency_store = CoResidencyStore(self.db_path)
        self.preemption_store = PreemptionStore(self.db_path)
        self.broker_store = BrokerStore(self.db_path)

    def _active_holds_by_host(self, host_id: str) -> tuple[str, ...]:
        try:
            pstore = SparkPreemptionStore(self.db_path, host_id)
            try:
                active = pstore.list_holds(include_inactive=False)
            finally:
                pstore.close()
            # Ignore our own transient startup holds when planning
            return tuple(
                h.hold_id
                for h in active
                if h.owner_principal != "fleet-baseline-reconciler"
            )
        except Exception:
            return ()

    def _protected_reservations_by_host(self, host_id: str) -> tuple[str, ...]:
        try:
            res = self.broker_store.list_reservations(
                host_id=host_id,
                include_inactive=False,
            )
            return tuple(
                r.reservation_id
                for r in res
                if r.workload_class == WorkloadClass.PROTECTED_NON_PREEMPTIBLE
            )
        except Exception:
            return ()

    def _overrides_by_host(self, host_id: str) -> tuple[OperatorOverride, ...]:
        try:
            return tuple(self.coresidency_store.list_active_overrides(host_id=host_id))
        except Exception:
            return ()

    def observe_fleet(self) -> tuple[dict[str, SparkHostObservation], bool]:
        """Collect fleet state with zero SSH when all primary endpoints are healthy."""
        host_ids: list[str] = []
        for s in self.specs:
            if s.primary_host not in host_ids:
                host_ids.append(s.primary_host)
            for fh in s.failover_hosts:
                if fh not in host_ids:
                    host_ids.append(fh)

        # Phase 1: Pure LAN HTTP probes (zero SSH)
        endpoints_by_host: dict[str, dict[str, EndpointHealth]] = {h: {} for h in host_ids}
        for spec in self.specs:
            for h in (spec.primary_host, *spec.failover_hosts):
                endpoints_by_host[h][spec.workload_id] = self.backend.probe_endpoint(h, spec)

        # Determine if steady-state fast path applies:
        # every spec healthy on primary AND none running on failover AND primary unblocked in SQLite.
        all_primary_healthy = True
        any_failover_http = False
        for spec in self.specs:
            if not endpoints_by_host[spec.primary_host][spec.workload_id].serves_expected:
                all_primary_healthy = False
            for fh in spec.failover_hosts:
                if endpoints_by_host[fh][spec.workload_id].serves_expected:
                    any_failover_http = True

        hosts: dict[str, SparkHostObservation] = {}
        ssh_used = False
        for h in host_ids:
            active_holds = self._active_holds_by_host(h)
            protected = self._protected_reservations_by_host(h)
            overrides = self._overrides_by_host(h)
            if all_primary_healthy and not any_failover_http:
                hosts[h] = SparkHostObservation(
                    host_id=h,
                    reachable=True,
                    mem_available_gib=0.0,
                    active_holds=active_holds,
                    protected_reservations=protected,
                    operator_overrides=overrides,
                    endpoints=endpoints_by_host[h],
                )
            else:
                ssh_used = True
                insp = self.backend.inspect_host(h, self.specs)
                hosts[h] = SparkHostObservation(
                    host_id=h,
                    reachable=bool(insp.get("reachable", False)),
                    mem_available_gib=float(insp.get("mem_available_gib", 0.0)),
                    mem_total_gib=float(insp.get("mem_total_gib", 121.7)),
                    active_holds=active_holds,
                    protected_reservations=protected,
                    operator_overrides=overrides,
                    conflicting_processes=tuple(insp.get("conflicting_processes") or ()),
                    container_states=dict(insp.get("container_states") or {}),
                    endpoints=endpoints_by_host[h],
                    probe_error=insp.get("probe_error"),
                )

        return hosts, ssh_used

    def _update_primary_clear_timers(
        self, hosts: dict[str, SparkHostObservation], now: datetime
    ) -> dict[str, datetime]:
        clear_since: dict[str, datetime] = {}
        primary_hosts = sorted({s.primary_host for s in self.specs})
        for ph in primary_hosts:
            obs = hosts.get(ph)
            key = f"primary_clear_since:{ph}"
            if obs is None:
                self.store.clear_meta(key)
                continue
            blocked, _ = obs.is_blocked_for_baseline()
            if blocked:
                self.store.clear_meta(key)
            else:
                existing = self.store.get_meta(key)
                if existing:
                    try:
                        clear_since[ph] = datetime.fromisoformat(existing.replace("Z", "+00:00"))
                    except ValueError:
                        clear_since[ph] = now
                        self.store.set_meta(key, iso_utc(now), now)
                else:
                    clear_since[ph] = now
                    self.store.set_meta(key, iso_utc(now), now)
        return clear_since

    def _sync_coresidency(self, hosts: dict[str, SparkHostObservation]) -> None:
        """Keep CoResidencyStore resident_allocations aligned with live healthy baselines."""
        for spec in self.specs:
            for h, obs in hosts.items():
                ep = obs.endpoints.get(spec.workload_id)
                alloc_id = f"baseline:{h}:{spec.workload_id}"
                if ep and ep.serves_expected:
                    self.coresidency_store.upsert_resident(
                        ResidentAllocation(
                            allocation_id=alloc_id,
                            host_id=h,
                            workload_id=spec.workload_id,
                            model_id=spec.served_model_name,
                            endpoint_url=spec.endpoint_url(h),
                            priority=PriorityTier.P05_BASELINE,
                            state=(ResidentState.ACTIVE if (ep.requests_running + ep.requests_waiting) > 0 else ResidentState.IDLE_RESIDENT),
                            memory_gib=spec.required_memory_gib,
                            exclusive_compute=False,
                            migratable=True,
                        )
                    )
                else:
                    self.coresidency_store.remove_resident(alloc_id)

    def _wait_for_endpoint_healthy(
        self, host_id: str, spec: BaselineWorkloadSpec
    ) -> tuple[bool, EndpointHealth]:
        deadline = time.monotonic() + spec.startup_timeout_s
        last_ep = self.backend.probe_endpoint(host_id, spec)
        while not last_ep.serves_expected and time.monotonic() < deadline:
            self.sleeper(3.0)
            last_ep = self.backend.probe_endpoint(host_id, spec)
        return last_ep.serves_expected, last_ep

    def _next_backoff(self, failures: int, now: datetime) -> datetime:
        idx = min(max(failures - 1, 0), len(self.backoff_schedule_s) - 1)
        return now + timedelta(seconds=self.backoff_schedule_s[idx])

    def reconcile_once(self, *, dry_run: bool = False) -> dict[str, Any]:
        now = self.clock()
        paused = self.pause_path.exists()
        hosts, ssh_used = self.observe_fleet()
        clear_since = self._update_primary_clear_timers(hosts, now)
        backoffs = self.store.get_backoffs()

        actions = plan_baseline_reconciliation(
            self.specs,
            hosts,
            now=now,
            paused=paused,
            backoffs=backoffs,
            primary_clear_since=clear_since,
            failback_cooldown_s=self.failback_cooldown_s,
        )

        spec_by_id = {s.workload_id: s for s in self.specs}
        executed: list[dict[str, Any]] = []

        if dry_run:
            return {
                "schema_version": RECONCILER_SCHEMA_VERSION,
                "observed_at": iso_utc(now),
                "dry_run": True,
                "paused": paused,
                "ssh_used": ssh_used,
                "actions": [a.to_dict() for a in actions],
            }

        # Group startup actions by host so we acquire at most one In Frame startup hold per host.
        startup_hosts = {
            a.target_host
            for a in actions
            if a.action in ("start_on_primary", "failover_to_secondary", "failback_to_primary")
            and a.target_host
        }
        acquired_holds: dict[str, str | None] = {}
        try:
            for sh in sorted(startup_hosts):
                acquired_holds[sh] = self.holds.acquire_startup_hold(
                    sh,
                    reason="P0.5 baseline vLLM startup yield",
                    ttl_seconds=DEFAULT_STARTUP_HOLD_TTL_SECONDS,
                )

            for act in actions:
                spec = spec_by_id[act.workload_id]
                prev_backoff = backoffs.get(spec.workload_id, BackoffState())

                if act.action == "noop":
                    active_host = act.target_host
                    self.store.save_workload_state(
                        workload_id=spec.workload_id,
                        active_host=active_host,
                        endpoint_url=spec.endpoint_url(active_host) if active_host else None,
                        status="healthy",
                        consecutive_failures=0,
                        next_retry_at=None,
                        last_error=None,
                        last_action=act.action,
                        reasons=act.reasons,
                        now=now,
                    )
                    executed.append({**act.to_dict(), "outcome": "ok"})
                    continue

                if act.action == "defer":
                    self.store.save_workload_state(
                        workload_id=spec.workload_id,
                        active_host=None,
                        endpoint_url=None,
                        status="paused" if paused else "deferred",
                        consecutive_failures=prev_backoff.consecutive_failures,
                        next_retry_at=prev_backoff.next_retry_at,
                        last_error=prev_backoff.last_error,
                        last_action=act.action,
                        reasons=act.reasons,
                        now=now,
                    )
                    executed.append({**act.to_dict(), "outcome": "deferred"})
                    continue

                if act.action in ("start_on_primary", "failover_to_secondary", "failback_to_primary"):
                    assert act.target_host is not None
                    started, start_detail = self.backend.ensure_started(act.target_host, spec)
                    if not started:
                        failures = prev_backoff.consecutive_failures + 1
                        retry_at = self._next_backoff(failures, now)
                        self.store.save_workload_state(
                            workload_id=spec.workload_id,
                            active_host=None,
                            endpoint_url=None,
                            status="error_backoff",
                            consecutive_failures=failures,
                            next_retry_at=retry_at,
                            last_error=start_detail,
                            last_action=act.action,
                            reasons=act.reasons,
                            now=now,
                        )
                        self.store.record_event(
                            workload_id=spec.workload_id,
                            action=act.action,
                            target_host=act.target_host,
                            outcome="error",
                            detail=start_detail,
                            now=now,
                        )
                        executed.append({**act.to_dict(), "outcome": "error", "detail": start_detail})
                        continue

                    ok, ep = self._wait_for_endpoint_healthy(act.target_host, spec)
                    if not ok:
                        failures = prev_backoff.consecutive_failures + 1
                        retry_at = self._next_backoff(failures, now)
                        detail = f"startup_timeout_or_unhealthy:{ep.error or 'timeout'}"
                        self.store.save_workload_state(
                            workload_id=spec.workload_id,
                            active_host=None,
                            endpoint_url=None,
                            status="error_backoff",
                            consecutive_failures=failures,
                            next_retry_at=retry_at,
                            last_error=detail,
                            last_action=act.action,
                            reasons=act.reasons,
                            now=now,
                        )
                        self.store.record_event(
                            workload_id=spec.workload_id,
                            action=act.action,
                            target_host=act.target_host,
                            outcome="error",
                            detail=detail,
                            now=now,
                        )
                        executed.append({**act.to_dict(), "outcome": "error", "detail": detail})
                        continue

                    # Update in-memory snapshot so coresidency sync reflects the newly live endpoint.
                    if act.target_host in hosts:
                        hosts[act.target_host].endpoints[spec.workload_id] = ep

                    detail = f"{start_detail};healthy_on:{act.target_host}"

                    # Blue/green failback: primary is now verified healthy; stop idle secondary if clear.
                    if act.action == "failback_to_primary" and act.secondary_host:
                        sec_ep = self.backend.probe_endpoint(act.secondary_host, spec)
                        if (sec_ep.requests_running + sec_ep.requests_waiting) == 0:
                            stop_ok, stop_detail = self.backend.stop_container(act.secondary_host, spec)
                            detail += f";failback_stop:{stop_ok}:{stop_detail}"
                            if stop_ok and act.secondary_host in hosts:
                                hosts[act.secondary_host].endpoints[spec.workload_id] = EndpointHealth(
                                    host_id=act.secondary_host,
                                    workload_id=spec.workload_id,
                                    container_name=spec.container_name,
                                    url=spec.endpoint_url(act.secondary_host),
                                    http_ok=False,
                                    error="stopped_after_failback",
                                )
                        else:
                            detail += ";failover_draining_will_stop_next_tick"

                    self.store.save_workload_state(
                        workload_id=spec.workload_id,
                        active_host=act.target_host,
                        endpoint_url=spec.endpoint_url(act.target_host),
                        status="healthy",
                        consecutive_failures=0,
                        next_retry_at=None,
                        last_error=None,
                        last_action=act.action,
                        reasons=act.reasons,
                        now=now,
                    )
                    self.store.record_event(
                        workload_id=spec.workload_id,
                        action=act.action,
                        target_host=act.target_host,
                        outcome="ok",
                        detail=detail,
                        now=now,
                    )
                    executed.append({**act.to_dict(), "outcome": "ok", "detail": detail})
                    continue

                if act.action == "stop_failover" and act.secondary_host:
                    stop_ok, stop_detail = self.backend.stop_container(act.secondary_host, spec)
                    if stop_ok and act.secondary_host in hosts:
                        hosts[act.secondary_host].endpoints[spec.workload_id] = EndpointHealth(
                            host_id=act.secondary_host,
                            workload_id=spec.workload_id,
                            container_name=spec.container_name,
                            url=spec.endpoint_url(act.secondary_host),
                            http_ok=False,
                            error="stopped_failover",
                        )
                    self.store.record_event(
                        workload_id=spec.workload_id,
                        action=act.action,
                        target_host=act.secondary_host,
                        outcome="ok" if stop_ok else "error",
                        detail=stop_detail,
                        now=now,
                    )
                    executed.append(
                        {
                            **act.to_dict(),
                            "outcome": "ok" if stop_ok else "error",
                            "detail": stop_detail,
                        }
                    )
        finally:
            for sh, hid in acquired_holds.items():
                if hid:
                    self.holds.release_startup_hold(
                        sh, hid, reason="P0.5 baseline startup complete"
                    )

        self._sync_coresidency(hosts)
        self.store.set_meta("last_tick_at", iso_utc(now), now)
        self.store.set_meta("last_tick_ssh_used", "true" if ssh_used else "false", now)

        return {
            "schema_version": RECONCILER_SCHEMA_VERSION,
            "observed_at": iso_utc(now),
            "dry_run": False,
            "paused": paused,
            "ssh_used": ssh_used,
            "actions": executed,
        }

    def run_daemon(self, *, interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS) -> int:
        stop_requested = False

        def _handle_sig(_signum: int, _frame: Any) -> None:
            nonlocal stop_requested
            stop_requested = True

        signal.signal(signal.SIGTERM, _handle_sig)
        signal.signal(signal.SIGINT, _handle_sig)

        print(
            f"fleet-baseline-reconciler started (interval={interval_seconds}s, db={self.db_path})",
            flush=True,
        )
        while not stop_requested:
            try:
                result = self.reconcile_once(dry_run=False)
                non_noop = [a for a in result["actions"] if a["action"] != "noop"]
                if non_noop:
                    print(
                        f"[reconciler] {result['observed_at']} ssh={result['ssh_used']} actions={json.dumps(non_noop)}",
                        flush=True,
                    )
            except Exception as exc:
                print(
                    f"[reconciler] tick error: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            deadline = time.monotonic() + max(5.0, interval_seconds)
            while not stop_requested and time.monotonic() < deadline:
                self.sleeper(min(1.0, max(0.1, deadline - time.monotonic())))
        print("fleet-baseline-reconciler stopped cleanly", flush=True)
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fleet-reconciler",
        description="GPU Fleet P0.5 Always-Available Baseline Reconciler",
    )
    parser.add_argument("--db", default=str(_default_db_path()))
    parser.add_argument("--pause-file", default=str(_default_pause_path()))
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show persisted reconciler status and recent events")
    sub.add_parser("plan", help="Dry-run one reconciliation pass without mutating hosts")
    sub.add_parser("once", help="Execute one reconciliation pass now")
    d = sub.add_parser("daemon", help="Run continuous P0.5 reconciliation loop")
    d.add_argument("--interval", type=float, default=DEFAULT_POLL_INTERVAL_SECONDS)
    sub.add_parser("pause", help="Pause automatic reconciler mutations")
    sub.add_parser("resume", help="Resume automatic reconciler mutations")

    args = parser.parse_args(argv)
    db_path = Path(args.db)
    pause_path = Path(args.pause_file)

    if args.cmd == "pause":
        pause_path.parent.mkdir(parents=True, exist_ok=True)
        pause_path.write_text(f"paused_at={iso_utc(_utc_now())}\n", encoding="utf-8")
        print(json.dumps({"ok": True, "paused": True, "pause_file": str(pause_path)}))
        return 0
    if args.cmd == "resume":
        pause_path.unlink(missing_ok=True)
        print(json.dumps({"ok": True, "paused": False, "pause_file": str(pause_path)}))
        return 0
    if args.cmd == "status":
        store = ReconcilerStore(db_path)
        data = store.read_status()
        data["paused"] = pause_path.exists()
        print(json.dumps(data, indent=2, sort_keys=True))
        return 0

    reconciler = BaselineReconciler(db_path=db_path, pause_path=pause_path)
    if args.cmd == "plan":
        print(json.dumps(reconciler.reconcile_once(dry_run=True), indent=2, sort_keys=True))
        return 0
    if args.cmd == "once":
        print(json.dumps(reconciler.reconcile_once(dry_run=False), indent=2, sort_keys=True))
        return 0
    if args.cmd == "daemon":
        return reconciler.run_daemon(interval_seconds=args.interval)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
