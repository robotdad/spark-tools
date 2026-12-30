"""Machen (M4 Max 128 GiB) readiness gating and zero-SSH oMLX eviction/reload controller.

Policy invariants:
- Zero SSH to machen. Readiness comes from `$MACHEN_READINESS_URL` (default `http://machen:8099/readiness`);
  oMLX unload/reload hooks run over Amplifier Reach (`device='machen'`, `process.run`
  with strict argv curl against `http://127.0.0.1:8000/v1/models/<id>/(unload|load)`).
- Hard 64 GiB broker allocation cap (`MACHEN_MEMORY_CAP_GIB = 64.0`) to keep macOS
  desktop headroom responsive.
- Refuses eviction or dispatch when:
  - on battery (`power_source != "ac"`),
  - off home LAN (`on_home_lan is False`),
  - memory pressure is `critical`,
  - oMLX has active or waiting inference requests (`omlx_active_requests > 0` or
    `omlx_waiting_requests > 0`), unless `force=True`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

MACHEN_READINESS_URL = os.environ.get("MACHEN_READINESS_URL", "http://machen:8099/readiness")
MACHEN_OMLX_LOCAL_BASE = "http://127.0.0.1:8000"
MACHEN_MEMORY_CAP_GIB = 64.0
MACHEN_CONTROL_SCHEMA_VERSION = "gpu-broker.machen-control.v1"
REACH_PYTHON = Path(
    "/home/robotdad/.local/share/amplifier-smart-tool-reach/.venv/bin/python"
)

_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def validate_model_id(model_id: str) -> str:
    clean = str(model_id).strip()
    if not _MODEL_ID_RE.match(clean):
        raise ValueError(f"Invalid oMLX model_id: {model_id!r}")
    return clean


@dataclass(frozen=True)
class MachenEvictionPlan:
    admitted: bool
    need_gib: float
    memory_cap_gib: float
    omlx_used_gib: float
    mem_available_gib: float
    headroom_within_cap_gib: float
    evict_models: tuple[str, ...]
    estimated_reclaim_gib: float
    blocking_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted,
            "need_gib": round(self.need_gib, 2),
            "memory_cap_gib": round(self.memory_cap_gib, 2),
            "omlx_used_gib": round(self.omlx_used_gib, 2),
            "mem_available_gib": round(self.mem_available_gib, 2),
            "headroom_within_cap_gib": round(self.headroom_within_cap_gib, 2),
            "evict_models": list(self.evict_models),
            "estimated_reclaim_gib": round(self.estimated_reclaim_gib, 2),
            "blocking_reasons": list(self.blocking_reasons),
        }


def fetch_machen_readiness(
    url: str = MACHEN_READINESS_URL,
    *,
    timeout_seconds: float = 4.0,
) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout_seconds) as resp:
        return json.loads(resp.read().decode("utf-8"))


def plan_machen_eviction(
    readiness: dict[str, Any],
    *,
    need_gib: float,
    keep_models: Sequence[str] = (),
    memory_cap_gib: float = MACHEN_MEMORY_CAP_GIB,
    force: bool = False,
) -> MachenEvictionPlan:
    """Pure deterministic planner deciding if a Mac workload fits or needs idle oMLX eviction."""
    need = max(0.0, float(need_gib))
    cap = float(memory_cap_gib)
    reasons: list[str] = []

    power = str(readiness.get("power_source") or "unknown").lower()
    pressure = str(readiness.get("memory_pressure") or "unknown").lower()
    on_lan = readiness.get("on_home_lan")
    active_reqs = int(readiness.get("omlx_active_requests") or 0)
    waiting_reqs = int(readiness.get("omlx_waiting_requests") or 0)
    mem_avail = float(readiness.get("mem_available_gib") or 0.0)
    omlx_used = float(readiness.get("omlx_memory_used_gib") or 0.0)

    if need > cap:
        reasons.append(f"need_gib_exceeds_cap:{need:.1f}>{cap:.1f}")
    if not force:
        if power != "ac":
            reasons.append(f"on_{power}_power")
        if on_lan is False:
            reasons.append("off_home_lan")
        if pressure == "critical":
            reasons.append("memory_pressure_critical")

    headroom_within_cap = max(0.0, min(mem_avail, cap - omlx_used))
    if reasons:
        return MachenEvictionPlan(
            admitted=False,
            need_gib=need,
            memory_cap_gib=cap,
            omlx_used_gib=omlx_used,
            mem_available_gib=mem_avail,
            headroom_within_cap_gib=headroom_within_cap,
            evict_models=(),
            estimated_reclaim_gib=0.0,
            blocking_reasons=tuple(reasons),
        )

    if need <= headroom_within_cap:
        return MachenEvictionPlan(
            admitted=True,
            need_gib=need,
            memory_cap_gib=cap,
            omlx_used_gib=omlx_used,
            mem_available_gib=mem_avail,
            headroom_within_cap_gib=headroom_within_cap,
            evict_models=(),
            estimated_reclaim_gib=0.0,
            blocking_reasons=(),
        )

    # Need to evict idle warm oMLX models to fit within cap & available memory.
    if not force and (active_reqs > 0 or waiting_reqs > 0):
        reasons.append(f"omlx_busy:active={active_reqs},waiting={waiting_reqs}")
        return MachenEvictionPlan(
            admitted=False,
            need_gib=need,
            memory_cap_gib=cap,
            omlx_used_gib=omlx_used,
            mem_available_gib=mem_avail,
            headroom_within_cap_gib=headroom_within_cap,
            evict_models=(),
            estimated_reclaim_gib=0.0,
            blocking_reasons=tuple(reasons),
        )

    keep_set = {m.strip() for m in keep_models if m.strip()}
    warm_models = [str(m) for m in readiness.get("mlx_warm_models") or []]
    details = readiness.get("omlx_loaded_details") or {}

    # Estimate per-model reclaimable GiB (if single warm model, credit full omlx_used_gib).
    candidates: list[tuple[float, str, float]] = []
    for mid in warm_models:
        if mid in keep_set:
            continue
        det = details.get(mid) or {}
        if det.get("pinned") and not force:
            continue
        last_access = float(det.get("last_access") or 0.0)
        est = float(det.get("estimated_gib") or 0.0)
        if len(warm_models) == 1 and omlx_used > est:
            est = omlx_used
        candidates.append((last_access, mid, est))

    # Evict least-recently-used idle warm models first.
    candidates.sort(key=lambda item: (item[0], item[1]))
    chosen: list[str] = []
    reclaimed = 0.0
    for _la, mid, est in candidates:
        chosen.append(mid)
        reclaimed += est
        projected_cap_free = cap - max(0.0, omlx_used - reclaimed)
        projected_avail = mem_avail + reclaimed
        if need <= min(projected_cap_free, projected_avail):
            break

    projected_cap_free = cap - max(0.0, omlx_used - reclaimed)
    projected_avail = mem_avail + reclaimed
    if need <= min(projected_cap_free, projected_avail):
        return MachenEvictionPlan(
            admitted=True,
            need_gib=need,
            memory_cap_gib=cap,
            omlx_used_gib=omlx_used,
            mem_available_gib=mem_avail,
            headroom_within_cap_gib=headroom_within_cap,
            evict_models=tuple(chosen),
            estimated_reclaim_gib=reclaimed,
            blocking_reasons=(),
        )

    reasons.append(
        f"insufficient_headroom_even_after_eviction:need={need:.1f},projected={min(projected_cap_free, projected_avail):.1f}"
    )
    return MachenEvictionPlan(
        admitted=False,
        need_gib=need,
        memory_cap_gib=cap,
        omlx_used_gib=omlx_used,
        mem_available_gib=mem_avail,
        headroom_within_cap_gib=headroom_within_cap,
        evict_models=tuple(chosen),
        estimated_reclaim_gib=reclaimed,
        blocking_reasons=tuple(reasons),
    )


class OmlxActionBackend(Protocol):
    def model_action(self, model_id: str, action: str) -> dict[str, Any]:
        """Execute `unload` or `load` on machen's local oMLX server."""


class ReachOmlxBackend:
    """Zero-SSH Amplifier Reach backend calling local oMLX on machen via strict argv curl."""

    def __init__(
        self,
        *,
        device: str = "machen",
        reach_python: Path = REACH_PYTHON,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._device = device
        self._reach_python = reach_python
        self._timeout = float(timeout_seconds)

    def model_action(self, model_id: str, action: str) -> dict[str, Any]:
        clean_id = validate_model_id(model_id)
        if action not in ("unload", "load"):
            raise ValueError(f"Unsupported oMLX action: {action!r}")
        url = f"{MACHEN_OMLX_LOCAL_BASE}/v1/models/{clean_id}/{action}"
        py_snippet = (
            "import json, sys; "
            "from amplifier_reach import AmplifierReach; "
            "r = AmplifierReach(device=sys.argv[1]); "
            "res = r.call('process.run', {'argv': ['curl', '-sS', '-X', 'POST', '--max-time', '25', sys.argv[2]], 'timeout': 28}); "
            "print(json.dumps(res))"
        )
        proc = subprocess.run(
            [str(self._reach_python), "-c", py_snippet, self._device, url],
            capture_output=True,
            text=True,
            timeout=self._timeout,
            check=False,
        )
        if proc.returncode != 0:
            return {
                "ok": False,
                "model_id": clean_id,
                "action": action,
                "error": (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:240],
            }
        try:
            payload = json.loads(proc.stdout)
        except Exception as exc:
            return {"ok": False, "model_id": clean_id, "action": action, "error": f"bad_json:{exc}"}
        inner = payload.get("result") or payload
        rc = int(inner.get("returncode", 1))
        stdout = str(inner.get("stdout") or "").strip()
        return {
            "ok": rc == 0,
            "model_id": clean_id,
            "action": action,
            "returncode": rc,
            "response": stdout[:400],
        }


class MachenEvictionController:
    """Broker-side controller for machen readiness checks and idle oMLX unload/restore."""

    def __init__(
        self,
        *,
        readiness_loader: Callable[[], dict[str, Any]] | None = None,
        action_backend: OmlxActionBackend | None = None,
        memory_cap_gib: float = MACHEN_MEMORY_CAP_GIB,
    ) -> None:
        self._load_readiness = readiness_loader or fetch_machen_readiness
        self._backend = action_backend or ReachOmlxBackend()
        self._cap = float(memory_cap_gib)

    def status(self) -> dict[str, Any]:
        rd = self._load_readiness()
        plan = plan_machen_eviction(rd, need_gib=0.0, memory_cap_gib=self._cap)
        return {
            "schema_version": MACHEN_CONTROL_SCHEMA_VERSION,
            "action": "status",
            "host_id": "machen",
            "readiness": rd,
            "headroom_within_cap_gib": plan.headroom_within_cap_gib,
            "memory_cap_gib": self._cap,
        }

    def prepare_for_workload(
        self,
        *,
        need_gib: float,
        keep_models: Sequence[str] = (),
        dry_run: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        rd_before = self._load_readiness()
        plan = plan_machen_eviction(
            rd_before,
            need_gib=need_gib,
            keep_models=keep_models,
            memory_cap_gib=self._cap,
            force=force,
        )
        actions: list[dict[str, Any]] = []
        if plan.admitted and plan.evict_models and not dry_run:
            for mid in plan.evict_models:
                actions.append(self._backend.model_action(mid, "unload"))
        rd_after = self._load_readiness() if (actions and not dry_run) else rd_before
        all_ok = plan.admitted and all(a.get("ok") for a in actions)
        return {
            "schema_version": MACHEN_CONTROL_SCHEMA_VERSION,
            "action": "prepare",
            "dry_run": dry_run,
            "ok": all_ok,
            "plan": plan.to_dict(),
            "evictions": actions,
            "evicted_models": [a["model_id"] for a in actions if a.get("ok")],
            "readiness_after": rd_after,
        }

    def restore_models(self, model_ids: Sequence[str], *, dry_run: bool = False) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        for mid in model_ids:
            clean = validate_model_id(mid)
            if dry_run:
                results.append({"ok": True, "model_id": clean, "action": "load", "dry_run": True})
            else:
                results.append(self._backend.model_action(clean, "load"))
        return {
            "schema_version": MACHEN_CONTROL_SCHEMA_VERSION,
            "action": "restore",
            "dry_run": dry_run,
            "ok": all(r.get("ok") for r in results),
            "results": results,
        }


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="machen-ctl",
        description="Zero-SSH readiness & oMLX eviction/reload hook for machen.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")

    p_plan = sub.add_parser("plan-eviction")
    p_plan.add_argument("--need-gib", type=float, required=True)
    p_plan.add_argument("--keep", action="append", default=[])
    p_plan.add_argument("--force", action="store_true")

    p_evict = sub.add_parser("evict")
    p_evict.add_argument("--need-gib", type=float, required=True)
    p_evict.add_argument("--keep", action="append", default=[])
    p_evict.add_argument("--dry-run", action="store_true")
    p_evict.add_argument("--force", action="store_true")

    p_rest = sub.add_parser("restore")
    p_rest.add_argument("--model", action="append", required=True)
    p_rest.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(list(argv) if argv is not None else None)
    ctrl = MachenEvictionController()

    if args.cmd == "status":
        out = ctrl.status()
    elif args.cmd == "plan-eviction":
        out = ctrl.prepare_for_workload(
            need_gib=args.need_gib, keep_models=args.keep, dry_run=True, force=args.force
        )
    elif args.cmd == "evict":
        out = ctrl.prepare_for_workload(
            need_gib=args.need_gib,
            keep_models=args.keep,
            dry_run=args.dry_run,
            force=args.force,
        )
    elif args.cmd == "restore":
        out = ctrl.restore_models(args.model, dry_run=args.dry_run)
    else:
        return 2

    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(run_cli())
