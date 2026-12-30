"""Broker-coordinated media job lifecycle and persistent benchmark capture.

Wraps media workloads (`ideogram-4.6`, `ltx-2.5`, `minimax-h3`, `shadow-comfy`,
`qwen-image-lightning-8`, etc.) in one uniform broker path:
  acquire (yield backfill on Spark / check headroom)
    -> execute workload (with fleet-media-record telemetry)
    -> release (always releases hold so In Frame resumes)
    -> record empirical profile sample into CoResidencyStore + durable JSONL log.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from .coresidency import CoResidencyStore
from .models import Actor, ActorRole, iso_utc
from .spark_preempt import (
    SUPPORTED_SPARK_HOSTS,
    SparkPreemptionController,
    build_live_spark_preemption_controller,
)

MEDIA_LIFECYCLE_SCHEMA_VERSION = "gpu-broker.media-lifecycle.v1"

HOST_ARCH_MAP: dict[str, str] = {
    "monad": "spark-gb10",
    "dyad": "spark-gb10",
    "machen": "apple-m4-max",
    "ducasse": "rtx-5090",
}

DEFAULT_MEDIA_PROFILES: dict[str, dict[str, Any]] = {
    "ideogram-4.6": {"kind": "image", "default_host": "monad", "seed_peak_gib": 38.4, "ttl_s": 900},
    "ltx-2.5": {"kind": "video", "default_host": "monad", "seed_peak_gib": 42.0, "ttl_s": 1800},
    "minimax-h3": {"kind": "video", "default_host": "monad", "seed_peak_gib": 48.0, "ttl_s": 1800},
    "shadow-comfy": {"kind": "image", "default_host": "monad", "seed_peak_gib": 36.0, "ttl_s": 1200},
    "qwen-image-lightning-8": {"kind": "image", "default_host": "machen", "seed_peak_gib": 26.0, "ttl_s": 600},
}


@dataclass(frozen=True)
class MediaJobSpec:
    workload_id: str
    host_id: str
    workload_kind: str = "image"
    caller: str = "fleet-media"
    ttl_seconds: int = 900
    wait_for_clear: bool = True
    wait_timeout_seconds: float = 45.0
    notes: str = ""
    extra_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MediaExecutionOutcome:
    returncode: int
    duration_s: float
    peak_gib: float | None = None
    startup_s: float | None = None
    unit_latency_s: float | None = None
    units: int = 1
    stdout: str = ""
    stderr: str = ""
    status: str = "ok"


def parse_guard_metrics(output: str) -> dict[str, float]:
    """Extract peakGiB / elapsed from monad guard.py `unload {...}` lines if present."""
    metrics: dict[str, float] = {}
    for line in output.splitlines():
        if "unload " in line and "peakGiB" in line:
            m_peak = re.search(r"'peakGiB':\s*([0-9.]+)", line)
            if m_peak:
                metrics["peak_gib"] = float(m_peak.group(1))
            m_el = re.search(r"'elapsed':\s*([0-9.]+)", line)
            if m_el:
                metrics["elapsed_s"] = float(m_el.group(1))
        if line.strip().startswith("{") and "peak_gib" in line:
            try:
                obj = json.loads(line.strip())
                if "peak_gib" in obj:
                    metrics["peak_gib"] = float(obj["peak_gib"])
                if "startup_s" in obj:
                    metrics["startup_s"] = float(obj["startup_s"])
            except Exception:
                pass
    return metrics


class MediaLifecycleManager:
    """Coordinates acquire -> run -> release + persistent benchmark logging."""

    def __init__(
        self,
        *,
        coresidency_store: CoResidencyStore,
        spark_controllers: dict[str, SparkPreemptionController] | None = None,
        benchmark_log_path: str | Path | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._coresidency = coresidency_store
        self._spark_controllers = dict(spark_controllers or {})
        default_log = Path(__file__).resolve().parent / "state" / "media_benchmarks.jsonl"
        self._log_path = Path(benchmark_log_path) if benchmark_log_path else default_log
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def _append_log(self, entry: dict[str, Any]) -> None:
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")

    def run_managed_job(
        self,
        spec: MediaJobSpec,
        runner: Callable[[], MediaExecutionOutcome],
        *,
        actor: Actor | None = None,
    ) -> dict[str, Any]:
        """Acquire host hold (if Spark), run job, ALWAYS release hold, record benchmark."""
        eff_actor = actor or Actor(principal=spec.caller, role=ActorRole.OWNER)
        hold_id: str | None = None
        acquire_info: dict[str, Any] | None = None
        release_info: dict[str, Any] | None = None
        ctrl = self._spark_controllers.get(spec.host_id)

        started_at = self._clock()
        t0 = time.monotonic()

        if ctrl is not None:
            acquire_info = ctrl.begin(
                eff_actor,
                reason=f"media_job:{spec.workload_id}",
                ttl_seconds=spec.ttl_seconds,
                wait_for_clear=spec.wait_for_clear,
                wait_timeout_seconds=spec.wait_timeout_seconds,
            )
            hold_id = acquire_info["hold"]["hold_id"]
            if spec.wait_for_clear and not acquire_info["host"]["in_frame_backfill_cleared"]:
                # Fail closed and release our hold if backfill did not clear in time
                release_info = ctrl.end(
                    eff_actor,
                    hold_id=hold_id,
                    reason="acquire_wait_timeout",
                )
                return {
                    "schema_version": MEDIA_LIFECYCLE_SCHEMA_VERSION,
                    "ok": False,
                    "error": f"backfill_not_cleared_on_{spec.host_id}",
                    "workload_id": spec.workload_id,
                    "host_id": spec.host_id,
                    "acquire": acquire_info,
                    "release": release_info,
                }

        outcome: MediaExecutionOutcome | None = None
        run_error: str | None = None
        try:
            outcome = runner()
        except Exception as exc:
            run_error = str(exc)
            outcome = MediaExecutionOutcome(
                returncode=1,
                duration_s=round(time.monotonic() - t0, 3),
                status="error",
                stderr=run_error,
            )
        finally:
            if ctrl is not None and hold_id is not None:
                release_info = ctrl.end(
                    eff_actor,
                    hold_id=hold_id,
                    reason=f"media_job_finished:{spec.workload_id}",
                )

        assert outcome is not None
        finished_at = self._clock()
        host_arch = HOST_ARCH_MAP.get(spec.host_id, "unknown")
        defaults = DEFAULT_MEDIA_PROFILES.get(spec.workload_id, {})
        recorded_peak = outcome.peak_gib
        if recorded_peak is None and outcome.status == "ok":
            recorded_peak = defaults.get("seed_peak_gib")

        profile_dict: dict[str, Any] | None = None
        if recorded_peak is not None and recorded_peak > 0:
            prof = self._coresidency.record_sample(
                workload_id=spec.workload_id,
                host_id=spec.host_id,
                host_arch=host_arch,
                peak_gib=float(recorded_peak),
                startup_seconds=outcome.startup_s,
                workload_kind=spec.workload_kind,
                notes=spec.notes or f"status={outcome.status} duration_s={outcome.duration_s}",
            )
            profile_dict = prof.to_dict()

        log_entry = {
            "recorded_at": iso_utc(finished_at),
            "started_at": iso_utc(started_at),
            "workload_id": spec.workload_id,
            "workload_kind": spec.workload_kind,
            "host_id": spec.host_id,
            "host_arch": host_arch,
            "status": outcome.status,
            "returncode": outcome.returncode,
            "duration_s": round(outcome.duration_s, 3),
            "startup_s": outcome.startup_s,
            "unit_latency_s": outcome.unit_latency_s,
            "units": outcome.units,
            "peak_gib": recorded_peak,
            "hold_id": hold_id,
            "notes": spec.notes,
        }
        self._append_log(log_entry)

        return {
            "schema_version": MEDIA_LIFECYCLE_SCHEMA_VERSION,
            "ok": outcome.returncode == 0 and run_error is None,
            "error": run_error,
            "workload_id": spec.workload_id,
            "host_id": spec.host_id,
            "outcome": {
                "returncode": outcome.returncode,
                "status": outcome.status,
                "duration_s": round(outcome.duration_s, 3),
                "peak_gib": recorded_peak,
                "startup_s": outcome.startup_s,
                "unit_latency_s": outcome.unit_latency_s,
                "units": outcome.units,
            },
            "profile": profile_dict,
            "acquire": acquire_info,
            "release": release_info,
            "benchmark_log": str(self._log_path),
        }

    def ingest_receipts_jsonl(
        self,
        lines: Sequence[str],
        *,
        host_id: str = "monad",
        dedupe_state_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Idempotently ingest `fleet-media-record` JSONL receipts into CoResidencyStore."""
        state_file = (
            Path(dedupe_state_path)
            if dedupe_state_path
            else self._log_path.parent / "ingested_media_receipts.json"
        )
        seen: set[str] = set()
        if state_file.is_file():
            try:
                seen = set(json.loads(state_file.read_text(encoding="utf-8")))
            except Exception:
                seen = set()

        ingested = 0
        skipped = 0
        host_arch = HOST_ARCH_MAP.get(host_id, "spark-gb10")
        for raw in lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            ts = rec.get("timestamp")
            model = str(rec.get("model") or "").strip()
            if not model or ts is None:
                continue
            key = f"{host_id}:{model}:{ts}"
            if key in seen:
                skipped += 1
                continue
            peak_bytes = float(rec.get("peak_memory_bytes") or 0)
            peak_gib = round(peak_bytes / (1024**3), 3) if peak_bytes > 0 else 0.0
            duration_s = float(rec.get("duration_s") or 0.0)
            kind = str(rec.get("kind") or "image")
            status = str(rec.get("status") or "ok")
            if peak_gib > 0:
                self._coresidency.record_sample(
                    workload_id=model,
                    host_id=host_id,
                    host_arch=host_arch,
                    peak_gib=peak_gib,
                    workload_kind=kind,
                    notes=f"ingested_receipt status={status} duration_s={duration_s}",
                )
            self._append_log(
                {
                    "recorded_at": iso_utc(self._clock()),
                    "source": "fleet-media-record",
                    "receipt_timestamp": ts,
                    "workload_id": model,
                    "workload_kind": kind,
                    "host_id": host_id,
                    "host_arch": host_arch,
                    "status": status,
                    "duration_s": round(duration_s, 3),
                    "peak_gib": peak_gib,
                }
            )
            seen.add(key)
            ingested += 1

        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps(sorted(seen), indent=2), encoding="utf-8")
        return {"ingested": ingested, "skipped": skipped, "host_id": host_id}


def _run_ssh_command(host_id: str, remote_cmd: str, timeout_s: float) -> MediaExecutionOutcome:
    t0 = time.monotonic()
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", host_id, remote_cmd],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    elapsed = round(time.monotonic() - t0, 3)
    parsed = parse_guard_metrics((proc.stdout or "") + "\n" + (proc.stderr or ""))
    return MediaExecutionOutcome(
        returncode=proc.returncode,
        duration_s=parsed.get("elapsed_s", elapsed),
        peak_gib=parsed.get("peak_gib"),
        startup_s=parsed.get("startup_s"),
        stdout=proc.stdout or "",
        stderr=proc.stderr or "",
        status="ok" if proc.returncode == 0 else "error",
    )


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fleet-media-run",
        description="Broker-coordinated media job runner & empirical benchmark ingester.",
    )
    parser.add_argument("--db", default=None)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_run = sub.add_parser("run", help="Acquire broker hold, run media command on host, release & log")
    p_run.add_argument("--workload", required=True)
    p_run.add_argument("--host", default="monad")
    p_run.add_argument("--kind", default="image", choices=["image", "video", "render"])
    p_run.add_argument("--ttl", type=int, default=900)
    p_run.add_argument("--wait-timeout", type=float, default=45.0)
    p_run.add_argument("--command-timeout", type=float, default=1800.0)
    p_run.add_argument("--notes", default="")
    p_run.add_argument("--cmd", required=True, help="Remote shell command to run on target host")

    p_ing = sub.add_parser("ingest-monad", help="Ingest monad fleet-media-record receipts into broker ledger")
    p_ing.add_argument("--file", default=None, help="Local JSONL file (omit to fetch from monad via SSH)")

    p_rec = sub.add_parser("record", help="Record an explicit empirical media benchmark run")
    p_rec.add_argument("--workload", required=True)
    p_rec.add_argument("--host", required=True)
    p_rec.add_argument("--kind", default="image")
    p_rec.add_argument("--peak-gib", type=float, required=True)
    p_rec.add_argument("--duration-s", type=float, required=True)
    p_rec.add_argument("--startup-s", type=float, default=None)
    p_rec.add_argument("--unit-latency-s", type=float, default=None)
    p_rec.add_argument("--units", type=int, default=1)
    p_rec.add_argument("--notes", default="")

    args = parser.parse_args(list(argv) if argv is not None else None)
    default_db = Path(__file__).resolve().parent / "state" / "broker.sqlite3"
    db_path = Path(args.db) if args.db else default_db
    c_store = CoResidencyStore(db_path)

    if args.subcommand == "ingest-monad":
        mgr = MediaLifecycleManager(coresidency_store=c_store, benchmark_log_path=db_path.parent / 'media_benchmarks.jsonl')
        if args.file:
            lines = Path(args.file).read_text(encoding="utf-8").splitlines()
        else:
            proc = subprocess.run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "StrictHostKeyChecking=yes",
                    "monad",
                    "cat ~/.local/state/fleet-telemetry/media-receipts.jsonl 2>/dev/null || true",
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            lines = (proc.stdout or "").splitlines()
        res = mgr.ingest_receipts_jsonl(lines, host_id="monad")
        print(json.dumps({"ok": True, "result": res}, indent=2, sort_keys=True))
        return 0

    if args.subcommand == "record":
        mgr = MediaLifecycleManager(coresidency_store=c_store, benchmark_log_path=db_path.parent / 'media_benchmarks.jsonl')
        spec = MediaJobSpec(
            workload_id=args.workload,
            host_id=args.host,
            workload_kind=args.kind,
            notes=args.notes,
        )
        res = mgr.run_managed_job(
            spec,
            lambda: MediaExecutionOutcome(
                returncode=0,
                duration_s=args.duration_s,
                peak_gib=args.peak_gib,
                startup_s=args.startup_s,
                unit_latency_s=args.unit_latency_s,
                units=args.units,
                status="ok",
            ),
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.subcommand == "run":
        ctrls: dict[str, SparkPreemptionController] = {}
        extra_stores: list[Any] = []
        try:
            if args.host in SUPPORTED_SPARK_HOSTS:
                ctrl, bs, ps = build_live_spark_preemption_controller(args.host, db_path=db_path)
                ctrls[args.host] = ctrl
                extra_stores.extend([bs, ps])
            mgr = MediaLifecycleManager(coresidency_store=c_store, spark_controllers=ctrls, benchmark_log_path=db_path.parent / 'media_benchmarks.jsonl')
            spec = MediaJobSpec(
                workload_id=args.workload,
                host_id=args.host,
                workload_kind=args.kind,
                ttl_seconds=args.ttl,
                wait_for_clear=True,
                wait_timeout_seconds=args.wait_timeout,
                notes=args.notes,
            )
            res = mgr.run_managed_job(
                spec,
                lambda: _run_ssh_command(args.host, args.cmd, args.command_timeout),
            )
            print(json.dumps(res, indent=2, sort_keys=True))
            return 0 if res.get("ok") else 1
        finally:
            for s in extra_stores:
                s.close()

    return 2


if __name__ == "__main__":
    raise SystemExit(run_cli())
