#!/usr/bin/env python3
"""Lightweight Prometheus exporter for DGX Spark host, GPU, LLM, and image/video media telemetry.

Stdlib-only. Binds strictly to the host Tailscale IP (or EXPORTER_BIND_HOST).
Exposes /metrics (Prometheus text exposition) and /health (JSON).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HOST = os.environ.get("EXPORTER_HOST_LABEL", socket.gethostname().split(".")[0])
BIND_HOST = os.environ.get("EXPORTER_BIND_HOST", "127.0.0.1")
BIND_PORT = int(os.environ.get("EXPORTER_BIND_PORT", "9109"))
STATE_DIR = Path(os.environ.get("FLEET_TELEMETRY_STATE_DIR", Path.home() / ".local/state/fleet-telemetry"))
ACTIVE_MEDIA_FILE = STATE_DIR / "active-media.json"
RECEIPTS_FILE = STATE_DIR / "media-receipts.jsonl"
CACHE_TTL_SECONDS = 4.0

_cache_lock = threading.Lock()
_cache_ts = 0.0
_cache_body = ""
_peak_mem_by_key: dict[tuple[str, str, str], int] = {}

MEDIA_PATTERNS: list[tuple[re.Pattern[str], str, str, str]] = [
    (re.compile(r"ideogram[-_]?4\.?6|ideo46", re.I), "ideogram-4.6", "image", "diffusers"),
    (re.compile(r"ltx[-_]?2\.?5|ltx25|ltx_2", re.I), "ltx-2.5", "video", "diffusers"),
    (re.compile(r"minimax[-_]?h3|hailuo|minimax_h3", re.I), "minimax-h3", "video", "diffusers"),
    (re.compile(r"wan[-_]?2\.?2|wan22", re.I), "wan-2.2", "video", "diffusers"),
    (re.compile(r"qwen[-_]?image", re.I), "qwen-image", "image", "diffusers"),
    (re.compile(r"flux[-_]?2|flux\.2", re.I), "flux-2", "image", "diffusers"),
    (re.compile(r"flux[-_]?1|flux\.1|mflux", re.I), "flux-1", "image", "diffusers"),
    (re.compile(r"sdxl|stable[-_]?diffusion", re.I), "sdxl", "image", "diffusers"),
    (re.compile(r"comfyui|main\.py.*--port\s+8188", re.I), "comfyui", "image", "comfyui"),
    (re.compile(r"shadow[-_]?render", re.I), "shadow-render", "render", "systemd"),
]


def _esc(val: str) -> str:
    return val.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _fmt_labels(labels: dict[str, str]) -> str:
    inner = ",".join(f'{k}="{_esc(str(v))}"' for k, v in labels.items())
    return f"{{{inner}}}"


def _read_meminfo() -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                key = parts[0][:-1]
                val_kb = int(parts[1])
                out[key] = val_kb * 1024
    except Exception:
        pass
    return out


def _run_cmd(args: list[str], timeout: float = 4.0) -> str:
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        return p.stdout if p.returncode == 0 else ""
    except Exception:
        return ""


def _read_gpu_stats() -> list[dict[str, Any]]:
    raw = _run_cmd([
        "nvidia-smi",
        "--query-gpu=index,name,utilization.gpu,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ])
    gpus: list[dict[str, Any]] = []
    for line in raw.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 5:
            continue
        def _f(s: str) -> float | None:
            try:
                return float(s)
            except Exception:
                return None
        gpus.append({
            "index": parts[0],
            "name": parts[1],
            "util": _f(parts[2]),
            "temp": _f(parts[3]),
            "power": _f(parts[4]),
        })
    return gpus


def _read_compute_apps() -> list[dict[str, Any]]:
    raw = _run_cmd([
        "nvidia-smi",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ])
    apps: list[dict[str, Any]] = []
    for line in raw.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
        except Exception:
            continue
        vram_bytes = 0
        try:
            vram_bytes = int(float(parts[2]) * 1024 * 1024)
        except Exception:
            vram_bytes = 0
        apps.append({"pid": pid, "name": parts[1], "vram_bytes": vram_bytes})
    return apps


def _proc_rss_bytes(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 0


def _proc_cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""


def _proc_cgroup(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cgroup").read_text()
    except Exception:
        return ""


def _cgroup_memory_stats(cgroup_text: str) -> tuple[int, int]:
    """Return (memory.current, memory.peak) in bytes if readable from cgroup v2."""
    for line in cgroup_text.splitlines():
        if line.startswith("0::"):
            rel = line[3:].strip().lstrip("/")
            base = Path("/sys/fs/cgroup") / rel
            cur = 0
            peak = 0
            try:
                cur = int((base / "memory.current").read_text().strip())
            except Exception:
                pass
            try:
                peak = int((base / "memory.peak").read_text().strip())
            except Exception:
                pass
            return cur, peak
    return 0, 0


def _docker_vllm_map() -> dict[str, dict[str, str]]:
    """Map Docker container ID prefix -> {name, model, runtime} for running containers."""
    raw = _run_cmd(["docker", "ps", "--no-trunc", "--format", "{{.ID}}|{{.Names}}|{{.Image}}"])
    out: dict[str, dict[str, str]] = {}
    for line in raw.splitlines():
        parts = line.split("|")
        if len(parts) < 3:
            continue
        cid, cname, image = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if not (cname.startswith("vllm-") or "vllm" in image.lower() or "comfy" in cname.lower()):
            continue
        model = cname.removeprefix("vllm-")
        kind = "llm"
        runtime = "vllm"
        if "comfy" in cname.lower():
            kind = "image"
            runtime = "comfyui"
        else:
            inspect_raw = _run_cmd(["docker", "inspect", "--format", "{{json .Config.Cmd}}", cid])
            if inspect_raw:
                try:
                    cmd_list = json.loads(inspect_raw) or []
                    for i, arg in enumerate(cmd_list):
                        if arg == "--served-model-name" and i + 1 < len(cmd_list):
                            model = str(cmd_list[i + 1])
                            break
                except Exception:
                    pass
        out[cid[:12]] = {"container": cname, "workload": model, "kind": kind, "runtime": runtime}
    return out


def _classify_process(pid: int, proc_name: str, docker_map: dict[str, dict[str, str]]) -> dict[str, str]:
    cg = _proc_cgroup(pid)
    cmd = _proc_cmdline(pid)
    # 1. Check Docker container ID in cgroup
    m = re.search(r"docker-([0-9a-f]{12,64})\.scope|/docker/([0-9a-f]{12,64})", cg)
    if m:
        cid12 = (m.group(1) or m.group(2))[:12]
        if cid12 in docker_map:
            info = docker_map[cid12]
            return {
                "workload": info["workload"],
                "kind": info["kind"],
                "runtime": info["runtime"],
                "unit": info["container"],
            }
    # 2. Check systemd unit & cmdline against media patterns
    unit = "process"
    um = re.search(r"/([^/\n]+\.(?:service|scope))", cg)
    if um:
        unit = um.group(1)
    haystack = f"{unit} {proc_name} {cmd}"
    for rx, workload, kind, runtime in MEDIA_PATTERNS:
        if rx.search(haystack):
            return {"workload": workload, "kind": kind, "runtime": runtime, "unit": unit}
    # 3. Generic vLLM or Python GPU workload fallback
    if "vllm" in haystack.lower():
        return {"workload": "vllm-unknown", "kind": "llm", "runtime": "vllm", "unit": unit}
    return {"workload": Path(proc_name).name or "gpu-app", "kind": "other", "runtime": "native", "unit": unit}


def _read_active_media_marker() -> dict[str, Any] | None:
    if not ACTIVE_MEDIA_FILE.exists():
        return None
    try:
        data = json.loads(ACTIVE_MEDIA_FILE.read_text())
        pid = int(data.get("pid", 0))
        if pid > 0 and Path(f"/proc/{pid}").exists():
            return data
        # Stale marker if pid is dead and older than 10s
        if time.time() - float(data.get("started_at", 0)) > 10:
            return None
    except Exception:
        return None
    return None


def _read_media_receipts() -> tuple[dict[tuple[str, str, str], int], dict[tuple[str, str], dict[str, Any]]]:
    counts: dict[tuple[str, str, str], int] = {}
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    if not RECEIPTS_FILE.exists():
        return counts, latest
    try:
        for line in RECEIPTS_FILE.read_text().splitlines()[-500:]:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            model = str(rec.get("model", "unknown"))
            kind = str(rec.get("kind", "image"))
            status = str(rec.get("status", "ok"))
            counts[(model, kind, status)] = counts.get((model, kind, status), 0) + 1
            prev = latest.get((model, kind))
            ts = float(rec.get("timestamp", 0.0))
            if prev is None or ts >= float(prev.get("timestamp", 0.0)):
                latest[(model, kind)] = rec
    except Exception:
        pass
    return counts, latest


def collect_metrics() -> str:
    lines: list[str] = []
    mem = _read_meminfo()
    total = mem.get("MemTotal", 0)
    avail = mem.get("MemAvailable", 0)
    used = max(0, total - avail) if total else 0
    swap_total = mem.get("SwapTotal", 0)
    swap_free = mem.get("SwapFree", 0)
    swap_used = max(0, swap_total - swap_free) if swap_total else 0

    lines.append("# HELP fleet_host_reachable Host exporter reachability (1=up)")
    lines.append("# TYPE fleet_host_reachable gauge")
    lines.append(f"fleet_host_reachable{_fmt_labels({'host': HOST, 'arch': 'gb10'})} 1")

    lines.append("# HELP fleet_host_memory_total_bytes Total unified/system memory in bytes")
    lines.append("# TYPE fleet_host_memory_total_bytes gauge")
    lines.append(f"fleet_host_memory_total_bytes{_fmt_labels({'host': HOST, 'arch': 'gb10'})} {total}")

    lines.append("# HELP fleet_host_memory_available_bytes Available unified/system memory in bytes")
    lines.append("# TYPE fleet_host_memory_available_bytes gauge")
    lines.append(f"fleet_host_memory_available_bytes{_fmt_labels({'host': HOST, 'arch': 'gb10'})} {avail}")

    lines.append("# HELP fleet_host_memory_used_bytes Used unified/system memory in bytes")
    lines.append("# TYPE fleet_host_memory_used_bytes gauge")
    lines.append(f"fleet_host_memory_used_bytes{_fmt_labels({'host': HOST, 'arch': 'gb10'})} {used}")

    lines.append("# HELP fleet_host_swap_used_bytes Used swap in bytes")
    lines.append("# TYPE fleet_host_swap_used_bytes gauge")
    lines.append(f"fleet_host_swap_used_bytes{_fmt_labels({'host': HOST, 'arch': 'gb10'})} {swap_used}")

    try:
        du = shutil.disk_usage("/")
        lines.append("# HELP fleet_host_disk_free_bytes Free root filesystem bytes")
        lines.append("# TYPE fleet_host_disk_free_bytes gauge")
        lines.append(f"fleet_host_disk_free_bytes{_fmt_labels({'host': HOST, 'mount': '/'})} {du.free}")
    except Exception:
        pass

    gpus = _read_gpu_stats()
    lines.append("# HELP fleet_gpu_utilization_percent GPU compute utilization percent")
    lines.append("# TYPE fleet_gpu_utilization_percent gauge")
    lines.append("# HELP fleet_gpu_temperature_celsius GPU temperature in Celsius")
    lines.append("# TYPE fleet_gpu_temperature_celsius gauge")
    lines.append("# HELP fleet_gpu_power_watts GPU power draw in Watts")
    lines.append("# TYPE fleet_gpu_power_watts gauge")
    for g in gpus:
        lbl = _fmt_labels({"host": HOST, "gpu": g["name"], "index": g["index"]})
        if g["util"] is not None:
            lines.append(f"fleet_gpu_utilization_percent{lbl} {g['util']}")
        if g["temp"] is not None:
            lines.append(f"fleet_gpu_temperature_celsius{lbl} {g['temp']}")
        if g["power"] is not None:
            lines.append(f"fleet_gpu_power_watts{lbl} {g['power']}")

    docker_map = _docker_vllm_map()
    apps = _read_compute_apps()

    # Inspect active-media.json marker first so live GPU PIDs merge cleanly (no duplicate series)
    active_marker = _read_active_media_marker()
    marker_pid = int(active_marker.get("pid", 0)) if active_marker else 0
    marker_key = (
        str(active_marker.get("model", "unknown-media")),
        str(active_marker.get("kind", "image")),
        str(active_marker.get("runtime", "diffusers")),
        str(active_marker.get("unit", "media-job")),
    ) if active_marker else None

    # Aggregate active workloads by (workload, kind, runtime, unit)
    workloads: dict[tuple[str, str, str, str], dict[str, int]] = {}
    seen_marker = False
    for app in apps:
        pid = app["pid"]
        if marker_key and marker_pid > 0 and pid == marker_pid:
            key = marker_key
            kind = marker_key[1]
            seen_marker = True
        else:
            meta = _classify_process(pid, app["name"], docker_map)
            key = (meta["workload"], meta["kind"], meta["runtime"], meta["unit"])
            kind = meta["kind"]
        rss = _proc_rss_bytes(pid)
        cg_cur, cg_peak = _cgroup_memory_stats(_proc_cgroup(pid))
        effective_rss = max(rss, cg_cur) if kind in ("image", "video", "render") else (rss or cg_cur)
        entry = workloads.setdefault(key, {"rss": 0, "vram": 0, "peak": 0})
        entry["rss"] += effective_rss
        entry["vram"] += app["vram_bytes"]
        entry["peak"] = max(entry["peak"], cg_peak, effective_rss, app["vram_bytes"])

    # Also capture CPU/model-loading phase before CUDA allocation appears in nvidia-smi
    if active_marker and marker_key and not seen_marker:
        rss = _proc_rss_bytes(marker_pid) if marker_pid > 0 else 0
        cg_cur, cg_peak = _cgroup_memory_stats(_proc_cgroup(marker_pid)) if marker_pid > 0 else (0, 0)
        entry = workloads.setdefault(marker_key, {"rss": 0, "vram": 0, "peak": 0})
        entry["rss"] = max(entry["rss"], rss, cg_cur)
        entry["peak"] = max(entry["peak"], cg_peak, entry["rss"], entry["vram"])

    lines.append("# HELP fleet_workload_active Active GPU/LLM/image/video workload (1=active)")
    lines.append("# TYPE fleet_workload_active gauge")
    lines.append("# HELP fleet_workload_memory_rss_bytes Live RSS/cgroup memory in bytes per workload")
    lines.append("# TYPE fleet_workload_memory_rss_bytes gauge")
    lines.append("# HELP fleet_workload_vram_bytes Live GPU compute memory in bytes per workload")
    lines.append("# TYPE fleet_workload_vram_bytes gauge")
    lines.append("# HELP fleet_workload_memory_peak_bytes Peak observed memory in bytes per workload")
    lines.append("# TYPE fleet_workload_memory_peak_bytes gauge")
    for (workload, kind, runtime, unit), stats in sorted(workloads.items()):
        pkey = (workload, kind, runtime)
        prev_peak = _peak_mem_by_key.get(pkey, 0)
        peak = max(prev_peak, stats["peak"], stats["rss"], stats["vram"])
        _peak_mem_by_key[pkey] = peak
        lbl = _fmt_labels({"host": HOST, "workload": workload, "kind": kind, "runtime": runtime, "unit": unit})
        lines.append(f"fleet_workload_active{lbl} 1")
        lines.append(f"fleet_workload_memory_rss_bytes{lbl} {stats['rss']}")
        lines.append(f"fleet_workload_vram_bytes{lbl} {stats['vram']}")
        lines.append(f"fleet_workload_memory_peak_bytes{lbl} {peak}")

    # Media job receipts
    counts, latest = _read_media_receipts()
    lines.append("# HELP fleet_media_jobs_total Completed image/video generation jobs by model and status")
    lines.append("# TYPE fleet_media_jobs_total counter")
    for (model, kind, status), cnt in sorted(counts.items()):
        lines.append(f"fleet_media_jobs_total{_fmt_labels({'host': HOST, 'model': model, 'kind': kind, 'status': status})} {cnt}")

    lines.append("# HELP fleet_media_last_duration_seconds Wall time of last render by model")
    lines.append("# TYPE fleet_media_last_duration_seconds gauge")
    lines.append("# HELP fleet_media_last_peak_memory_bytes Peak memory of last render by model")
    lines.append("# TYPE fleet_media_last_peak_memory_bytes gauge")
    lines.append("# HELP fleet_media_last_timestamp_seconds Unix timestamp of last render by model")
    lines.append("# TYPE fleet_media_last_timestamp_seconds gauge")
    for (model, kind), rec in sorted(latest.items()):
        lbl = _fmt_labels({"host": HOST, "model": model, "kind": kind})
        if "duration_s" in rec:
            lines.append(f"fleet_media_last_duration_seconds{lbl} {float(rec['duration_s'])}")
        if "peak_memory_bytes" in rec:
            lines.append(f"fleet_media_last_peak_memory_bytes{lbl} {int(rec['peak_memory_bytes'])}")
        if "timestamp" in rec:
            lines.append(f"fleet_media_last_timestamp_seconds{lbl} {float(rec['timestamp'])}")

    return "\n".join(lines) + "\n"


def get_cached_metrics() -> str:
    global _cache_ts, _cache_body
    now = time.monotonic()
    with _cache_lock:
        if now - _cache_ts >= CACHE_TTL_SECONDS or not _cache_body:
            _cache_body = collect_metrics()
            _cache_ts = now
        return _cache_body


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path.startswith("/metrics"):
            body = get_cached_metrics().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/health"):
            body = json.dumps({"status": "ok", "host": HOST}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


if __name__ == "__main__":
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((BIND_HOST, BIND_PORT), Handler)
    server.serve_forever()
