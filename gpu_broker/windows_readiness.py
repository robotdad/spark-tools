#!/usr/bin/env python3
"""Read-only, zero-SSH HTTP readiness & GPU telemetry daemon for native Windows CUDA hosts.

Mirrors the machen `:8099/readiness` contract so `ambrose` (fleet-remote-bridge,
GPU Fleet Dashboard, and gpu_broker) polls Windows workstations (`ducasse`, `lawlor`)
over plain home LAN with the exact same schema and zero SSH/Ollama dependencies.

Runs cleanly under `pythonw.exe` in an Interactive Scheduled Task (LogonType=Interactive)
so `GetLastInputInfo` measures true desktop user idle time and `CREATE_NO_WINDOW`
prevents any console window flicker.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

DEFAULT_PORT = int(os.environ.get("READINESS_PORT", "8099"))
DEFAULT_IDLE_THRESHOLD_S = int(os.environ.get("READINESS_IDLE_SECONDS", "600"))
DEFAULT_MAX_GPU_UTIL_PCT = float(os.environ.get("READINESS_MAX_GPU_UTIL_PCT", "15.0"))
DEFAULT_MIN_VRAM_FREE_GIB = float(os.environ.get("READINESS_MIN_VRAM_FREE_GIB", "8.0"))
DEFAULT_CACHE_TTL_S = float(os.environ.get("READINESS_CACHE_TTL_S", "3.0"))

# Windows WDDM `nvidia-smi --query-compute-apps` includes every DWM/Chromium/UWP UI app
# with `[N/A]` VRAM. Only surface real compute/ML processes as fleet workloads.
COMPUTE_PROCESS_RX = re.compile(
    r"(inframe|comfy|vllm|blender|ffmpeg|torch|onnx|sd[-_]?xl|ideogram|ltx|python)",
    re.I,
)
DESKTOP_NOISE_RX = re.compile(
    r"(\\windows\\|\\program files\\windowsapps\\|\\microsoft\\edge|powertoys|"
    r"amplifier\.exe|chatgpt\.exe|1password|tailscale|icue|nzxt|3dconnexion|"
    r"logioptions|samsungmagician|icloud)",
    re.I,
)


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.wintypes.UINT),
        ("dwTime", ctypes.wintypes.DWORD),
    ]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.wintypes.DWORD),
        ("dwMemoryLoad", ctypes.wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _run_quiet(cmd: list[str], timeout: float = 3.0) -> str | None:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            creationflags=CREATE_NO_WINDOW,
        )
        if proc.returncode == 0:
            return proc.stdout
    except Exception:
        return None
    return None


def _get_session_and_idle() -> tuple[bool, float | None]:
    """Return (interactive_session, user_idle_seconds) via Win32 API."""
    if os.name != "nt":
        return False, None
    try:
        kernel32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32

        session_id = ctypes.wintypes.DWORD(0)
        pid = kernel32.GetCurrentProcessId()
        ok_sess = bool(kernel32.ProcessIdToSessionId(pid, ctypes.byref(session_id)))
        interactive = ok_sess and int(session_id.value) > 0
        if not interactive:
            return False, None

        lii = _LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if not user32.GetLastInputInfo(ctypes.byref(lii)):
            return True, None

        # GetLastInputInfo dwTime is 32-bit tick count (wraps every 49.7 days);
        # use unsigned 32-bit modular difference against GetTickCount.
        now_ms = int(kernel32.GetTickCount()) & 0xFFFFFFFF
        last_ms = int(lii.dwTime) & 0xFFFFFFFF
        elapsed_ms = (now_ms - last_ms) & 0xFFFFFFFF
        return True, round(elapsed_ms / 1000.0, 1)
    except Exception:
        return False, None


def _get_system_memory_gib() -> tuple[float, float, str]:
    """Return (total_gib, available_gib, memory_pressure)."""
    if os.name != "nt":
        return 0.0, 0.0, "unknown"
    try:
        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return 0.0, 0.0, "unknown"
        tot = ms.ullTotalPhys / (1024 ** 3)
        avail = ms.ullAvailPhys / (1024 ** 3)
        load_pct = int(ms.dwMemoryLoad)
        if load_pct >= 92 or avail < 4.0:
            pressure = "critical"
        elif load_pct >= 82 or avail < 8.0:
            pressure = "warn"
        else:
            pressure = "normal"
        return round(tot, 2), round(avail, 2), pressure
    except Exception:
        return 0.0, 0.0, "unknown"


def _get_disk_usage(drive: str = "C:\\") -> tuple[float, float]:
    try:
        usage = shutil.disk_usage(drive)
        free_gib = round(usage.free / (1024 ** 3), 1)
        used_pct = round((usage.used / usage.total) * 100.0, 1) if usage.total > 0 else 0.0
        return free_gib, used_pct
    except Exception:
        return 0.0, 0.0


def _parse_float(val: str) -> float | None:
    s = val.strip()
    if not s or s.upper() in ("[N/A]", "N/A", "NONE"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _get_nvidia_gpu() -> dict[str, Any]:
    out = _run_quiet(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        timeout=3.0,
    )
    if not out:
        return {"gpu_ok": False}
    first = next((line.strip() for line in out.splitlines() if line.strip()), "")
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 7:
        return {"gpu_ok": False}
    vram_tot_mib = _parse_float(parts[1]) or 0.0
    vram_used_mib = _parse_float(parts[2]) or 0.0
    vram_free_mib = _parse_float(parts[3]) or max(0.0, vram_tot_mib - vram_used_mib)
    return {
        "gpu_ok": True,
        "gpu_name": parts[0],
        "vram_total_gib": round(vram_tot_mib / 1024.0, 2),
        "vram_used_gib": round(vram_used_mib / 1024.0, 2),
        "vram_free_gib": round(vram_free_mib / 1024.0, 2),
        "gpu_util_pct": round(_parse_float(parts[4]) or 0.0, 1),
        "gpu_temp_c": round(_parse_float(parts[5]) or 0.0, 1),
        "gpu_power_w": round(_parse_float(parts[6]) or 0.0, 1),
    }


def _read_inframe_worker_state(worker_dir: Path) -> dict[str, Any] | None:
    """Detect active Windows In Frame worker via its status/PID marker if present."""
    state_file = worker_dir / "active.json"
    if not state_file.exists():
        return None
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        pid = int(data.get("pid", 0))
        if pid <= 0:
            return None
        # Verify PID is actually alive via OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)
        if os.name == "nt":
            SYNCHRONIZE = 0x00100000
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = ctypes.windll.kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, pid
            )
            if not handle:
                return None
            try:
                exit_code = ctypes.wintypes.DWORD(0)
                if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    # STILL_ACTIVE == 259
                    if int(exit_code.value) != 259:
                        return None
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        return data
    except Exception:
        return None


def _get_compute_processes(worker_dir: Path) -> list[dict[str, Any]]:
    procs: list[dict[str, Any]] = []
    seen_pids: set[int] = set()

    inframe = _read_inframe_worker_state(worker_dir)
    if inframe:
        pid = int(inframe["pid"])
        seen_pids.add(pid)
        procs.append(
            {
                "pid": pid,
                "name": "inframe",
                "command": str(inframe.get("command", "inframe-worker")),
                "workload": "inframe",
                "kind": "backfill",
                "runtime": "onnx",
                "memory_gib": round(float(inframe.get("vram_gib", 0.0)), 2),
            }
        )

    out = _run_quiet(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        timeout=3.0,
    )
    if not out:
        return procs

    for raw_line in out.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid in seen_pids:
            continue
        full_path = parts[1]
        mem_mib = _parse_float(parts[2])
        if DESKTOP_NOISE_RX.search(full_path):
            continue
        # Only include processes with actual reported compute VRAM OR known compute binary names
        # (filtering out random python desktop helpers with [N/A] unless they match non-python compute).
        base = os.path.basename(full_path)
        is_python = base.lower() in ("python.exe", "pythonw.exe")
        if mem_mib is None and (is_python or not COMPUTE_PROCESS_RX.search(full_path)):
            continue
        procs.append(
            {
                "pid": pid,
                "name": base,
                "command": full_path,
                "memory_gib": round((mem_mib or 0.0) / 1024.0, 2),
            }
        )
        seen_pids.add(pid)

    return procs


def _active_hold_ids(holds_dir: Path, now_s: float) -> list[str]:
    if not holds_dir.is_dir():
        return []
    active: list[str] = []
    for path in sorted(holds_dir.glob("*.hold")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            exp = float(data.get("expires_at_epoch", 0))
            if exp == 0 or exp > now_s:
                active.append(str(data.get("hold_id", path.stem)))
        except Exception:
            # Fail closed on unreadable hold file
            active.append(path.stem)
    return active


DEFAULT_LAN_IPV4_PREFIX = os.environ.get("GPU_BROKER_LAN_PREFIX", "192.168.")

def _detect_lan_ipv4(prefix: str = DEFAULT_LAN_IPV4_PREFIX) -> str | None:
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip.startswith(prefix):
                return ip
    except Exception:
        pass
    return None


def evaluate_readiness(
    *,
    host_id: str,
    bind_host: str,
    idle_threshold_s: int,
    max_gpu_util_pct: float,
    min_vram_free_gib: float,
    pause_file: Path,
    worker_dir: Path,
    gpu: dict[str, Any] | None = None,
    interactive_and_idle: tuple[bool, float | None] | None = None,
    sys_mem: tuple[float, float, str] | None = None,
    disk: tuple[float, float] | None = None,
    gpu_processes: list[dict[str, Any]] | None = None,
    active_holds: list[str] | None = None,
) -> dict[str, Any]:
    """Pure-ish collector/evaluator so unit tests can verify gating logic on Linux."""
    now_dt = datetime.now(timezone.utc)
    gpu_info = gpu if gpu is not None else _get_nvidia_gpu()
    interactive, idle_s = (
        interactive_and_idle if interactive_and_idle is not None else _get_session_and_idle()
    )
    sys_tot, sys_avail, pressure = sys_mem if sys_mem is not None else _get_system_memory_gib()
    disk_free, disk_used_pct = disk if disk is not None else _get_disk_usage("C:\\")
    procs = gpu_processes if gpu_processes is not None else _get_compute_processes(worker_dir)
    holds = (
        active_holds
        if active_holds is not None
        else _active_hold_ids(worker_dir / ".ambrose-holds", now_dt.timestamp())
    )
    manual_pause = pause_file.exists()

    gpu_ok = bool(gpu_info.get("gpu_ok", False))
    vram_tot = float(gpu_info.get("vram_total_gib", 0.0))
    vram_used = float(gpu_info.get("vram_used_gib", 0.0))
    vram_free = float(gpu_info.get("vram_free_gib", 0.0))
    gpu_util = float(gpu_info.get("gpu_util_pct", 0.0))
    gpu_temp = float(gpu_info.get("gpu_temp_c", 0.0))
    gpu_power = float(gpu_info.get("gpu_power_w", 0.0))

    on_home_lan = bind_host.startswith(DEFAULT_LAN_IPV4_PREFIX) or (_detect_lan_ipv4(DEFAULT_LAN_IPV4_PREFIX) is not None)

    inframe_active = any(p.get("workload") == "inframe" for p in procs)
    non_inframe_busy = (not inframe_active) and (gpu_util >= max_gpu_util_pct)

    reason = "ready"
    ready = True
    if manual_pause:
        ready, reason = False, "manual_pause"
    elif holds:
        ready, reason = False, f"broker_hold ({','.join(holds)})"
    elif not gpu_ok:
        ready, reason = False, "gpu_probe_unavailable"
    elif not interactive or idle_s is None:
        ready, reason = False, "non_interactive_session"
    elif idle_s < idle_threshold_s:
        ready, reason = False, f"user_active (idle {int(idle_s)}s < {idle_threshold_s}s)"
    elif non_inframe_busy:
        ready, reason = False, f"gpu_busy ({gpu_util:.1f}% >= {max_gpu_util_pct:.1f}%)"
    elif (not inframe_active) and vram_free < min_vram_free_gib:
        ready, reason = False, f"low_vram ({vram_free:.1f} GiB < {min_vram_free_gib:.1f} GiB)"
    elif pressure != "normal":
        ready, reason = False, f"memory_pressure ({pressure})"
    elif not on_home_lan:
        ready, reason = False, "off_home_lan"

    return {
        "observed_at": now_dt.isoformat(),
        "probe_kind": "windows_cuda_readiness_v1",
        "host": host_id,
        "gpu_name": gpu_info.get("gpu_name", "unknown"),
        "gpu_ok": gpu_ok,
        # Discrete GPU VRAM (primary fleet memory metric for CUDA workstations)
        "vram_total_gib": vram_tot,
        "vram_used_gib": vram_used,
        "vram_free_gib": vram_free,
        "gpu_util_pct": gpu_util,
        "gpu_temp_c": gpu_temp,
        "gpu_power_w": gpu_power,
        # Normalized fields mirroring machen_readiness_v1
        "total_memory_gib": vram_tot,
        "mem_available_gib": vram_free,
        "system_ram_total_gib": sys_tot,
        "system_ram_available_gib": sys_avail,
        "memory_pressure": pressure,
        "disk_free_gib": disk_free,
        "disk_used_pct": disk_used_pct,
        "power_source": "ac",
        "on_home_lan": on_home_lan,
        "on_call": False,
        "interactive_session": interactive,
        "user_idle_seconds": idle_s,
        "idle_threshold_seconds": idle_threshold_s,
        "gpu_util_threshold_pct": max_gpu_util_pct,
        "min_vram_free_gib": min_vram_free_gib,
        "manual_pause": manual_pause,
        "active_holds": holds,
        "ready_for_fleet": ready,
        "ready_reason": reason,
        "gpu_processes": procs,
    }


def serve(args: argparse.Namespace) -> None:
    bind_host = args.host or _detect_lan_ipv4(DEFAULT_LAN_IPV4_PREFIX) or "127.0.0.1"
    pause_file = Path(args.pause_file)
    worker_dir = Path(args.worker_dir)

    lock = threading.Lock()
    cache: dict[str, Any] = {"ts": 0.0, "payload": b"{}"}

    def _snapshot_bytes() -> bytes:
        now = time.monotonic()
        with lock:
            if now - cache["ts"] >= args.cache_ttl or not cache["payload"]:
                data = evaluate_readiness(
                    host_id=args.host_id,
                    bind_host=bind_host,
                    idle_threshold_s=args.idle_seconds,
                    max_gpu_util_pct=args.max_gpu_util,
                    min_vram_free_gib=args.min_vram_free_gib,
                    pause_file=pause_file,
                    worker_dir=worker_dir,
                )
                cache["payload"] = json.dumps(data, sort_keys=True).encode("utf-8")
                cache["ts"] = now
            return cache["payload"]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path in ("/readiness", "/readiness/", "/"):
                body = _snapshot_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/healthz":
                body = json.dumps({"ok": True, "host": args.host_id}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    server = ThreadingHTTPServer((bind_host, args.port), Handler)
    server.serve_forever()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Native Windows GPU readiness daemon (:8099)")
    parser.add_argument("--host", default=os.environ.get("READINESS_BIND_HOST", ""))
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host-id", default=os.environ.get("READINESS_HOST_ID", socket.gethostname().lower()))
    parser.add_argument("--idle-seconds", type=int, default=DEFAULT_IDLE_THRESHOLD_S)
    parser.add_argument("--max-gpu-util", type=float, default=DEFAULT_MAX_GPU_UTIL_PCT)
    parser.add_argument("--min-vram-free-gib", type=float, default=DEFAULT_MIN_VRAM_FREE_GIB)
    parser.add_argument("--cache-ttl", type=float, default=DEFAULT_CACHE_TTL_S)
    parser.add_argument(
        "--pause-file",
        default=str(Path.home() / ".local" / "share" / "fleet-readiness" / "pause"),
    )
    parser.add_argument(
        "--worker-dir",
        default=str(Path.home() / "inframe-worker"),
    )
    parser.add_argument("--once", action="store_true", help="Print one JSON readiness snapshot and exit")
    args = parser.parse_args(argv)
    if args.once:
        bind_host = args.host or _detect_lan_ipv4(DEFAULT_LAN_IPV4_PREFIX) or "127.0.0.1"
        data = evaluate_readiness(
            host_id=args.host_id,
            bind_host=bind_host,
            idle_threshold_s=args.idle_seconds,
            max_gpu_util_pct=args.max_gpu_util,
            min_vram_free_gib=args.min_vram_free_gib,
            pause_file=Path(args.pause_file),
            worker_dir=Path(args.worker_dir),
        )
        print(json.dumps(data, indent=2, sort_keys=True))
        return 0
    serve(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
