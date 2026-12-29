"""Live read-only fleet telemetry probes for the Ambrose GPU Broker (Slice 4).

Transport & safety invariants:
- Strictly READ-ONLY: zero host mutations, zero process signals, zero lock
  acquisition (`flock` is never called; `/proc/locks` is read passively),
  zero SSH config/key edits, zero new network listeners, zero third-party deps.
- Uses existing host SSH (`BatchMode=yes`, `StrictHostKeyChecking=yes`) from
  `ambrose` for `dyad`, `monad`, and `ducasse`.
- Strictly ZERO SSH for `machen` (never shells out to `ssh machen`).
- Privacy-minimal: never collects or exposes media filenames, window titles,
  raw desktop app lists, or full command lines.
- All raw-output parsers are pure functions so offline unit tests can verify
  parsing against real captured outputs without touching live hosts.
"""

from __future__ import annotations

import base64
import csv
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from typing import Callable, Iterable, Sequence

from .models import GuardMode, ObservedHoldMarker, ObservedWorker
from .telemetry import (
    DucasseRawPayload,
    DucasseTelemetryAdapter,
    FleetTelemetryCollector,
    HostProfile,
    HostTelemetryAdapter,
    MachenRawPayload,
    MachenTelemetryAdapter,
    SparkRawPayload,
    SparkTelemetryAdapter,
)

# ---------------------------------------------------------------------------
# Fleet host profiles (dyad first, matching operational priority)
# ---------------------------------------------------------------------------

DEFAULT_HOST_ORDER: tuple[str, ...] = ("dyad", "monad", "ducasse", "machen")


def default_fleet_profiles() -> dict[str, HostProfile]:
    """Return verified read-only fleet `HostProfile` entries."""
    return {
        "dyad": HostProfile(
            host_id="dyad",
            os="linux",
            gpu_model="NVIDIA GB10",
            total_vram_gib=121.69,
            unified_memory=True,
            runtimes=frozenset(
                {"cuda", "comfyui", "vllm", "python-torch", "in-frame"}
            ),
            shadow_guard_mode=GuardMode.CO_RESIDENT_ALLOWLIST,
            allowed_co_resident_services=frozenset({"prose-detector.service"}),
            protected_service_units=frozenset({"prose-detector.service"}),
            shadow_min_mem_available_gib=16.0,
            allow_automatic_spillover=True,
            is_workstation=False,
            max_usable_vram_gib=None,
            min_disk_free_gib=150.0,
            max_age_seconds=90.0,
            timeout_seconds=8.0,
        ),
        "monad": HostProfile(
            host_id="monad",
            os="linux",
            gpu_model="NVIDIA GB10",
            total_vram_gib=121.69,
            unified_memory=True,
            runtimes=frozenset(
                {"cuda", "comfyui", "vllm", "spark-proxy", "python-torch", "in-frame"}
            ),
            shadow_guard_mode=GuardMode.CO_RESIDENT_ALLOWLIST,
            allowed_co_resident_services=frozenset({"prose-detector.service"}),
            protected_service_units=frozenset({"prose-detector.service"}),
            shadow_min_mem_available_gib=16.0,
            allow_automatic_spillover=True,
            is_workstation=False,
            max_usable_vram_gib=None,
            min_disk_free_gib=150.0,
            max_age_seconds=90.0,
            timeout_seconds=8.0,
        ),
        "ducasse": HostProfile(
            host_id="ducasse",
            os="windows",
            gpu_model="NVIDIA GeForce RTX 4080",
            total_vram_gib=16.0,
            unified_memory=False,
            runtimes=frozenset({"cuda", "comfyui", "ollama", "python-torch"}),
            shadow_guard_mode=GuardMode.NONE,
            allow_automatic_spillover=True,
            is_workstation=True,
            max_usable_vram_gib=None,
            min_disk_free_gib=100.0,
            max_age_seconds=90.0,
            timeout_seconds=10.0,
            desktop_vram_busy_threshold_gib=2.5,
        ),
        "machen": HostProfile(
            host_id="machen",
            os="macos",
            gpu_model="Apple M4 Max",
            total_vram_gib=128.0,
            unified_memory=True,
            runtimes=frozenset({"mlx"}),
            shadow_guard_mode=GuardMode.NONE,
            allow_automatic_spillover=False,
            is_workstation=True,
            max_usable_vram_gib=64.0,
            min_disk_free_gib=0.0,
            max_age_seconds=90.0,
            timeout_seconds=4.0,
        ),
    }


# ---------------------------------------------------------------------------
# Pure section-splitting helper
# ---------------------------------------------------------------------------

_SECTION_RE = re.compile(r"^===([A-Z0-9_]+)===$")


def _split_sections(raw_stdout: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw_line in raw_stdout.splitlines():
        line = raw_line.rstrip("\r")
        match = _SECTION_RE.match(line.strip())
        if match:
            current = match.group(1)
            sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


# ---------------------------------------------------------------------------
# Linux DGX Spark (`dyad`, `monad`) read-only probe + parser
# ---------------------------------------------------------------------------

SPARK_READONLY_PROBE_SCRIPT = r"""set -u
echo "===TIME==="
date -u +%Y-%m-%dT%H:%M:%SZ

echo "===GPU==="
if nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits 2>/dev/null; then
  echo "===GPU_OK==="
  echo "1"
else
  echo "===GPU_OK==="
  echo "0"
fi

echo "===APPS==="
APPS_OUT=""
if APPS_OUT=$(nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits 2>/dev/null); then
  printf '%s\n' "$APPS_OUT"
  echo "===APPS_OK==="
  echo "1"
else
  echo "===APPS_OK==="
  echo "0"
fi

echo "===MEMINFO==="
grep -E '^(MemTotal|MemAvailable|MemFree):' /proc/meminfo 2>/dev/null || true

echo "===DF==="
df -B1 / 2>/dev/null || true

echo "===LOCK_PIDS==="
LOCK_PATH="$HOME/.cache/comfyui-worker/gpu.lock"
LOCK_OK="1"
if [ -e "$LOCK_PATH" ]; then
  INODE=$(stat -c '%i' "$LOCK_PATH" 2>/dev/null || true)
  if [ -n "$INODE" ] && [ -r /proc/locks ]; then
    awk -v ino=":$INODE" '$6 ~ (ino "$") {print $5}' /proc/locks 2>/dev/null || LOCK_OK="0"
  else
    LOCK_OK="0"
  fi
fi
echo "===LOCK_OK==="
echo "$LOCK_OK"

INFRAME_ROOT="$HOME/inframe-worker"
echo "===PID_META==="
if [ -n "$APPS_OUT" ]; then
  printf '%s\n' "$APPS_OUT" | while IFS=',' read -r raw_pid _rest; do
    p=$(printf '%s' "$raw_pid" | tr -d ' \t\r')
    case "$p" in
      ''|*[!0-9]*) continue ;;
    esac
    unit=""
    if [ -r "/proc/$p/cgroup" ]; then
      unit=$(sed -n 's|.*/\([^/]*\.service\)$|\1|p' "/proc/$p/cgroup" 2>/dev/null | tail -n 1)
    fi
    cwd=$(readlink "/proc/$p/cwd" 2>/dev/null || true)
    exe=$(readlink "/proc/$p/exe" 2>/dev/null || true)
    cmd=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null || true)
    wclass=""
    case "$cwd" in
      "$INFRAME_ROOT"|"$INFRAME_ROOT/"*) wclass="in_frame_backfill" ;;
    esac
    if [ -z "$wclass" ]; then
      case "$exe" in
        "$INFRAME_ROOT/"*) wclass="in_frame_backfill" ;;
      esac
    fi
    if [ -z "$wclass" ]; then
      case "$cmd" in
        *"$INFRAME_ROOT/"*) wclass="in_frame_backfill" ;;
      esac
    fi
    echo "${p},${unit},${wclass}"
  done
fi

echo "===INFRAME_WORKERS==="
for d in /proc/[0-9]*; do
  p="${d#/proc/}"
  [ -r "$d/comm" ] || continue
  comm=$(cat "$d/comm" 2>/dev/null || true)
  case "$comm" in
    python*) ;;
    *) continue ;;
  esac
  cwd=$(readlink "$d/cwd" 2>/dev/null || true)
  exe=$(readlink "$d/exe" 2>/dev/null || true)
  cmd=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null || true)
  is_inframe=0
  case "$cwd" in
    "$INFRAME_ROOT"|"$INFRAME_ROOT/"*) is_inframe=1 ;;
  esac
  if [ "$is_inframe" -eq 0 ]; then
    case "$exe" in
      "$INFRAME_ROOT/"*) is_inframe=1 ;;
    esac
  fi
  if [ "$is_inframe" -eq 0 ]; then
    case "$cmd" in
      *"$INFRAME_ROOT/"*) is_inframe=1 ;;
    esac
  fi
  if [ "$is_inframe" -eq 1 ]; then
    role="worker"
    case "$cmd" in
      *scan.py*) role="scanner" ;;
      *episode.py*) role="episode_runner" ;;
      *receive.py*) role="receiver" ;;
      *pipeline_fast.py*|*monad_fast.py*|*pipeline_receive*) role="coordinator" ;;
    esac
    echo "${p},${role}"
  fi
done

echo "===HOLDS==="
HOLD_DIR="$INFRAME_ROOT/.ambrose-holds"
if [ -d "$HOLD_DIR" ]; then
  NOW_EPOCH=$(date +%s 2>/dev/null || echo 0)
  for f in "$HOLD_DIR"/*.hold; do
    [ -f "$f" ] || continue
    bn=$(basename "$f" .hold)
    case "$bn" in
      ''|*[!A-Za-z0-9_-]*) continue ;;
    esac
    mt=$(stat -c '%Y' "$f" 2>/dev/null || true)
    case "$mt" in
      ''|*[!0-9]*) continue ;;
    esac
    age=$((NOW_EPOCH - mt))
    echo "${bn},${age}"
  done
fi
"""


def parse_spark_probe_output(raw_stdout: str) -> SparkRawPayload | None:
    """Parse structured read-only Spark probe output into `SparkRawPayload`."""
    sections = _split_sections(raw_stdout)
    if not sections or "TIME" not in sections:
        return None

    observed_at = sections.get("TIME", "").strip() or None
    gpu_ok = sections.get("GPU_OK", "").strip() == "1"
    apps_ok = sections.get("APPS_OK", "").strip() == "1"
    lock_ok = sections.get("LOCK_OK", "").strip() == "1"

    nvidia_gpu_csv = sections.get("GPU", "") if gpu_ok else None
    if nvidia_gpu_csv is not None and not nvidia_gpu_csv.strip():
        nvidia_gpu_csv = None

    nvidia_apps_csv = sections.get("APPS", "") if apps_ok else None
    proc_meminfo = sections.get("MEMINFO", "") or None
    df_output = sections.get("DF", "") or None

    # Parse lock-holding PIDs on ~/.cache/comfyui-worker/gpu.lock (passive /proc/locks read)
    lock_holder_pids: set[int] = set()
    for line in sections.get("LOCK_PIDS", "").splitlines():
        token = line.strip()
        if token.isdigit():
            lock_holder_pids.add(int(token))

    active_locks: list[str] = []
    if lock_holder_pids:
        active_locks.append("comfyui-worker/gpu.lock")

    # Parse per-GPU-PID cgroup service unit & worker class
    pid_service_units: dict[int, str] = {}
    pid_worker_classes: dict[int, str] = {}
    for line in sections.get("PID_META", "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(",")
        if len(parts) < 3 or not parts[0].strip().isdigit():
            continue
        pid = int(parts[0].strip())
        unit = parts[1].strip()
        wclass = parts[2].strip()
        if unit:
            pid_service_units[pid] = unit
        if wclass:
            pid_worker_classes[pid] = wclass

    # Build quick lookup of GPU VRAM per PID from nvidia-smi compute apps output
    gpu_vram_by_pid: dict[int, float] = {}
    if nvidia_apps_csv:
        for raw_line in nvidia_apps_csv.splitlines():
            line = raw_line.strip()
            if not line or line.lower().startswith("no running processes found"):
                continue
            try:
                row = next(csv.reader([line]))
                if len(row) >= 3 and row[0].strip().isdigit():
                    pid = int(row[0].strip())
                    raw_mem = row[2].strip()
                    try:
                        mem_val = float(raw_mem)
                    except ValueError:
                        mem_val = 0.0
                    gpu_vram_by_pid[pid] = max(0.0, mem_val)
            except Exception:
                continue

    # Parse privacy-minimal In Frame backfill workers
    observed_workers: list[ObservedWorker] = []
    seen_worker_pids: set[int] = set()
    for line in sections.get("INFRAME_WORKERS", "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(",")
        if len(parts) < 2 or not parts[0].strip().isdigit():
            continue
        pid = int(parts[0].strip())
        if pid in seen_worker_pids:
            continue
        seen_worker_pids.add(pid)
        role = parts[1].strip() or "worker"
        active_on_gpu = pid in gpu_vram_by_pid
        vram_mib = gpu_vram_by_pid.get(pid, 0.0)
        lock_held = pid in lock_holder_pids
        if active_on_gpu and pid not in pid_worker_classes:
            pid_worker_classes[pid] = "in_frame_backfill"
        observed_workers.append(
            ObservedWorker(
                worker_family="in_frame",
                worker_class="in_frame_backfill",
                worker_role=role,
                pid=pid,
                yieldable=True,
                active_on_gpu=active_on_gpu,
                gpu_vram_mib=vram_mib,
                gpu_lock_held=lock_held,
            )
        )

    observed_hold_markers: list[ObservedHoldMarker] = []
    seen_hold_ids: set[str] = set()
    for line in sections.get("HOLDS", "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(",")
        if len(parts) < 2:
            continue
        hold_id = parts[0].strip()
        if not hold_id or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", hold_id):
            continue
        if hold_id in seen_hold_ids:
            continue
        try:
            age_s = float(parts[1].strip())
        except ValueError:
            continue
        seen_hold_ids.add(hold_id)
        observed_hold_markers.append(
            ObservedHoldMarker(
                hold_id=hold_id,
                age_seconds=age_s,
                fresh_within_window=(-5.0 <= age_s <= 120.0),
            )
        )

    return SparkRawPayload(
        observed_at=observed_at,
        nvidia_smi_gpu_csv=nvidia_gpu_csv,
        nvidia_smi_apps_csv=nvidia_apps_csv,
        proc_meminfo=proc_meminfo,
        df_output=df_output,
        active_locks=tuple(active_locks),
        lock_probe_ok=lock_ok,
        process_probe_ok=apps_ok,
        pid_service_units=pid_service_units,
        pid_worker_classes=pid_worker_classes,
        observed_workers=tuple(observed_workers),
        observed_hold_markers=tuple(observed_hold_markers),
    )


# ---------------------------------------------------------------------------
# Native Windows RTX 4080 (`ducasse`) read-only probe + WDDM-safe parser
# ---------------------------------------------------------------------------

_WINDOWS_COMPUTE_EXECUTABLES = frozenset(
    {
        "python.exe",
        "pythonw.exe",
        "python3.exe",
        "ollama.exe",
        "ollama_llama_server.exe",
        "llama-server.exe",
        "llama-cli.exe",
        "comfyui.exe",
        "ffmpeg.exe",
        "vllm.exe",
        "whisper.exe",
    }
)

_WINDOWS_SHELL_EXECUTABLES = frozenset(
    {
        "dwm.exe",
        "explorer.exe",
        "csrss.exe",
        "shellhost.exe",
        "shellexperiencehost.exe",
        "startmenuexperiencehost.exe",
        "searchhost.exe",
        "applicationframehost.exe",
        "textinputhost.exe",
        "crossdeviceresume.exe",
        "tabtip.exe",
        "systemsettings.exe",
        "lockapp.exe",
    }
)

DUCASSE_READONLY_POWERSHELL_SCRIPT = r"""
$ErrorActionPreference = 'SilentlyContinue'
Write-Output '===TIME==='
[DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ')

Write-Output '===GPU==='
$gpuOut = & nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits 2>$null
$gpuExit = $LASTEXITCODE
if ($gpuExit -eq 0 -and $gpuOut) {
  $gpuOut | ForEach-Object { Write-Output $_ }
  Write-Output '===GPU_OK==='
  Write-Output '1'
} else {
  Write-Output '===GPU_OK==='
  Write-Output '0'
}

Write-Output '===APPS==='
$appsOut = & nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader,nounits 2>$null
$appsExit = $LASTEXITCODE
if ($appsExit -eq 0) {
  if ($appsOut) { $appsOut | ForEach-Object { Write-Output $_ } }
  Write-Output '===APPS_OK==='
  Write-Output '1'
} else {
  Write-Output '===APPS_OK==='
  Write-Output '0'
}

Write-Output '===PMON==='
$pmonOut = & nvidia-smi pmon -c 1 2>$null
if ($pmonOut) { $pmonOut | ForEach-Object { Write-Output $_ } }

Write-Output '===GPU_PROC_MEM==='
try {
  $samples = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples
  if ($samples) {
    $byPid = @{}
    foreach ($s in $samples) {
      if ($s.CookedValue -gt 1048576 -and $s.InstanceName -match 'pid_(\d+)_') {
        $p = $Matches[1]
        $mib = [double]$s.CookedValue / 1048576.0
        if ($byPid.ContainsKey($p)) { $byPid[$p] = $byPid[$p] + $mib } else { $byPid[$p] = $mib }
      }
    }
    foreach ($k in $byPid.Keys) {
      Write-Output ($k + ',' + [math]::Round($byPid[$k], 1))
    }
  }
} catch {}

Write-Output '===MEM==='
$os = Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory
if ($os) { $os | ConvertTo-Json -Compress }

Write-Output '===DISK==='
$disk = Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='C:'" | Select-Object Size,FreeSpace
if ($disk) { $disk | ConvertTo-Json -Compress }

Write-Output '===OLLAMA_PS==='
try {
  (Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:11434/api/ps).Content
} catch {
  Write-Output ''
}

Write-Output '===OLLAMA_TAGS==='
try {
  (Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:11434/api/tags).Content
} catch {
  Write-Output ''
}
"""


def _encode_powershell_command(script: str) -> str:
    return base64.b64encode(script.encode("utf-16le")).decode("ascii")


def _parse_pmon_types(pmon_text: str) -> dict[int, tuple[str, int, int]]:
    """Return `{pid: (type_str, sm_pct, mem_pct)}` from `nvidia-smi pmon -c 1`."""
    result: dict[int, tuple[str, int, int]] = {}
    for raw_line in pmon_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        if not parts[1].isdigit():
            continue
        pid = int(parts[1])
        ptype = parts[2].upper()
        sm_pct = int(parts[3]) if parts[3].isdigit() else 0
        mem_pct = int(parts[4]) if parts[4].isdigit() else 0
        result[pid] = (ptype, sm_pct, mem_pct)
    return result


def parse_ducasse_probe_output(raw_stdout: str) -> DucasseRawPayload | None:
    """Parse native Windows PowerShell probe output into `DucasseRawPayload`.

    Separates genuine GPU compute workloads from Windows WDDM `C+G` / `[N/A]`
    desktop GUI processes without exposing private desktop application names.
    """
    sections = _split_sections(raw_stdout)
    if not sections or "TIME" not in sections:
        return None

    observed_at = sections.get("TIME", "").strip() or None
    gpu_ok = sections.get("GPU_OK", "").strip() == "1"
    apps_ok = sections.get("APPS_OK", "").strip() == "1"

    nvidia_gpu_csv = sections.get("GPU", "") if gpu_ok else None
    if nvidia_gpu_csv is not None and not nvidia_gpu_csv.strip():
        nvidia_gpu_csv = None

    gpu_used_mib = 0.0
    if nvidia_gpu_csv:
        try:
            row = next(csv.reader([nvidia_gpu_csv.splitlines()[0].strip()]))
            if len(row) >= 3:
                gpu_used_mib = max(0.0, float(row[2].strip()))
        except Exception:
            gpu_used_mib = 0.0

    pmon_map = _parse_pmon_types(sections.get("PMON", ""))

    # WDDM per-PID dedicated GPU memory fallback (privacy-minimal: pid,mib only).
    # Sanity-clamped to (0, gpu_used_mib] to reject occasional WDDM counter wraparound.
    wddm_pid_mib: dict[int, float] = {}
    for raw_line in sections.get("GPU_PROC_MEM", "").splitlines():
        line = raw_line.strip()
        if not line or "," not in line:
            continue
        p_str, m_str = line.split(",", 1)
        if not p_str.strip().isdigit():
            continue
        try:
            mib = float(m_str.strip())
        except ValueError:
            continue
        if mib > 0.0 and (gpu_used_mib <= 0.0 or mib <= gpu_used_mib * 1.05):
            wddm_pid_mib[int(p_str.strip())] = mib

    compute_rows: list[str] = []
    compute_vram_mib = 0.0
    non_shell_desktop_active = False

    raw_apps = sections.get("APPS", "") if apps_ok else None
    if raw_apps is not None:
        for raw_line in raw_apps.splitlines():
            line = raw_line.strip()
            if not line or line.lower().startswith("no running processes found"):
                continue
            try:
                row = next(csv.reader([line]))
            except Exception:
                continue
            if len(row) < 3 or not row[0].strip().isdigit():
                continue
            pid = int(row[0].strip())
            proc_path = row[1].strip()
            exe_name = proc_path.replace("\\", "/").rsplit("/", 1)[-1].lower()
            vram_token = row[2].strip()
            vram_val: float | None = None
            if vram_token and vram_token.upper() not in {"[N/A]", "N/A", "NOT SUPPORTED"}:
                try:
                    vram_val = float(vram_token)
                except ValueError:
                    vram_val = None

            ptype, sm_pct, mem_pct = pmon_map.get(pid, ("", 0, 0))
            is_compute = (
                (vram_val is not None and vram_val > 0.0)
                or ptype == "C"
                or exe_name in _WINDOWS_COMPUTE_EXECUTABLES
            )
            if is_compute:
                effective_vram = vram_val
                if effective_vram is None or effective_vram <= 0.0:
                    wddm_vram = wddm_pid_mib.get(pid)
                    if wddm_vram is not None and wddm_vram > 0.0:
                        effective_vram = wddm_vram
                if effective_vram is not None and effective_vram > 0.0:
                    compute_rows.append(f"{pid}, {proc_path}, {effective_vram:.1f}")
                    compute_vram_mib += effective_vram
                else:
                    compute_rows.append(line)
            else:
                if exe_name not in _WINDOWS_SHELL_EXECUTABLES and (
                    sm_pct >= 5 or mem_pct >= 5
                ):
                    non_shell_desktop_active = True

    desktop_vram_mib = max(0.0, gpu_used_mib - compute_vram_mib)
    desktop_gpu_processes: list[dict[str, object]] = []
    if desktop_vram_mib > 0.0:
        # Privacy-minimal desktop attribution (never leaks personal app names).
        if non_shell_desktop_active:
            desktop_gpu_processes.append(
                {"name": "desktop_interactive_session", "vram_mib": round(desktop_vram_mib, 1)}
            )
        else:
            desktop_gpu_processes.append(
                {"name": "dwm.exe", "vram_mib": round(desktop_vram_mib, 1)}
            )

    # Normalize Windows disk JSON key (`FreeSpace` -> `Free` expected by parser)
    windows_disk_json: str | None = None
    raw_disk = sections.get("DISK", "").strip()
    if raw_disk:
        try:
            disk_obj = json.loads(raw_disk)
            if isinstance(disk_obj, dict):
                if "Free" not in disk_obj and "FreeSpace" in disk_obj:
                    disk_obj["Free"] = disk_obj["FreeSpace"]
                windows_disk_json = json.dumps(disk_obj)
        except json.JSONDecodeError:
            windows_disk_json = raw_disk

    windows_memory_json = sections.get("MEM", "").strip() or None
    ollama_ps_json = sections.get("OLLAMA_PS", "").strip() or None
    ollama_tags_json = sections.get("OLLAMA_TAGS", "").strip() or None

    return DucasseRawPayload(
        observed_at=observed_at,
        nvidia_smi_gpu_csv=nvidia_gpu_csv,
        nvidia_smi_apps_csv="\n".join(compute_rows) if apps_ok else None,
        desktop_gpu_processes=desktop_gpu_processes,
        windows_memory_json=windows_memory_json,
        windows_disk_json=windows_disk_json,
        ollama_tags_json=ollama_tags_json,
        ollama_ps_json=ollama_ps_json,
        process_probe_ok=apps_ok,
        desktop_active_override=non_shell_desktop_active or (desktop_vram_mib >= 2560.0),
    )


# ---------------------------------------------------------------------------
# SSH execution helpers (existing host SSH only; NEVER for `machen`)
# ---------------------------------------------------------------------------

_FORBIDDEN_SSH_HOSTS = frozenset({"machen", "mac.media.lan"})


def _run_ssh_command(
    ssh_target: str,
    remote_args: Sequence[str],
    *,
    stdin_text: str | None = None,
    timeout_seconds: float = 8.0,
    ssh_binary: str = "/usr/bin/ssh",
) -> str | None:
    """Run a single read-only SSH command using existing host SSH credentials."""
    normalized = ssh_target.strip().lower().split("@")[-1]
    if normalized in _FORBIDDEN_SSH_HOSTS:
        raise RuntimeError(
            f"SSH probe is strictly prohibited for zero-SSH host {ssh_target!r}"
        )

    cmd = [
        ssh_binary if os.path.exists(ssh_binary) else "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"ConnectTimeout={max(2, min(int(timeout_seconds), 6))}",
        "-o",
        "ServerAliveInterval=3",
        "-o",
        "ServerAliveCountMax=1",
        ssh_target,
        *remote_args,
    ]
    proc = subprocess.run(
        cmd,
        input=stdin_text,
        text=True,
        capture_output=True,
        timeout=timeout_seconds,
        check=False,
    )
    if proc.returncode != 0 and not proc.stdout.strip():
        return None
    return proc.stdout


class SparkSshProbe:
    """Callable read-only live probe for `dyad` or `monad` over existing SSH."""

    def __init__(
        self,
        ssh_target: str,
        *,
        timeout_seconds: float = 8.0,
        ssh_binary: str = "/usr/bin/ssh",
    ) -> None:
        self._ssh_target = ssh_target
        self._timeout_seconds = timeout_seconds
        self._ssh_binary = ssh_binary

    def __call__(self) -> SparkRawPayload | None:
        stdout = _run_ssh_command(
            self._ssh_target,
            ["bash", "-s"],
            stdin_text=SPARK_READONLY_PROBE_SCRIPT,
            timeout_seconds=self._timeout_seconds,
            ssh_binary=self._ssh_binary,
        )
        if not stdout:
            return None
        return parse_spark_probe_output(stdout)


class DucasseWindowsSshProbe:
    """Callable read-only live probe for `ducasse` (native Windows RTX 4080)."""

    def __init__(
        self,
        ssh_target: str = "ducasse",
        *,
        timeout_seconds: float = 10.0,
        ssh_binary: str = "/usr/bin/ssh",
    ) -> None:
        self._ssh_target = ssh_target
        self._timeout_seconds = timeout_seconds
        self._ssh_binary = ssh_binary
        self._encoded_cmd = _encode_powershell_command(
            DUCASSE_READONLY_POWERSHELL_SCRIPT
        )

    def __call__(self) -> DucasseRawPayload | None:
        stdout = _run_ssh_command(
            self._ssh_target,
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-EncodedCommand",
                self._encoded_cmd,
            ],
            timeout_seconds=self._timeout_seconds,
            ssh_binary=self._ssh_binary,
        )
        if not stdout:
            return None
        return parse_ducasse_probe_output(stdout)


class MachenZeroSshProbe:
    """Strictly zero-SSH probe for `machen`.

    Never invokes SSH and never reads credentials. Without an explicitly
    authorized non-SSH readiness source, returns a fail-closed zero-SSH payload
    that `MachenTelemetryAdapter` keeps unschedulable (`UNREACHABLE` or
    `LIVENESS_ONLY`).
    """

    def __init__(
        self,
        readiness_loader: Callable[[], MachenRawPayload | None] | None = None,
    ) -> None:
        self._readiness_loader = readiness_loader

    def __call__(self) -> MachenRawPayload:
        if self._readiness_loader is not None:
            loaded = self._readiness_loader()
            if loaded is not None:
                if loaded.ssh_probe_attempted:
                    raise RuntimeError("SSH probe attempted on zero-SSH host machen")
                return loaded
        return MachenRawPayload(
            observed_at=datetime.now(timezone.utc),
            reach_liveness_ok=False,
            reach_version=None,
            readiness_payload_json=None,
            ssh_probe_attempted=False,
        )


class MachenHttpReadinessLoader:
    """Strictly zero-SSH HTTP readiness loader for `machen` over Tailscale.

    Performs a bounded read-only GET against the privacy-minimal `macos_readiness_v1`
    endpoint (e.g. `http://machen:8099/readiness` or `$MACHEN_READINESS_URL`). Fails closed (`None`)
    on timeout or network error and never invokes SSH.
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        timeout_seconds: float = 2.5,
    ) -> None:
        import os

        self.url = url or os.environ.get("MACHEN_READINESS_URL", "http://machen:8099/readiness")
        self.timeout_seconds = timeout_seconds

    def __call__(self) -> MachenRawPayload | None:
        import urllib.request

        try:
            req = urllib.request.Request(self.url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                if getattr(resp, "status", 200) != 200:
                    return None
                raw_json = resp.read().decode("utf-8", "replace")
            return MachenRawPayload(
                observed_at=datetime.now(timezone.utc),
                reach_liveness_ok=True,
                reach_version=None,
                readiness_payload_json=raw_json,
                ssh_probe_attempted=False,
            )
        except Exception:
            return None


def build_live_fleet_collector(
    *,
    host_ids: Iterable[str] | None = None,
    ssh_binary: str = "/usr/bin/ssh",
    machen_readiness_loader: Callable[[], MachenRawPayload | None] | None = None,
    machen_readiness_url: str | None = None,
) -> FleetTelemetryCollector:
    """Construct a `FleetTelemetryCollector` wired to live read-only host probes.

    Default host order prioritizes `dyad`, then `monad`, `ducasse`, `machen`.
    """
    profiles = default_fleet_profiles()
    requested = (
        tuple(DEFAULT_HOST_ORDER)
        if host_ids is None
        else tuple(h.strip().lower() for h in host_ids if h.strip())
    )
    adapters: list[HostTelemetryAdapter] = []
    for hid in requested:
        profile = profiles.get(hid)
        if profile is None:
            raise ValueError(f"Unknown fleet host_id: {hid!r}")
        if hid in ("dyad", "monad"):
            adapters.append(
                SparkTelemetryAdapter(
                    profile,
                    SparkSshProbe(
                        hid,
                        timeout_seconds=profile.timeout_seconds,
                        ssh_binary=ssh_binary,
                    ),
                )
            )
        elif hid == "ducasse":
            adapters.append(
                DucasseTelemetryAdapter(
                    profile,
                    DucasseWindowsSshProbe(
                        "ducasse",
                        timeout_seconds=profile.timeout_seconds,
                        ssh_binary=ssh_binary,
                    ),
                )
            )
        elif hid == "machen":
            loader = machen_readiness_loader
            if loader is None and machen_readiness_url:
                loader = MachenHttpReadinessLoader(url=machen_readiness_url)
            adapters.append(
                MachenTelemetryAdapter(
                    profile,
                    MachenZeroSshProbe(readiness_loader=loader),
                )
            )
    return FleetTelemetryCollector(adapters)
