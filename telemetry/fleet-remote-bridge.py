#!/usr/bin/env python3
"""Loopback Prometheus bridge for workstation / non-Linux fleet nodes (stdlib-only).

Polls a zero-SSH macOS readiness endpoint (MAC_READINESS_URL) and an optional
Windows/desktop Ollama endpoint (WIN_OLLAMA_PS_URL) and emits unified
fleet_host_* and fleet_workload_* Prometheus metrics.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

BIND_HOST = os.environ.get("BRIDGE_BIND_HOST", "127.0.0.1")
BIND_PORT = int(os.environ.get("BRIDGE_BIND_PORT", "9110"))
MAC_HOST_LABEL = os.environ.get("MAC_HOST_LABEL", "mac-m4max")
MAC_READINESS_URL = os.environ.get("MAC_READINESS_URL", "http://mac-m4max:8099/readiness")
WIN_HOST_LABEL = os.environ.get("WIN_HOST_LABEL", "win-4080")
WIN_OLLAMA_PS_URL = os.environ.get("WIN_OLLAMA_PS_URL", "http://win-4080:11434/api/ps")
CACHE_TTL = 5.0

_lock = threading.Lock()
_ts = 0.0
_cached = ""

MEDIA_RX = [
    (re.compile(r"ideogram|ideo46", re.I), "ideogram-4.6", "image", "mps"),
    (re.compile(r"mflux|flux", re.I), "flux", "image", "mlx"),
    (re.compile(r"qwen[-_]?image", re.I), "qwen-image", "image", "mlx"),
    (re.compile(r"ltx", re.I), "ltx-2.5", "video", "mps"),
    (re.compile(r"minimax|hailuo", re.I), "minimax-h3", "video", "mps"),
    (re.compile(r"comfy", re.I), "comfyui", "image", "comfyui"),
]


def _esc(val: str) -> str:
    return val.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _lbl(d: dict[str, str]) -> str:
    return "{" + ",".join(f'{k}="{_esc(str(v))}"' for k, v in d.items()) + "}"


def _fetch_json(url: str, timeout: float = 2.5) -> dict[str, Any] | None:
    if not url:
        return None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "fleet-remote-bridge/1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    return None


def collect() -> str:
    lines: list[str] = [
        "# HELP fleet_host_reachable Workstation/remote node reachability (1=up, 0=offline/asleep)",
        "# TYPE fleet_host_reachable gauge",
        "# HELP fleet_host_ready Workstation placement readiness gate (1=ready)",
        "# TYPE fleet_host_ready gauge",
        "# HELP fleet_host_ac_power Workstation AC power status (1=ac, 0=battery)",
        "# TYPE fleet_host_ac_power gauge",
        "# HELP fleet_host_on_home_lan Workstation home-LAN gate (1=home, 0=away)",
        "# TYPE fleet_host_on_home_lan gauge",
        "# HELP fleet_host_on_call Workstation active call gate (1=on_call, 0=free)",
        "# TYPE fleet_host_on_call gauge",
        "# HELP fleet_host_memory_total_bytes Total memory in bytes",
        "# TYPE fleet_host_memory_total_bytes gauge",
        "# HELP fleet_host_memory_available_bytes Available memory in bytes",
        "# TYPE fleet_host_memory_available_bytes gauge",
        "# HELP fleet_host_memory_used_bytes Used memory in bytes",
        "# TYPE fleet_host_memory_used_bytes gauge",
        "# HELP fleet_host_disk_free_bytes Free disk space in bytes",
        "# TYPE fleet_host_disk_free_bytes gauge",
        "# HELP fleet_workload_active Active GPU/LLM/image/video workload (1=active)",
        "# TYPE fleet_workload_active gauge",
        "# HELP fleet_workload_memory_rss_bytes Live RSS memory in bytes",
        "# TYPE fleet_workload_memory_rss_bytes gauge",
        "# HELP fleet_workload_vram_bytes Live VRAM/unified allocation in bytes",
        "# TYPE fleet_workload_vram_bytes gauge",
    ]

    m = _fetch_json(MAC_READINESS_URL)
    if m is None:
        lines.append(f"fleet_host_reachable{_lbl({'host': MAC_HOST_LABEL, 'arch': 'apple-silicon'})} 0")
        lines.append(f"fleet_host_ready{_lbl({'host': MAC_HOST_LABEL, 'arch': 'apple-silicon'})} 0")
    else:
        lines.append(f"fleet_host_reachable{_lbl({'host': MAC_HOST_LABEL, 'arch': 'apple-silicon'})} 1")
        ac = 1 if str(m.get("power_source", "")).lower() == "ac" else 0
        on_home = 1 if m.get("on_home_lan", True) else 0
        on_call = 1 if m.get("on_call", False) else 0
        pressure_ok = str(m.get("memory_pressure", "normal")).lower() == "normal"
        ready = 1 if (ac and on_home and not on_call and pressure_ok) else 0
        lines.append(f"fleet_host_ready{_lbl({'host': MAC_HOST_LABEL, 'arch': 'apple-silicon'})} {ready}")
        lines.append(f"fleet_host_ac_power{_lbl({'host': MAC_HOST_LABEL, 'arch': 'apple-silicon'})} {ac}")
        lines.append(f"fleet_host_on_home_lan{_lbl({'host': MAC_HOST_LABEL, 'arch': 'apple-silicon'})} {on_home}")
        lines.append(f"fleet_host_on_call{_lbl({'host': MAC_HOST_LABEL, 'arch': 'apple-silicon'})} {on_call}")

        tot_b = int(float(m.get("total_memory_gib", 128.0)) * (1024 ** 3))
        avail_b = int(float(m.get("mem_available_gib", 0.0)) * (1024 ** 3))
        used_b = max(0, tot_b - avail_b)
        lines.append(f"fleet_host_memory_total_bytes{_lbl({'host': MAC_HOST_LABEL, 'arch': 'apple-silicon'})} {tot_b}")
        lines.append(f"fleet_host_memory_available_bytes{_lbl({'host': MAC_HOST_LABEL, 'arch': 'apple-silicon'})} {avail_b}")
        lines.append(f"fleet_host_memory_used_bytes{_lbl({'host': MAC_HOST_LABEL, 'arch': 'apple-silicon'})} {used_b}")
        if "disk_free_gib" in m:
            lines.append(f"fleet_host_disk_free_bytes{_lbl({'host': MAC_HOST_LABEL, 'mount': '/'})} {int(float(m['disk_free_gib']) * (1024 ** 3))}")

        warm = m.get("mlx_warm_models") or []
        per_model_mem = m.get("mlx_model_memory_gib") or {}
        for model in warm:
            lbl = _lbl({"host": MAC_HOST_LABEL, "workload": str(model), "kind": "llm", "runtime": "omlx", "unit": "omlx"})
            lines.append(f"fleet_workload_active{lbl} 1")
            if str(model) in per_model_mem:
                mb = int(float(per_model_mem[str(model)]) * (1024 ** 3))
                lines.append(f"fleet_workload_vram_bytes{lbl} {mb}")

        for proc in (m.get("gpu_processes") or []):
            pname = str(proc.get("name", proc.get("command", "gpu-proc")))
            rss_b = int(float(proc.get("memory_gib", 0.0)) * (1024 ** 3))
            w_name, w_kind, w_rt = pname, "other", "metal"
            for rx, wn, wk, wr in MEDIA_RX:
                if rx.search(pname):
                    w_name, w_kind, w_rt = wn, wk, wr
                    break
            lbl = _lbl({"host": MAC_HOST_LABEL, "workload": w_name, "kind": w_kind, "runtime": w_rt, "unit": pname})
            lines.append(f"fleet_workload_active{lbl} 1")
            lines.append(f"fleet_workload_memory_rss_bytes{lbl} {rss_b}")

    d = _fetch_json(WIN_OLLAMA_PS_URL)
    if d is None:
        lines.append(f"fleet_host_reachable{_lbl({'host': WIN_HOST_LABEL, 'arch': 'discrete-gpu'})} 0")
    else:
        lines.append(f"fleet_host_reachable{_lbl({'host': WIN_HOST_LABEL, 'arch': 'discrete-gpu'})} 1")
        for mod in (d.get("models") or []):
            mname = str(mod.get("name", "ollama-model"))
            vram_b = int(mod.get("size_vram", mod.get("size", 0)))
            lbl = _lbl({"host": WIN_HOST_LABEL, "workload": mname, "kind": "llm", "runtime": "ollama", "unit": "ollama"})
            lines.append(f"fleet_workload_active{lbl} 1")
            lines.append(f"fleet_workload_vram_bytes{lbl} {vram_b}")

    return "\n".join(lines) + "\n"


def get_cached() -> str:
    global _ts, _cached
    now = time.monotonic()
    with _lock:
        if now - _ts >= CACHE_TTL or not _cached:
            _cached = collect()
            _ts = now
        return _cached


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path.startswith("/metrics"):
            body = get_cached().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


if __name__ == "__main__":
    ThreadingHTTPServer((BIND_HOST, BIND_PORT), Handler).serve_forever()
