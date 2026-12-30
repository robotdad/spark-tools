"""GPU Fleet Dashboard — live Staged / Warm / Active inventory, holds, and usage history.

Stdlib-only HTTP server intended to bind strictly to 127.0.0.1:8450 on the control plane
behind Frontdoor SSO + Caddy, linking into Grafana for detailed time-series graphs.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sqlite3
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

DEFAULT_PROMETHEUS_URL = os.environ.get("FLEET_PROMETHEUS_URL", "http://127.0.0.1:9090")
DEFAULT_MACHEN_READINESS_URL = os.environ.get("MACHEN_READINESS_URL", "http://machen:8099/readiness")
DEFAULT_DUCASSE_READINESS_URL = os.environ.get("DUCASSE_READINESS_URL", "http://ducasse:8099/readiness")
DEFAULT_GRAFANA_BASE = os.environ.get("FLEET_GRAFANA_BASE_URL", "http://localhost:8449")

GRAFANA_FLEET_OVERVIEW_PATH = "/d/fleet-overview-media/0079b50"
GRAFANA_VLLM_FLEET_PATH = "/d/spark-vllm-fleet/dgx-spark-vllm-fleet"

# Verified fleet topology and on-disk staged workloads (dynamically pruned when Warm or Active)
HOST_METADATA: dict[str, dict[str, Any]] = {
    "dyad": {
        "display_name": "dyad",
        "role": "24/7 LLM Anchor",
        "hardware": "DGX Spark GB10 · 128 GiB Unified",
        "arch": "spark-gb10",
        "broker_cap_gib": 115.0,
        "grafana_path": GRAFANA_VLLM_FLEET_PATH,
        "staged": [
            {"id": "qwen4-35b", "kind": "llm", "runtime": "vllm", "priority": "P0.5"},
            {"id": "inkling-2-mini", "kind": "llm", "runtime": "vllm", "priority": "P0.5"},
            {"id": "inframe", "kind": "backfill", "runtime": "onnx", "priority": "P3", "note": "co-resident while vLLM idle (≥16 GiB)"},
        ],
    },
    "monad": {
        "display_name": "monad",
        "role": "Flex Media + Backfill",
        "hardware": "DGX Spark GB10 · 128 GiB Unified",
        "arch": "spark-gb10",
        "broker_cap_gib": 115.0,
        "grafana_path": GRAFANA_FLEET_OVERVIEW_PATH,
        "staged": [
            {"id": "ideogram-4.6", "kind": "image", "runtime": "ideogram4", "priority": "P1"},
            {"id": "ltx-2.5", "kind": "video", "runtime": "diffusers", "priority": "P1"},
            {"id": "minimax-h3", "kind": "video", "runtime": "diffusers", "priority": "P1"},
            {"id": "comfyui", "kind": "image", "runtime": "comfyui", "priority": "P1"},
            {"id": "inframe", "kind": "backfill", "runtime": "onnx", "priority": "P3"},
        ],
    },
    "machen": {
        "display_name": "machen",
        "role": "Interactive M4 Max (Capped)",
        "hardware": "Apple M4 Max · 128 GiB Unified (64 GiB Cap)",
        "arch": "apple-m4-max",
        "broker_cap_gib": 64.0,
        "grafana_path": GRAFANA_FLEET_OVERVIEW_PATH,
        "staged": [
            {"id": "qwen-image-lightning-8", "kind": "image", "runtime": "mlx", "priority": "P1"},
        ],
    },
    "ducasse": {
        "display_name": "ducasse",
        "role": "Primary Desktop Workstation",
        "hardware": "Windows · RTX 4080 (16 GiB VRAM)",
        "arch": "rtx-4080",
        "broker_cap_gib": 14.0,
        "grafana_path": GRAFANA_FLEET_OVERVIEW_PATH,
        "staged": [
            {"id": "inframe", "kind": "backfill", "runtime": "onnx", "priority": "P3", "note": "idle-gated (10m user idle + <15% GPU)"},
        ],
    },
}

HOST_ORDER = ("dyad", "monad", "machen", "ducasse")


def _http_get_json(url: str, timeout: float = 2.0) -> dict[str, Any] | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "gpu-fleet-dashboard/1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    return None


def _prom_query(prom_url: str, query: str, fetcher: Callable[[str, float], dict[str, Any] | None] = _http_get_json) -> list[dict[str, Any]]:
    encoded = urllib.parse.urlencode({"query": query})
    url = f"{prom_url.rstrip('/')}/api/v1/query?{encoded}"
    payload = fetcher(url, 2.5)
    if not payload or payload.get("status") != "success":
        return []
    return list((payload.get("data") or {}).get("result") or [])


def _read_sqlite_state(db_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "active_holds": [],
        "recent_holds": [],
        "profiles": [],
        "samples_count": 0,
    }
    if not db_path.is_file():
        return out
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
        con.row_factory = sqlite3.Row
        try:
            try:
                rows = con.execute(
                    """
                    SELECT hold_id, host_id, principal, state, reason, ttl_seconds,
                           created_at, expires_at, released_at, release_reason, marker_state
                    FROM preemption_holds
                    ORDER BY created_at DESC
                    LIMIT 20
                    """
                ).fetchall()
                for r in rows:
                    item = dict(r)
                    out["recent_holds"].append(item)
                    if item.get("state") == "active":
                        out["active_holds"].append(item)
            except Exception:
                pass

            try:
                profs = con.execute(
                    """
                    SELECT workload_id, host_arch, workload_kind, compute_class,
                           seed_peak_gib, observed_idle_gib, observed_peak_gib,
                           p95_peak_gib, median_startup_seconds, median_tokens_per_sec,
                           sample_count, last_observed_at
                    FROM workload_profiles
                    ORDER BY workload_kind, workload_id, host_arch
                    """
                ).fetchall()
                out["profiles"] = [dict(r) for r in profs]
            except Exception:
                pass

            try:
                cnt = con.execute("SELECT count(*) FROM workload_samples").fetchone()
                out["samples_count"] = int(cnt[0]) if cnt else 0
            except Exception:
                pass
        finally:
            con.close()
    except Exception:
        pass
    return out


def _read_media_benchmarks(log_path: Path, limit: int = 50) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    except Exception:
        return []
    rows.reverse()
    return rows[:limit]


def _fval(sample: dict[str, Any]) -> float:
    try:
        return float((sample.get("value") or [0, "0"])[1])
    except Exception:
        return 0.0


def _gib(num_bytes: float | None) -> float | None:
    if num_bytes is None or num_bytes <= 0:
        return None
    return round(num_bytes / (1024 ** 3), 2)


def collect_fleet_snapshot(
    *,
    db_path: Path,
    media_log_path: Path,
    prometheus_url: str = DEFAULT_PROMETHEUS_URL,
    machen_readiness_url: str = DEFAULT_MACHEN_READINESS_URL,
    ducasse_readiness_url: str = DEFAULT_DUCASSE_READINESS_URL,
    grafana_base_url: str = DEFAULT_GRAFANA_BASE,
    fetcher: Callable[[str, float], dict[str, Any] | None] = _http_get_json,
) -> dict[str, Any]:
    now_iso = datetime.now(timezone.utc).isoformat()

    # 1. Pull core live metrics from Prometheus
    q_host_reach = _prom_query(prometheus_url, "fleet_host_reachable", fetcher)
    q_host_ready = _prom_query(prometheus_url, "fleet_host_ready", fetcher)
    q_host_ac = _prom_query(prometheus_url, "fleet_host_ac_power", fetcher)
    q_host_lan = _prom_query(prometheus_url, "fleet_host_on_home_lan", fetcher)
    q_host_call = _prom_query(prometheus_url, "fleet_host_on_call", fetcher)

    q_mem_tot = _prom_query(prometheus_url, "fleet_host_memory_total_bytes", fetcher)
    q_mem_used = _prom_query(prometheus_url, "fleet_host_memory_used_bytes", fetcher)
    q_mem_avail = _prom_query(prometheus_url, "fleet_host_memory_available_bytes", fetcher)
    q_disk_free = _prom_query(prometheus_url, "fleet_host_disk_free_bytes", fetcher)

    q_gpu_util = _prom_query(prometheus_url, "fleet_gpu_utilization_percent", fetcher)
    q_gpu_temp = _prom_query(prometheus_url, "fleet_gpu_temperature_celsius", fetcher)
    q_gpu_power = _prom_query(prometheus_url, "fleet_gpu_power_watts", fetcher)

    q_wk_active = _prom_query(prometheus_url, "fleet_workload_active", fetcher)
    q_wk_rss = _prom_query(prometheus_url, "fleet_workload_memory_rss_bytes", fetcher)
    q_wk_vram = _prom_query(prometheus_url, "fleet_workload_vram_bytes", fetcher)
    q_wk_peak = _prom_query(prometheus_url, "fleet_workload_memory_peak_bytes", fetcher)

    # vLLM live activity (distinguish Warm idle vs Active serving)
    q_vllm_running = _prom_query(prometheus_url, "vllm:num_requests_running", fetcher)
    q_vllm_waiting = _prom_query(prometheus_url, "vllm:num_requests_waiting", fetcher)
    q_vllm_reqs_total = _prom_query(prometheus_url, "vllm:request_success_total", fetcher)
    q_vllm_gen_tokens = _prom_query(prometheus_url, "vllm:generation_tokens_total", fetcher)

    # 1h & 24h utilization & duty-cycle rollups
    q_gpu_avg_1h = _prom_query(prometheus_url, "avg_over_time(fleet_gpu_utilization_percent[1h])", fetcher)
    q_gpu_max_1h = _prom_query(prometheus_url, "max_over_time(fleet_gpu_utilization_percent[1h])", fetcher)
    q_gpu_avg_24h = _prom_query(prometheus_url, "avg_over_time(fleet_gpu_utilization_percent[24h])", fetcher)
    q_gpu_max_24h = _prom_query(prometheus_url, "max_over_time(fleet_gpu_utilization_percent[24h])", fetcher)
    q_mem_max_24h = _prom_query(prometheus_url, "max_over_time(fleet_host_memory_used_bytes[24h])", fetcher)
    q_wk_duty_24h = _prom_query(prometheus_url, "avg_over_time(fleet_workload_active[24h])", fetcher)
    q_media_runs_total = _prom_query(prometheus_url, "fleet_media_runs_total", fetcher)

    # 2. Live workstation readiness (:8099/readiness for machen & ducasse)
    machen_live = fetcher(machen_readiness_url, 1.5)
    ducasse_live = fetcher(ducasse_readiness_url, 1.5)

    # 3. Broker SQLite + durable media benchmark ledger
    sqlite_state = _read_sqlite_state(db_path)
    media_runs = _read_media_benchmarks(media_log_path, limit=50)

    # Index Prometheus series by host
    def _by_host(series: list[dict[str, Any]]) -> dict[str, float]:
        res: dict[str, float] = {}
        for s in series:
            h = str((s.get("metric") or {}).get("host") or "").strip().lower()
            if h:
                res[h] = _fval(s)
        return res

    reach_map = _by_host(q_host_reach)
    ready_map = _by_host(q_host_ready)
    ac_map = _by_host(q_host_ac)
    lan_map = _by_host(q_host_lan)
    call_map = _by_host(q_host_call)
    mem_tot_map = _by_host(q_mem_tot)
    mem_used_map = _by_host(q_mem_used)
    mem_avail_map = _by_host(q_mem_avail)
    disk_free_map = _by_host(q_disk_free)
    gpu_util_map = _by_host(q_gpu_util)
    gpu_temp_map = _by_host(q_gpu_temp)
    gpu_power_map = _by_host(q_gpu_power)

    gpu_avg_1h = _by_host(q_gpu_avg_1h)
    gpu_max_1h = _by_host(q_gpu_max_1h)
    gpu_avg_24h = _by_host(q_gpu_avg_24h)
    gpu_max_24h = _by_host(q_gpu_max_24h)
    mem_max_24h = _by_host(q_mem_max_24h)

    # Index vLLM stats by (host, model)
    vllm_running: dict[tuple[str, str], float] = {}
    vllm_waiting: dict[tuple[str, str], float] = {}
    vllm_reqs: dict[tuple[str, str], float] = {}
    vllm_tokens: dict[tuple[str, str], float] = {}
    for s in q_vllm_running:
        m = s.get("metric") or {}
        vllm_running[(str(m.get("host", "")).lower(), str(m.get("model", "")))] = _fval(s)
    for s in q_vllm_waiting:
        m = s.get("metric") or {}
        vllm_waiting[(str(m.get("host", "")).lower(), str(m.get("model", "")))] = _fval(s)
    for s in q_vllm_reqs_total:
        m = s.get("metric") or {}
        k = (str(m.get("host", "")).lower(), str(m.get("model", "")))
        vllm_reqs[k] = vllm_reqs.get(k, 0.0) + _fval(s)
    for s in q_vllm_gen_tokens:
        m = s.get("metric") or {}
        k = (str(m.get("host", "")).lower(), str(m.get("model", "")))
        vllm_tokens[k] = vllm_tokens.get(k, 0.0) + _fval(s)

    # Index workload memory metrics by (host, workload, unit)
    wk_rss_map: dict[tuple[str, str, str], float] = {}
    wk_vram_map: dict[tuple[str, str, str], float] = {}
    wk_peak_map: dict[tuple[str, str, str], float] = {}
    for s in q_wk_rss:
        m = s.get("metric") or {}
        wk_rss_map[(str(m.get("host", "")).lower(), str(m.get("workload", "")), str(m.get("unit", "")))] = _fval(s)
    for s in q_wk_vram:
        m = s.get("metric") or {}
        wk_vram_map[(str(m.get("host", "")).lower(), str(m.get("workload", "")), str(m.get("unit", "")))] = _fval(s)
    for s in q_wk_peak:
        m = s.get("metric") or {}
        wk_peak_map[(str(m.get("host", "")).lower(), str(m.get("workload", "")), str(m.get("unit", "")))] = _fval(s)

    # Group live Prometheus workloads per host (deduping duplicate units for same workload)
    live_wk_by_host: dict[str, dict[str, dict[str, Any]]] = {h: {} for h in HOST_ORDER}
    for s in q_wk_active:
        if _fval(s) < 0.5:
            continue
        m = s.get("metric") or {}
        h = str(m.get("host", "")).lower()
        w = str(m.get("workload", "")).strip()
        kind = str(m.get("kind", "other"))
        runtime = str(m.get("runtime", "native"))
        unit = str(m.get("unit", ""))
        if h not in live_wk_by_host or not w:
            continue
        rss_b = wk_rss_map.get((h, w, unit), 0.0)
        vram_b = wk_vram_map.get((h, w, unit), 0.0)
        peak_b = wk_peak_map.get((h, w, unit), 0.0)
        prev = live_wk_by_host[h].get(w)
        if prev is None:
            live_wk_by_host[h][w] = {
                "id": w,
                "kind": kind,
                "runtime": runtime,
                "unit": unit,
                "rss_gib": _gib(rss_b),
                "vram_gib": _gib(vram_b),
                "peak_gib": _gib(max(peak_b, rss_b, vram_b)),
            }
        else:
            prev["rss_gib"] = round(max(prev["rss_gib"] or 0.0, _gib(rss_b) or 0.0), 2) or None
            prev["vram_gib"] = round(max(prev["vram_gib"] or 0.0, _gib(vram_b) or 0.0), 2) or None
            prev["peak_gib"] = round(max(prev["peak_gib"] or 0.0, _gib(max(peak_b, rss_b, vram_b)) or 0.0), 2) or None

    holds_by_host: dict[str, list[dict[str, Any]]] = {h: [] for h in HOST_ORDER}
    for hold in sqlite_state["active_holds"]:
        hh = str(hold.get("host_id") or "").lower()
        if hh in holds_by_host:
            holds_by_host[hh].append(hold)

    # Build rich per-host cards with Active / Warm / Staged lanes
    hosts_out: list[dict[str, Any]] = []
    total_fleet_mem_gib = 0.0
    total_fleet_used_gib = 0.0
    online_hosts = 0
    active_count = 0
    warm_count = 0

    for h in HOST_ORDER:
        meta = HOST_METADATA[h]
        reachable = bool(reach_map.get(h, 0.0) >= 0.5)
        if h == "machen" and machen_live is not None:
            reachable = True
        elif h == "ducasse" and ducasse_live is not None:
            reachable = True
        if reachable:
            online_hosts += 1

        # Ready semantics: Sparks are ready when reachable (unless overridden); machen uses readiness gate; ducasse uses ready_map
        if h in ("dyad", "monad"):
            ready = reachable
        elif h == "machen":
            ready = bool(machen_live.get("ready_for_fleet")) if machen_live else bool(ready_map.get(h, 0.0) >= 0.5)
        elif h == "ducasse":
            ready = bool(ducasse_live.get("ready_for_fleet")) if ducasse_live else bool(ready_map.get(h, 0.0) >= 0.5)
        else:
            ready = bool(ready_map.get(h, 0.0) >= 0.5)

        mem_tot_gib = _gib(mem_tot_map.get(h))
        mem_used_gib = _gib(mem_used_map.get(h))
        mem_avail_gib = _gib(mem_avail_map.get(h))
        if h == "machen" and machen_live:
            mem_tot_gib = round(float(machen_live.get("total_memory_gib", 128.0)), 2)
            mem_avail_gib = round(float(machen_live.get("mem_available_gib", 0.0)), 2)
            mem_used_gib = round(max(0.0, mem_tot_gib - mem_avail_gib), 2)
        elif h == "ducasse" and ducasse_live:
            mem_tot_gib = round(float(ducasse_live.get("vram_total_gib", ducasse_live.get("total_memory_gib", 16.0))), 2)
            mem_avail_gib = round(float(ducasse_live.get("vram_free_gib", ducasse_live.get("mem_available_gib", 0.0))), 2)
            mem_used_gib = round(float(ducasse_live.get("vram_used_gib", max(0.0, mem_tot_gib - mem_avail_gib))), 2)
        if mem_tot_gib:
            total_fleet_mem_gib += mem_tot_gib
        if mem_used_gib:
            total_fleet_used_gib += mem_used_gib

        active_items: list[dict[str, Any]] = []
        warm_items: list[dict[str, Any]] = []
        staged_items: list[dict[str, Any]] = []
        present_ids: set[str] = set()

        # Classify live Prometheus workloads into ACTIVE vs WARM
        for w_id, info in sorted(live_wk_by_host[h].items()):
            present_ids.add(w_id)
            kind = info["kind"]
            runtime = info["runtime"]
            item = dict(info)
            if kind == "llm":
                if runtime == "vllm":
                    running = int(vllm_running.get((h, w_id), 0.0))
                    waiting = int(vllm_waiting.get((h, w_id), 0.0))
                    item["priority"] = "P0.5"
                    item["requests_running"] = running
                    item["requests_waiting"] = waiting
                    item["requests_total"] = int(vllm_reqs.get((h, w_id), 0.0))
                    item["tokens_generated"] = int(vllm_tokens.get((h, w_id), 0.0))
                    if running > 0 or waiting > 0:
                        item["state"] = "active"
                        active_items.append(item)
                    else:
                        item["state"] = "warm"
                        warm_items.append(item)
                elif runtime == "omlx":
                    omlx_act = int((machen_live or {}).get("omlx_active_requests", 0) or 0)
                    omlx_wait = int((machen_live or {}).get("omlx_waiting_requests", 0) or 0)
                    details = ((machen_live or {}).get("omlx_loaded_details") or {}).get(w_id) or {}
                    if "estimated_gib" in details and not item.get("vram_gib"):
                        item["vram_gib"] = round(float(details["estimated_gib"]), 2)
                    item["priority"] = "P1"
                    item["requests_running"] = omlx_act
                    item["requests_waiting"] = omlx_wait
                    if omlx_act > 0 or omlx_wait > 0:
                        item["state"] = "active"
                        active_items.append(item)
                    else:
                        item["state"] = "warm"
                        warm_items.append(item)
                else:
                    item["priority"] = "P1"
                    item["state"] = "warm"
                    warm_items.append(item)
            elif kind == "backfill":
                item["priority"] = "P3"
                item["state"] = "active"
                active_items.append(item)
            else:
                item["priority"] = "P1"
                item["state"] = "active"
                active_items.append(item)

        # Populate STAGED from live cached models (machen) + curated host catalog
        if h == "machen" and machen_live:
            for cached_model in (machen_live.get("mlx_cached_models") or []):
                cm = str(cached_model)
                if cm not in present_ids:
                    present_ids.add(cm)
                    staged_items.append({"id": cm, "kind": "llm", "runtime": "omlx", "priority": "P1", "state": "staged"})

        for st in meta["staged"]:
            if st["id"] not in present_ids:
                present_ids.add(st["id"])
                s_copy = dict(st)
                s_copy["state"] = "staged"
                staged_items.append(s_copy)

        active_count += len(active_items)
        warm_count += len(warm_items)

        gates: dict[str, Any] = {}
        if h == "machen":
            gates["ac_power"] = (str((machen_live or {}).get("power_source", "")).lower() == "ac") if machen_live else bool(ac_map.get(h, 0.0) >= 0.5)
            gates["on_home_lan"] = bool((machen_live or {}).get("on_home_lan", True)) if machen_live else bool(lan_map.get(h, 0.0) >= 0.5)
            gates["on_call"] = bool((machen_live or {}).get("on_call", False)) if machen_live else bool(call_map.get(h, 0.0) >= 0.5)
            gates["memory_pressure"] = str((machen_live or {}).get("memory_pressure", "normal")) if machen_live else "unknown"
            gates["omlx_used_gib"] = round(float((machen_live or {}).get("omlx_memory_used_gib", 0.0)), 2) if machen_live else None
        elif h == "ducasse":
            if ducasse_live:
                gates["ac_power"] = True
                gates["on_home_lan"] = bool(ducasse_live.get("on_home_lan", True))
                gates["user_idle_seconds"] = ducasse_live.get("user_idle_seconds")
                gates["ready_reason"] = str(ducasse_live.get("ready_reason", ""))
                gates["system_ram_available_gib"] = ducasse_live.get("system_ram_available_gib")
                gates["system_ram_total_gib"] = ducasse_live.get("system_ram_total_gib")
                reason = gates["ready_reason"]
                ram_s = (
                    f"System RAM {gates['system_ram_available_gib']} / {gates['system_ram_total_gib']} GiB free"
                    if gates.get("system_ram_total_gib")
                    else ""
                )
                gates["note"] = (
                    f"LAN :8099/readiness · {reason}" + (f" · {ram_s}" if ram_s else "")
                    if reason and reason != "ready"
                    else (f"LAN :8099/readiness · idle & ready" + (f" · {ram_s}" if ram_s else ""))
                )
            else:
                gates["note"] = "Unreachable on ducasse :8099/readiness" if not reachable else ""

        hosts_out.append(
            {
                "id": h,
                "display_name": meta["display_name"],
                "role": meta["role"],
                "hardware": meta["hardware"],
                "arch": meta["arch"],
                "reachable": reachable,
                "ready": ready,
                "broker_cap_gib": meta["broker_cap_gib"],
                "memory_total_gib": mem_tot_gib,
                "memory_used_gib": mem_used_gib,
                "memory_available_gib": mem_avail_gib,
                "disk_free_gib": (
                    round(float(ducasse_live["disk_free_gib"]), 2)
                    if h == "ducasse" and ducasse_live and ducasse_live.get("disk_free_gib") is not None
                    else _gib(disk_free_map.get(h))
                ),
                "gpu_util_pct": (
                    round(float(ducasse_live["gpu_util_pct"]), 1)
                    if h == "ducasse" and ducasse_live and ducasse_live.get("gpu_util_pct") is not None
                    else (round(gpu_util_map[h], 1) if h in gpu_util_map else None)
                ),
                "gpu_temp_c": (
                    round(float(ducasse_live["gpu_temp_c"]), 1)
                    if h == "ducasse" and ducasse_live and ducasse_live.get("gpu_temp_c") is not None
                    else (round(gpu_temp_map[h], 1) if h in gpu_temp_map else None)
                ),
                "gpu_power_w": (
                    round(float(ducasse_live["gpu_power_w"]), 1)
                    if h == "ducasse" and ducasse_live and ducasse_live.get("gpu_power_w") is not None
                    else (round(gpu_power_map[h], 1) if h in gpu_power_map else None)
                ),
                "stats_1h": {
                    "gpu_avg_pct": round(gpu_avg_1h[h], 1) if h in gpu_avg_1h else None,
                    "gpu_max_pct": round(gpu_max_1h[h], 1) if h in gpu_max_1h else None,
                },
                "stats_24h": {
                    "gpu_avg_pct": round(gpu_avg_24h[h], 1) if h in gpu_avg_24h else None,
                    "gpu_max_pct": round(gpu_max_24h[h], 1) if h in gpu_max_24h else None,
                    "mem_max_gib": _gib(mem_max_24h.get(h)),
                },
                "gates": gates,
                "active_holds": holds_by_host[h],
                "workloads": {
                    "active": active_items,
                    "warm": warm_items,
                    "staged": staged_items,
                },
                "grafana_url": f"{grafana_base_url.rstrip('/')}{meta['grafana_path']}",
            }
        )

    # 24h workload duty-cycle rollups
    duty_rows: list[dict[str, Any]] = []
    seen_duty: set[tuple[str, str, str]] = set()
    for s in q_wk_duty_24h:
        m = s.get("metric") or {}
        h = str(m.get("host", "")).lower()
        w = str(m.get("workload", ""))
        kind = str(m.get("kind", "other"))
        if not h or not w or (h, w, kind) in seen_duty:
            continue
        seen_duty.add((h, w, kind))
        duty_rows.append(
            {
                "host": h,
                "workload": w,
                "kind": kind,
                "runtime": str(m.get("runtime", "")),
                "duty_24h_pct": round(min(100.0, _fval(s) * 100.0), 1),
            }
        )
    duty_rows.sort(key=lambda r: (-r["duty_24h_pct"], r["host"], r["workload"]))

    # vLLM cumulative usage summary
    vllm_usage: list[dict[str, Any]] = []
    all_vllm_keys = sorted(set(vllm_reqs.keys()) | set(vllm_tokens.keys()))
    for h, model in all_vllm_keys:
        vllm_usage.append(
            {
                "host": h,
                "model": model,
                "requests_running": int(vllm_running.get((h, model), 0.0)),
                "requests_total": int(vllm_reqs.get((h, model), 0.0)),
                "tokens_generated": int(vllm_tokens.get((h, model), 0.0)),
            }
        )

    media_counters: list[dict[str, Any]] = []
    for s in q_media_runs_total:
        m = s.get("metric") or {}
        media_counters.append(
            {
                "host": str(m.get("host", "")),
                "model": str(m.get("model", "")),
                "kind": str(m.get("kind", "")),
                "status": str(m.get("status", "")),
                "runs": int(_fval(s)),
            }
        )

    return {
        "schema_version": "gpu-broker.fleet-dashboard.v1",
        "observed_at": now_iso,
        "grafana": {
            "base_url": grafana_base_url.rstrip("/"),
            "fleet_overview_url": f"{grafana_base_url.rstrip('/')}{GRAFANA_FLEET_OVERVIEW_PATH}",
            "vllm_fleet_url": f"{grafana_base_url.rstrip('/')}{GRAFANA_VLLM_FLEET_PATH}",
        },
        "summary": {
            "hosts_total": len(HOST_ORDER),
            "hosts_online": online_hosts,
            "active_workloads": active_count,
            "warm_workloads": warm_count,
            "active_holds": len(sqlite_state["active_holds"]),
            "fleet_memory_total_gib": round(total_fleet_mem_gib, 1),
            "fleet_memory_used_gib": round(total_fleet_used_gib, 1),
            "recorded_media_runs": len(media_runs),
        },
        "hosts": hosts_out,
        "usage": {
            "vllm": vllm_usage,
            "duty_24h": duty_rows,
            "media_counters": media_counters,
        },
        "media_runs": media_runs,
        "profiles": sqlite_state["profiles"],
        "recent_holds": sqlite_state["recent_holds"],
    }


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>GPU Fleet Control Plane</title>
<style>
  :root {
    --bg: #0a0e16;
    --panel: #111827;
    --panel-2: #161f31;
    --border: #243047;
    --text: #e5ecf6;
    --muted: #8ea0bc;
    --green: #22c55e;
    --green-bg: rgba(34, 197, 94, 0.14);
    --amber: #f59e0b;
    --amber-bg: rgba(245, 158, 11, 0.14);
    --blue: #38bdf8;
    --blue-bg: rgba(56, 189, 248, 0.14);
    --red: #f43f5e;
    --red-bg: rgba(244, 63, 94, 0.16);
    --slate-bg: rgba(148, 163, 184, 0.12);
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 20px 24px 48px;
    background: var(--bg); color: var(--text);
    font-family: var(--sans); font-size: 14px; line-height: 1.45;
  }
  a { color: var(--blue); text-decoration: none; }
  a:hover { text-decoration: underline; }
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 18px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
  }
  .title-wrap h1 { margin: 0; font-size: 20px; font-weight: 650; letter-spacing: -0.01em; }
  .subtitle { color: var(--muted); font-size: 12.5px; margin-top: 2px; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .btn {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 7px 12px; border-radius: 7px; border: 1px solid var(--border);
    background: var(--panel); color: var(--text); font-size: 12.5px; font-weight: 500;
    cursor: pointer; text-decoration: none;
  }
  .btn:hover { background: var(--panel-2); text-decoration: none; }
  .btn-primary { border-color: rgba(56, 189, 248, 0.45); background: var(--blue-bg); color: #bae6fd; }
  .summary-strip {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px; margin-bottom: 18px;
  }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px;
  }
  .kpi-label { color: var(--muted); font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi-val { font-size: 22px; font-weight: 700; margin-top: 4px; font-family: var(--mono); }
  .kpi-sub { color: var(--muted); font-size: 11.5px; margin-top: 2px; }

  .hosts-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }
  .host-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; display: flex; flex-direction: column; gap: 12px;
  }
  .host-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; }
  .host-name { font-size: 17px; font-weight: 700; display: flex; align-items: center; gap: 8px; }
  .host-role { color: var(--muted); font-size: 12.5px; margin-top: 2px; }
  .badges { display: flex; flex-wrap: wrap; gap: 6px; justify-content: flex-end; }
  .badge {
    font-size: 11px; font-weight: 600; padding: 3px 8px; border-radius: 999px;
    border: 1px solid transparent; white-space: nowrap;
  }
  .b-green { background: var(--green-bg); color: #86efac; border-color: rgba(34,197,94,0.35); }
  .b-amber { background: var(--amber-bg); color: #fcd34d; border-color: rgba(245,158,11,0.35); }
  .b-red { background: var(--red-bg); color: #fda4af; border-color: rgba(244,63,94,0.4); }
  .b-slate { background: var(--slate-bg); color: #cbd5e1; border-color: rgba(148,163,184,0.28); }
  .b-blue { background: var(--blue-bg); color: #7dd3fc; border-color: rgba(56,189,248,0.35); }

  .metrics-row {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px;
    background: var(--panel-2); border-radius: 8px; padding: 9px 10px;
  }
  .m-cell .m-lbl { font-size: 10.5px; color: var(--muted); text-transform: uppercase; }
  .m-cell .m-num { font-family: var(--mono); font-size: 13.5px; font-weight: 600; margin-top: 2px; }

  .mem-bar-wrap { display: flex; flex-direction: column; gap: 4px; }
  .mem-bar-head { display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); font-family: var(--mono); }
  .mem-track { position: relative; height: 9px; background: #1e293b; border-radius: 999px; overflow: hidden; }
  .mem-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #0ea5e9, #38bdf8); transition: width 0.25s ease; }
  .mem-fill.high { background: linear-gradient(90deg, #f59e0b, #f97316); }
  .mem-cap-tick { position: absolute; top: 0; bottom: 0; width: 2px; background: #f43f5e; }

  .hold-banner {
    background: var(--red-bg); border: 1px solid rgba(244,63,94,0.45);
    border-radius: 8px; padding: 8px 10px; font-size: 12px; color: #fecdd3;
  }

  .lane { display: flex; flex-direction: column; gap: 6px; }
  .lane-title { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .pills { display: flex; flex-wrap: wrap; gap: 6px; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 9px; border-radius: 7px; font-size: 12px; font-family: var(--mono);
    border: 1px solid var(--border); background: var(--panel-2);
  }
  .pill.active { border-color: rgba(34,197,94,0.55); background: var(--green-bg); color: #dcfce7; }
  .pill.warm { border-color: rgba(245,158,11,0.45); background: var(--amber-bg); color: #fef3c7; }
  .pill.staged { border-color: rgba(148,163,184,0.28); background: var(--slate-bg); color: #cbd5e1; }
  .pill-meta { font-size: 10.5px; opacity: 0.8; }
  .empty-lane { color: var(--muted); font-size: 12px; font-style: italic; }

  .host-foot {
    display: flex; justify-content: space-between; align-items: center;
    padding-top: 8px; border-top: 1px solid var(--border); font-size: 12px; color: var(--muted);
  }

  .section {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; margin-bottom: 16px;
  }
  .section h2 { margin: 0 0 12px; font-size: 15px; font-weight: 650; display: flex; justify-content: space-between; align-items: center; }
  .two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }

  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid #1e293b; }
  th { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; font-weight: 600; }
  td.mono { font-family: var(--mono); }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; }
  .dot-g { background: var(--green); box-shadow: 0 0 8px var(--green); }
  .dot-r { background: var(--red); }
  .dot-a { background: var(--amber); }
</style>
</head>
<body>
  <div class="topbar">
    <div class="title-wrap">
      <h1>GPU Fleet Control Plane</h1>
      <div class="subtitle" id="observedAt">Loading live fleet telemetry...</div>
    </div>
    <div class="controls">
      <a class="btn btn-primary" id="linkFleetGrafana" href="#" target="_blank" rel="noopener">Grafana: Fleet Overview ↗</a>
      <a class="btn" id="linkVllmGrafana" href="#" target="_blank" rel="noopener">Grafana: vLLM Fleet ↗</a>
      <button class="btn" id="btnAuto" onclick="toggleAuto()">Auto: 5s</button>
      <button class="btn" onclick="refreshNow()">Refresh</button>
    </div>
  </div>

  <div class="summary-strip" id="summaryStrip"></div>
  <div class="hosts-grid" id="hostsGrid"></div>

  <div class="section">
    <h2>
      <span>Empirical Media &amp; Workload Runs</span>
      <span class="subtitle" id="mediaCount"></span>
    </h2>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr><th>Recorded (UTC)</th><th>Host</th><th>Workload</th><th>Kind</th><th>Status</th><th>Startup</th><th>Duration</th><th>Peak GiB</th><th>Notes</th></tr>
        </thead>
        <tbody id="mediaBody"></tbody>
      </table>
    </div>
  </div>

  <div class="two-col">
    <div class="section">
      <h2><span>24h Workload Presence &amp; vLLM Usage</span></h2>
      <div style="overflow-x:auto; margin-bottom:14px">
        <table>
          <thead><tr><th>Host</th><th>Workload</th><th>Kind</th><th>Runtime</th><th>24h Active</th></tr></thead>
          <tbody id="dutyBody"></tbody>
        </table>
      </div>
      <div style="overflow-x:auto">
        <table>
          <thead><tr><th>Host</th><th>LLM</th><th>Running</th><th>Requests</th><th>Gen Tokens</th></tr></thead>
          <tbody id="vllmBody"></tbody>
        </table>
      </div>
    </div>

    <div class="section">
      <h2><span>Broker Empirical Profiles &amp; Recent Holds</span></h2>
      <div style="overflow-x:auto; margin-bottom:14px">
        <table>
          <thead><tr><th>Workload</th><th>Arch</th><th>Samples</th><th>Peak GiB</th><th>p95 GiB</th><th>Startup</th></tr></thead>
          <tbody id="profilesBody"></tbody>
        </table>
      </div>
      <div style="overflow-x:auto">
        <table>
          <thead><tr><th>Host</th><th>State</th><th>Caller</th><th>Reason</th><th>Created (UTC)</th></tr></thead>
          <tbody id="holdsBody"></tbody>
        </table>
      </div>
    </div>
  </div>

<script>
let autoRefresh = true;
let timer = null;

function esc(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function fmtNum(v, suffix='') {
  return v == null ? '—' : `${v}${suffix}`;
}

function fmtTime(iso) {
  if (!iso) return '—';
  return String(iso).replace('T', ' ').replace(/\.\d+/, '').replace('+00:00', 'Z');
}

function renderPill(item, cls) {
  const parts = [];
  if (item.priority) parts.push(item.priority);
  if (item.kind) parts.push(item.kind);
  if (item.peak_gib || item.vram_gib) parts.push(`${item.vram_gib || item.peak_gib}G`);
  if (item.requests_running > 0) parts.push(`${item.requests_running} req`);
  if (item.note) parts.push(item.note);
  return `<span class="pill ${cls}"><strong>${esc(item.id)}</strong><span class="pill-meta">${esc(parts.join(' · '))}</span></span>`;
}

function render(data) {
  document.getElementById('observedAt').textContent =
    `Observed ${fmtTime(data.observed_at)} · Broker SQLite + Prometheus + Live Readiness`;
  document.getElementById('linkFleetGrafana').href = data.grafana.fleet_overview_url;
  document.getElementById('linkVllmGrafana').href = data.grafana.vllm_fleet_url;

  const s = data.summary;
  document.getElementById('summaryStrip').innerHTML = `
    <div class="kpi"><div class="kpi-label">Nodes Online</div><div class="kpi-val">${s.hosts_online} / ${s.hosts_total}</div><div class="kpi-sub">LAN + Tailscale telemetry</div></div>
    <div class="kpi"><div class="kpi-label">Active Now</div><div class="kpi-val" style="color:var(--green)">${s.active_workloads}</div><div class="kpi-sub">Executing / serving</div></div>
    <div class="kpi"><div class="kpi-label">Warm Resident</div><div class="kpi-val" style="color:var(--amber)">${s.warm_workloads}</div><div class="kpi-sub">0s cold start in RAM</div></div>
    <div class="kpi"><div class="kpi-label">Active Holds</div><div class="kpi-val" style="color:${s.active_holds ? 'var(--red)' : 'var(--text)'}">${s.active_holds}</div><div class="kpi-sub">Backfill preemption</div></div>
    <div class="kpi"><div class="kpi-label">Fleet Memory</div><div class="kpi-val">${s.fleet_memory_used_gib} / ${s.fleet_memory_total_gib}G</div><div class="kpi-sub">Observed hosts</div></div>
    <div class="kpi"><div class="kpi-label">Media Runs</div><div class="kpi-val">${s.recorded_media_runs}</div><div class="kpi-sub">Durable receipts</div></div>
  `;

  document.getElementById('hostsGrid').innerHTML = data.hosts.map(h => {
    const dotCls = h.reachable ? (h.ready ? 'dot-g' : 'dot-a') : 'dot-r';
    const badges = [];
    badges.push(h.reachable ? '<span class="badge b-green">ONLINE</span>' : '<span class="badge b-red">OFFLINE</span>');
    badges.push(h.ready ? '<span class="badge b-blue">READY</span>' : '<span class="badge b-amber">GATED</span>');
    if (h.gates && h.gates.ac_power === true) badges.push('<span class="badge b-slate">AC</span>');
    if (h.gates && h.gates.ac_power === false) badges.push('<span class="badge b-red">BATTERY</span>');
    if (h.gates && h.gates.on_home_lan === true) badges.push('<span class="badge b-slate">HOME LAN</span>');
    if (h.gates && h.gates.on_call === true) badges.push('<span class="badge b-red">ON CALL</span>');
    if (h.gates && typeof h.gates.user_idle_seconds === 'number') {
      const mins = Math.floor(h.gates.user_idle_seconds / 60);
      badges.push(mins >= 10
        ? `<span class="badge b-green">IDLE ${mins}m</span>`
        : `<span class="badge b-amber">ACTIVE (${Math.round(h.gates.user_idle_seconds)}s)</span>`);
    }

    const pct = (h.memory_total_gib && h.memory_used_gib != null)
      ? Math.min(100, Math.round((h.memory_used_gib / h.memory_total_gib) * 100))
      : 0;
    const capPct = (h.memory_total_gib && h.broker_cap_gib && h.broker_cap_gib < h.memory_total_gib)
      ? Math.round((h.broker_cap_gib / h.memory_total_gib) * 100)
      : null;

    const holdHtml = (h.active_holds || []).map(hold =>
      `<div class="hold-banner"><strong>PREEMPTION HOLD ACTIVE:</strong> ${esc(hold.reason)} · caller=${esc(hold.principal)} · expires ${esc(fmtTime(hold.expires_at))}</div>`
    ).join('');

    const actHtml = h.workloads.active.length
      ? h.workloads.active.map(x => renderPill(x, 'active')).join('')
      : '<span class="empty-lane">None running right now</span>';
    const warmHtml = h.workloads.warm.length
      ? h.workloads.warm.map(x => renderPill(x, 'warm')).join('')
      : '<span class="empty-lane">None loaded in memory</span>';
    const stagedHtml = h.workloads.staged.length
      ? h.workloads.staged.map(x => renderPill(x, 'staged')).join('')
      : '<span class="empty-lane">All staged workloads are currently warm/active</span>';

    const noteHtml = (h.gates && h.gates.note) ? `<div class="subtitle">${esc(h.gates.note)}</div>` : '';

    return `
      <div class="host-card">
        <div class="host-head">
          <div>
            <div class="host-name"><span class="dot ${dotCls}"></span>${esc(h.display_name)}</div>
            <div class="host-role">${esc(h.role)} · ${esc(h.hardware)}</div>
          </div>
          <div class="badges">${badges.join('')}</div>
        </div>
        ${holdHtml}
        <div class="metrics-row">
          <div class="m-cell"><div class="m-lbl">GPU Util</div><div class="m-num">${fmtNum(h.gpu_util_pct, '%')}</div></div>
          <div class="m-cell"><div class="m-lbl">1h Max GPU</div><div class="m-num">${fmtNum(h.stats_1h.gpu_max_pct, '%')}</div></div>
          <div class="m-cell"><div class="m-lbl">Power</div><div class="m-num">${fmtNum(h.gpu_power_w, ' W')}</div></div>
          <div class="m-cell"><div class="m-lbl">Temp</div><div class="m-num">${fmtNum(h.gpu_temp_c, '°C')}</div></div>
        </div>
        <div class="mem-bar-wrap">
          <div class="mem-bar-head">
            <span>Memory: ${fmtNum(h.memory_used_gib, ' GiB')} / ${fmtNum(h.memory_total_gib, ' GiB')} (${pct}%)</span>
            <span>Free: ${fmtNum(h.memory_available_gib, ' GiB')}${capPct ? ` · Cap ${h.broker_cap_gib}G` : ''}</span>
          </div>
          <div class="mem-track">
            <div class="mem-fill ${pct >= 80 ? 'high' : ''}" style="width:${pct}%"></div>
            ${capPct ? `<div class="mem-cap-tick" style="left:${capPct}%" title="Broker Cap ${h.broker_cap_gib} GiB"></div>` : ''}
          </div>
        </div>
        ${noteHtml}
        <div class="lane"><div class="lane-title">Active (Running Now)</div><div class="pills">${actHtml}</div></div>
        <div class="lane"><div class="lane-title">Warm (Loaded in Memory)</div><div class="pills">${warmHtml}</div></div>
        <div class="lane"><div class="lane-title">Staged (On Disk)</div><div class="pills">${stagedHtml}</div></div>
        <div class="host-foot">
          <span>24h GPU avg/max: ${fmtNum(h.stats_24h.gpu_avg_pct, '%')} / ${fmtNum(h.stats_24h.gpu_max_pct, '%')} · Disk free: ${fmtNum(h.disk_free_gib, ' GiB')}</span>
          <a href="${esc(h.grafana_url)}" target="_blank" rel="noopener">Grafana details ↗</a>
        </div>
      </div>
    `;
  }).join('');

  document.getElementById('mediaCount').textContent = `${data.media_runs.length} recorded run(s)`;
  document.getElementById('mediaBody').innerHTML = data.media_runs.length
    ? data.media_runs.map(r => `
        <tr>
          <td class="mono">${esc(fmtTime(r.recorded_at))}</td>
          <td class="mono">${esc(r.host_id)}</td>
          <td class="mono"><strong>${esc(r.workload_id)}</strong></td>
          <td>${esc(r.workload_kind)}</td>
          <td><span class="badge ${r.status === 'ok' ? 'b-green' : 'b-red'}">${esc(r.status)}</span></td>
          <td class="mono">${fmtNum(r.startup_s, 's')}</td>
          <td class="mono">${fmtNum(r.duration_s, 's')}</td>
          <td class="mono">${fmtNum(r.peak_gib, ' GiB')}</td>
          <td>${esc(r.notes || r.source || '')}</td>
        </tr>`).join('')
    : '<tr><td colspan="9" class="empty-lane">No media runs recorded yet.</td></tr>';

  document.getElementById('dutyBody').innerHTML = data.usage.duty_24h.length
    ? data.usage.duty_24h.map(d => `
        <tr>
          <td class="mono">${esc(d.host)}</td>
          <td class="mono"><strong>${esc(d.workload)}</strong></td>
          <td>${esc(d.kind)}</td>
          <td class="mono">${esc(d.runtime)}</td>
          <td class="mono">${d.duty_24h_pct}%</td>
        </tr>`).join('')
    : '<tr><td colspan="5" class="empty-lane">No 24h workload series yet.</td></tr>';

  document.getElementById('vllmBody').innerHTML = data.usage.vllm.length
    ? data.usage.vllm.map(v => `
        <tr>
          <td class="mono">${esc(v.host)}</td>
          <td class="mono"><strong>${esc(v.model)}</strong></td>
          <td class="mono">${v.requests_running}</td>
          <td class="mono">${v.requests_total.toLocaleString()}</td>
          <td class="mono">${v.tokens_generated.toLocaleString()}</td>
        </tr>`).join('')
    : '<tr><td colspan="5" class="empty-lane">No vLLM usage counters yet.</td></tr>';

  document.getElementById('profilesBody').innerHTML = data.profiles.length
    ? data.profiles.map(p => `
        <tr>
          <td class="mono"><strong>${esc(p.workload_id)}</strong></td>
          <td class="mono">${esc(p.host_arch)}</td>
          <td class="mono">${p.sample_count}</td>
          <td class="mono">${fmtNum(p.observed_peak_gib, 'G')}</td>
          <td class="mono">${fmtNum(p.p95_peak_gib, 'G')}</td>
          <td class="mono">${fmtNum(p.median_startup_seconds, 's')}</td>
        </tr>`).join('')
    : '<tr><td colspan="6" class="empty-lane">No empirical profiles recorded yet.</td></tr>';

  document.getElementById('holdsBody').innerHTML = data.recent_holds.length
    ? data.recent_holds.slice(0, 10).map(hl => `
        <tr>
          <td class="mono">${esc(hl.host_id)}</td>
          <td><span class="badge ${hl.state === 'active' ? 'b-red' : 'b-slate'}">${esc(hl.state)}</span></td>
          <td class="mono">${esc(hl.principal)}</td>
          <td>${esc(hl.reason)}</td>
          <td class="mono">${esc(fmtTime(hl.created_at))}</td>
        </tr>`).join('')
    : '<tr><td colspan="5" class="empty-lane">No preemption holds recorded yet.</td></tr>';
}

async function refreshNow() {
  try {
    const resp = await fetch('/api/fleet', { cache: 'no-store' });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    render(await resp.json());
  } catch (err) {
    document.getElementById('observedAt').textContent = `Refresh error: ${err.message}`;
  }
}

function toggleAuto() {
  autoRefresh = !autoRefresh;
  document.getElementById('btnAuto').textContent = autoRefresh ? 'Auto: 5s' : 'Auto: Off';
  if (autoRefresh) schedule();
  else if (timer) { clearTimeout(timer); timer = null; }
}

function schedule() {
  if (timer) clearTimeout(timer);
  if (!autoRefresh) return;
  timer = setTimeout(async () => { await refreshNow(); schedule(); }, 5000);
}

refreshNow().then(schedule);
</script>
</body>
</html>
"""


def make_handler(
    *,
    db_path: Path,
    media_log_path: Path,
    prometheus_url: str,
    machen_readiness_url: str,
    ducasse_readiness_url: str = DEFAULT_DUCASSE_READINESS_URL,
    grafana_base_url: str = DEFAULT_GRAFANA_BASE,
    cache_ttl_seconds: float = 2.0,
) -> type[BaseHTTPRequestHandler]:
    lock = threading.Lock()
    cache: dict[str, Any] = {"ts": 0.0, "payload": None}

    class FleetDashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_HEAD(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(200, DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path == "/health":
                body = json.dumps({"ok": True, "service": "gpu-fleet-dashboard"}).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
                return
            if parsed.path == "/api/fleet":
                now = time.monotonic()
                with lock:
                    if cache["payload"] is None or (now - cache["ts"]) >= cache_ttl_seconds:
                        cache["payload"] = collect_fleet_snapshot(
                            db_path=db_path,
                            media_log_path=media_log_path,
                            prometheus_url=prometheus_url,
                            machen_readiness_url=machen_readiness_url,
                            ducasse_readiness_url=ducasse_readiness_url,
                            grafana_base_url=grafana_base_url,
                        )
                        cache["ts"] = now
                    data = cache["payload"]
                self._send(200, json.dumps(data, sort_keys=True).encode("utf-8"), "application/json; charset=utf-8")
                return
            self._send(404, b'{"error":"not_found"}', "application/json; charset=utf-8")

    return FleetDashboardHandler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fleet-dashboard", description="GPU Fleet Control Plane Dashboard")
    parser.add_argument("--bind", default=os.environ.get("FLEET_DASHBOARD_BIND", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("FLEET_DASHBOARD_PORT", "8450")))
    parser.add_argument("--db", default=None)
    parser.add_argument("--media-log", default=None)
    parser.add_argument("--prometheus-url", default=DEFAULT_PROMETHEUS_URL)
    parser.add_argument("--machen-url", default=DEFAULT_MACHEN_READINESS_URL)
    parser.add_argument("--ducasse-url", default=DEFAULT_DUCASSE_READINESS_URL)
    parser.add_argument("--grafana-url", default=DEFAULT_GRAFANA_BASE)
    args = parser.parse_args(argv)

    state_dir = Path(__file__).resolve().parent / "state"
    db_path = Path(args.db) if args.db else state_dir / "broker.sqlite3"
    media_log = Path(args.media_log) if args.media_log else state_dir / "media_benchmarks.jsonl"

    handler = make_handler(
        db_path=db_path,
        media_log_path=media_log,
        prometheus_url=args.prometheus_url,
        machen_readiness_url=args.machen_url,
        ducasse_readiness_url=args.ducasse_url,
        grafana_base_url=args.grafana_url,
    )
    server = ThreadingHTTPServer((args.bind, args.port), handler)
    print(f"gpu-fleet-dashboard listening on http://{args.bind}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
