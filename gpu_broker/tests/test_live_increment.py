"""Offline unit & integration tests for Slice 4 live increment.

Covers:
- Server-side identity profile mapping & anti-elevation (`identity.py`)
- Live Spark & Windows WDDM Ducasse probe parsers + zero-SSH Machen guard (`live_probes.py`)
- Host-scoped In Frame backfill coordination (`backfill.py` + `gpu_backfill_coordination`)
  including protected Telltale separation, non-backfill interactive job protection,
  and strict non-equating of ledger yield with actual GPU release (tested in temp DBs only)
- MCP stdio JSON-RPC framing (both NDJSON and Content-Length) & locked wrapper arg rejection
"""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from gpu_broker.identity import (
    DEFAULT_READONLY_PROFILE,
    IdentityError,
    SERVER_PROFILES,
    resolve_server_profile,
)
from gpu_broker.live_probes import (
    MachenZeroSshProbe,
    _run_ssh_command,
    default_fleet_profiles,
    parse_ducasse_probe_output,
    parse_spark_probe_output,
)
from gpu_broker.mcp import BrokerMcpServer
from gpu_broker.mcp_stdio import serve_stdio
from gpu_broker.models import Actor, ActorRole, GuardMode, ObservedWorker
from gpu_broker.service import BrokerService
from gpu_broker.store import BrokerStore
from gpu_broker.telemetry import (
    DucasseTelemetryAdapter,
    FleetTelemetryCollector,
    MachenTelemetryAdapter,
    SparkRawPayload,
    SparkTelemetryAdapter,
)

OWNER = Actor(principal="marc", role=ActorRole.OWNER)
IN_FRAME = Actor(principal="in-frame-coordinator", role=ActorRole.LEASE_HOLDER)
READER = Actor(principal="codex-ducasse", role=ActorRole.READ_ONLY)


class IdentityMappingTests(unittest.TestCase):
    def test_defaults_to_least_privilege_readonly(self) -> None:
        actor = resolve_server_profile(None)
        self.assertEqual(actor.role, ActorRole.READ_ONLY)
        self.assertEqual(actor, SERVER_PROFILES[DEFAULT_READONLY_PROFILE])

    def test_no_remote_profile_grants_owner(self) -> None:
        for name, actor in SERVER_PROFILES.items():
            self.assertNotEqual(actor.role, ActorRole.OWNER, f"profile {name} leaked OWNER")
        with self.assertRaises(IdentityError):
            resolve_server_profile("owner")
        with self.assertRaises(IdentityError):
            resolve_server_profile("marc")
        with self.assertRaises(IdentityError):
            resolve_server_profile("unknown-profile")

    def test_locked_wrapper_rejects_any_client_args(self) -> None:
        wrapper = Path("gpu_broker/bin/mcp-stdio-readonly")
        self.assertTrue(wrapper.exists())
        proc = subprocess.run(
            [str(wrapper), "--locked-profile", "owner"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("no client arguments", proc.stderr)


class LiveProbeParserTests(unittest.TestCase):
    def test_spark_probe_parser_separates_prose_detector_and_inframe(self) -> None:
        raw = """===TIME===
2026-12-26T22:55:00Z
===GPU===
NVIDIA GB10, [N/A], [N/A], [N/A], 42
===GPU_OK===
1
===APPS===
2954, /home/robotdad/media/ltx-layout/venv/bin/python, 1995
2715001, /home/robotdad/inframe-worker/.venv/bin/python, 6400
===APPS_OK===
1
===MEMINFO===
MemTotal:       127598672 kB
MemFree:         22668992 kB
MemAvailable:   118332920 kB
===DF===
Filesystem     1B-blocks          Used     Available Use% Mounted on
/dev/nvme0n1p2 3934098878464 2217096626176 1516939542528  60% /
===LOCK_PIDS===
2714984
===LOCK_OK===
1
===PID_META===
2954,prose-detector.service,
2715001,,in_frame_backfill
===INFRAME_WORKERS===
2714984,coordinator
2715001,episode_runner
"""
        payload = parse_spark_probe_output(raw)
        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual(payload.pid_service_units, {2954: "prose-detector.service"})
        self.assertEqual(payload.pid_worker_classes, {2715001: "in_frame_backfill"})
        self.assertEqual(payload.active_locks, ("comfyui-worker/gpu.lock",))
        self.assertEqual(len(payload.observed_workers), 2)
        by_pid = {w.pid: w for w in payload.observed_workers}
        self.assertEqual(by_pid[2714984].worker_role, "coordinator")
        self.assertTrue(by_pid[2714984].gpu_lock_held)
        self.assertFalse(by_pid[2714984].active_on_gpu)
        self.assertEqual(by_pid[2715001].worker_role, "episode_runner")
        self.assertTrue(by_pid[2715001].active_on_gpu)
        self.assertEqual(by_pid[2715001].gpu_vram_mib, 6400.0)

        profile = default_fleet_profiles()["dyad"]
        adapter = SparkTelemetryAdapter(profile, lambda: payload)
        snap, diag = adapter.collect_host(datetime(2026, 12, 26, 22, 55, 5, tzinfo=timezone.utc))
        self.assertEqual(snap.telemetry_confidence.value, "fresh")
        self.assertEqual(len(snap.gpu_processes), 2)
        procs = {p.pid: p for p in snap.gpu_processes}
        self.assertTrue(procs[2954].protected_service)
        self.assertIsNone(procs[2954].worker_class)
        self.assertFalse(procs[2715001].protected_service)
        self.assertEqual(procs[2715001].worker_class, "in_frame_backfill")

    def test_ducasse_wddm_parser_filters_gui_apps_and_keeps_privacy(self) -> None:
        raw = """===TIME===
2026-12-26T22:55:00Z
===GPU===
NVIDIA GeForce RTX 4080, 16376, 2226, 13823, 5
===GPU_OK===
1
===APPS===
1908, C:\\Windows\\System32\\dwm.exe, [N/A]
15588, C:\\Users\\robotdad\\AppData\\Local\\1Password\\app\\8\\1Password.exe, [N/A]
12345, C:\\Program Files\\WindowsApps\\OpenAI.ChatGPT\\ChatGPT.exe, [N/A]
===APPS_OK===
1
===PMON===
# gpu         pid   type     sm    mem    enc    dec    jpg    ofa    command
    0        1908    C+G      2      4      -      -      -      -    dwm.exe
    0       15588    C+G      0      0      -      -      -      -    1Password.exe
    0       12345    C+G      8      6      -      -      -      -    ChatGPT.exe
===MEM===
{"TotalVisibleMemorySize":66261796,"FreePhysicalMemory":16859996}
===DISK===
{"Size":1999238922240,"FreeSpace":719507021824}
===OLLAMA_PS===
{"models":[]}
===OLLAMA_TAGS===
{"models":[{"name":"qwen2.5:14b"}]}
"""
        payload = parse_ducasse_probe_output(raw)
        self.assertIsNotNone(payload)
        assert payload is not None
        # WDDM GUI processes are NOT misclassified as compute GPU processes
        self.assertEqual(payload.nvidia_smi_apps_csv, "")
        # Private desktop app names are NEVER leaked into desktop_gpu_processes
        desktop_names = [d["name"] for d in payload.desktop_gpu_processes]
        self.assertNotIn("1Password.exe", desktop_names)
        self.assertNotIn("ChatGPT.exe", desktop_names)
        self.assertTrue(payload.desktop_active_override)

        profile = default_fleet_profiles()["ducasse"]
        adapter = DucasseTelemetryAdapter(profile, lambda: payload)
        snap, _ = adapter.collect_host(datetime(2026, 12, 26, 22, 55, 5, tzinfo=timezone.utc))
        self.assertEqual(snap.telemetry_confidence.value, "fresh")
        self.assertEqual(len(snap.gpu_processes), 0)
        self.assertTrue(snap.human_desktop_active)
        self.assertIn("qwen2.5:14b", snap.cached_models)
        self.assertAlmostEqual(snap.free_vram_gib or 0.0, 13823 / 1024.0, places=2)

    def test_ducasse_wddm_gpu_proc_mem_fallback_and_wraparound_clamp(self) -> None:
        """When Windows WDDM nvidia-smi reports [N/A] for a compute PID (e.g. ComfyUI),
        ===GPU_PROC_MEM=== attributes exact MiB to the compute process instead of blaming
        the human desktop, while rejecting WDDM counter wraparound outliers."""
        raw = """===TIME===
2026-12-29T08:12:00Z
===GPU===
NVIDIA GeForce RTX 4080, 16376, 10312, 5734, 12
===GPU_OK===
1
===APPS===
66664, C:\\Users\\robotdad\\AppData\\Roaming\\uv\\python\\python.exe, [N/A]
3136, C:\\Windows\\System32\\dwm.exe, [N/A]
===APPS_OK===
1
===PMON===
# gpu        pid  type    sm    mem    enc    dec    command
    0      66664     C     0      0      0      0    python
    0       3136   C+G     2      1      0      0    dwm
===GPU_PROC_MEM===
66664,6939.9
75884,12822719.6
===MEM===
{"TotalVisibleMemorySize":67023972,"FreePhysicalMemory":39000000}
===DISK===
{"Size":2000000000000,"FreeSpace":800000000000}
===OLLAMA_PS===
===OLLAMA_TAGS===
"""
        payload = parse_ducasse_probe_output(raw)
        self.assertIsNotNone(payload)
        assert payload is not None
        profile = default_fleet_profiles()["ducasse"]
        self.assertIn("comfyui", profile.runtimes)
        self.assertTrue(profile.allow_automatic_spillover)
        snap, _ = DucasseTelemetryAdapter(profile, lambda: payload).collect_host(
            datetime(2026, 12, 29, 8, 12, 2, tzinfo=timezone.utc)
        )
        self.assertEqual(len(snap.gpu_processes), 1)
        self.assertEqual(snap.gpu_processes[0].pid, 66664)
        self.assertAlmostEqual(snap.gpu_processes[0].vram_mib, 6939.9, places=1)
        self.assertAlmostEqual(snap.desktop_vram_gib, (10312.0 - 6939.9) / 1024.0, places=1)
        self.assertTrue(snap.human_desktop_active)

    def test_machen_strictly_forbids_ssh(self) -> None:
        with self.assertRaises(RuntimeError):
            _run_ssh_command("machen", ["echo", "nope"])
        profile = default_fleet_profiles()["machen"]
        adapter = MachenTelemetryAdapter(profile, MachenZeroSshProbe())
        snap, diag = adapter.collect_host(datetime(2026, 12, 26, 22, 55, 5, tzinfo=timezone.utc))
        self.assertFalse(snap.allow_automatic_spillover)
        self.assertIsNone(snap.free_vram_gib)
        self.assertIn(snap.telemetry_confidence.value, {"unreachable", "liveness_only"})



    def test_machen_battery_and_mlx_metadata(self) -> None:
        from gpu_broker.telemetry import MachenRawPayload, MachenTelemetryAdapter
        from gpu_broker.live_probes import MachenZeroSshProbe, default_fleet_profiles
        from datetime import datetime, timezone
        import json

        now = datetime.now(timezone.utc)
        profile = default_fleet_profiles()["machen"]
        self.assertEqual(profile.max_usable_vram_gib, 64.0)
        self.assertIn("mlx", profile.runtimes)

        # Normal battery (74%): emits warning, remains schedulable if explicitly targeted.
        payload_ok = MachenRawPayload(
            observed_at=now,
            reach_liveness_ok=True,
            reach_version=None,
            readiness_payload_json=json.dumps({
                "observed_at": now.isoformat(),
                "probe_kind": "macos_readiness_v1",
                "total_memory_gib": 128.0,
                "mem_available_gib": 74.0,
                "memory_pressure": "normal",
                "power_source": "battery",
                "battery_pct": 74,
                "mlx_cached_models": ["qwen4-35b", "inkling-2-mini"],
                "mlx_warm_models": ["qwen4-35b"],
                "mlx_warm_endpoints": {"qwen4-35b": "http://machen:8000/v1"},
            }),
            ssh_probe_attempted=False,
        )
        snap, diag = MachenTelemetryAdapter(profile, MachenZeroSshProbe(lambda: payload_ok)).collect_host(now)
        self.assertEqual(snap.free_vram_gib, 74.0)
        self.assertIn("macos_on_battery", diag.warnings)
        self.assertNotIn("macos_low_battery_clamp", diag.warnings)
        self.assertIn("qwen4-35b", snap.warm_models)

        # Low battery (<25%): clamps free_vram_gib to 0.0 to protect work laptop.
        payload_low = MachenRawPayload(
            observed_at=now,
            reach_liveness_ok=True,
            reach_version=None,
            readiness_payload_json=json.dumps({
                "observed_at": now.isoformat(),
                "probe_kind": "macos_readiness_v1",
                "total_memory_gib": 128.0,
                "mem_available_gib": 74.0,
                "memory_pressure": "normal",
                "power_source": "battery",
                "battery_pct": 18,
            }),
            ssh_probe_attempted=False,
        )
        snap_low, diag_low = MachenTelemetryAdapter(profile, MachenZeroSshProbe(lambda: payload_low)).collect_host(now)
        self.assertEqual(snap_low.free_vram_gib, 0.0)
        self.assertIn("macos_low_battery_clamp", diag_low.warnings)

class BackfillCoordinationAndStdioTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmpdir.name) / "test_broker.sqlite3")
        self.now = datetime(2026, 12, 26, 23, 0, 0, tzinfo=timezone.utc)
        self.dyad_payload = self._make_dyad_payload()
        self.store = BrokerStore(self.db_path)
        dyad_profile = default_fleet_profiles()["dyad"]
        self.collector = FleetTelemetryCollector(
            [SparkTelemetryAdapter(dyad_profile, lambda: self.dyad_payload)]
        )
        self.service = BrokerService(self.store, self.collector, clock=lambda: self.now)
        self.mcp = BrokerMcpServer(self.service)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def _make_dyad_payload(
        self,
        *,
        apps_csv: str = "2954, /home/robotdad/media/ltx-layout/venv/bin/python, 1995",
        pid_units: dict[int, str] | None = None,
        pid_workers: dict[int, str] | None = None,
        workers: tuple[ObservedWorker, ...] = (
            ObservedWorker(
                worker_family="in_frame",
                worker_class="in_frame_backfill",
                worker_role="coordinator",
                pid=2714984,
                yieldable=True,
                active_on_gpu=False,
                gpu_vram_mib=0.0,
                gpu_lock_held=False,
            ),
        ),
        active_locks: tuple[str, ...] = (),
        observed_offset_s: int = 5,
    ) -> SparkRawPayload:
        return SparkRawPayload(
            observed_at=self.now - timedelta(seconds=observed_offset_s),
            nvidia_smi_gpu_csv="NVIDIA GB10, [N/A], [N/A], [N/A], 10",
            nvidia_smi_apps_csv=apps_csv,
            proc_meminfo="MemTotal: 127598672 kB\nMemAvailable: 118332920 kB\n",
            df_output=(
                "Filesystem 1B-blocks Used Available Use% Mounted\n"
                "/dev/nvme0n1p2 3934098878464 2217096626176 1516939542528 60% /\n"
            ),
            active_locks=active_locks,
            pid_service_units=pid_units if pid_units is not None else {2954: "prose-detector.service"},
            pid_worker_classes=pid_workers if pid_workers is not None else {},
            observed_workers=workers,
        )

    def test_dyad_backfill_lifecycle_and_ledger_not_proof_of_gpu_release(self) -> None:
        # 1. Baseline: prose-detector protected, idle backfill coordinator -> safe_to_run
        res = self.service.backfill_coordination(READER, host_id="dyad")
        self.assertEqual(res["recommended_action"], "safe_to_run")
        self.assertTrue(res["safe_to_resume"])
        self.assertEqual(res["protected_services"]["units"], ["prose-detector.service"])
        self.assertTrue(res["protected_services"]["never_yield"])
        self.assertNotIn("pids", res["yieldable_backfill"])
        self.assertTrue(res["gpu_release_verification"]["gpu_actually_clear_of_backfill"])

        # 1b. Acquire a yieldable_backfill lease in the temp SQLite DB while dyad is clear
        bf_acq = self.mcp.call_tool(
            IN_FRAME,
            "gpu_acquire_lease",
            {
                "workload_class": "yieldable_backfill",
                "workload_type": "media_analysis",
                "runtime": "in-frame",
                "est_vram_gib": 8.0,
                "target_host": "dyad",
            },
        )
        self.assertIsNone(bf_acq.error, str(bf_acq.error))
        assert bf_acq.data is not None and bf_acq.data["reservation"] is not None
        bf_id = bf_acq.data["reservation"]["reservation_id"]

        # 2. In Frame actively scanning GPU (no other jobs) -> does NOT self-yield!
        self.dyad_payload = self._make_dyad_payload(
            apps_csv=(
                "2954, /home/robotdad/media/ltx-layout/venv/bin/python, 1995\n"
                "2715001, /home/robotdad/inframe-worker/.venv/bin/python, 8192"
            ),
            pid_workers={2715001: "in_frame_backfill"},
            workers=(
                ObservedWorker("in_frame", "in_frame_backfill", "coordinator", 2714984, True, False, 0.0, True),
                ObservedWorker("in_frame", "in_frame_backfill", "episode_runner", 2715001, True, True, 8192.0, False),
            ),
            active_locks=("comfyui-worker/gpu.lock",),
        )
        res_active = self.service.backfill_coordination(READER, host_id="dyad")
        self.assertEqual(res_active["recommended_action"], "safe_to_run")
        self.assertFalse(res_active["non_backfill_gpu_processes"]["active"])
        self.assertTrue(res_active["yieldable_backfill"]["active_on_gpu"])
        self.assertFalse(res_active["gpu_release_verification"]["gpu_actually_clear_of_backfill"])

        # 3. Marc starts an interactive GPU process on dyad AND In Frame releases its ledger lease
        #    while episode.py is STILL draining the GPU and holding gpu.lock!
        rel = self.mcp.call_tool(IN_FRAME, "gpu_release_lease", {"reservation_id": bf_id, "reason": "yielding"})
        self.assertIsNone(rel.error, str(rel.error))

        self.dyad_payload = self._make_dyad_payload(
            apps_csv=(
                "2954, /home/robotdad/media/ltx-layout/venv/bin/python, 1995\n"
                "2715001, /home/robotdad/inframe-worker/.venv/bin/python, 8192\n"
                "3300001, /usr/bin/python3, 18000"
            ),
            pid_workers={2715001: "in_frame_backfill"},
            workers=(
                ObservedWorker("in_frame", "in_frame_backfill", "coordinator", 2714984, True, False, 0.0, True),
                ObservedWorker("in_frame", "in_frame_backfill", "episode_runner", 2715001, True, True, 8192.0, False),
            ),
            active_locks=("comfyui-worker/gpu.lock",),
        )
        res_yield = self.service.backfill_coordination(READER, host_id="dyad")
        self.assertEqual(res_yield["recommended_action"], "yield_required")
        self.assertTrue(res_yield["non_backfill_gpu_processes"]["active"])
        self.assertTrue(res_yield["non_backfill_gpu_processes"]["never_yield"])
        self.assertTrue(res_yield["ledger_state"]["ledger_yield_is_not_gpu_release"])
        # Even though ledger lease was released, GPU is NOT clear yet!
        self.assertFalse(res_yield["gpu_release_verification"]["gpu_actually_clear_of_backfill"])

        # 4. In Frame finishes draining GPU & drops gpu.lock while Marc's job still runs
        self.dyad_payload = self._make_dyad_payload(
            apps_csv=(
                "2954, /home/robotdad/media/ltx-layout/venv/bin/python, 1995\n"
                "3300001, /usr/bin/python3, 18000"
            ),
            pid_workers={},
            workers=(
                ObservedWorker("in_frame", "in_frame_backfill", "coordinator", 2714984, True, False, 0.0, False),
            ),
            active_locks=(),
        )
        res_hold = self.service.backfill_coordination(READER, host_id="dyad")
        self.assertEqual(res_hold["recommended_action"], "hold_yield")
        self.assertFalse(res_hold["safe_to_resume"])
        self.assertTrue(res_hold["gpu_release_verification"]["gpu_actually_clear_of_backfill"])

        # 5. Marc's interactive job finishes -> safe_to_run again!
        self.dyad_payload = self._make_dyad_payload()
        res_resume = self.service.backfill_coordination(READER, host_id="dyad")
        self.assertEqual(res_resume["recommended_action"], "safe_to_run")
        self.assertTrue(res_resume["safe_to_resume"])

        # 6. Stale telemetry fails closed
        self.dyad_payload = self._make_dyad_payload(observed_offset_s=300)
        res_stale = self.service.backfill_coordination(READER, host_id="dyad")
        self.assertEqual(res_stale["recommended_action"], "hold_yield")
        self.assertFalse(res_stale["safe_to_resume"])
        self.assertFalse(res_stale["gpu_release_verification"]["gpu_actually_clear_of_backfill"])

    def test_mcp_stdio_ndjson_and_content_length_framing(self) -> None:
        # NDJSON session under READ_ONLY actor
        ndjson_in = "\n".join(
            [
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {"protocolVersion": "2024-11-05"},
                    }
                ),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "gpu_backfill_coordination",
                            "arguments": {"host_id": "dyad"},
                        },
                    }
                ),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "gpu_acquire_lease",
                            "arguments": {
                                "workload_class": "interactive",
                                "workload_type": "llm_chat",
                                "runtime": "cuda",
                                "est_vram_gib": 8.0,
                            },
                        },
                    }
                ),
            ]
        ) + "\n"
        out_buf = io.BytesIO()
        rc = serve_stdio(
            self.mcp,
            actor=READER,
            stdin_bin=io.BytesIO(ndjson_in.encode("utf-8")),
            stdout_bin=out_buf,
        )
        self.assertEqual(rc, 0)
        responses = [json.loads(line) for line in out_buf.getvalue().decode("utf-8").splitlines() if line.strip()]
        self.assertEqual(len(responses), 4)
        self.assertEqual(responses[0]["result"]["protocolVersion"], "2024-11-05")
        tool_names = {t["name"] for t in responses[1]["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {
                "gpu_fleet_status",
                "gpu_advise_placement",
                "gpu_list_reservations",
                "gpu_backfill_coordination",
                "gpu_backfill_pool",
            },
        )
        coord = responses[2]["result"]["structuredContent"]["result"]
        self.assertEqual(coord["recommended_action"], "safe_to_run")
        # Unauthorized write rejected even when invoked over stdio
        self.assertTrue(responses[3]["result"]["isError"])
        self.assertEqual(
            responses[3]["result"]["structuredContent"]["error"]["code"],
            "UNAUTHORIZED",
        )

        # Content-Length framing test
        req_body = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}).encode("utf-8")
        cl_in = f"Content-Length: {len(req_body)}\r\n\r\n".encode("ascii") + req_body
        cl_out = io.BytesIO()
        serve_stdio(self.mcp, actor=READER, stdin_bin=io.BytesIO(cl_in), stdout_bin=cl_out)
        raw_out = cl_out.getvalue()
        self.assertTrue(raw_out.startswith(b"Content-Length: "))
        _, body_bytes = raw_out.split(b"\r\n\r\n", 1)
        self.assertEqual(json.loads(body_bytes.decode("utf-8")), {"jsonrpc": "2.0", "id": 9, "result": {}})


if __name__ == "__main__":
    unittest.main()
