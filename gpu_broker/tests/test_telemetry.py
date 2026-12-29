"""Offline unit tests for Slice 3 read-only telemetry parsers, adapters, and collector."""

from __future__ import annotations

import json
import time
import unittest
from datetime import datetime, timedelta, timezone

import tempfile
from gpu_broker.models import (
    Actor,
    ActorRole,
    DecisionKind,
    GuardMode,
    JobLifecycleState,
    LeaseKind,
    LeaseState,
    PlacementRequest,
    TelemetryConfidence,
    WorkloadClass,
    WorkloadType,
)
from gpu_broker.store import BrokerStore
from gpu_broker.scheduler import evaluate_placement
from gpu_broker.telemetry import (
    DucasseRawPayload,
    DucasseTelemetryAdapter,
    FleetTelemetryCollector,
    HostProfile,
    MachenRawPayload,
    MachenTelemetryAdapter,
    SparkRawPayload,
    SparkTelemetryAdapter,
    parse_df_output,
    parse_nvidia_smi_compute_apps_csv,
    parse_nvidia_smi_gpu_csv,
    parse_proc_meminfo,
    parse_supervisor_records,
    parse_systemd_unit_observation,
)

NOW = datetime(2026, 12, 26, 22, 0, 0, tzinfo=timezone.utc)


def _monad_profile() -> HostProfile:
    return HostProfile(
        host_id="monad",
        os="linux",
        gpu_model="NVIDIA GB10",
        total_vram_gib=121.0,
        unified_memory=True,
        runtimes=frozenset({"cuda", "comfyui", "vllm", "spark-proxy", "ollama", "python-torch"}),
        shadow_guard_mode=GuardMode.CO_RESIDENT_ALLOWLIST,
        allowed_co_resident_services=frozenset({"prose-detector.service"}),
        shadow_min_mem_available_gib=64.0,
        min_disk_free_gib=150.0,
    )


def _dyad_profile(*, guard_mode: GuardMode = GuardMode.ZERO_FOREIGN_PID) -> HostProfile:
    return HostProfile(
        host_id="dyad",
        os="linux",
        gpu_model="NVIDIA GB10",
        total_vram_gib=121.0,
        unified_memory=True,
        runtimes=frozenset({"cuda", "comfyui", "vllm", "spark-proxy", "ollama", "python-torch"}),
        shadow_guard_mode=guard_mode,
        allowed_co_resident_services=(
            frozenset({"prose-detector.service"})
            if guard_mode == GuardMode.CO_RESIDENT_ALLOWLIST
            else frozenset()
        ),
        protected_service_units=frozenset({"prose-detector.service"}),
        shadow_min_mem_available_gib=64.0,
        min_disk_free_gib=150.0,
    )


def _ducasse_profile() -> HostProfile:
    return HostProfile(
        host_id="ducasse",
        os="windows",
        gpu_model="NVIDIA GeForce RTX 4080",
        total_vram_gib=16.0,
        unified_memory=False,
        runtimes=frozenset({"cuda", "ollama", "python-torch", "windows-native-llm"}),
        is_workstation=True,
        max_usable_vram_gib=16.0,
        min_disk_free_gib=40.0,
    )


def _machen_profile(*, allow_auto_spillover: bool = False) -> HostProfile:
    return HostProfile(
        host_id="machen",
        os="macos",
        gpu_model="Apple M4 Max",
        total_vram_gib=128.0,
        unified_memory=True,
        runtimes=frozenset({"mlx", "ollama", "metal"}),
        allow_automatic_spillover=allow_auto_spillover,
        is_workstation=True,
    )


class TestConcreteParsersAndSparkAdapter(unittest.TestCase):
    def test_spark_gb10_unified_memory_meminfo_fallback_and_protected_service(self) -> None:
        raw_meminfo = (
            "MemTotal:       126877696 kB\n"
            "MemFree:         20971520 kB\n"
            "MemAvailable:   115343360 kB\n"
        )
        raw_df = (
            "Filesystem     1B-blocks          Used      Available Use% Mounted on\n"
            "/dev/nvme0n1  980000000000  891800000000    88200000000  91% /\n"
        )
        adapter = SparkTelemetryAdapter(
            _dyad_profile(guard_mode=GuardMode.ZERO_FOREIGN_PID),
            lambda: SparkRawPayload(
                observed_at=NOW - timedelta(seconds=10),
                nvidia_smi_gpu_csv="NVIDIA GB10, [N/A], [N/A], [N/A], 3",
                nvidia_smi_apps_csv="4102, /usr/bin/python3, 1971",
                proc_meminfo=raw_meminfo,
                df_output=raw_df,
                pid_service_units={4102: "prose-detector.service"},
                cached_models=frozenset({"qwen2.5-72b", "flux-dev"}),
                systemd_units=[
                    {
                        "unit": "train-run-7.service",
                        "job_instance_id": "train-run-7",
                        "reservation_id": "res-7",
                        "active_state": "active",
                        "sub_state": "running",
                        "main_pid": 9901,
                        "observed_at": NOW.isoformat(),
                    }
                ],
            ),
        )
        snap, diag = adapter.collect_host(NOW)

        self.assertEqual(snap.telemetry_confidence, TelemetryConfidence.FRESH)
        self.assertEqual(snap.gpu_model, "NVIDIA GB10")
        self.assertAlmostEqual(snap.total_vram_gib, 121.0, places=1)
        self.assertAlmostEqual(snap.free_vram_gib or 0.0, 110.0, places=1)
        self.assertAlmostEqual(snap.mem_available_gib or 0.0, 110.0, places=1)
        self.assertAlmostEqual(snap.disk_used_pct or 0.0, 91.0, places=1)
        self.assertEqual(len(snap.gpu_processes), 1)
        self.assertEqual(snap.gpu_processes[0].name, "python3")
        self.assertTrue(snap.gpu_processes[0].protected_service)
        self.assertEqual(snap.gpu_processes[0].service_unit, "prose-detector.service")
        self.assertEqual(len(snap.job_observations), 1)
        self.assertEqual(snap.job_observations[0].state, JobLifecycleState.RUNNING)
        self.assertTrue(snap.job_observations[0].supervisor_alive)
        self.assertEqual(diag.confidence, TelemetryConfidence.FRESH)
        self.assertEqual(diag.warnings, ())

    def test_spark_contradictory_partial_and_stale_inputs_fail_safely(self) -> None:
        # 1. Stale observation timestamp
        stale_adapter = SparkTelemetryAdapter(
            _monad_profile(),
            lambda: SparkRawPayload(
                observed_at=NOW - timedelta(seconds=180),
                nvidia_smi_gpu_csv="NVIDIA GB10, [N/A], [N/A], [N/A], 0",
                nvidia_smi_apps_csv="",
                proc_meminfo="MemTotal: 126877696 kB\nMemAvailable: 120586240 kB\n",
            ),
        )
        snap_stale, diag_stale = stale_adapter.collect_host(NOW)
        self.assertEqual(snap_stale.telemetry_confidence, TelemetryConfidence.STALE)
        self.assertIn("telemetry_stale", diag_stale.warnings)

        # 2. Future clock skew
        future_adapter = SparkTelemetryAdapter(
            _monad_profile(),
            lambda: SparkRawPayload(
                observed_at=NOW + timedelta(seconds=120),
                nvidia_smi_gpu_csv="NVIDIA GB10, [N/A], [N/A], [N/A], 0",
                nvidia_smi_apps_csv="",
                proc_meminfo="MemTotal: 126877696 kB\nMemAvailable: 120586240 kB\n",
            ),
        )
        snap_fut, diag_fut = future_adapter.collect_host(NOW)
        self.assertEqual(snap_fut.telemetry_confidence, TelemetryConfidence.STALE)
        self.assertIn("telemetry_clock_skew_future", diag_fut.warnings)

        # 3. Missing process probe must fail closed (never appear as empty fresh GPU!)
        no_proc_adapter = SparkTelemetryAdapter(
            _monad_profile(),
            lambda: SparkRawPayload(
                observed_at=NOW,
                nvidia_smi_gpu_csv="NVIDIA GB10, [N/A], [N/A], [N/A], 0",
                nvidia_smi_apps_csv=None,
                process_probe_ok=False,
                proc_meminfo="MemTotal: 126877696 kB\nMemAvailable: 120586240 kB\n",
            ),
        )
        snap_np, diag_np = no_proc_adapter.collect_host(NOW)
        self.assertEqual(snap_np.telemetry_confidence, TelemetryConfidence.STALE)
        self.assertIn("process_probe_missing_or_failed", diag_np.warnings)

        # 4. Contradictory VRAM (free > total)
        contra_adapter = SparkTelemetryAdapter(
            _monad_profile(),
            lambda: SparkRawPayload(
                observed_at=NOW,
                nvidia_smi_gpu_csv="NVIDIA GB10, 123904, 1024, 200000, 0",
                nvidia_smi_apps_csv="",
                proc_meminfo="MemTotal: 126877696 kB\nMemAvailable: 120586240 kB\n",
            ),
        )
        snap_c, diag_c = contra_adapter.collect_host(NOW)
        self.assertEqual(snap_c.telemetry_confidence, TelemetryConfidence.STALE)
        self.assertIsNone(snap_c.free_vram_gib)
        self.assertIn("contradictory_vram_reading", diag_c.warnings)

        # 5. Contradictory systemd observation (dead unit still reporting MainPID > 0)
        contra_unit_adapter = SparkTelemetryAdapter(
            _monad_profile(),
            lambda: SparkRawPayload(
                observed_at=NOW,
                nvidia_smi_gpu_csv="NVIDIA GB10, [N/A], [N/A], [N/A], 0",
                nvidia_smi_apps_csv="",
                proc_meminfo="MemTotal: 126877696 kB\nMemAvailable: 120586240 kB\n",
                systemd_units=[
                    {
                        "unit": "train.service",
                        "job_instance_id": "job-1",
                        "active_state": "inactive",
                        "sub_state": "dead",
                        "main_pid": 4242,
                        "exec_main_status": 0,
                        "observed_at": NOW.isoformat(),
                    }
                ],
            ),
        )
        snap_u, diag_u = contra_unit_adapter.collect_host(NOW)
        self.assertEqual(snap_u.job_observations[0].state, JobLifecycleState.UNKNOWN)
        self.assertTrue(snap_u.job_observations[0].supervisor_alive)
        self.assertIn("systemd_contradictory_dead_with_main_pid", diag_u.warnings)

    def test_low_level_parser_validation(self) -> None:
        m = parse_nvidia_smi_gpu_csv("NVIDIA GeForce RTX 4080, 16376, 1024, 15100, 5")
        self.assertAlmostEqual(m.total_vram_gib or 0.0, 16376 / 1024.0, places=3)
        self.assertAlmostEqual(m.free_vram_gib or 0.0, 15100 / 1024.0, places=3)
        with self.assertRaises(ValueError):
            parse_nvidia_smi_gpu_csv("bad_row_only_one_col")
        with self.assertRaises(ValueError):
            parse_nvidia_smi_compute_apps_csv("notapid, python, 100")
        with self.assertRaises(ValueError):
            parse_proc_meminfo("MemAvailable: -50 kB\n")
        with self.assertRaises(ValueError):
            parse_df_output("/dev/nvme0n1 100 50 50 150% /")


class TestDucasseWindowsAdapter(unittest.TestCase):
    def test_windows_native_rtx4080_ollama_and_desktop_protection(self) -> None:
        ollama_tags = json.dumps({"models": [{"name": "qwen2.5:14b"}, {"name": "llama3.1:8b"}]})
        ollama_ps = json.dumps({"models": [{"name": "llama3.1:8b"}]})
        win_mem = json.dumps({"TotalVisibleMemorySize": 67108864, "FreePhysicalMemory": 41943040})
        win_disk = json.dumps({"Size": 2 * (1024**4), "Free": 500 * (1024**3)})

        # Idle desktop (dwm only at 0.5 GiB) -> human_desktop_active=False
        idle_adapter = DucasseTelemetryAdapter(
            _ducasse_profile(),
            lambda: DucasseRawPayload(
                observed_at=NOW,
                nvidia_smi_gpu_csv="NVIDIA GeForce RTX 4080, 16376, 800, 15360, 2",
                nvidia_smi_apps_csv="",
                desktop_gpu_processes=[{"name": "dwm.exe", "vram_mib": 512}],
                windows_memory_json=win_mem,
                windows_disk_json=win_disk,
                ollama_tags_json=ollama_tags,
                ollama_ps_json=ollama_ps,
            ),
        )
        snap_idle, diag_idle = idle_adapter.collect_host(NOW)
        self.assertEqual(snap_idle.telemetry_confidence, TelemetryConfidence.FRESH)
        self.assertFalse(snap_idle.human_desktop_active)
        self.assertAlmostEqual(snap_idle.free_vram_gib or 0.0, 15.0, places=1)
        self.assertIn("qwen2.5:14b", snap_idle.cached_models)
        self.assertIn("llama3.1:8b", snap_idle.warm_models)
        self.assertEqual(snap_idle.warm_endpoints["llama3.1:8b"], "http://127.0.0.1:11434")
        self.assertEqual(diag_idle.warnings, ())

        # Active desktop game/app -> human_desktop_active=True
        busy_adapter = DucasseTelemetryAdapter(
            _ducasse_profile(),
            lambda: DucasseRawPayload(
                observed_at=NOW,
                nvidia_smi_gpu_csv="NVIDIA GeForce RTX 4080, 16376, 6144, 10000, 75",
                nvidia_smi_apps_csv="",
                desktop_gpu_processes=[
                    {"name": "dwm.exe", "vram_mib": 512},
                    {"name": "cyberpunk2077.exe", "vram_mib": 5632},
                ],
                windows_memory_json=win_mem,
                windows_disk_json=win_disk,
            ),
        )
        snap_busy, _ = busy_adapter.collect_host(NOW)
        self.assertEqual(snap_busy.telemetry_confidence, TelemetryConfidence.FRESH)
        self.assertTrue(snap_busy.human_desktop_active)
        self.assertGreater(snap_busy.desktop_vram_gib, 5.0)

        # Contradictory Windows VRAM (used + free != total) fails safely
        contra_adapter = DucasseTelemetryAdapter(
            _ducasse_profile(),
            lambda: DucasseRawPayload(
                observed_at=NOW,
                nvidia_smi_gpu_csv="NVIDIA GeForce RTX 4080, 16376, 15000, 15000, 0",
                nvidia_smi_apps_csv="",
                windows_memory_json=win_mem,
                windows_disk_json=win_disk,
            ),
        )
        snap_contra, diag_contra = contra_adapter.collect_host(NOW)
        self.assertEqual(snap_contra.telemetry_confidence, TelemetryConfidence.STALE)
        self.assertIsNone(snap_contra.free_vram_gib)
        self.assertIn("contradictory_vram_accounting", diag_contra.warnings)


class TestMachenZeroSshAdapter(unittest.TestCase):
    def test_reach_liveness_alone_strictly_liveness_only_and_rejected_by_scheduler(self) -> None:
        adapter = MachenTelemetryAdapter(
            _machen_profile(allow_auto_spillover=False),
            lambda: MachenRawPayload(
                observed_at=NOW,
                reach_liveness_ok=True,
                reach_version="0.6.10",
                readiness_payload_json=None,
                mlx_cached_models=frozenset({"mlx-qwen-72b"}),
            ),
        )
        snap, diag = adapter.collect_host(NOW)
        self.assertEqual(snap.telemetry_confidence, TelemetryConfidence.LIVENESS_ONLY)
        self.assertIsNone(snap.free_vram_gib)
        self.assertIsNone(snap.mem_available_gib)
        self.assertIn("reach_liveness_only_insufficient_for_placement", diag.warnings)

        # Even explicit deliberate targeting of machen must be rejected on LIVENESS_ONLY.
        req = PlacementRequest(
            requester="marc",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.LLM_INFERENCE,
            runtime="mlx",
            est_vram_gib=32.0,
            model_id="mlx-qwen-72b",
            target_host="machen",
        )
        decision = evaluate_placement(req, [snap], [], NOW)
        self.assertIsNone(decision.recommended_host)
        self.assertEqual(decision.decision, DecisionKind.TEMPORARILY_UNAVAILABLE)
        self.assertTrue(
            any("liveness" in reason for reason in decision.evaluations[0].blocking_reasons)
        )

    def test_machen_disguised_liveness_partial_ssh_violation_and_fresh_readiness(self) -> None:
        # 1. Disguised liveness JSON payload -> still LIVENESS_ONLY
        disguised = MachenTelemetryAdapter(
            _machen_profile(),
            lambda: MachenRawPayload(
                observed_at=NOW,
                reach_liveness_ok=True,
                readiness_payload_json={"probe_kind": "reach_liveness", "reachable": True},
            ),
        )
        snap_d, _ = disguised.collect_host(NOW)
        self.assertEqual(snap_d.telemetry_confidence, TelemetryConfidence.LIVENESS_ONLY)
        self.assertIsNone(snap_d.free_vram_gib)

        # 2. SSH probe attempted -> explicit zero_ssh_policy_violation & UNREACHABLE
        ssh_violation = MachenTelemetryAdapter(
            _machen_profile(),
            lambda: MachenRawPayload(
                observed_at=NOW,
                reach_liveness_ok=True,
                ssh_probe_attempted=True,
            ),
        )
        snap_ssh, diag_ssh = ssh_violation.collect_host(NOW)
        self.assertEqual(snap_ssh.telemetry_confidence, TelemetryConfidence.UNREACHABLE)
        self.assertIn("zero_ssh_policy_violation", diag_ssh.errors)

        # 3. Critical memory pressure -> free_vram_gib forced to 0.0
        crit = MachenTelemetryAdapter(
            _machen_profile(),
            lambda: MachenRawPayload(
                observed_at=NOW,
                reach_liveness_ok=True,
                readiness_payload_json={
                    "observed_at": NOW.isoformat(),
                    "total_memory_gib": 128.0,
                    "mem_available_gib": 12.0,
                    "memory_pressure": "critical",
                },
            ),
        )
        snap_crit, diag_crit = crit.collect_host(NOW)
        self.assertEqual(snap_crit.free_vram_gib, 0.0)
        self.assertIn("macos_memory_pressure_critical", diag_crit.warnings)

        # 4. Fresh valid non-SSH readiness allows deliberate MLX while keeping auto spillover off
        fresh = MachenTelemetryAdapter(
            _machen_profile(allow_auto_spillover=False),
            lambda: MachenRawPayload(
                observed_at=NOW,
                reach_liveness_ok=True,
                readiness_payload_json=json.dumps(
                    {
                        "observed_at": NOW.isoformat(),
                        "total_memory_gib": 128.0,
                        "mem_available_gib": 92.0,
                        "memory_pressure": "normal",
                        "disk_free_gib": 600.0,
                        "disk_used_pct": 40.0,
                        "human_desktop_active": False,
                    }
                ),
                mlx_cached_models=frozenset({"mlx-qwen-72b"}),
            ),
        )
        snap_fresh, diag_fresh = fresh.collect_host(NOW)
        self.assertEqual(snap_fresh.telemetry_confidence, TelemetryConfidence.FRESH)
        self.assertEqual(snap_fresh.free_vram_gib, 92.0)
        self.assertFalse(snap_fresh.allow_automatic_spillover)
        self.assertEqual(diag_fresh.warnings, ())

        # Non-targeted request still refuses automatic spillover to machen
        auto_req = PlacementRequest(
            requester="marc",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.LLM_INFERENCE,
            runtime="mlx",
            est_vram_gib=32.0,
            model_id="mlx-qwen-72b",
        )
        auto_dec = evaluate_placement(auto_req, [snap_fresh], [], NOW)
        self.assertIsNone(auto_dec.recommended_host)

        # Deliberate targeted MLX succeeds
        target_req = PlacementRequest(
            requester="marc",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.LLM_INFERENCE,
            runtime="mlx",
            est_vram_gib=32.0,
            model_id="mlx-qwen-72b",
            target_host="machen",
        )
        target_dec = evaluate_placement(target_req, [snap_fresh], [], NOW)
        self.assertEqual(target_dec.recommended_host, "machen")


class TestFleetCollectorFaultIsolation(unittest.TestCase):
    def test_per_host_timeout_and_exception_do_not_degrade_healthy_peers(self) -> None:
        def _hang_probe() -> SparkRawPayload:
            time.sleep(0.35)
            return SparkRawPayload(observed_at=NOW)

        def _crash_probe() -> DucasseRawPayload:
            raise RuntimeError("simulated local parser/probe failure")

        collector = FleetTelemetryCollector(
            [
                SparkTelemetryAdapter(
                    _monad_profile(),
                    lambda: SparkRawPayload(
                        observed_at=NOW,
                        nvidia_smi_gpu_csv="NVIDIA GB10, [N/A], [N/A], [N/A], 0",
                        nvidia_smi_apps_csv="",
                        proc_meminfo="MemTotal: 126877696 kB\nMemAvailable: 120586240 kB\n",
                        df_output="Filesystem 1B-blocks Used Available Use% Mounted\n/dev/nvme0n1 980000000000 891800000000 88200000000 91% /\n",
                    ),
                ),
                SparkTelemetryAdapter(
                    HostProfile(
                        host_id="dyad",
                        os="linux",
                        gpu_model="NVIDIA GB10",
                        total_vram_gib=121.0,
                        unified_memory=True,
                        timeout_seconds=0.05,
                    ),
                    _hang_probe,
                ),
                DucasseTelemetryAdapter(_ducasse_profile(), _crash_probe),
                MachenTelemetryAdapter(
                    _machen_profile(),
                    lambda: MachenRawPayload(observed_at=NOW, reach_liveness_ok=True),
                ),
            ]
        )

        report = collector.collect(NOW)
        snaps = report.snapshot_map()

        self.assertEqual(snaps["monad"].telemetry_confidence, TelemetryConfidence.FRESH)
        self.assertEqual(snaps["dyad"].telemetry_confidence, TelemetryConfidence.UNREACHABLE)
        self.assertTrue(report.diagnostics["dyad"].timed_out)
        self.assertEqual(snaps["ducasse"].telemetry_confidence, TelemetryConfidence.UNREACHABLE)
        self.assertIn("host_probe_exception:RuntimeError", report.diagnostics["ducasse"].errors)
        self.assertEqual(snaps["machen"].telemetry_confidence, TelemetryConfidence.LIVENESS_ONLY)




class TestStrictExitEvidenceParsingAndProtectionReconciliation(unittest.TestCase):
    """Regression suite for strict boolean/PID/timestamp parsing and fail-closed protection."""

    def test_strict_parsing_rejects_malformed_ambiguous_and_preserves_live_signals(self) -> None:
        valid_exit = (NOW - timedelta(seconds=10)).isoformat()

        # 1. trustworthy="false" must parse to False (never bool("false") -> True)
        obs_sys, warns_sys = parse_systemd_unit_observation(
            {
                "unit": "train.service",
                "job_instance_id": "job-1",
                "active_state": "inactive",
                "sub_state": "dead",
                "main_pid": 0,
                "exec_main_status": 0,
                "observed_at": NOW.isoformat(),
                "exited_at": valid_exit,
                "trustworthy": "false",
            },
            now_utc=NOW,
            max_age_seconds=60.0,
        )
        assert obs_sys is not None
        self.assertFalse(obs_sys.trustworthy)
        self.assertEqual(warns_sys, [])

        obs_sup, warns_sup = parse_supervisor_records(
            [
                {
                    "job_instance_id": "job-1",
                    "state": "completed",
                    "source": "supervisor",
                    "supervisor_alive": False,
                    "observed_at": NOW.isoformat(),
                    "exited_at": valid_exit,
                    "trustworthy": "false",
                }
            ],
            now_utc=NOW,
            max_age_seconds=60.0,
        )
        self.assertEqual(len(obs_sup), 1)
        self.assertFalse(obs_sup[0].trustworthy)
        self.assertEqual(warns_sup, [])

        # 2. supervisor_alive="true" parses to True and contradicts terminal state
        obs_alive, warns_alive = parse_supervisor_records(
            [
                {
                    "job_instance_id": "job-1",
                    "state": "completed",
                    "source": "supervisor",
                    "supervisor_alive": "true",
                    "observed_at": NOW.isoformat(),
                    "exited_at": valid_exit,
                }
            ],
            now_utc=NOW,
            max_age_seconds=60.0,
        )
        self.assertEqual(obs_alive[0].state, JobLifecycleState.UNKNOWN)
        self.assertTrue(obs_alive[0].supervisor_alive)
        self.assertFalse(obs_alive[0].trustworthy)
        self.assertTrue(any("contradictory_terminal_with_supervisor_alive" in w for w in warns_alive))

        # 3. main_pid="1234" parses to 1234 (never 0) and preserves live signal on dead/failed
        for active_state, sub_state in (("inactive", "dead"), ("failed", "failed")):
            obs_pid, warns_pid = parse_systemd_unit_observation(
                {
                    "unit": "train.service",
                    "job_instance_id": "job-1",
                    "active_state": active_state,
                    "sub_state": sub_state,
                    "main_pid": "1234",
                    "exec_main_status": "0",
                    "observed_at": NOW.isoformat(),
                    "exited_at": valid_exit,
                },
                now_utc=NOW,
                max_age_seconds=60.0,
            )
            assert obs_pid is not None
            self.assertEqual(obs_pid.state, JobLifecycleState.UNKNOWN)
            self.assertTrue(obs_pid.supervisor_alive)
            self.assertFalse(obs_pid.trustworthy)
            self.assertTrue(any("with_main_pid" in w for w in warns_pid))

        # 4. Missing or malformed main_pid on inactive/dead or failed never infers PID absence
        for bad_pid in (None, "abc", "-5", True, 12.5, ""):
            payload = {
                "unit": "train.service",
                "job_instance_id": "job-1",
                "active_state": "inactive",
                "sub_state": "dead",
                "exec_main_status": 0,
                "observed_at": NOW.isoformat(),
                "exited_at": valid_exit,
            }
            if bad_pid is not None:
                payload["main_pid"] = bad_pid
            obs_bad_pid, _ = parse_systemd_unit_observation(
                payload, now_utc=NOW, max_age_seconds=60.0
            )
            assert obs_bad_pid is not None
            self.assertEqual(obs_bad_pid.state, JobLifecycleState.UNKNOWN)
            self.assertIsNone(obs_bad_pid.supervisor_alive)
            self.assertFalse(obs_bad_pid.trustworthy)

        # 5. Ambiguous inactive/dead missing exit status or exit timestamp fails closed
        for extra in ({"main_pid": 0}, {"main_pid": 0, "exec_main_status": 0}, {"main_pid": 0, "exited_at": valid_exit}):
            obs_amb, warns_amb = parse_systemd_unit_observation(
                {
                    "unit": "train.service",
                    "job_instance_id": "job-1",
                    "active_state": "inactive",
                    "sub_state": "dead",
                    "observed_at": NOW.isoformat(),
                    **extra,
                },
                now_utc=NOW,
                max_age_seconds=60.0,
            )
            assert obs_amb is not None
            self.assertEqual(obs_amb.state, JobLifecycleState.UNKNOWN)
            self.assertIsNone(obs_amb.supervisor_alive)
            self.assertFalse(obs_amb.trustworthy)
            self.assertIn("systemd_ambiguous_inactive_dead_missing_exit_metadata", warns_amb)

        # 6. Invalid supplied exit timestamps fail closed in both systemd & supervisor parsers
        future_ts = (NOW + timedelta(minutes=5)).isoformat()
        after_obs_ts = (NOW - timedelta(seconds=1)).isoformat()
        earlier_obs_ts = (NOW - timedelta(seconds=30)).isoformat()
        for bad_ts in ("not-a-timestamp", "", "2026-12-26", 1234567890, future_ts):
            obs_sys_ts, _ = parse_systemd_unit_observation(
                {
                    "unit": "train.service",
                    "job_instance_id": "job-1",
                    "active_state": "inactive",
                    "sub_state": "dead",
                    "main_pid": 0,
                    "exec_main_status": 0,
                    "observed_at": NOW.isoformat(),
                    "exited_at": bad_ts,
                },
                now_utc=NOW,
                max_age_seconds=60.0,
            )
            assert obs_sys_ts is not None
            self.assertEqual(obs_sys_ts.state, JobLifecycleState.UNKNOWN)
            self.assertFalse(obs_sys_ts.trustworthy)

            obs_sup_ts, _ = parse_supervisor_records(
                [
                    {
                        "job_instance_id": "job-1",
                        "state": "completed",
                        "source": "supervisor",
                        "supervisor_alive": False,
                        "observed_at": NOW.isoformat(),
                        "exited_at": bad_ts,
                    }
                ],
                now_utc=NOW,
                max_age_seconds=60.0,
            )
            self.assertEqual(obs_sup_ts[0].state, JobLifecycleState.UNKNOWN)
            self.assertFalse(obs_sup_ts[0].trustworthy)

        # exited_at after observed_at also fails closed
        obs_after, warns_after = parse_supervisor_records(
            [
                {
                    "job_instance_id": "job-1",
                    "state": "completed",
                    "source": "supervisor",
                    "supervisor_alive": False,
                    "observed_at": earlier_obs_ts,
                    "exited_at": after_obs_ts,
                }
            ],
            now_utc=NOW,
            max_age_seconds=60.0,
        )
        self.assertEqual(obs_after[0].state, JobLifecycleState.UNKNOWN)
        self.assertFalse(obs_after[0].trustworthy)
        self.assertTrue(any("exited_after_observed_at" in w for w in warns_after))

        # 7. Known-live unit/supervisor keeps live signal even if paired with malformed fields
        obs_live_sys, _ = parse_systemd_unit_observation(
            {
                "unit": "train.service",
                "job_instance_id": "job-1",
                "active_state": "active",
                "sub_state": "running",
                "main_pid": "malformed",
                "observed_at": NOW.isoformat(),
            },
            now_utc=NOW,
            max_age_seconds=60.0,
        )
        assert obs_live_sys is not None
        self.assertEqual(obs_live_sys.state, JobLifecycleState.RUNNING)
        self.assertTrue(obs_live_sys.supervisor_alive)

        obs_live_sup, _ = parse_supervisor_records(
            [
                {
                    "job_instance_id": "job-1",
                    "state": "checkpointing",
                    "source": "supervisor",
                    "supervisor_alive": "true",
                    "exit_code": "bad",
                    "observed_at": NOW.isoformat(),
                }
            ],
            now_utc=NOW,
            max_age_seconds=60.0,
        )
        self.assertEqual(obs_live_sup[0].state, JobLifecycleState.CHECKPOINTING)
        self.assertTrue(obs_live_sup[0].supervisor_alive)

    def _make_empty_spark_payload(
        self,
        now_utc: datetime,
        *,
        systemd_units: list[dict] | None = None,
        supervisor_records: list[dict] | None = None,
    ) -> SparkRawPayload:
        return SparkRawPayload(
            observed_at=now_utc - timedelta(seconds=2),
            nvidia_smi_gpu_csv="NVIDIA GB10, [N/A], [N/A], [N/A], 0",
            nvidia_smi_apps_csv="",
            proc_meminfo="MemTotal: 126877696 kB\nMemAvailable: 120586240 kB\n",
            df_output="Filesystem 1B-blocks Used Available Use% Mounted\n/dev/nvme0n1 980000000000 891800000000 88200000000 91% /\n",
            systemd_units=systemd_units or [],
            supervisor_records=supervisor_records or [],
        )

    def test_adapter_through_protection_reconciliation_blocks_malformed_and_allows_confirmed_release(self) -> None:
        owner = Actor(principal="marc", role=ActorRole.OWNER)
        job_id = "train-protect-regression-42"
        unit_name = "train-protect-42.service"
        t_create = NOW

        # Build malformed/ambiguous/contradictory scenarios that MUST NEVER release
        # even past the 180s exit_grace_seconds window with completely absent GPU activity.
        def _blocked_cases(prot_id: str, t_obs: datetime, t_exit: datetime) -> list[tuple[str, list[dict], list[dict]]]:
            obs_iso = t_obs.isoformat()
            exit_iso = t_exit.isoformat()
            return [
                (
                    "supervisor_trustworthy_string_false",
                    [],
                    [{
                        "job_instance_id": job_id,
                        "reservation_id": prot_id,
                        "state": "completed",
                        "source": "supervisor",
                        "supervisor_alive": False,
                        "exit_code": 0,
                        "observed_at": obs_iso,
                        "exited_at": exit_iso,
                        "trustworthy": "false",
                    }],
                ),
                (
                    "supervisor_alive_string_true_with_terminal_state",
                    [],
                    [{
                        "job_instance_id": job_id,
                        "reservation_id": prot_id,
                        "state": "completed",
                        "source": "supervisor",
                        "supervisor_alive": "true",
                        "exit_code": 0,
                        "observed_at": obs_iso,
                        "exited_at": exit_iso,
                    }],
                ),
                (
                    "supervisor_malformed_supervisor_alive",
                    [],
                    [{
                        "job_instance_id": job_id,
                        "reservation_id": prot_id,
                        "state": "completed",
                        "source": "supervisor",
                        "supervisor_alive": "maybe",
                        "observed_at": obs_iso,
                        "exited_at": exit_iso,
                    }],
                ),
                (
                    "supervisor_invalid_exited_at",
                    [],
                    [{
                        "job_instance_id": job_id,
                        "reservation_id": prot_id,
                        "state": "completed",
                        "source": "supervisor",
                        "supervisor_alive": False,
                        "observed_at": obs_iso,
                        "exited_at": "not-a-timestamp",
                    }],
                ),
                (
                    "supervisor_future_exited_at",
                    [],
                    [{
                        "job_instance_id": job_id,
                        "reservation_id": prot_id,
                        "state": "completed",
                        "source": "supervisor",
                        "supervisor_alive": False,
                        "observed_at": obs_iso,
                        "exited_at": (t_obs + timedelta(minutes=10)).isoformat(),
                    }],
                ),
                (
                    "systemd_main_pid_string_live",
                    [{
                        "unit": unit_name,
                        "job_instance_id": job_id,
                        "reservation_id": prot_id,
                        "active_state": "inactive",
                        "sub_state": "dead",
                        "main_pid": "1234",
                        "exec_main_status": 0,
                        "observed_at": obs_iso,
                        "exited_at": exit_iso,
                    }],
                    [],
                ),
                (
                    "systemd_missing_main_pid_inactive_dead",
                    [{
                        "unit": unit_name,
                        "job_instance_id": job_id,
                        "reservation_id": prot_id,
                        "active_state": "inactive",
                        "sub_state": "dead",
                        "exec_main_status": 0,
                        "observed_at": obs_iso,
                        "exited_at": exit_iso,
                    }],
                    [],
                ),
                (
                    "systemd_malformed_main_pid_inactive_dead",
                    [{
                        "unit": unit_name,
                        "job_instance_id": job_id,
                        "reservation_id": prot_id,
                        "active_state": "inactive",
                        "sub_state": "dead",
                        "main_pid": "not-a-pid",
                        "exec_main_status": 0,
                        "observed_at": obs_iso,
                        "exited_at": exit_iso,
                    }],
                    [],
                ),
                (
                    "systemd_ambiguous_inactive_dead_without_exit_timestamp",
                    [{
                        "unit": unit_name,
                        "job_instance_id": job_id,
                        "reservation_id": prot_id,
                        "active_state": "inactive",
                        "sub_state": "dead",
                        "main_pid": 0,
                        "exec_main_status": 0,
                        "observed_at": obs_iso,
                    }],
                    [],
                ),
                (
                    "systemd_invalid_exited_at",
                    [{
                        "unit": unit_name,
                        "job_instance_id": job_id,
                        "reservation_id": prot_id,
                        "active_state": "inactive",
                        "sub_state": "dead",
                        "main_pid": 0,
                        "exec_main_status": 0,
                        "observed_at": obs_iso,
                        "exited_at": "",
                    }],
                    [],
                ),
                (
                    "systemd_trustworthy_string_false",
                    [{
                        "unit": unit_name,
                        "job_instance_id": job_id,
                        "reservation_id": prot_id,
                        "active_state": "inactive",
                        "sub_state": "dead",
                        "main_pid": 0,
                        "exec_main_status": 0,
                        "observed_at": obs_iso,
                        "exited_at": exit_iso,
                        "trustworthy": "false",
                    }],
                    [],
                ),
                (
                    "contradictory_clean_systemd_plus_live_supervisor_string_true",
                    [{
                        "unit": unit_name,
                        "job_instance_id": job_id,
                        "reservation_id": prot_id,
                        "active_state": "inactive",
                        "sub_state": "dead",
                        "main_pid": 0,
                        "exec_main_status": 0,
                        "observed_at": obs_iso,
                        "exited_at": exit_iso,
                    }],
                    [{
                        "job_instance_id": job_id,
                        "reservation_id": prot_id,
                        "state": "completed",
                        "source": "supervisor",
                        "supervisor_alive": "true",
                        "observed_at": obs_iso,
                        "exited_at": exit_iso,
                    }],
                ),
            ]

        with tempfile.TemporaryDirectory() as tmpdir:
            # Verify every malformed/ambiguous case stays protected past exit_grace_seconds (180s)
            for case_idx in range(12):
                db_path = f"{tmpdir}/blocked_{case_idx}.db"
                store = BrokerStore(db_path)
                try:
                    init_snap, _ = SparkTelemetryAdapter(
                        _monad_profile(),
                        lambda: self._make_empty_spark_payload(t_create),
                    ).collect_host(t_create)
                    acq = store.acquire(
                        owner,
                        PlacementRequest(
                            requester="marc",
                            workload_class=WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
                            workload_type=WorkloadType.TRAINING,
                            runtime="python-torch",
                            est_vram_gib=80.0,
                            requires_exclusive_gpu=True,
                            target_host="monad",
                        ),
                        [init_snap],
                        now=t_create,
                        kind=LeaseKind.PROTECTED,
                        lease_ttl_seconds=1800,
                        startup_grace_seconds=60,
                        exit_grace_seconds=180,
                        job_instance_id=job_id,
                        anchor_service_unit=unit_name,
                    )
                    self.assertTrue(acq.acquired)
                    assert acq.reservation is not None
                    prot_id = acq.reservation.reservation_id

                    # Reconcile at +40m, +42m, and +45m (well past TTL, startup grace, AND 180s exit grace)
                    t_exit = t_create + timedelta(minutes=39)
                    case_name = ""
                    for offset_min in (40, 42, 45):
                        t_step = t_create + timedelta(minutes=offset_min)
                        case_name, sys_units, sup_recs = _blocked_cases(prot_id, t_step, t_exit)[case_idx]
                        snap, _ = SparkTelemetryAdapter(
                            _monad_profile(),
                            lambda su=sys_units, sr=sup_recs, ts=t_step: self._make_empty_spark_payload(
                                ts, systemd_units=su, supervisor_records=sr
                            ),
                        ).collect_host(t_step)
                        self.assertEqual(snap.telemetry_confidence, TelemetryConfidence.FRESH, case_name)
                        self.assertEqual(snap.gpu_processes, (), case_name)

                        effs = store.reconcile([snap], t_step)
                        self.assertEqual(len(effs), 1, case_name)
                        self.assertTrue(effs[0].is_blocking, f"{case_name} unexpectedly released!")
                        self.assertEqual(
                            effs[0].record.state,
                            LeaseState.PROTECTED_UNRENEWED,
                            f"{case_name} entered {effs[0].record.state}",
                        )
                        self.assertIsNone(effs[0].record.exit_first_observed_at, case_name)
                finally:
                    store.close()

            # Positive release cases: real confirmed completion via systemd & supervisor
            # (also verifying documented string formats like main_pid="0", supervisor_alive="false").
            positive_variants = [
                (
                    "systemd_confirmed_completion",
                    lambda prot_id, t_obs, t_exit: (
                        [{
                            "unit": unit_name,
                            "job_instance_id": job_id,
                            "reservation_id": prot_id,
                            "active_state": "inactive",
                            "sub_state": "dead",
                            "main_pid": "0",
                            "exec_main_status": "0",
                            "observed_at": t_obs.isoformat(),
                            "exited_at": t_exit.isoformat(),
                            "trustworthy": "true",
                        }],
                        [],
                    ),
                ),
                (
                    "supervisor_confirmed_completion",
                    lambda prot_id, t_obs, t_exit: (
                        [],
                        [{
                            "job_instance_id": job_id,
                            "reservation_id": prot_id,
                            "state": "completed",
                            "source": "supervisor",
                            "supervisor_alive": "false",
                            "exit_code": "0",
                            "observed_at": t_obs.isoformat(),
                            "exited_at": t_exit.isoformat(),
                            "trustworthy": "true",
                        }],
                    ),
                ),
            ]

            for label, builder in positive_variants:
                store = BrokerStore(f"{tmpdir}/{label}.db")
                try:
                    init_snap, _ = SparkTelemetryAdapter(
                        _monad_profile(),
                        lambda: self._make_empty_spark_payload(t_create),
                    ).collect_host(t_create)
                    acq = store.acquire(
                        owner,
                        PlacementRequest(
                            requester="marc",
                            workload_class=WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
                            workload_type=WorkloadType.TRAINING,
                            runtime="python-torch",
                            est_vram_gib=80.0,
                            requires_exclusive_gpu=True,
                            target_host="monad",
                        ),
                        [init_snap],
                        now=t_create,
                        kind=LeaseKind.PROTECTED,
                        lease_ttl_seconds=1800,
                        startup_grace_seconds=60,
                        exit_grace_seconds=180,
                        job_instance_id=job_id,
                        anchor_service_unit=unit_name,
                    )
                    assert acq.reservation is not None
                    prot_id = acq.reservation.reservation_id
                    t_exit = t_create + timedelta(minutes=39)

                    # Step 1: Enter EXITING_GRACE (still blocking)
                    t0 = t_create + timedelta(minutes=40)
                    su0, sr0 = builder(prot_id, t0, t_exit)
                    snap0, diag0 = SparkTelemetryAdapter(
                        _monad_profile(),
                        lambda: self._make_empty_spark_payload(t0, systemd_units=su0, supervisor_records=sr0),
                    ).collect_host(t0)
                    self.assertEqual(diag0.warnings, (), label)
                    eff0 = store.reconcile([snap0], t0)[0]
                    self.assertEqual(eff0.record.state, LeaseState.EXITING_GRACE, label)
                    self.assertTrue(eff0.is_blocking, label)

                    # Step 2: Mid-grace (+120s) still blocking
                    t1 = t0 + timedelta(seconds=120)
                    su1, sr1 = builder(prot_id, t1, t_exit)
                    snap1, _ = SparkTelemetryAdapter(
                        _monad_profile(),
                        lambda: self._make_empty_spark_payload(t1, systemd_units=su1, supervisor_records=sr1),
                    ).collect_host(t1)
                    eff1 = store.reconcile([snap1], t1)[0]
                    self.assertEqual(eff1.record.state, LeaseState.EXITING_GRACE, label)
                    self.assertTrue(eff1.is_blocking, label)

                    # Step 3: Past grace (+185s) cleanly released!
                    t2 = t0 + timedelta(seconds=185)
                    su2, sr2 = builder(prot_id, t2, t_exit)
                    snap2, _ = SparkTelemetryAdapter(
                        _monad_profile(),
                        lambda: self._make_empty_spark_payload(t2, systemd_units=su2, supervisor_records=sr2),
                    ).collect_host(t2)
                    eff2 = store.reconcile([snap2], t2)[0]
                    self.assertEqual(eff2.record.state, LeaseState.RELEASED, label)
                    self.assertFalse(eff2.is_blocking, label)
                finally:
                    store.close()


if __name__ == "__main__":
    unittest.main()
