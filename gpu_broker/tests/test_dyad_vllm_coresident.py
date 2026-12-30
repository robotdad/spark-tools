"""Offline tests for co-resident warm vLLM backfill admission, yield, and cooldown on dyad."""

from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone

from gpu_broker.backfill import evaluate_backfill_coordination
from gpu_broker.live_probes import default_fleet_profiles, parse_spark_probe_output
from gpu_broker.models import Actor, ActorRole
from gpu_broker.telemetry import SparkTelemetryAdapter


def _build_dyad_probe_output(
    *,
    observed_at: str = "2026-12-30T00:30:00Z",
    mem_avail_kib: int = 23_500_000,  # ~22.41 GiB
    apps_lines: list[str] | None = None,
    pid_meta_lines: list[str] | None = None,
    inframe_workers: list[str] | None = None,
    vllm_endpoints: list[str] | None = None,
    vllm_cooldown_epoch: int | None = None,
    vllm_last_active_ts: float | None = None,
) -> str:
    if apps_lines is None:
        apps_lines = [
            "194419, VLLM::EngineCore, 35924",
            "200690, VLLM::EngineCore, 30299",
        ]
    if pid_meta_lines is None:
        pid_meta_lines = [
            "194419,vllm-qwen4,",
            "200690,vllm-inkling,",
        ]
    if vllm_endpoints is None:
        vllm_endpoints = [
            "vllm-qwen4,8001,1,0,0,134,qwen4-35b",
            "vllm-inkling,8002,1,0,0,170,inkling-2-mini",
        ]
    cooldown_section = ""
    if vllm_cooldown_epoch is not None and vllm_last_active_ts is not None:
        state_json = json.dumps({"last_active_ts": vllm_last_active_ts, "totals": {}})
        cooldown_section = f"NOW_EPOCH={vllm_cooldown_epoch}\n{state_json}"

    return "\n".join(
        [
            "===TIME===",
            observed_at,
            "===GPU===",
            "NVIDIA GB10, [N/A], [N/A], [N/A], 0",
            "===GPU_OK===",
            "1",
            "===APPS===",
            *apps_lines,
            "===APPS_OK===",
            "1",
            "===MEMINFO===",
            "MemTotal:       127598700 kB",
            f"MemAvailable:   {mem_avail_kib} kB",
            "MemFree:        10000000 kB",
            "===DF===",
            "Filesystem     1B-blocks          Used     Available Use% Mounted on",
            "/dev/nvme0n1p2 4000000000000 1800000000000 2200000000000  45% /",
            "===LOCK_PIDS===",
            "===LOCK_OK===",
            "1",
            "===PID_META===",
            *pid_meta_lines,
            "===INFRAME_WORKERS===",
            *(inframe_workers or []),
            "===HOLDS===",
            "===VLLM_ENDPOINTS===",
            *vllm_endpoints,
            "===VLLM_COOLDOWN===",
            cooldown_section,
        ]
    )


class TestDyadVllmCoResident(unittest.TestCase):
    def setUp(self) -> None:
        self.now = datetime(2026, 12, 30, 0, 30, 5, tzinfo=timezone.utc)
        self.profile = default_fleet_profiles()["dyad"]
        self.actor = Actor(principal="in-frame-fleet", role=ActorRole.READ_ONLY)

    def _eval(self, raw_stdout: str) -> dict:
        payload = parse_spark_probe_output(
            raw_stdout, cooldown_seconds=self.profile.co_resident_cooldown_seconds
        )
        self.assertIsNotNone(payload)
        adapter = SparkTelemetryAdapter(self.profile, lambda: payload)
        snap, _diag = adapter.collect_host(self.now)
        return evaluate_backfill_coordination(
            actor=self.actor,
            snapshot=snap,
            active_reservations=(),
            collected_at=self.now,
            now_utc=self.now,
        )

    def test_admits_when_vllm_warm_idle_and_mem_above_16_gib(self) -> None:
        coord = self._eval(_build_dyad_probe_output())
        self.assertEqual(coord["recommended_action"], "safe_to_run")
        self.assertTrue(coord["safe_to_resume"])
        self.assertEqual(coord["reasons"], [])
        self.assertEqual(
            coord["protected_services"]["units"], ["vllm-inkling", "vllm-qwen4"]
        )
        self.assertTrue(coord["protected_services"]["never_yield"])
        self.assertFalse(coord["non_backfill_gpu_processes"]["active"])
        self.assertEqual(len(coord["co_resident_endpoints"]), 2)

    def test_blocks_when_mem_available_below_16_gib_floor(self) -> None:
        coord = self._eval(_build_dyad_probe_output(mem_avail_kib=16_000_000))  # 15.26 GiB
        self.assertEqual(coord["recommended_action"], "hold_yield")
        self.assertFalse(coord["safe_to_resume"])
        self.assertIn("mem_available_below_guard_floor", coord["reasons"])

    def test_yield_required_when_vllm_running_and_backfill_active(self) -> None:
        coord = self._eval(
            _build_dyad_probe_output(
                apps_lines=[
                    "194419, VLLM::EngineCore, 35924",
                    "200690, VLLM::EngineCore, 30299",
                    "311111, python3, 1800",
                ],
                pid_meta_lines=[
                    "194419,vllm-qwen4,",
                    "200690,vllm-inkling,",
                    "311111,,in_frame_backfill",
                ],
                inframe_workers=["311111,scanner"],
                vllm_endpoints=[
                    "vllm-qwen4,8001,1,1,0,134,qwen4-35b",
                    "vllm-inkling,8002,1,0,0,170,inkling-2-mini",
                ],
            )
        )
        self.assertEqual(coord["recommended_action"], "yield_required")
        self.assertFalse(coord["safe_to_resume"])
        self.assertIn("co_resident_vllm_active", coord["reasons"])

    def test_blocks_when_vllm_waiting_requests_nonzero(self) -> None:
        coord = self._eval(
            _build_dyad_probe_output(
                vllm_endpoints=[
                    "vllm-qwen4,8001,1,0,0,134,qwen4-35b",
                    "vllm-inkling,8002,1,0,2,170,inkling-2-mini",
                ],
            )
        )
        self.assertEqual(coord["recommended_action"], "hold_yield")
        self.assertIn("co_resident_vllm_active", coord["reasons"])

    def test_enforces_cooldown_and_clears_after_expiry(self) -> None:
        # 12 seconds after last traffic -> inside 45s cooldown
        coord_cool = self._eval(
            _build_dyad_probe_output(
                vllm_cooldown_epoch=1_798_590_600,
                vllm_last_active_ts=1_798_590_588.0,
            )
        )
        self.assertEqual(coord_cool["recommended_action"], "hold_yield")
        self.assertIn("co_resident_vllm_cooldown", coord_cool["reasons"])

        # 50 seconds after last traffic -> past 45s cooldown
        coord_ready = self._eval(
            _build_dyad_probe_output(
                vllm_cooldown_epoch=1_798_590_600,
                vllm_last_active_ts=1_798_590_550.0,
            )
        )
        self.assertEqual(coord_ready["recommended_action"], "safe_to_run")
        self.assertEqual(coord_ready["reasons"], [])

    def test_fails_closed_when_vllm_metrics_unavailable_or_missing(self) -> None:
        # probe_ok = 0
        coord_err = self._eval(
            _build_dyad_probe_output(
                vllm_endpoints=[
                    "vllm-qwen4,8001,0,0,0,,",
                    "vllm-inkling,8002,1,0,0,170,inkling-2-mini",
                ],
            )
        )
        self.assertEqual(coord_err["recommended_action"], "hold_yield")
        self.assertIn("co_resident_vllm_metrics_unavailable", coord_err["reasons"])

        # vllm-qwen4 on GPU with zero VLLM_ENDPOINTS reported
        coord_missing = self._eval(_build_dyad_probe_output(vllm_endpoints=[]))
        self.assertEqual(coord_missing["recommended_action"], "hold_yield")
        self.assertIn("co_resident_vllm_metrics_unavailable", coord_missing["reasons"])

    def test_foreign_gpu_process_still_blocks_even_when_vllm_idle(self) -> None:
        coord = self._eval(
            _build_dyad_probe_output(
                apps_lines=[
                    "194419, VLLM::EngineCore, 35924",
                    "200690, VLLM::EngineCore, 30299",
                    "999001, python3, 4096",
                ],
                pid_meta_lines=[
                    "194419,vllm-qwen4,",
                    "200690,vllm-inkling,",
                    "999001,,",
                ],
            )
        )
        self.assertEqual(coord["recommended_action"], "hold_yield")
        self.assertIn("non_backfill_gpu_process_active", coord["reasons"])
        self.assertTrue(coord["non_backfill_gpu_processes"]["active"])


if __name__ == "__main__":
    unittest.main()
