"""Tests for native Windows readiness (:8099), DucasseHttpReadinessLoader, and gpu_backfill_pool."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from gpu_broker.backfill import evaluate_backfill_coordination, evaluate_backfill_pool
from gpu_broker.live_probes import DucasseHttpReadinessLoader, default_fleet_profiles
from gpu_broker.models import Actor, ActorRole, HostSnapshot, TelemetryConfidence
from gpu_broker.telemetry import DucasseTelemetryAdapter
from gpu_broker.windows_readiness import evaluate_readiness


class WindowsReadinessTests(unittest.TestCase):
    def _eval(self, **overrides):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kwargs = dict(
                host_id="ducasse",
                bind_host="192.168.10.100",
                idle_threshold_s=600,
                max_gpu_util_pct=15.0,
                min_vram_free_gib=8.0,
                pause_file=root / "pause",
                worker_dir=root / "worker",
                gpu={
                    "gpu_ok": True,
                    "gpu_name": "NVIDIA GeForce RTX 4080",
                    "vram_total_gib": 15.99,
                    "vram_used_gib": 1.8,
                    "vram_free_gib": 14.0,
                    "gpu_util_pct": 2.0,
                    "gpu_temp_c": 36.0,
                    "gpu_power_w": 11.0,
                },
                interactive_and_idle=(True, 900.0),
                sys_mem=(64.0, 48.0, "normal"),
                disk=(1500.0, 20.0),
                gpu_processes=[],
                active_holds=[],
            )
            kwargs.update(overrides)
            return evaluate_readiness(**kwargs)

    def test_ready_when_idle_and_gpu_quiet(self):
        snap = self._eval()
        self.assertTrue(snap["ready_for_fleet"])
        self.assertEqual(snap["ready_reason"], "ready")

    def test_blocked_when_user_active(self):
        snap = self._eval(interactive_and_idle=(True, 45.0))
        self.assertFalse(snap["ready_for_fleet"])
        self.assertIn("user_active", snap["ready_reason"])

    def test_blocked_when_session_non_interactive(self):
        snap = self._eval(interactive_and_idle=(False, None))
        self.assertFalse(snap["ready_for_fleet"])
        self.assertEqual(snap["ready_reason"], "non_interactive_session")

    def test_blocked_when_gpu_busy_without_inframe(self):
        snap = self._eval(
            gpu={
                "gpu_ok": True,
                "gpu_name": "NVIDIA GeForce RTX 4080",
                "vram_total_gib": 15.99,
                "vram_used_gib": 4.0,
                "vram_free_gib": 11.9,
                "gpu_util_pct": 42.0,
                "gpu_temp_c": 52.0,
                "gpu_power_w": 110.0,
            }
        )
        self.assertFalse(snap["ready_for_fleet"])
        self.assertIn("gpu_busy", snap["ready_reason"])

    def test_inframe_own_gpu_util_does_not_self_block_while_user_idle(self):
        snap = self._eval(
            gpu={
                "gpu_ok": True,
                "gpu_name": "NVIDIA GeForce RTX 4080",
                "vram_total_gib": 15.99,
                "vram_used_gib": 4.2,
                "vram_free_gib": 11.5,
                "gpu_util_pct": 85.0,
                "gpu_temp_c": 61.0,
                "gpu_power_w": 140.0,
            },
            gpu_processes=[{"pid": 1234, "name": "inframe", "workload": "inframe", "memory_gib": 2.4}],
        )
        self.assertTrue(snap["ready_for_fleet"])

    def test_blocked_on_broker_hold(self):
        snap = self._eval(active_holds=["hold-123"])
        self.assertFalse(snap["ready_for_fleet"])
        self.assertIn("broker_hold", snap["ready_reason"])


class DucasseHttpLoaderAndBackfillPoolTests(unittest.TestCase):
    def test_loader_maps_readiness_json_to_ducasse_snapshot(self):
        raw = json.dumps(
            {
                "observed_at": "2026-12-29T23:55:00+00:00",
                "gpu_ok": True,
                "gpu_name": "NVIDIA GeForce RTX 4080",
                "vram_total_gib": 15.99,
                "vram_used_gib": 1.85,
                "vram_free_gib": 13.8,
                "gpu_util_pct": 3.0,
                "system_ram_total_gib": 63.92,
                "system_ram_available_gib": 48.1,
                "disk_free_gib": 1515.0,
                "disk_used_pct": 20.0,
                "ready_for_fleet": True,
                "active_holds": [],
                "gpu_processes": [],
            }
        )
        payload = DucasseHttpReadinessLoader.parse_readiness_json(raw)
        self.assertIsNotNone(payload)
        self.assertFalse(payload.desktop_active_override)
        profile = default_fleet_profiles()["ducasse"]
        self.assertIn("in-frame", profile.runtimes)
        self.assertNotIn("ollama", profile.runtimes)
        adapter = DucasseTelemetryAdapter(profile, lambda: payload)
        snap, _ = adapter.collect_host(datetime(2026, 12, 29, 23, 55, 5, tzinfo=timezone.utc))
        self.assertEqual(snap.telemetry_confidence, TelemetryConfidence.FRESH)
        self.assertFalse(snap.human_desktop_active)
        self.assertAlmostEqual(snap.free_vram_gib, 13.8, places=1)

    def test_backfill_pool_includes_cuda_hosts_and_excludes_machen(self):
        now = datetime(2026, 12, 29, 23, 56, 0, tzinfo=timezone.utc)
        profiles = default_fleet_profiles()
        snaps = [
            HostSnapshot(
                host_id="monad",
                os="linux",
                gpu_model="GB10",
                total_vram_gib=128.0,
                free_vram_gib=115.0,
                mem_available_gib=115.0,
                disk_free_gib=2500.0,
                disk_used_pct=30.0,
                runtimes=profiles["monad"].runtimes,
                is_workstation=False,
                allow_automatic_spillover=True,
                telemetry_confidence=TelemetryConfidence.FRESH,
                observed_at=now,
            ),
            HostSnapshot(
                host_id="ducasse",
                os="windows",
                gpu_model="RTX 4080",
                total_vram_gib=16.0,
                free_vram_gib=13.8,
                mem_available_gib=48.0,
                disk_free_gib=1500.0,
                disk_used_pct=20.0,
                runtimes=profiles["ducasse"].runtimes,
                is_workstation=True,
                human_desktop_active=True,
                allow_automatic_spillover=True,
                telemetry_confidence=TelemetryConfidence.FRESH,
                observed_at=now,
            ),
            HostSnapshot(
                host_id="machen",
                os="macos",
                gpu_model="Apple M4 Max",
                total_vram_gib=128.0,
                free_vram_gib=95.0,
                mem_available_gib=95.0,
                disk_free_gib=1800.0,
                disk_used_pct=25.0,
                runtimes=profiles["machen"].runtimes,
                is_workstation=True,
                human_desktop_active=False,
                allow_automatic_spillover=False,
                telemetry_confidence=TelemetryConfidence.FRESH,
                observed_at=now,
            ),
        ]
        actor = Actor(principal="inframe", role=ActorRole.READ_ONLY)
        pool = evaluate_backfill_pool(
            actor=actor,
            snapshots=snaps,
            active_reservations=(),
            active_preemption_holds_by_host={},
            collected_at=now,
            now_utc=now,
        )
        self.assertEqual([h["host_id"] for h in pool["eligible_hosts"]], ["monad", "ducasse"])
        self.assertEqual([h["host_id"] for h in pool["excluded_hosts"]], ["machen"])
        self.assertEqual(pool["ready_host_ids"], ["monad"])
        self.assertEqual(pool["eligible_hosts"][1]["worker_profile"], "windows_cuda_single")

        # Direct coordination query against machen is also denied by policy
        machen_coord = evaluate_backfill_coordination(
            actor=actor,
            snapshot=snaps[2],
            active_reservations=(),
            collected_at=now,
            now_utc=now,
        )
        self.assertIn("backfill_not_permitted_by_host_policy", machen_coord["reasons"])
        self.assertFalse(machen_coord["safe_to_resume"])


if __name__ == "__main__":
    unittest.main()
