"""Unit tests for Slice 7: Dual-Spark preemption, media lifecycle + benchmark capture, and Machen control."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from gpu_broker.coresidency import CoResidencyStore
from gpu_broker.machen_control import (
    MACHEN_MEMORY_CAP_GIB,
    MachenEvictionController,
    plan_machen_eviction,
)
from gpu_broker.media_lifecycle import (
    MediaExecutionOutcome,
    MediaJobSpec,
    MediaLifecycleManager,
    parse_guard_metrics,
)
from gpu_broker.models import Actor, ActorRole, HostSnapshot, ObservedHoldMarker, ObservedWorker, TelemetryConfidence
from gpu_broker.preemption import LocalDirHoldMarkerBackend
from gpu_broker.service import BrokerService
from gpu_broker.spark_preempt import (
    MultiSparkKeeper,
    SparkPreemptionController,
    SparkPreemptionStore,
)
from gpu_broker.store import BrokerStore
from gpu_broker.live_probes import default_fleet_profiles
from gpu_broker.telemetry import FleetTelemetryCollector, SparkTelemetryAdapter


class _StubSparkProbe:
    def __init__(self, *, now_fn, marker_backend: LocalDirHoldMarkerBackend | None = None) -> None:
        self._now_fn = now_fn
        self._marker_backend = marker_backend

    def __call__(self):
        from gpu_broker.telemetry import SparkRawPayload

        markers = self._marker_backend.observe_markers() if self._marker_backend else ()
        return SparkRawPayload(
            observed_at=self._now_fn(),
            nvidia_smi_gpu_csv="NVIDIA GB10, [N/A], [N/A], [N/A], 12",
            nvidia_smi_apps_csv="",
            proc_meminfo="MemTotal:       125534208 kB\nMemAvailable:   113246208 kB\n",
            df_output="Filesystem 1B-blocks Used Available Use% Mounted on\n/dev/nvme0n1 3800000000000 1800000000000 2000000000000 48% /\n",
            active_locks=(),
            lock_probe_ok=True,
            process_probe_ok=True,
            observed_workers=(),
            observed_hold_markers=tuple(markers),
        )


class _StubOmlxBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def model_action(self, model_id: str, action: str) -> dict:
        self.calls.append((model_id, action))
        return {"ok": True, "model_id": model_id, "action": action, "returncode": 0, "response": "{}"}


class TestDualSparkPreemption(unittest.TestCase):
    def test_monad_and_dyad_holds_are_isolated_and_visible_to_backfill_coordination(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "broker.sqlite3"
            monad_holds = Path(td) / "monad-holds"
            dyad_holds = Path(td) / "dyad-holds"

            now = datetime(2026, 12, 29, 22, 0, 0, tzinfo=timezone.utc)
            b_store = BrokerStore(db)
            monad_ps = SparkPreemptionStore(db, "monad")
            dyad_ps = SparkPreemptionStore(db, "dyad")

            profiles = default_fleet_profiles()
            monad_backend = LocalDirHoldMarkerBackend(monad_holds)
            monad_adapter = SparkTelemetryAdapter(profiles["monad"], _StubSparkProbe(now_fn=lambda: now, marker_backend=monad_backend))
            dyad_backend = LocalDirHoldMarkerBackend(dyad_holds)
            dyad_adapter = SparkTelemetryAdapter(profiles["dyad"], _StubSparkProbe(now_fn=lambda: now, marker_backend=dyad_backend))

            monad_ctrl = SparkPreemptionController(
                host_id="monad",
                broker_store=b_store,
                preemption_store=monad_ps,
                spark_adapter=monad_adapter,
                marker_backend=monad_backend,
                clock=lambda: now,
            )
            dyad_ctrl = SparkPreemptionController(
                host_id="dyad",
                broker_store=b_store,
                preemption_store=dyad_ps,
                spark_adapter=dyad_adapter,
                marker_backend=dyad_backend,
                clock=lambda: now,
            )

            owner = Actor(principal="owner", role=ActorRole.OWNER)
            beg = monad_ctrl.begin(owner, reason="ideogram-4.6 render", ttl_seconds=120)
            hid = beg["hold"]["hold_id"]
            self.assertTrue((monad_holds / f"{hid}.hold").is_file())
            self.assertEqual(list(dyad_holds.glob("*.hold")), [])

            # Backfill coordination on monad MUST see the active monad hold; dyad MUST NOT.
            collector = FleetTelemetryCollector([monad_adapter, dyad_adapter])
            svc = BrokerService(b_store, collector, clock=lambda: now)
            monad_coord = svc.backfill_coordination(owner, host_id="monad")
            dyad_coord = svc.backfill_coordination(owner, host_id="dyad")
            self.assertFalse(monad_coord["safe_to_resume"])
            self.assertIn("ambrose_preemption_hold_active", monad_coord["reasons"])
            self.assertTrue(dyad_coord["safe_to_resume"])

            # Release monad hold -> marker removed & safe_to_resume restored
            end_res = monad_ctrl.end(owner, hold_id=hid)
            self.assertTrue(end_res["sync_ok"])
            self.assertFalse((monad_holds / f"{hid}.hold").exists())
            self.assertTrue(svc.backfill_coordination(owner, host_id="monad")["safe_to_resume"])

            # MultiSparkKeeper makes ZERO backend syncs when both hosts are idle
            keeper = MultiSparkKeeper({"monad": monad_ctrl, "dyad": dyad_ctrl}, clock=lambda: now)
            tick_res, _ = keeper.tick(pid=1234, started_at=now, last_heartbeat_at=None)
            self.assertFalse(tick_res["monad"]["synced_with_host"])
            self.assertFalse(tick_res["dyad"]["synced_with_host"])

            monad_ps.close()
            dyad_ps.close()
            b_store.close()


class TestMediaLifecycleAndBenchmarks(unittest.TestCase):
    def test_acquire_yield_run_release_and_persist_profile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "broker.sqlite3"
            monad_holds = Path(td) / "monad-holds"
            log_path = Path(td) / "media_benchmarks.jsonl"

            b_store = BrokerStore(db)
            ps = SparkPreemptionStore(db, "monad")
            cs = CoResidencyStore(db)

            mb = LocalDirHoldMarkerBackend(monad_holds)
            probe = _StubSparkProbe(now_fn=lambda: datetime.now(timezone.utc), marker_backend=mb)
            adapter = SparkTelemetryAdapter(default_fleet_profiles()["monad"], probe)
            ctrl = SparkPreemptionController(
                host_id="monad",
                broker_store=b_store,
                preemption_store=ps,
                spark_adapter=adapter,
                marker_backend=mb,
            )
            mgr = MediaLifecycleManager(
                coresidency_store=cs,
                spark_controllers={"monad": ctrl},
                benchmark_log_path=log_path,
            )

            seen_hold_during_run = []

            def fake_run() -> MediaExecutionOutcome:
                seen_hold_during_run.extend(list(monad_holds.glob("*.hold")))
                return MediaExecutionOutcome(
                    returncode=0,
                    duration_s=21.5,
                    peak_gib=38.4,
                    startup_s=6.2,
                    unit_latency_s=15.3,
                    units=1,
                    status="ok",
                )

            res = mgr.run_managed_job(
                MediaJobSpec(workload_id="ideogram-4.6", host_id="monad", workload_kind="image", wait_timeout_seconds=1.0),
                fake_run,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(len(seen_hold_during_run), 1)
            # Hold must be released after job completes
            self.assertEqual(list(monad_holds.glob("*.hold")), [])
            self.assertEqual(ps.list_holds(include_inactive=False), [])

            # Empirical profile must be recorded in CoResidencyStore + JSONL
            prof = cs.get_profile("ideogram-4.6", "spark-gb10")
            self.assertIsNotNone(prof)
            self.assertAlmostEqual(prof.observed_peak_gib, 38.4, places=1)
            self.assertAlmostEqual(prof.median_startup_seconds, 6.2, places=1)
            self.assertTrue(log_path.is_file())

            # Receipt ingestion must be idempotent
            receipt_lines = [
                json.dumps(
                    {
                        "timestamp": 1798580140.15,
                        "model": "ideogram-4.6",
                        "kind": "image",
                        "duration_s": 231.8,
                        "peak_memory_bytes": int(38.32 * (1024**3)),
                        "status": "ok",
                    }
                )
            ]
            ing1 = mgr.ingest_receipts_jsonl(receipt_lines, host_id="monad")
            ing2 = mgr.ingest_receipts_jsonl(receipt_lines, host_id="monad")
            self.assertEqual(ing1["ingested"], 1)
            self.assertEqual(ing2["ingested"], 0)
            self.assertEqual(ing2["skipped"], 1)

            ps.close()
            b_store.close()

    def test_parse_guard_metrics(self) -> None:
        sample = "unload {'peakGiB': 38.32, 'elapsed': 231.83, 'rss': 12.1}"
        m = parse_guard_metrics(sample)
        self.assertAlmostEqual(m["peak_gib"], 38.32, places=2)
        self.assertAlmostEqual(m["elapsed_s"], 231.83, places=2)


class TestMachenReadinessAndEviction(unittest.TestCase):
    def _base_readiness(self, **overrides) -> dict:
        rd = {
            "total_memory_gib": 128.0,
            "mem_available_gib": 78.5,
            "memory_pressure": "normal",
            "power_source": "ac",
            "on_home_lan": True,
            "omlx_memory_used_gib": 34.44,
            "omlx_active_requests": 0,
            "omlx_waiting_requests": 0,
            "mlx_warm_models": ["qwen4-35b"],
            "omlx_loaded_details": {
                "qwen4-35b": {"loaded": True, "pinned": False, "estimated_gib": 34.44, "last_access": 100.0}
            },
        }
        rd.update(overrides)
        return rd

    def test_fits_without_eviction_under_cap(self) -> None:
        plan = plan_machen_eviction(self._base_readiness(), need_gib=26.0)
        self.assertTrue(plan.admitted)
        self.assertEqual(plan.evict_models, ())

    def test_evicts_idle_warm_model_when_heavier_job_needs_cap_headroom(self) -> None:
        plan = plan_machen_eviction(self._base_readiness(), need_gib=48.0)
        self.assertTrue(plan.admitted)
        self.assertEqual(plan.evict_models, ("qwen4-35b",))

    def test_refuses_on_battery_or_active_requests_or_off_lan(self) -> None:
        self.assertFalse(plan_machen_eviction(self._base_readiness(power_source="battery"), need_gib=20.0).admitted)
        self.assertFalse(plan_machen_eviction(self._base_readiness(on_home_lan=False), need_gib=20.0).admitted)
        self.assertFalse(plan_machen_eviction(self._base_readiness(omlx_active_requests=1), need_gib=48.0).admitted)
        self.assertFalse(plan_machen_eviction(self._base_readiness(), need_gib=MACHEN_MEMORY_CAP_GIB + 5.0).admitted)

    def test_controller_executes_unload_and_restore(self) -> None:
        rd_state = [self._base_readiness()]
        backend = _StubOmlxBackend()
        ctrl = MachenEvictionController(
            readiness_loader=lambda: rd_state[0],
            action_backend=backend,
        )
        prep = ctrl.prepare_for_workload(need_gib=50.0, dry_run=False)
        self.assertTrue(prep["ok"])
        self.assertEqual(backend.calls, [("qwen4-35b", "unload")])
        rest = ctrl.restore_models(prep["evicted_models"])
        self.assertTrue(rest["ok"])
        self.assertEqual(backend.calls, [("qwen4-35b", "unload"), ("qwen4-35b", "load")])


if __name__ == "__main__":
    unittest.main()
