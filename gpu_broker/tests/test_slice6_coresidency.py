"""Tests for Slice 6: empirical co-residency ledger, priority tiers,
operator overrides with P0.5 baseline migration, and capability discovery."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from gpu_broker.coresidency import (
    CapabilityBinding,
    ComputeClass,
    CoResidentRequest,
    CoResidencyStore,
    DEFAULT_SPARK_OS_RESERVE_GIB,
    HostCapacityState,
    OperatorOverride,
    PriorityTier,
    ResidentAllocation,
    ResidentState,
    flush_model_page_cache,
    main as cli_main,
    plan_coresident_placement,
    plan_operator_reserve,
    resolve_capability,
)


def _spark_host(
    host_id: str,
    residents: tuple[ResidentAllocation, ...] = (),
    overrides: tuple[OperatorOverride, ...] = (),
    reachable: bool = True,
) -> HostCapacityState:
    return HostCapacityState(
        host_id=host_id,
        host_arch="spark-gb10",
        total_usable_gib=121.7,
        os_reserve_gib=DEFAULT_SPARK_OS_RESERVE_GIB,
        capabilities=frozenset({"cuda", "gb10-unified", "nvfp4", "llm", "image-gen"}),
        reachable=reachable,
        residents=residents,
        overrides=overrides,
    )


def _ducasse_host(
    residents: tuple[ResidentAllocation, ...] = (),
    desktop_busy: bool = False,
) -> HostCapacityState:
    return HostCapacityState(
        host_id="ducasse",
        host_arch="windows-rtx",
        total_usable_gib=16.0,
        os_reserve_gib=2.0,
        capabilities=frozenset({"cuda", "windows-rtx", "llm-small"}),
        reachable=True,
        desktop_busy=desktop_busy,
        residents=residents,
    )


def _machen_host(residents: tuple[ResidentAllocation, ...] = ()) -> HostCapacityState:
    return HostCapacityState(
        host_id="machen",
        host_arch="apple-mlx",
        total_usable_gib=48.0,
        os_reserve_gib=12.0,
        capabilities=frozenset({"apple-mlx", "llm-small"}),
        reachable=True,
        residents=residents,
    )


class Slice6CoResidencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "broker.sqlite3"
        self.store = CoResidencyStore(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_empirical_profile_updates_budget_from_samples(self) -> None:
        seed = self.store.upsert_profile_seed(
            workload_id="ltx-2.5",
            host_arch="spark-gb10",
            workload_kind="video-gen",
            compute_class=ComputeClass.DIFFUSION_BURST,
            seed_peak_gib=90.0,
            exclusive_compute=False,
        )
        self.assertEqual(seed.effective_memory_budget_gib(), 90.0)
        self.assertEqual(seed.sample_count, 0)

        # Real observed runs show LTX-2.5 actually peaks around 68-72 GiB
        self.store.record_sample(
            workload_id="ltx-2.5",
            host_id="monad",
            host_arch="spark-gb10",
            idle_gib=42.0,
            peak_gib=68.4,
            startup_seconds=18.0,
        )
        prof = self.store.record_sample(
            workload_id="ltx-2.5",
            host_id="dyad",
            host_arch="spark-gb10",
            idle_gib=44.0,
            peak_gib=71.8,
            startup_seconds=20.0,
        )
        self.assertEqual(prof.sample_count, 2)
        self.assertEqual(prof.observed_idle_gib, 43.0)
        self.assertEqual(prof.observed_peak_gib, 71.8)
        self.assertEqual(prof.effective_memory_budget_gib(), 71.8)
        self.assertEqual(prof.median_startup_seconds, 19.0)

    def test_ltx_and_small_llm_coreside_when_empirical_peaks_fit(self) -> None:
        # 121.7 - 16.0 OS reserve = 105.7 GiB schedulable.
        # LTX-2.5 measured peak 71.8 GiB + Inkling-2-Mini measured peak 24.5 GiB = 96.3 GiB <= 105.7 GiB!
        self.store.record_sample(
            workload_id="inkling-2-mini",
            host_id="dyad",
            host_arch="spark-gb10",
            idle_gib=21.0,
            peak_gib=24.5,
            tokens_per_sec=92.0,
        )
        ltx_res = ResidentAllocation(
            allocation_id="alloc-ltx",
            host_id="monad",
            workload_id="ltx-2.5",
            model_id="ltx-2.5",
            endpoint_url="http://monad:9000",
            priority=PriorityTier.P2_BATCH,
            state=ResidentState.ACTIVE,
            memory_gib=71.8,
        )
        hosts = [_spark_host("monad", residents=(ltx_res,))]
        plan = plan_coresident_placement(
            CoResidentRequest(
                workload_id="inkling-2-mini",
                model_id="inkling-2-mini",
                priority=PriorityTier.P1_INTERACTIVE,
                required_capabilities=frozenset({"cuda"}),
            ),
            hosts,
            self.store.list_profiles(),
        )
        self.assertEqual(plan.action, "launch_coresident")
        self.assertEqual(plan.host_id, "monad")
        self.assertEqual(plan.required_memory_gib, 24.5)
        self.assertAlmostEqual(plan.projected_free_gib or 0.0, 9.4, places=1)
        self.assertEqual(plan.evict_allocations, ())

    def test_idle_image_model_is_evicted_before_active_work_and_p0_never_evicted(self) -> None:
        self.store.record_sample(
            workload_id="nemochonk-nano",
            host_id="monad",
            host_arch="spark-gb10",
            idle_gib=65.0,
            peak_gib=72.0,
        )
        idle_img = ResidentAllocation(
            allocation_id="alloc-idle-img",
            host_id="monad",
            workload_id="ideogram-4.6",
            model_id="ideogram-4.6",
            endpoint_url="http://monad:9000",
            priority=PriorityTier.P1_INTERACTIVE,
            state=ResidentState.IDLE_RESIDENT,
            memory_gib=42.0,
        )
        p0_daemon = ResidentAllocation(
            allocation_id="alloc-prose",
            host_id="dyad",
            workload_id="prose-detector",
            model_id="prose-detector",
            endpoint_url="http://dyad:8087",
            priority=PriorityTier.P0_PROTECTED,
            state=ResidentState.ACTIVE,
            memory_gib=45.0,
        )
        hosts = [
            _spark_host("monad", residents=(idle_img,)),
            _spark_host("dyad", residents=(p0_daemon,)),
        ]
        plan = plan_coresident_placement(
            CoResidentRequest(
                workload_id="nemochonk-nano",
                model_id="nemochonk-nano",
                priority=PriorityTier.P1_INTERACTIVE,
                required_capabilities=frozenset({"cuda"}),
            ),
            hosts,
            self.store.list_profiles(),
        )
        self.assertEqual(plan.action, "evict_and_launch")
        self.assertEqual(plan.host_id, "monad")
        self.assertEqual([a.allocation_id for a in plan.evict_allocations], ["alloc-idle-img"])

    def test_operator_training_reserve_plans_zero_downtime_baseline_migration(self) -> None:
        baseline = ResidentAllocation(
            allocation_id="alloc-baseline",
            host_id="monad",
            workload_id="inkling-2-mini",
            model_id="inkling-2-mini",
            endpoint_url="http://monad:8002/v1",
            priority=PriorityTier.P05_BASELINE,
            state=ResidentState.ACTIVE,
            memory_gib=24.0,
            migratable=True,
        )
        backfill = ResidentAllocation(
            allocation_id="alloc-inframe",
            host_id="monad",
            workload_id="inframe-worker",
            model_id="inframe",
            endpoint_url=None,
            priority=PriorityTier.P3_BACKFILL,
            state=ResidentState.ACTIVE,
            memory_gib=18.0,
        )
        hosts = [
            _spark_host("monad", residents=(baseline, backfill)),
            _spark_host("dyad", residents=()),
        ]
        ov = self.store.create_override(
            host_id="monad",
            kind="reserve_host",
            reason="prep monad for training run",
            owner="marc",
        )
        reserve_plan = plan_operator_reserve(ov, hosts, self.store.list_profiles())
        self.assertTrue(reserve_plan.ready_to_drain)
        self.assertEqual(len(reserve_plan.baseline_migrations), 1)
        self.assertEqual(reserve_plan.baseline_migrations[0].source_host_id, "monad")
        self.assertEqual(reserve_plan.baseline_migrations[0].target_host_id, "dyad")
        self.assertTrue(reserve_plan.baseline_migrations[0].feasible)
        self.assertEqual([a.allocation_id for a in reserve_plan.evict_allocations], ["alloc-inframe"])

    def test_capability_resolution_direct_vs_managed_hosted_fallback(self) -> None:
        self.store.record_sample(
            workload_id="inkling-2-mini",
            host_id="dyad",
            host_arch="spark-gb10",
            idle_gib=21.0,
            peak_gib=24.0,
        )
        binding = CapabilityBinding(
            capability="llm:tools-fast",
            local_workload_id="inkling-2-mini",
            local_model_id="inkling-2-mini",
            default_priority=PriorityTier.P1_INTERACTIVE,
            required_capabilities=frozenset({"cuda"}),
            allow_hosted_fallback=True,
            hosted_gateway_url="https://control-plane.example.ts.net:18490/v1",
            hosted_model_id="claude-sonnet-4-6",
            hosted_token_scope="app:default:llm-fallback",
        )
        self.store.upsert_capability(binding)
        reloaded = self.store.get_capability("llm:tools-fast")
        self.assertIsNotNone(reloaded)

        # Case 1: warm resident -> direct LAN endpoint (no proxy!)
        warm = ResidentAllocation(
            allocation_id="alloc-warm",
            host_id="dyad",
            workload_id="inkling-2-mini",
            model_id="inkling-2-mini",
            endpoint_url="http://dyad:8002/v1",
            priority=PriorityTier.P05_BASELINE,
            state=ResidentState.ACTIVE,
            memory_gib=24.0,
            migratable=True,
        )
        res_direct = resolve_capability(reloaded, [_spark_host("dyad", residents=(warm,))], self.store.list_profiles())
        self.assertEqual(res_direct.mode, "direct")
        self.assertEqual(res_direct.base_url, "http://dyad:8002/v1")
        self.assertFalse(res_direct.fallback_used)

        # Case 2: both Sparks locked in P0 training -> automatic managed hosted fallback
        ov_m = self.store.create_override(host_id="monad", kind="reserve_host", reason="training", owner="marc")
        ov_d = self.store.create_override(host_id="dyad", kind="reserve_host", reason="training", owner="marc")
        res_fallback = resolve_capability(
            reloaded,
            [
                _spark_host("monad", overrides=(ov_m,)),
                _spark_host("dyad", overrides=(ov_d,)),
            ],
            self.store.list_profiles(),
        )
        self.assertEqual(res_fallback.mode, "managed_hosted")
        self.assertTrue(res_fallback.fallback_used)
        self.assertEqual(res_fallback.scoped_token_ref, "app:default:llm-fallback")

    def test_heterogeneous_ducasse_and_machen_small_model_placement(self) -> None:
        self.store.record_sample(
            workload_id="small-embed-8b",
            host_id="ducasse",
            host_arch="windows-rtx",
            idle_gib=6.0,
            peak_gib=7.5,
        )
        self.store.record_sample(
            workload_id="small-embed-8b",
            host_id="machen",
            host_arch="apple-mlx",
            idle_gib=6.5,
            peak_gib=8.0,
        )
        # When ducasse desktop is busy, P2 batch avoids ducasse and picks machen!
        hosts = [_ducasse_host(desktop_busy=True), _machen_host()]
        plan = plan_coresident_placement(
            CoResidentRequest(
                workload_id="small-embed-8b",
                model_id="small-embed-8b",
                priority=PriorityTier.P2_BATCH,
                required_capabilities=frozenset({"llm-small"}),
            ),
            hosts,
            self.store.list_profiles(),
        )
        self.assertEqual(plan.action, "launch_coresident")
        self.assertEqual(plan.host_id, "machen")

        # When ducasse is idle, it happily takes small workloads
        plan_idle = plan_coresident_placement(
            CoResidentRequest(
                workload_id="small-embed-8b",
                model_id="small-embed-8b",
                priority=PriorityTier.P1_INTERACTIVE,
                required_capabilities=frozenset({"llm-small"}),
                preferred_host_id="ducasse",
            ),
            [_ducasse_host(desktop_busy=False), _machen_host()],
            self.store.list_profiles(),
        )
        self.assertEqual(plan_idle.host_id, "ducasse")

    def test_real_world_sdxl_interactive_spillover_to_non_idle_ducasse_when_sparks_busy(self) -> None:
        """Empirical 2026-12-29 case: both Sparks saturated by vLLM, ducasse RTX 4080
        non-idle desktop (3.49 GiB used, 12.18 GiB free) runs interactive SDXL 768x768
        (measured 6.58 GiB idle / 6.80 GiB peak delta, 9.03s cold / 4.09s warm)."""
        self.store.record_sample(
            workload_id="sdxl-base-1.0",
            host_id="ducasse",
            host_arch="windows-rtx",
            workload_kind="diffusion",
            compute_class=ComputeClass.DIFFUSION_BURST,
            idle_gib=6.58,
            peak_gib=6.80,
            startup_seconds=9.03,
        )
        monad_busy = HostCapacityState(
            host_id="monad",
            host_arch="spark-gb10",
            total_usable_gib=121.69,
            os_reserve_gib=16.0,
            capabilities=frozenset({"llm", "comfyui", "image-gen"}),
            residents=(
                ResidentAllocation(
                    allocation_id="alloc-monad-1",
                    host_id="monad",
                    workload_id="nemochonk-nano",
                    model_id="nemochonk-nano",
                    endpoint_url="http://monad:8000/v1",
                    priority=PriorityTier.P1_INTERACTIVE,
                    state=ResidentState.ACTIVE,
                    memory_gib=100.0,
                ),
            ),
        )
        dyad_busy = HostCapacityState(
            host_id="dyad",
            host_arch="spark-gb10",
            total_usable_gib=121.69,
            os_reserve_gib=16.0,
            capabilities=frozenset({"llm", "comfyui", "image-gen"}),
            residents=(
                ResidentAllocation(
                    allocation_id="alloc-dyad-1",
                    host_id="dyad",
                    workload_id="qwen4-35b",
                    model_id="qwen4-35b",
                    endpoint_url="http://dyad:8000/v1",
                    priority=PriorityTier.P1_INTERACTIVE,
                    state=ResidentState.ACTIVE,
                    memory_gib=100.0,
                ),
            ),
        )
        ducasse_non_idle = HostCapacityState(
            host_id="ducasse",
            host_arch="windows-rtx",
            total_usable_gib=12.18,
            os_reserve_gib=2.0,
            capabilities=frozenset({"comfyui", "image-gen", "llm-small"}),
            desktop_busy=True,
        )
        plan = plan_coresident_placement(
            CoResidentRequest(
                workload_id="sdxl-base-1.0",
                model_id="sd_xl_base_1.0_0.9vae.safetensors",
                priority=PriorityTier.P1_INTERACTIVE,
                required_capabilities=frozenset({"comfyui", "image-gen"}),
            ),
            [monad_busy, dyad_busy, ducasse_non_idle],
            self.store.list_profiles(),
        )
        self.assertEqual(plan.action, "launch_coresident")
        self.assertEqual(plan.host_id, "ducasse")
        self.assertAlmostEqual(plan.required_memory_gib, 6.80, places=2)

        # P2 batch must still avoid non-idle ducasse!
        plan_batch = plan_coresident_placement(
            CoResidentRequest(
                workload_id="sdxl-base-1.0",
                model_id="sd_xl_base_1.0_0.9vae.safetensors",
                priority=PriorityTier.P2_BATCH,
                required_capabilities=frozenset({"comfyui", "image-gen"}),
            ),
            [monad_busy, dyad_busy, ducasse_non_idle],
            self.store.list_profiles(),
        )
        self.assertNotEqual(plan_batch.host_id, "ducasse")

    def test_cli_record_sample_and_override_lifecycle(self) -> None:
        rc = cli_main([
            "--db", str(self.db_path),
            "record-sample",
            "--workload", "qwen4-35b",
            "--host", "dyad",
            "--peak-gib", "52.4",
            "--idle-gib", "48.1",
            "--tps", "64.2",
        ])
        self.assertEqual(rc, 0)
        prof = self.store.get_profile("qwen4-35b", "spark-gb10")
        self.assertIsNotNone(prof)
        assert prof is not None
        self.assertEqual(prof.observed_peak_gib, 52.4)
        self.assertEqual(prof.median_tokens_per_sec, 64.2)


    def test_flush_model_page_cache_handles_files_and_missing_paths(self) -> None:
        sample_file = Path(self._tmp.name) / "weights.safetensors"
        sample_file.write_bytes(b"0" * 4096)
        res = flush_model_page_cache([sample_file, Path(self._tmp.name) / "does-not-exist"])
        self.assertEqual(res["advised_files"], 1)
        self.assertEqual(res["advised_bytes"], 4096)

if __name__ == "__main__":
    unittest.main()
