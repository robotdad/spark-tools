"""Offline fixture test suite for the Ambrose GPU Broker (Slice 1 + checkpoint hardening)."""

from __future__ import annotations

import json
import unittest
from datetime import timedelta

from gpu_broker import (
    DecisionKind,
    EtaSource,
    GpuProcess,
    GuardMode,
    JobEvidenceSource,
    JobLifecycleState,
    JobObservation,
    LeaseKind,
    LeaseState,
    PlacementRequest,
    ReservationRecord,
    TelemetryConfidence,
    WorkloadClass,
    WorkloadType,
    evaluate_placement,
    evaluate_reservation,
    explicit_owner_release,
    format_shadow_cauldron_response,
    unmaterialized_vram_gib,
)
from gpu_broker.tests.fixtures import (
    BASE_TIME,
    make_ducasse,
    make_dyad,
    make_machen,
    make_monad,
)


class TestPeerSymmetryAndConstraints(unittest.TestCase):
    def test_sparks_are_interchangeable_peers_when_guards_match(self) -> None:
        """With matched guards and models, monad and dyad are treated symmetrically."""
        monad = make_monad(
            disk_free_gib=1400.0,
            free_vram_gib=112.0,
            shadow_guard_mode=GuardMode.CO_RESIDENT_ALLOWLIST,
        )
        dyad = make_dyad(
            disk_free_gib=1400.0,
            free_vram_gib=112.0,
            shadow_guard_mode=GuardMode.CO_RESIDENT_ALLOWLIST,
        )
        req = PlacementRequest(
            requester="shadow-cauldron",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.VIDEO_GEN,
            runtime="shadow_comfy",
            model_id="wan2.2-14b-fp8",
            est_vram_gib=45.0,
            requires_exclusive_gpu=True,
            shadow_guard_sensitive=True,
        )
        decision = evaluate_placement(req, [monad, dyad], [], BASE_TIME)
        self.assertEqual(decision.decision, DecisionKind.PLACE)
        self.assertIn(decision.recommended_host, {"monad", "dyad"})
        self.assertEqual(set([decision.recommended_host, *decision.fallback_hosts]), {"monad", "dyad"})

        # Flipping warm model onto monad picks monad; onto dyad picks dyad.
        monad_warm = make_monad(
            warm_models=frozenset({"gemma-4-26b"}),
            warm_endpoints={"gemma-4-26b": "http://monad:9000/v1"},
        )
        dyad_cold = make_dyad(cached_models=frozenset({"gemma-4-26b"}))
        llm_req = PlacementRequest(
            requester="amplifier:ducasse",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.LLM_INFERENCE,
            runtime="vllm",
            model_id="gemma-4-26b",
            est_vram_gib=32.0,
        )
        d1 = evaluate_placement(llm_req, [dyad_cold, monad_warm], [], BASE_TIME)
        self.assertEqual(d1.decision, DecisionKind.REUSE_WARM)
        self.assertEqual(d1.recommended_host, "monad")
        self.assertEqual(d1.recommended_endpoint, "http://monad:9000/v1")

        dyad_warm = make_dyad(
            warm_models=frozenset({"gemma-4-26b"}),
            warm_endpoints={"gemma-4-26b": "http://dyad:8001/v1"},
        )
        monad_cold = make_monad(cached_models=frozenset({"gemma-4-26b"}))
        d2 = evaluate_placement(llm_req, [monad_cold, dyad_warm], [], BASE_TIME)
        self.assertEqual(d2.decision, DecisionKind.REUSE_WARM)
        self.assertEqual(d2.recommended_host, "dyad")
        self.assertEqual(d2.recommended_endpoint, "http://dyad:8001/v1")

    def test_current_dyad_shadow_guard_mismatch_and_prose_detector_respected(self) -> None:
        """Legacy ZERO_FOREIGN_PID guard on dyad rejects Shadow render due to prose-detector."""
        monad = make_monad(shadow_guard_mode=GuardMode.ZERO_FOREIGN_PID)
        dyad = make_dyad(
            include_prose_detector=True,
            shadow_guard_mode=GuardMode.ZERO_FOREIGN_PID,
        )
        req = PlacementRequest(
            requester="shadow-cauldron",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.IMAGE_GEN,
            runtime="shadow_comfy",
            model_id="wan2.2-14b-fp8",
            est_vram_gib=30.0,
            requires_exclusive_gpu=True,
            shadow_guard_sensitive=True,
        )
        decision = evaluate_placement(req, [monad, dyad], [], BASE_TIME)
        self.assertEqual(decision.decision, DecisionKind.PLACE)
        self.assertEqual(decision.recommended_host, "monad")
        self.assertEqual(decision.fallback_hosts, ())
        dyad_eval = next(e for e in decision.evaluations if e.host_id == "dyad")
        self.assertFalse(dyad_eval.eligible_now)
        self.assertIn("shadow_guard_zero_foreign_pid_conflict", dyad_eval.blocking_reasons)

    def test_monad_disk_constraint_blocks_uncached_large_model_but_allows_cached(self) -> None:
        """Monad's 91% full disk blocks uncached large models without blocking cached ones."""
        monad = make_monad(disk_free_gib=260.0, min_disk_free_gib=220.0)
        dyad = make_dyad(disk_free_gib=1433.0, min_disk_free_gib=220.0)

        uncached_req = PlacementRequest(
            requester="codex:ducasse",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.LLM_SERVE,
            runtime="vllm",
            model_id="qwen3.6-35b-fp8",
            est_vram_gib=40.0,
            requires_disk_gib=70.0,
        )
        d_uncached = evaluate_placement(uncached_req, [monad, dyad], [], BASE_TIME)
        self.assertEqual(d_uncached.decision, DecisionKind.PLACE)
        self.assertEqual(d_uncached.recommended_host, "dyad")
        monad_ev = next(e for e in d_uncached.evaluations if e.host_id == "monad")
        self.assertIn("insufficient_disk_headroom", monad_ev.blocking_reasons)

        cached_req = PlacementRequest(
            requester="codex:ducasse",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.IMAGE_GEN,
            runtime="comfyui",
            model_id="sdxl-base",
            est_vram_gib=10.0,
            requires_disk_gib=70.0,
        )
        d_cached = evaluate_placement(cached_req, [monad], [], BASE_TIME)
        self.assertEqual(d_cached.decision, DecisionKind.PLACE)
        self.assertEqual(d_cached.recommended_host, "monad")

    def test_ducasse_compatible_subset_interchangeable_and_respects_16gb_and_desktop(self) -> None:
        """Ducasse accepts compatible <=16 GiB native Windows jobs when Sparks are busy."""
        monad_busy = make_monad()
        dyad_busy = make_dyad()
        ducasse = make_ducasse(free_vram_gib=14.8, human_desktop_active=False)

        busy_reservations = [
            ReservationRecord(
                reservation_id="res-m",
                host_id="monad",
                kind=LeaseKind.ORDINARY,
                state=LeaseState.ACTIVE,
                requester="shadow-cauldron",
                workload_class=WorkloadClass.INTERACTIVE,
                est_vram_gib=45.0,
                requires_exclusive_gpu=True,
                created_at=BASE_TIME - timedelta(minutes=2),
                lease_expires_at=BASE_TIME + timedelta(minutes=13),
            ),
            ReservationRecord(
                reservation_id="res-d",
                host_id="dyad",
                kind=LeaseKind.ORDINARY,
                state=LeaseState.ACTIVE,
                requester="shadow-cauldron",
                workload_class=WorkloadClass.INTERACTIVE,
                est_vram_gib=45.0,
                requires_exclusive_gpu=True,
                created_at=BASE_TIME - timedelta(minutes=2),
                lease_expires_at=BASE_TIME + timedelta(minutes=13),
            ),
        ]

        light_req = PlacementRequest(
            requester="agent:image",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.IMAGE_GEN,
            runtime="comfyui",
            model_id="sdxl-base",
            est_vram_gib=10.0,
        )
        d_light = evaluate_placement(
            light_req, [monad_busy, dyad_busy, ducasse], busy_reservations, BASE_TIME
        )
        self.assertEqual(d_light.decision, DecisionKind.PLACE)
        self.assertEqual(d_light.recommended_host, "ducasse")

        # Heavy 24 GiB job cannot structurally fit ducasse's 16 GiB RTX 4080.
        heavy_req = PlacementRequest(
            requester="agent:video",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.VIDEO_GEN,
            runtime="comfyui",
            model_id="wan2.2-14b-fp8",
            est_vram_gib=24.0,
        )
        d_heavy = evaluate_placement(heavy_req, [ducasse], [], BASE_TIME)
        self.assertEqual(d_heavy.decision, DecisionKind.NO_COMPATIBLE_HOST)

        # Active human desktop workload on ducasse blocks background jobs.
        ducasse_gaming = make_ducasse(human_desktop_active=True, desktop_vram_gib=4.0)
        bg_req = PlacementRequest(
            requester="in-frame:playback",
            workload_class=WorkloadClass.PRIORITY_BACKGROUND,
            workload_type=WorkloadType.MEDIA_ANALYSIS,
            runtime="in_frame",
            est_vram_gib=6.0,
        )
        d_bg = evaluate_placement(bg_req, [ducasse_gaming], [], BASE_TIME)
        self.assertEqual(d_bg.decision, DecisionKind.QUEUE)
        duc_ev = next(e for e in d_bg.evaluations if e.host_id == "ducasse")
        self.assertIn("human_desktop_active", duc_ev.blocking_reasons)


    def test_non_idle_ducasse_interactive_spillover_when_sparks_saturated(self) -> None:
        """Real-world case: Sparks saturated by vLLM, ducasse has active desktop (~3.2 GiB)
        with ~12.5 GiB free — interactive SDXL fits with 2.0 GiB desktop reserve while
        background/backfill, oversized interactive, and heavy-desktop workloads stay blocked."""
        now = BASE_TIME
        monad_saturated = make_monad(
            free_vram_gib=12.6,
            mem_available_gib=12.6,
            gpu_processes=(
                GpuProcess(pid=101, name="VLLM::EngineCore", vram_mib=73232.0),
                GpuProcess(pid=102, name="VLLM::EngineCore", vram_mib=27322.0),
            ),
        )
        dyad_saturated = make_dyad(
            free_vram_gib=22.7,
            mem_available_gib=22.7,
            extra_processes=(
                GpuProcess(pid=201, name="VLLM::EngineCore", vram_mib=35924.0),
                GpuProcess(pid=202, name="VLLM::EngineCore", vram_mib=30297.0),
            ),
        )
        ducasse_non_idle = make_ducasse(
            free_vram_gib=12.5,
            human_desktop_active=True,
            desktop_vram_gib=3.2,
            runtimes=frozenset({"cuda", "comfyui", "ollama", "python-torch"}),
        )

        # 1. Interactive SDXL (~9.5 GiB) fits cleanly inside 12.5 - 2.0 = 10.5 GiB usable!
        sdxl_req = PlacementRequest(
            requester="shadow-cauldron:marc",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.IMAGE_GEN,
            runtime="comfyui",
            model_id="sdxl-base",
            est_vram_gib=9.5,
            shadow_guard_sensitive=True,
            interactive_no_silent_queue=True,
            allow_overflow_hosts=True,
        )
        d_fit = evaluate_placement(
            sdxl_req, [monad_saturated, dyad_saturated, ducasse_non_idle], [], now
        )
        self.assertEqual(d_fit.decision, DecisionKind.PLACE)
        self.assertEqual(d_fit.recommended_host, "ducasse")
        duc_ev = next(e for e in d_fit.evaluations if e.host_id == "ducasse")
        self.assertAlmostEqual(duc_ev.effective_free_gib or 0.0, 10.5, places=1)
        self.assertIn("interactive_non_idle_desktop_reserve_gib:2.0", duc_ev.notes)

        # 2. Oversized interactive job (11.0 GiB > 10.5 GiB post-reserve) is refused cleanly.
        oversize_req = PlacementRequest(
            requester="shadow-cauldron:marc",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.IMAGE_GEN,
            runtime="comfyui",
            model_id="flux-nf4",
            est_vram_gib=11.0,
            shadow_guard_sensitive=True,
            interactive_no_silent_queue=True,
            allow_overflow_hosts=True,
        )
        d_over = evaluate_placement(
            oversize_req, [monad_saturated, dyad_saturated, ducasse_non_idle], [], now
        )
        self.assertEqual(d_over.decision, DecisionKind.TEMPORARILY_UNAVAILABLE)
        duc_over = next(e for e in d_over.evaluations if e.host_id == "ducasse")
        self.assertIn("insufficient_vram_headroom", duc_over.blocking_reasons)

        # 3. Heavy desktop GPU workload (e.g. Blender/game >= 5.0 GiB) blocks even interactive.
        ducasse_heavy_desktop = make_ducasse(
            free_vram_gib=10.0,
            human_desktop_active=True,
            desktop_vram_gib=5.5,
            runtimes=frozenset({"cuda", "comfyui", "ollama", "python-torch"}),
        )
        d_heavy = evaluate_placement(
            sdxl_req, [monad_saturated, dyad_saturated, ducasse_heavy_desktop], [], now
        )
        self.assertEqual(d_heavy.decision, DecisionKind.TEMPORARILY_UNAVAILABLE)
        duc_heavy = next(e for e in d_heavy.evaluations if e.host_id == "ducasse")
        self.assertIn("human_desktop_active", duc_heavy.blocking_reasons)

        # 4. When a Spark IS free, the Spark still outscores non-idle ducasse.
        dyad_free = make_dyad(free_vram_gib=95.0, mem_available_gib=95.0, include_prose_detector=False)
        d_spark = evaluate_placement(
            sdxl_req, [monad_saturated, dyad_free, ducasse_non_idle], [], now
        )
        self.assertEqual(d_spark.decision, DecisionKind.PLACE)
        self.assertEqual(d_spark.recommended_host, "dyad")


class TestMachenZeroSshAndReadinessPolicy(unittest.TestCase):
    def test_reach_liveness_alone_never_allows_automatic_or_targeted_placement(self) -> None:
        """Reach liveness without GPU/memory telemetry is insufficient for placement."""
        machen_liveness = make_machen(
            telemetry_confidence=TelemetryConfidence.LIVENESS_ONLY,
            allow_automatic_spillover=False,
        )
        auto_req = PlacementRequest(
            requester="agent:llm",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.LLM_INFERENCE,
            runtime="ollama",
            model_id="qwen2.5-32b-q4",
            est_vram_gib=20.0,
            allow_overflow_hosts=True,
        )
        d_auto = evaluate_placement(auto_req, [machen_liveness], [], BASE_TIME)
        self.assertEqual(d_auto.decision, DecisionKind.NO_COMPATIBLE_HOST)
        m_ev = d_auto.evaluations[0]
        self.assertIn("automatic_spillover_disabled", m_ev.blocking_reasons)

        # Even if Marc explicitly targets machen, LIVENESS_ONLY must still refuse placement.
        targeted_req = PlacementRequest(
            requester="marc",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.LLM_INFERENCE,
            runtime="mlx",
            model_id="qwen2.5-32b-q4",
            est_vram_gib=24.0,
            target_host="machen",
        )
        d_target = evaluate_placement(targeted_req, [machen_liveness], [], BASE_TIME)
        self.assertEqual(d_target.decision, DecisionKind.TEMPORARILY_UNAVAILABLE)
        self.assertEqual(d_target.reason, "readiness_unproven_liveness_only")

    def test_machen_deliberate_mlx_experiment_allowed_only_with_fresh_readiness(self) -> None:
        """Fresh readiness allows deliberate MLX target while keeping auto spillover off."""
        machen_ready = make_machen(
            telemetry_confidence=TelemetryConfidence.FRESH,
            free_vram_gib=88.0,
            mem_available_gib=88.0,
            disk_free_gib=400.0,
            allow_automatic_spillover=False,
        )
        # Automatic spillover remains OFF.
        auto_req = PlacementRequest(
            requester="agent:llm",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.LLM_INFERENCE,
            runtime="ollama",
            est_vram_gib=20.0,
            allow_overflow_hosts=True,
        )
        d_auto = evaluate_placement(auto_req, [machen_ready], [], BASE_TIME)
        self.assertEqual(d_auto.decision, DecisionKind.NO_COMPATIBLE_HOST)

        # Deliberate MLX experiment targeting machen succeeds.
        mlx_req = PlacementRequest(
            requester="marc",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.LLM_INFERENCE,
            runtime="mlx",
            model_id="qwen2.5-32b-q4",
            est_vram_gib=24.0,
            target_host="machen",
        )
        d_mlx = evaluate_placement(mlx_req, [machen_ready], [], BASE_TIME)
        self.assertEqual(d_mlx.decision, DecisionKind.PLACE)
        self.assertEqual(d_mlx.recommended_host, "machen")

    def test_machen_enabled_overflow_still_ranks_below_idle_primary_peers(self) -> None:
        """Even if automatic overflow is later enabled with fresh telemetry, idle peers win first."""
        monad_idle = make_monad(runtimes=frozenset({"ollama", "vllm"}))
        machen_overflow = make_machen(
            telemetry_confidence=TelemetryConfidence.FRESH,
            free_vram_gib=90.0,
            mem_available_gib=90.0,
            disk_free_gib=500.0,
            allow_automatic_spillover=True,
        )
        req = PlacementRequest(
            requester="agent:llm",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.LLM_INFERENCE,
            runtime="ollama",
            est_vram_gib=16.0,
            allow_overflow_hosts=True,
        )
        d_with_idle_peer = evaluate_placement(req, [machen_overflow, monad_idle], [], BASE_TIME)
        self.assertEqual(d_with_idle_peer.decision, DecisionKind.PLACE)
        self.assertEqual(d_with_idle_peer.recommended_host, "monad")
        self.assertEqual(d_with_idle_peer.fallback_hosts, ("machen",))


class TestInFrameBackfillAndPlaybackPriority(unittest.TestCase):
    def test_bulk_backfill_yields_to_interactive_render_when_no_idle_peer(self) -> None:
        """Temporary In Frame bulk backfill yields to an interactive render and retries later."""
        backfill_proc = GpuProcess(pid=9001, name="python", vram_mib=8192.0)
        monad = make_monad(
            free_vram_gib=107.0,
            gpu_processes=(backfill_proc,),
            active_locks=frozenset({"gpu.lock"}),
            shadow_guard_mode=GuardMode.ZERO_FOREIGN_PID,
        )
        backfill_res = ReservationRecord(
            reservation_id="res-backfill-1",
            host_id="monad",
            kind=LeaseKind.ORDINARY,
            state=LeaseState.ACTIVE,
            requester="in-frame:bulk-backfill",
            workload_class=WorkloadClass.YIELDABLE_BACKFILL,
            est_vram_gib=8.0,
            requires_exclusive_gpu=True,
            created_at=BASE_TIME - timedelta(minutes=5),
            lease_expires_at=BASE_TIME + timedelta(minutes=10),
            anchor_pids=(9001,),
        )
        render_req = PlacementRequest(
            requester="shadow-cauldron",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.IMAGE_GEN,
            runtime="shadow_comfy",
            model_id="sdxl-base",
            est_vram_gib=20.0,
            requires_exclusive_gpu=True,
            shadow_guard_sensitive=True,
        )
        decision = evaluate_placement(render_req, [monad], [backfill_res], BASE_TIME)
        self.assertEqual(decision.decision, DecisionKind.PLACE_YIELD_BACKFILL)
        self.assertEqual(decision.recommended_host, "monad")
        self.assertEqual(decision.yield_reservation_ids, ("res-backfill-1",))

    def test_playback_trigger_prefers_idle_host_over_backfill_and_never_interrupts_render(self) -> None:
        """Movie-triggered processing: idle host first -> yield backfill -> queue; never kill render."""
        backfill_proc = GpuProcess(pid=9001, name="python", vram_mib=8192.0)
        monad_backfill = make_monad(
            free_vram_gib=107.0,
            gpu_processes=(backfill_proc,),
            active_locks=frozenset({"gpu.lock"}),
        )
        dyad_idle = make_dyad()
        backfill_res = ReservationRecord(
            reservation_id="res-backfill-1",
            host_id="monad",
            kind=LeaseKind.ORDINARY,
            state=LeaseState.ACTIVE,
            requester="in-frame:bulk-backfill",
            workload_class=WorkloadClass.YIELDABLE_BACKFILL,
            est_vram_gib=8.0,
            requires_exclusive_gpu=True,
            created_at=BASE_TIME - timedelta(minutes=5),
            lease_expires_at=BASE_TIME + timedelta(minutes=10),
            anchor_pids=(9001,),
        )
        playback_req = PlacementRequest(
            requester="in-frame:playback-trigger",
            workload_class=WorkloadClass.PRIORITY_BACKGROUND,
            workload_type=WorkloadType.MEDIA_ANALYSIS,
            runtime="in_frame",
            est_vram_gib=8.0,
            requires_exclusive_gpu=True,
        )

        # 1. Idle compatible peer (dyad) is chosen without disturbing backfill on monad.
        d1 = evaluate_placement(playback_req, [monad_backfill, dyad_idle], [backfill_res], BASE_TIME)
        self.assertEqual(d1.decision, DecisionKind.PLACE)
        self.assertEqual(d1.recommended_host, "dyad")

        # 2. If only host with capacity is running bulk backfill, playback takes precedence.
        d2 = evaluate_placement(playback_req, [monad_backfill], [backfill_res], BASE_TIME)
        self.assertEqual(d2.decision, DecisionKind.PLACE_YIELD_BACKFILL)
        self.assertEqual(d2.yield_reservation_ids, ("res-backfill-1",))

        # 3. If all compatible hosts are running active renders, playback queues and NEVER interrupts.
        render_res_m = ReservationRecord(
            reservation_id="res-render-m",
            host_id="monad",
            kind=LeaseKind.ORDINARY,
            state=LeaseState.ACTIVE,
            requester="shadow-cauldron",
            workload_class=WorkloadClass.INTERACTIVE,
            est_vram_gib=30.0,
            requires_exclusive_gpu=True,
            created_at=BASE_TIME - timedelta(minutes=1),
            lease_expires_at=BASE_TIME + timedelta(minutes=14),
        )
        render_res_d = ReservationRecord(
            reservation_id="res-render-d",
            host_id="dyad",
            kind=LeaseKind.ORDINARY,
            state=LeaseState.ACTIVE,
            requester="shadow-cauldron",
            workload_class=WorkloadClass.INTERACTIVE,
            est_vram_gib=30.0,
            requires_exclusive_gpu=True,
            created_at=BASE_TIME - timedelta(minutes=1),
            lease_expires_at=BASE_TIME + timedelta(minutes=14),
        )
        d3 = evaluate_placement(
            playback_req, [make_monad(), make_dyad()], [render_res_m, render_res_d], BASE_TIME
        )
        self.assertEqual(d3.decision, DecisionKind.QUEUE)
        self.assertEqual(d3.yield_reservation_ids, ())


class TestProtectedRunsAndOrdinaryLeases(unittest.TestCase):
    def _make_protected_run(self) -> ReservationRecord:
        return ReservationRecord(
            reservation_id="prot-train-1",
            host_id="monad",
            kind=LeaseKind.PROTECTED,
            state=LeaseState.ACTIVE,
            requester="marc:training",
            workload_class=WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
            est_vram_gib=70.0,
            requires_exclusive_gpu=True,
            created_at=BASE_TIME - timedelta(hours=24),
            # Heartbeat lease expired 3 hours ago (client disconnected)
            lease_expires_at=BASE_TIME - timedelta(hours=3),
            job_instance_id="train-run-20261225-abc123",
            anchor_pids=(7777,),
            anchor_supervisor_pids=(7700,),
            # Owner ETA overran 2 hours ago
            estimated_available_at=BASE_TIME - timedelta(hours=2),
            eta_source=EtaSource.OWNER_ESTIMATE,
            exit_grace_seconds=180,
            max_exit_evidence_age_seconds=300,
        )

    def test_protected_run_survives_missed_heartbeat_long_checkpoint_and_releases_only_on_confirmed_exit(self) -> None:
        """Protected training survives missed heartbeat, uncertain telemetry, and long GPU-empty checkpoints;
        releases only on fresh trustworthy job-instance exit evidence + grace or explicit owner release.
        """
        train_proc = GpuProcess(pid=7777, name="train.py", vram_mib=72000.0)
        protected = self._make_protected_run()

        # 1. Process still active on host -> PROTECTED_UNRENEWED, blocking, overrun ETA -> unknown.
        monad_active = make_monad(free_vram_gib=40.0, gpu_processes=(train_proc,))
        eff1 = evaluate_reservation(protected, monad_active, BASE_TIME)
        self.assertTrue(eff1.is_blocking)
        self.assertEqual(eff1.record.state, LeaseState.PROTECTED_UNRENEWED)
        self.assertIsNone(eff1.credible_eta.estimated_available_at)
        self.assertEqual(eff1.credible_eta.eta_source, EtaSource.UNKNOWN)

        # 2. Telemetry becomes unreachable -> fail closed, remains blocking.
        monad_blind = make_monad(
            free_vram_gib=None,
            telemetry_confidence=TelemetryConfidence.UNREACHABLE,
            gpu_processes=(),
        )
        eff2 = evaluate_reservation(eff1.record, monad_blind, BASE_TIME + timedelta(minutes=5))
        self.assertTrue(eff2.is_blocking)
        self.assertEqual(eff2.record.state, LeaseState.PROTECTED_UNRENEWED)
        self.assertIsNone(eff2.record.exit_first_observed_at)

        # 3. Fresh GPU telemetry shows 0 GPU processes for 45 minutes (far beyond 180s grace)
        #    with NO job exit evidence -> absent GPU alone is INCONCLUSIVE; protection preserved!
        t_ckpt_start = BASE_TIME + timedelta(minutes=10)
        t_ckpt_late = t_ckpt_start + timedelta(minutes=45)
        monad_gpu_empty = make_monad(now=t_ckpt_start, free_vram_gib=115.0, gpu_processes=())
        eff3a = evaluate_reservation(eff2.record, monad_gpu_empty, t_ckpt_start)
        self.assertTrue(eff3a.is_blocking)
        self.assertEqual(eff3a.record.state, LeaseState.PROTECTED_UNRENEWED)
        self.assertIsNone(eff3a.record.exit_first_observed_at)
        self.assertEqual(eff3a.transition_note, "protected_preserved_absent_gpu_inconclusive")

        eff3b = evaluate_reservation(
            eff3a.record,
            make_monad(now=t_ckpt_late, free_vram_gib=115.0, gpu_processes=()),
            t_ckpt_late,
        )
        self.assertTrue(eff3b.is_blocking)
        self.assertEqual(eff3b.record.state, LeaseState.PROTECTED_UNRENEWED)
        self.assertIsNone(eff3b.record.exit_first_observed_at)

        # 4. GPU process returns after the long checkpoint -> stays protected.
        t_return = t_ckpt_late + timedelta(minutes=2)
        eff4 = evaluate_reservation(
            eff3b.record,
            make_monad(now=t_return, free_vram_gib=40.0, gpu_processes=(train_proc,)),
            t_return,
        )
        self.assertTrue(eff4.is_blocking)
        self.assertEqual(eff4.record.state, LeaseState.PROTECTED_UNRENEWED)
        self.assertIsNone(eff4.record.exit_first_observed_at)

        # 5. Real job completion: fresh, trustworthy job-instance exit evidence + empty GPU
        #    -> enters EXITING_GRACE, holds before 180s, and releases cleanly at 180s.
        t_exit_start = t_return + timedelta(minutes=10)
        exit_obs_start = JobObservation(
            job_instance_id="train-run-20261225-abc123",
            reservation_id="prot-train-1",
            state=JobLifecycleState.COMPLETED,
            observed_at=t_exit_start,
            source=JobEvidenceSource.SUPERVISOR,
            confidence=TelemetryConfidence.FRESH,
            trustworthy=True,
            supervisor_alive=False,
            exit_code=0,
            exited_at=t_exit_start,
        )
        eff5a = evaluate_reservation(
            eff4.record,
            make_monad(
                now=t_exit_start,
                free_vram_gib=115.0,
                gpu_processes=(),
                job_observations=(exit_obs_start,),
            ),
            t_exit_start,
        )
        self.assertTrue(eff5a.is_blocking)
        self.assertEqual(eff5a.record.state, LeaseState.EXITING_GRACE)
        self.assertEqual(eff5a.record.exit_first_observed_at, t_exit_start)

        # Mid-grace (90s): still blocking.
        t_mid = t_exit_start + timedelta(seconds=90)
        exit_obs_mid = JobObservation(
            job_instance_id="train-run-20261225-abc123",
            reservation_id="prot-train-1",
            state=JobLifecycleState.COMPLETED,
            observed_at=t_mid,
            source=JobEvidenceSource.SUPERVISOR,
            confidence=TelemetryConfidence.FRESH,
            trustworthy=True,
            supervisor_alive=False,
            exit_code=0,
            exited_at=t_exit_start,
        )
        eff5b = evaluate_reservation(
            eff5a.record,
            make_monad(
                now=t_mid,
                free_vram_gib=115.0,
                gpu_processes=(),
                job_observations=(exit_obs_mid,),
            ),
            t_mid,
        )
        self.assertTrue(eff5b.is_blocking)
        self.assertEqual(eff5b.record.state, LeaseState.EXITING_GRACE)

        # At full grace (180s): cleanly released!
        t_done = t_exit_start + timedelta(seconds=180)
        exit_obs_done = JobObservation(
            job_instance_id="train-run-20261225-abc123",
            reservation_id="prot-train-1",
            state=JobLifecycleState.COMPLETED,
            observed_at=t_done,
            source=JobEvidenceSource.SUPERVISOR,
            confidence=TelemetryConfidence.FRESH,
            trustworthy=True,
            supervisor_alive=False,
            exit_code=0,
            exited_at=t_exit_start,
        )
        eff5c = evaluate_reservation(
            eff5b.record,
            make_monad(
                now=t_done,
                free_vram_gib=115.0,
                gpu_processes=(),
                job_observations=(exit_obs_done,),
            ),
            t_done,
        )
        self.assertFalse(eff5c.is_blocking)
        self.assertEqual(eff5c.record.state, LeaseState.RELEASED)

        # 6. Explicit owner release immediately releases even while process is running.
        released_now = explicit_owner_release(eff1.record)
        eff_manual = evaluate_reservation(released_now, monad_active, BASE_TIME)
        self.assertFalse(eff_manual.is_blocking)
        self.assertEqual(eff_manual.record.state, LeaseState.RELEASED)

    def test_protected_exit_evidence_rejects_wrong_instance_stale_untrusted_and_contradictory_signals(self) -> None:
        """Wrong job_instance_id, stale/untrusted observations, live supervisor, or contradictions preserve protection."""
        protected = self._make_protected_run()
        t_check = BASE_TIME + timedelta(minutes=15)

        # A. Fresh COMPLETED observation for a DIFFERENT job_instance_id -> ignored, stays protected.
        wrong_instance = JobObservation(
            job_instance_id="different-run-999",
            state=JobLifecycleState.COMPLETED,
            observed_at=t_check,
            source=JobEvidenceSource.SUPERVISOR,
            confidence=TelemetryConfidence.FRESH,
            trustworthy=True,
            supervisor_alive=False,
        )
        eff_wrong = evaluate_reservation(
            protected,
            make_monad(now=t_check, free_vram_gib=115.0, gpu_processes=(), job_observations=(wrong_instance,)),
            t_check,
        )
        self.assertTrue(eff_wrong.is_blocking)
        self.assertEqual(eff_wrong.record.state, LeaseState.PROTECTED_UNRENEWED)
        self.assertIsNone(eff_wrong.record.exit_first_observed_at)

        # B. Supervisor still alive (e.g. between worker processes) even though state says EXITED -> contradictory!
        sup_alive = JobObservation(
            job_instance_id="train-run-20261225-abc123",
            state=JobLifecycleState.EXITED,
            observed_at=t_check,
            source=JobEvidenceSource.SUPERVISOR,
            confidence=TelemetryConfidence.FRESH,
            trustworthy=True,
            supervisor_alive=True,
        )
        eff_sup = evaluate_reservation(
            protected,
            make_monad(now=t_check, free_vram_gib=115.0, gpu_processes=(), job_observations=(sup_alive,)),
            t_check,
        )
        self.assertTrue(eff_sup.is_blocking)
        self.assertEqual(eff_sup.record.state, LeaseState.PROTECTED_UNRENEWED)
        self.assertEqual(eff_sup.transition_note, "protected_preserved_contradictory_exit_evidence")

        # C. Stale observation (older than max_exit_evidence_age_seconds=300) -> preserved!
        stale_exit = JobObservation(
            job_instance_id="train-run-20261225-abc123",
            state=JobLifecycleState.COMPLETED,
            observed_at=t_check - timedelta(seconds=600),
            source=JobEvidenceSource.JOB_COMPLETION_RECORD,
            confidence=TelemetryConfidence.FRESH,
            trustworthy=True,
            supervisor_alive=False,
        )
        eff_stale = evaluate_reservation(
            protected,
            make_monad(now=t_check, free_vram_gib=115.0, gpu_processes=(), job_observations=(stale_exit,)),
            t_check,
        )
        self.assertTrue(eff_stale.is_blocking)
        self.assertEqual(eff_stale.record.state, LeaseState.PROTECTED_UNRENEWED)
        self.assertEqual(eff_stale.transition_note, "protected_preserved_stale_or_untrusted_exit_evidence")

        # D. Untrusted source / trustworthy=False -> preserved!
        untrusted_exit = JobObservation(
            job_instance_id="train-run-20261225-abc123",
            state=JobLifecycleState.COMPLETED,
            observed_at=t_check,
            source=JobEvidenceSource.UNTRUSTED,
            confidence=TelemetryConfidence.FRESH,
            trustworthy=False,
            supervisor_alive=False,
        )
        eff_untrusted = evaluate_reservation(
            protected,
            make_monad(now=t_check, free_vram_gib=115.0, gpu_processes=(), job_observations=(untrusted_exit,)),
            t_check,
        )
        self.assertTrue(eff_untrusted.is_blocking)
        self.assertEqual(eff_untrusted.record.state, LeaseState.PROTECTED_UNRENEWED)

        # E. Contradictory pair: COMPLETED + CHECKPOINTING for same job_instance_id -> preserved!
        fresh_exit = JobObservation(
            job_instance_id="train-run-20261225-abc123",
            state=JobLifecycleState.COMPLETED,
            observed_at=t_check,
            source=JobEvidenceSource.JOB_COMPLETION_RECORD,
            confidence=TelemetryConfidence.FRESH,
            trustworthy=True,
            supervisor_alive=False,
        )
        still_ckpt = JobObservation(
            job_instance_id="train-run-20261225-abc123",
            state=JobLifecycleState.CHECKPOINTING,
            observed_at=t_check,
            source=JobEvidenceSource.SUPERVISOR,
            confidence=TelemetryConfidence.FRESH,
            trustworthy=True,
            supervisor_alive=True,
        )
        eff_contra = evaluate_reservation(
            protected,
            make_monad(
                now=t_check,
                free_vram_gib=115.0,
                gpu_processes=(),
                job_observations=(fresh_exit, still_ckpt),
            ),
            t_check,
        )
        self.assertTrue(eff_contra.is_blocking)
        self.assertEqual(eff_contra.record.state, LeaseState.PROTECTED_UNRENEWED)
        self.assertEqual(eff_contra.transition_note, "protected_preserved_contradictory_exit_evidence")

        # F. Contradictory GPU process still present despite COMPLETED job claim -> preserved!
        train_proc = GpuProcess(pid=7777, name="train.py", vram_mib=72000.0)
        eff_gpu_contra = evaluate_reservation(
            protected,
            make_monad(
                now=t_check,
                free_vram_gib=40.0,
                gpu_processes=(train_proc,),
                job_observations=(fresh_exit,),
            ),
            t_check,
        )
        self.assertTrue(eff_gpu_contra.is_blocking)
        self.assertEqual(eff_gpu_contra.record.state, LeaseState.PROTECTED_UNRENEWED)
        self.assertEqual(eff_gpu_contra.transition_note, "protected_preserved_contradictory_gpu_still_active")

        # G. Exit grace resets cleanly if exit evidence disappears before grace finishes!
        eff_grace = evaluate_reservation(
            protected,
            make_monad(
                now=t_check,
                free_vram_gib=115.0,
                gpu_processes=(),
                job_observations=(fresh_exit,),
            ),
            t_check,
        )
        self.assertEqual(eff_grace.record.state, LeaseState.EXITING_GRACE)
        eff_reset = evaluate_reservation(
            eff_grace.record,
            make_monad(
                now=t_check + timedelta(seconds=100),
                free_vram_gib=115.0,
                gpu_processes=(),
                job_observations=(),
            ),
            t_check + timedelta(seconds=100),
        )
        self.assertTrue(eff_reset.is_blocking)
        self.assertEqual(eff_reset.record.state, LeaseState.PROTECTED_UNRENEWED)
        self.assertIsNone(eff_reset.record.exit_first_observed_at)

    def test_ordinary_lease_prevents_double_booking_avoids_double_counting_and_expires_on_crash(self) -> None:
        """Startup grace stops double-booking without double-counting materialized VRAM; TTL expires on crash."""
        lease = ReservationRecord(
            reservation_id="ord-1",
            host_id="monad",
            kind=LeaseKind.ORDINARY,
            state=LeaseState.ACTIVE,
            requester="agent:a",
            workload_class=WorkloadClass.INTERACTIVE,
            est_vram_gib=60.0,
            requires_exclusive_gpu=False,
            created_at=BASE_TIME - timedelta(seconds=10),
            startup_grace_until=BASE_TIME + timedelta(seconds=110),
            lease_expires_at=BASE_TIME + timedelta(minutes=15),
            anchor_pids=(5555,),
        )
        # Before weights materialize, monad still shows 115 GiB free -> effective free = 55 GiB.
        monad_pre = make_monad(free_vram_gib=115.0, gpu_processes=())
        self.assertAlmostEqual(unmaterialized_vram_gib(lease, monad_pre, BASE_TIME), 60.0)
        req_70 = PlacementRequest(
            requester="agent:b",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.LLM_SERVE,
            runtime="vllm",
            est_vram_gib=70.0,
        )
        d_pre = evaluate_placement(req_70, [monad_pre], [lease], BASE_TIME)
        self.assertEqual(d_pre.decision, DecisionKind.TEMPORARILY_UNAVAILABLE)

        # Once 60 GiB weights materialize, free_vram_gib is 55 GiB and unmaterialized is 0 (no double-counting).
        loaded_proc = GpuProcess(pid=5555, name="vllm", vram_mib=60 * 1024)
        monad_post = make_monad(free_vram_gib=55.0, gpu_processes=(loaded_proc,))
        self.assertAlmostEqual(unmaterialized_vram_gib(lease, monad_post, BASE_TIME), 0.0)
        req_50 = PlacementRequest(
            requester="agent:c",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.LLM_SERVE,
            runtime="vllm",
            est_vram_gib=50.0,
        )
        d_post = evaluate_placement(req_50, [monad_post], [lease], BASE_TIME)
        self.assertEqual(d_post.decision, DecisionKind.PLACE)

        # After TTL elapses without renewal (crashed client), ordinary lease auto-expires.
        eff_expired = evaluate_reservation(lease, monad_pre, BASE_TIME + timedelta(minutes=16))
        self.assertFalse(eff_expired.is_blocking)
        self.assertEqual(eff_expired.record.state, LeaseState.EXPIRED)

    def test_direct_human_work_is_respected_without_broker_lease(self) -> None:
        """Unmanaged human GPU job blocks exclusive broker placement."""
        human_proc = GpuProcess(pid=8888, name="python", vram_mib=32000.0, owner_initiated=True)
        monad = make_monad(free_vram_gib=82.0, gpu_processes=(human_proc,))
        req = PlacementRequest(
            requester="shadow-cauldron",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.IMAGE_GEN,
            runtime="shadow_comfy",
            model_id="sdxl-base",
            est_vram_gib=20.0,
            requires_exclusive_gpu=True,
            shadow_guard_sensitive=True,
        )
        decision = evaluate_placement(req, [monad], [], BASE_TIME)
        self.assertEqual(decision.decision, DecisionKind.TEMPORARILY_UNAVAILABLE)
        self.assertEqual(decision.reason, "direct_human_gpu_work_active")


class TestShadowCauldronTemporarilyUnavailableContract(unittest.TestCase):
    def test_earliest_credible_eta_selected_and_lease_expiry_never_leaked(self) -> None:
        """Shadow Cauldron gets no silent queue, earliest credible ETA, and separate retry_after."""
        monad = make_monad(
            free_vram_gib=40.0,
            gpu_processes=(GpuProcess(pid=101, name="train.py", vram_mib=70000.0),),
            shadow_guard_mode=GuardMode.CO_RESIDENT_ALLOWLIST,
        )
        dyad = make_dyad(
            free_vram_gib=40.0,
            extra_processes=(GpuProcess(pid=202, name="train.py", vram_mib=70000.0),),
            shadow_guard_mode=GuardMode.CO_RESIDENT_ALLOWLIST,
        )
        # Monad protected run finishes in ~6 hours (lease renewal in 45 min - must NOT be used as ETA).
        prot_monad = ReservationRecord(
            reservation_id="prot-monad",
            host_id="monad",
            kind=LeaseKind.PROTECTED,
            state=LeaseState.ACTIVE,
            requester="marc:exp-a",
            workload_class=WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
            est_vram_gib=70.0,
            requires_exclusive_gpu=True,
            created_at=BASE_TIME - timedelta(hours=2),
            lease_expires_at=BASE_TIME + timedelta(minutes=45),
            anchor_pids=(101,),
            estimated_available_at=BASE_TIME + timedelta(hours=6),
            eta_source=EtaSource.OWNER_ESTIMATE,
        )
        # Dyad protected run has job-progress ETA in ~2 hours (earliest credible slot!).
        prot_dyad = ReservationRecord(
            reservation_id="prot-dyad",
            host_id="dyad",
            kind=LeaseKind.PROTECTED,
            state=LeaseState.ACTIVE,
            requester="marc:exp-b",
            workload_class=WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
            est_vram_gib=70.0,
            requires_exclusive_gpu=True,
            created_at=BASE_TIME - timedelta(hours=5),
            lease_expires_at=BASE_TIME + timedelta(minutes=30),
            anchor_pids=(202,),
            estimated_available_at=BASE_TIME + timedelta(hours=2),
            eta_source=EtaSource.JOB_PROGRESS,
        )
        req = PlacementRequest(
            requester="shadow-cauldron",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.VIDEO_GEN,
            runtime="shadow_comfy",
            model_id="wan2.2-14b-fp8",
            est_vram_gib=45.0,
            requires_exclusive_gpu=True,
            shadow_guard_sensitive=True,
        )
        decision = evaluate_placement(req, [monad, dyad], [prot_monad, prot_dyad], BASE_TIME)
        self.assertEqual(decision.decision, DecisionKind.TEMPORARILY_UNAVAILABLE)
        self.assertEqual(decision.reason, "protected_workload_active")

        payload = format_shadow_cauldron_response(decision)
        # Must be cleanly JSON-serializable.
        serialized = json.dumps(payload)
        parsed = json.loads(serialized)

        self.assertEqual(parsed["status"], "temporarily_unavailable")
        self.assertFalse(parsed["silent_queue"])
        self.assertEqual(parsed["estimated_available_at"], "2026-12-26T23:00:00Z")
        self.assertEqual(parsed["eta_source"], "job_progress")
        self.assertEqual(parsed["retry_after_seconds"], 600)
        # Lease expiries (21:30Z, 21:45Z) must NEVER appear as estimated_available_at.
        self.assertNotIn(parsed["estimated_available_at"], ("2026-12-26T21:30:00Z", "2026-12-26T21:45:00Z"))

    def test_host_with_unmanaged_shadow_guard_mismatch_does_not_advertise_false_eta(self) -> None:
        """If dyad still has ZERO_FOREIGN_PID + prose-detector, its reservation ETA must not promise Shadow readiness."""
        monad = make_monad(
            free_vram_gib=40.0,
            gpu_processes=(GpuProcess(pid=101, name="train.py", vram_mib=70000.0),),
            shadow_guard_mode=GuardMode.ZERO_FOREIGN_PID,
        )
        dyad_mismatched = make_dyad(
            free_vram_gib=40.0,
            include_prose_detector=True,
            extra_processes=(GpuProcess(pid=202, name="train.py", vram_mib=70000.0),),
            shadow_guard_mode=GuardMode.ZERO_FOREIGN_PID,
        )
        prot_monad = ReservationRecord(
            reservation_id="prot-monad",
            host_id="monad",
            kind=LeaseKind.PROTECTED,
            state=LeaseState.ACTIVE,
            requester="marc:exp-a",
            workload_class=WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
            est_vram_gib=70.0,
            requires_exclusive_gpu=True,
            created_at=BASE_TIME - timedelta(hours=1),
            lease_expires_at=BASE_TIME + timedelta(minutes=30),
            anchor_pids=(101,),
            estimated_available_at=BASE_TIME + timedelta(hours=5),
            eta_source=EtaSource.OWNER_ESTIMATE,
        )
        prot_dyad = ReservationRecord(
            reservation_id="prot-dyad",
            host_id="dyad",
            kind=LeaseKind.PROTECTED,
            state=LeaseState.ACTIVE,
            requester="marc:exp-b",
            workload_class=WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
            est_vram_gib=70.0,
            requires_exclusive_gpu=True,
            created_at=BASE_TIME - timedelta(hours=1),
            lease_expires_at=BASE_TIME + timedelta(minutes=30),
            anchor_pids=(202,),
            # Even though dyad's protected run finishes in 1 hour, prose-detector will still block Shadow!
            estimated_available_at=BASE_TIME + timedelta(hours=1),
            eta_source=EtaSource.JOB_PROGRESS,
        )
        req = PlacementRequest(
            requester="shadow-cauldron",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.VIDEO_GEN,
            runtime="shadow_comfy",
            model_id="wan2.2-14b-fp8",
            est_vram_gib=45.0,
            requires_exclusive_gpu=True,
            shadow_guard_sensitive=True,
        )
        decision = evaluate_placement(req, [monad, dyad_mismatched], [prot_monad, prot_dyad], BASE_TIME)
        payload = format_shadow_cauldron_response(decision)
        # Must report monad's +5h ETA, NOT dyad's misleading +1h ETA.
        self.assertEqual(payload["estimated_available_at"], "2026-12-27T02:00:00Z")
        self.assertEqual(payload["eta_source"], "owner_estimate")

    def test_stale_overrun_or_unknown_etas_are_omitted_never_falling_back_to_lease_expiry(self) -> None:
        """When all blocking runs have unknown or overrun ETAs, emit null + unknown, never lease_expires_at."""
        monad = make_monad(
            free_vram_gib=40.0,
            gpu_processes=(GpuProcess(pid=101, name="train.py", vram_mib=70000.0),),
        )
        overrun_prot = ReservationRecord(
            reservation_id="prot-overrun",
            host_id="monad",
            kind=LeaseKind.PROTECTED,
            state=LeaseState.ACTIVE,
            requester="marc:long-run",
            workload_class=WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
            est_vram_gib=70.0,
            requires_exclusive_gpu=True,
            created_at=BASE_TIME - timedelta(days=2),
            lease_expires_at=BASE_TIME + timedelta(minutes=60),
            anchor_pids=(101,),
            estimated_available_at=BASE_TIME - timedelta(minutes=15),
            eta_source=EtaSource.OWNER_ESTIMATE,
        )
        req = PlacementRequest(
            requester="shadow-cauldron",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.VIDEO_GEN,
            runtime="shadow_comfy",
            model_id="wan2.2-14b-fp8",
            est_vram_gib=45.0,
            requires_exclusive_gpu=True,
            shadow_guard_sensitive=True,
        )
        decision = evaluate_placement(req, [monad], [overrun_prot], BASE_TIME)
        payload = format_shadow_cauldron_response(decision)

        self.assertEqual(payload["status"], "temporarily_unavailable")
        self.assertFalse(payload["silent_queue"])
        self.assertIsNone(payload["estimated_available_at"])
        self.assertEqual(payload["eta_source"], "unknown")
        self.assertEqual(payload["retry_after_seconds"], 600)


if __name__ == "__main__":
    unittest.main()


class TestUnifiedMemoryGuardParity(unittest.TestCase):
    def test_workload_beyond_old_96gib_blanket_floor_places_when_it_fits_with_reserve(self) -> None:
        """60 GiB available with 16 GiB safety reserve fits a 40 GiB job (60 >= 56)."""
        monad = make_monad(
            free_vram_gib=60.0,
            mem_available_gib=60.0,
            shadow_min_mem_available_gib=16.0,
        )
        req = PlacementRequest(
            requester="shadow-cauldron",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.IMAGE_GEN,
            runtime="shadow_comfy",
            est_vram_gib=40.0,
            shadow_guard_sensitive=True,
        )
        d = evaluate_placement(req, [monad], [], BASE_TIME)
        self.assertEqual(d.decision, DecisionKind.PLACE)
        self.assertEqual(d.recommended_host, "monad")

    def test_job_exceeding_available_minus_safety_reserve_is_refused(self) -> None:
        """48 GiB available with 16 GiB reserve cannot fit a 40 GiB job (48 < 56)."""
        monad = make_monad(
            free_vram_gib=48.0,
            mem_available_gib=48.0,
            shadow_min_mem_available_gib=16.0,
        )
        req = PlacementRequest(
            requester="shadow-cauldron",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.IMAGE_GEN,
            runtime="shadow_comfy",
            est_vram_gib=40.0,
            shadow_guard_sensitive=True,
        )
        d = evaluate_placement(req, [monad], [], BASE_TIME)
        self.assertEqual(d.decision, DecisionKind.TEMPORARILY_UNAVAILABLE)
        self.assertIn("shadow_mem_available_below_guard_floor", d.evaluations[0].blocking_reasons)

    def test_dyad_stopped_telltale_and_clean_cache_co_resident_both_place(self) -> None:
        """Both stopped Telltale solo and ~20 GiB clean-cache idle peer admit on dyad."""
        dyad_solo = make_dyad(
            include_prose_detector=False,
            free_vram_gib=115.0,
            mem_available_gib=115.0,
            shadow_guard_mode=GuardMode.CO_RESIDENT_ALLOWLIST,
            shadow_min_mem_available_gib=16.0,
        )
        dyad_peer = make_dyad(
            include_prose_detector=True,
            free_vram_gib=112.74,
            mem_available_gib=112.74,
            shadow_guard_mode=GuardMode.CO_RESIDENT_ALLOWLIST,
            shadow_min_mem_available_gib=16.0,
        )
        req = PlacementRequest(
            requester="shadow-cauldron",
            workload_class=WorkloadClass.INTERACTIVE,
            workload_type=WorkloadType.IMAGE_GEN,
            runtime="shadow_comfy",
            est_vram_gib=48.0,
            shadow_guard_sensitive=True,
        )
        self.assertEqual(evaluate_placement(req, [dyad_solo], [], BASE_TIME).decision, DecisionKind.PLACE)
        self.assertEqual(evaluate_placement(req, [dyad_peer], [], BASE_TIME).decision, DecisionKind.PLACE)
