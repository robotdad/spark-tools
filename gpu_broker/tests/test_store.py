"""Offline SQLite ledger test suite for the Ambrose GPU Broker (Slice 2)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from datetime import timedelta
from pathlib import Path

from gpu_broker import (
    Actor,
    ActorRole,
    AuthorizationError,
    BrokerStore,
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
    ReservationNotFoundError,
    ReservationStateError,
    TelemetryConfidence,
    WorkloadClass,
    WorkloadType,
    format_shadow_cauldron_response,
)
from gpu_broker.tests.fixtures import BASE_TIME, make_dyad, make_monad

OWNER = Actor(principal="marc", role=ActorRole.OWNER)
HOLDER_A = Actor(principal="agent:a", role=ActorRole.LEASE_HOLDER)
HOLDER_B = Actor(principal="agent:b", role=ActorRole.LEASE_HOLDER)
SHADOW_CALLER = Actor(principal="shadow-cauldron", role=ActorRole.LEASE_HOLDER)
TRAIN_WRAPPER = Actor(principal="marc:training", role=ActorRole.LEASE_HOLDER)
READER = Actor(principal="observer:readonly", role=ActorRole.READ_ONLY)


class TestProtectedCheckpointAndRestart(unittest.TestCase):
    def test_long_checkpoint_beyond_grace_with_missed_renewal_restart_refused_competitor_gpu_return_and_real_completion(
        self,
    ) -> None:
        """Full end-to-end checkpoint edge case across SQLite persistence and broker restart."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "broker.sqlite3"
            train_proc = GpuProcess(pid=7777, name="train.py", vram_mib=72000.0)
            job_id = "train-run-20261226-longckpt"

            # 1. Owner acquires a protected training run on monad.
            with BrokerStore(db_path) as store:
                train_req = PlacementRequest(
                    requester="marc:training",
                    workload_class=WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
                    workload_type=WorkloadType.TRAINING,
                    runtime="python_cuda",
                    est_vram_gib=70.0,
                    requires_exclusive_gpu=True,
                )
                acq = store.acquire(
                    OWNER,
                    train_req,
                    [make_monad(now=BASE_TIME)],
                    BASE_TIME,
                    kind=LeaseKind.PROTECTED,
                    lease_ttl_seconds=1800,  # 30m heartbeat TTL
                    startup_grace_seconds=120,
                    job_instance_id=job_id,
                    anchor_pids=(7777,),
                    anchor_supervisor_pids=(7700,),
                    estimated_available_at=BASE_TIME + timedelta(hours=4),
                    eta_source=EtaSource.OWNER_ESTIMATE,
                    exit_grace_seconds=180,
                )
                self.assertTrue(acq.acquired)
                assert acq.reservation is not None
                prot_id = acq.reservation.reservation_id
                self.assertEqual(acq.reservation.kind, LeaseKind.PROTECTED)
                self.assertEqual(acq.reservation.job_instance_id, job_id)

                # 2. Client misses renewal (t = +60m > 30m TTL) AND enters a long CPU checkpoint
                #    where GPU processes are completely empty for 45 minutes (> 180s grace!).
                t_ckpt_start = BASE_TIME + timedelta(minutes=60)
                monad_ckpt_empty = make_monad(
                    now=t_ckpt_start,
                    free_vram_gib=115.0,
                    gpu_processes=(),
                    # No job exit observation at all (absent GPU alone is inconclusive).
                )
                eff_list = store.reconcile([monad_ckpt_empty], t_ckpt_start)
                self.assertEqual(len(eff_list), 1)
                self.assertTrue(eff_list[0].is_blocking)
                self.assertEqual(eff_list[0].record.state, LeaseState.PROTECTED_UNRENEWED)
                self.assertIsNone(eff_list[0].record.exit_first_observed_at)

                # 45 minutes later (way past 180s exit_grace_seconds!), GPU still empty.
                t_ckpt_45m = t_ckpt_start + timedelta(minutes=45)
                monad_ckpt_still_empty = make_monad(
                    now=t_ckpt_45m,
                    free_vram_gib=115.0,
                    gpu_processes=(),
                    job_observations=(
                        JobObservation(
                            job_instance_id=job_id,
                            reservation_id=prot_id,
                            state=JobLifecycleState.CHECKPOINTING,
                            observed_at=t_ckpt_45m,
                            source=JobEvidenceSource.SUPERVISOR,
                            confidence=TelemetryConfidence.FRESH,
                            trustworthy=True,
                            supervisor_alive=True,
                        ),
                    ),
                )
                eff_list2 = store.reconcile([monad_ckpt_still_empty], t_ckpt_45m)
                self.assertTrue(eff_list2[0].is_blocking)
                self.assertEqual(eff_list2[0].record.state, LeaseState.PROTECTED_UNRENEWED)
                self.assertIsNone(eff_list2[0].record.exit_first_observed_at)

            # 3. Simulate full broker restart (brand-new SQLite connection to same file).
            with BrokerStore(db_path) as restarted:
                persisted = restarted.get(prot_id)
                assert persisted is not None
                self.assertEqual(persisted.state, LeaseState.PROTECTED_UNRENEWED)
                self.assertEqual(persisted.job_instance_id, job_id)

                # Competing Shadow Cauldron render arrives during the long checkpoint (GPU still empty,
                # even with NO job observation at all). It MUST be refused!
                t_compete = t_ckpt_45m + timedelta(minutes=10)
                shadow_req = PlacementRequest(
                    requester="shadow-cauldron",
                    workload_class=WorkloadClass.INTERACTIVE,
                    workload_type=WorkloadType.VIDEO_GEN,
                    runtime="shadow_comfy",
                    model_id="wan2.2-14b-fp8",
                    est_vram_gib=45.0,
                    requires_exclusive_gpu=True,
                    shadow_guard_sensitive=True,
                )
                comp_res = restarted.acquire(
                    SHADOW_CALLER,
                    shadow_req,
                    [make_monad(now=t_compete, free_vram_gib=115.0, gpu_processes=())],
                    t_compete,
                )
                self.assertFalse(comp_res.acquired)
                self.assertIsNone(comp_res.reservation)
                self.assertEqual(comp_res.decision.decision, DecisionKind.TEMPORARILY_UNAVAILABLE)
                self.assertEqual(comp_res.decision.reason, "protected_workload_active")

                # Shadow Cauldron JSON contract still preserves credible owner ETA (and never lease expiry).
                sc_payload = format_shadow_cauldron_response(comp_res.decision)
                self.assertFalse(sc_payload["silent_queue"])
                self.assertEqual(sc_payload["estimated_available_at"], "2026-12-27T01:00:00Z")
                self.assertEqual(sc_payload["eta_source"], "owner_estimate")

                # 4. GPU training process returns after the checkpoint!
                t_return = t_compete + timedelta(minutes=5)
                eff_return = restarted.reconcile(
                    [make_monad(now=t_return, free_vram_gib=40.0, gpu_processes=(train_proc,))],
                    t_return,
                )
                self.assertTrue(eff_return[0].is_blocking)
                self.assertEqual(eff_return[0].record.state, LeaseState.PROTECTED_UNRENEWED)

                # Wrapper reconnects and renews heartbeat -> returns cleanly to ACTIVE.
                renewed = restarted.renew(
                    TRAIN_WRAPPER,
                    prot_id,
                    t_return + timedelta(minutes=1),
                    lease_ttl_seconds=1800,
                )
                self.assertEqual(renewed.state, LeaseState.ACTIVE)

                # 5. Real job completion: GPU empty + fresh trustworthy supervisor COMPLETED observation.
                t_exit = t_return + timedelta(hours=1)
                obs_exit_start = JobObservation(
                    job_instance_id=job_id,
                    reservation_id=prot_id,
                    state=JobLifecycleState.COMPLETED,
                    observed_at=t_exit,
                    source=JobEvidenceSource.SUPERVISOR,
                    confidence=TelemetryConfidence.FRESH,
                    trustworthy=True,
                    supervisor_alive=False,
                    exit_code=0,
                    exited_at=t_exit,
                )
                eff_grace = restarted.reconcile(
                    [
                        make_monad(
                            now=t_exit,
                            free_vram_gib=115.0,
                            gpu_processes=(),
                            job_observations=(obs_exit_start,),
                        )
                    ],
                    t_exit,
                )
                self.assertTrue(eff_grace[0].is_blocking)
                self.assertEqual(eff_grace[0].record.state, LeaseState.EXITING_GRACE)

            # Another restart mid-grace verifies exit_first_observed_at survived persistence!
            with BrokerStore(db_path) as restarted2:
                # Still before 180s grace -> competing request still refused.
                t_mid_grace = t_exit + timedelta(seconds=120)
                obs_exit_mid = JobObservation(
                    job_instance_id=job_id,
                    reservation_id=prot_id,
                    state=JobLifecycleState.COMPLETED,
                    observed_at=t_mid_grace,
                    source=JobEvidenceSource.SUPERVISOR,
                    confidence=TelemetryConfidence.FRESH,
                    trustworthy=True,
                    supervisor_alive=False,
                    exit_code=0,
                    exited_at=t_exit,
                )
                comp_mid = restarted2.acquire(
                    SHADOW_CALLER,
                    shadow_req,
                    [
                        make_monad(
                            now=t_mid_grace,
                            free_vram_gib=115.0,
                            gpu_processes=(),
                            job_observations=(obs_exit_mid,),
                        )
                    ],
                    t_mid_grace,
                )
                self.assertFalse(comp_mid.acquired)
                self.assertEqual(comp_mid.decision.decision, DecisionKind.TEMPORARILY_UNAVAILABLE)

                # Once 180s confirmed-exit grace elapses, slot is NOT stuck: protected run releases
                # atomically and Shadow Cauldron acquires monad cleanly!
                t_after_grace = t_exit + timedelta(seconds=180)
                obs_exit_done = JobObservation(
                    job_instance_id=job_id,
                    reservation_id=prot_id,
                    state=JobLifecycleState.COMPLETED,
                    observed_at=t_after_grace,
                    source=JobEvidenceSource.SUPERVISOR,
                    confidence=TelemetryConfidence.FRESH,
                    trustworthy=True,
                    supervisor_alive=False,
                    exit_code=0,
                    exited_at=t_exit,
                )
                comp_after = restarted2.acquire(
                    SHADOW_CALLER,
                    shadow_req,
                    [
                        make_monad(
                            now=t_after_grace,
                            free_vram_gib=115.0,
                            gpu_processes=(),
                            job_observations=(obs_exit_done,),
                        )
                    ],
                    t_after_grace,
                )
                self.assertTrue(comp_after.acquired)
                assert comp_after.reservation is not None
                self.assertEqual(comp_after.reservation.host_id, "monad")

                released_prot = restarted2.get(prot_id)
                assert released_prot is not None
                self.assertEqual(released_prot.state, LeaseState.RELEASED)

    def test_interrupted_exit_grace_resets_persisted_timer_across_restart(self) -> None:
        """If GPU activity returns mid-grace, persisted exit_first_observed_at resets so later exit waits full grace."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "grace_reset.sqlite3"
            job_id = "job-grace-reset"
            train_proc = GpuProcess(pid=8080, name="train.py", vram_mib=64000.0)

            with BrokerStore(db_path) as store:
                acq = store.acquire(
                    OWNER,
                    PlacementRequest(
                        requester="marc:training",
                        workload_class=WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
                        workload_type=WorkloadType.TRAINING,
                        runtime="python_cuda",
                        est_vram_gib=64.0,
                        requires_exclusive_gpu=True,
                    ),
                    [make_monad(now=BASE_TIME)],
                    BASE_TIME,
                    kind=LeaseKind.PROTECTED,
                    job_instance_id=job_id,
                    anchor_pids=(8080,),
                    exit_grace_seconds=180,
                )
                assert acq.reservation is not None
                prot_id = acq.reservation.reservation_id

                # Enters EXITING_GRACE at t0.
                t0 = BASE_TIME + timedelta(minutes=10)
                store.reconcile(
                    [
                        make_monad(
                            now=t0,
                            free_vram_gib=115.0,
                            gpu_processes=(),
                            job_observations=(
                                JobObservation(
                                    job_instance_id=job_id,
                                    reservation_id=prot_id,
                                    state=JobLifecycleState.EXITED,
                                    observed_at=t0,
                                    source=JobEvidenceSource.SUPERVISOR,
                                    confidence=TelemetryConfidence.FRESH,
                                    trustworthy=True,
                                    supervisor_alive=False,
                                ),
                            ),
                        )
                    ],
                    t0,
                )
                mid_rec = store.get(prot_id)
                assert mid_rec is not None
                self.assertEqual(mid_rec.state, LeaseState.EXITING_GRACE)
                self.assertEqual(mid_rec.exit_first_observed_at, t0)

            # Restart: at t0 + 90s GPU process is back -> persisted exit_first_observed_at MUST reset to None!
            with BrokerStore(db_path) as store2:
                t1 = t0 + timedelta(seconds=90)
                store2.reconcile(
                    [make_monad(now=t1, free_vram_gib=50.0, gpu_processes=(train_proc,))],
                    t1,
                )
                reset_rec = store2.get(prot_id)
                assert reset_rec is not None
                self.assertEqual(reset_rec.state, LeaseState.ACTIVE)
                self.assertIsNone(reset_rec.exit_first_observed_at)

                # Later at t0 + 200s (more than 180s after the old t0!), a fresh exit starts a brand-new grace window!
                t2 = t0 + timedelta(seconds=200)
                eff_new = store2.reconcile(
                    [
                        make_monad(
                            now=t2,
                            free_vram_gib=115.0,
                            gpu_processes=(),
                            job_observations=(
                                JobObservation(
                                    job_instance_id=job_id,
                                    reservation_id=prot_id,
                                    state=JobLifecycleState.COMPLETED,
                                    observed_at=t2,
                                    source=JobEvidenceSource.SUPERVISOR,
                                    confidence=TelemetryConfidence.FRESH,
                                    trustworthy=True,
                                    supervisor_alive=False,
                                ),
                            ),
                        )
                    ],
                    t2,
                )
                self.assertTrue(eff_new[0].is_blocking)
                self.assertEqual(eff_new[0].record.state, LeaseState.EXITING_GRACE)
                self.assertEqual(eff_new[0].record.exit_first_observed_at, t2)

    def test_owner_explicit_release_unblocks_slot_when_no_completion_record_exists(self) -> None:
        """If a protected job disappears without completion evidence, owner override cleanly clears the slot."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "owner_release_unblock.sqlite3"
            shadow_req = PlacementRequest(
                requester="shadow-cauldron",
                workload_class=WorkloadClass.INTERACTIVE,
                workload_type=WorkloadType.IMAGE_GEN,
                runtime="shadow_comfy",
                model_id="sdxl-base",
                est_vram_gib=20.0,
                requires_exclusive_gpu=True,
                shadow_guard_sensitive=True,
            )
            with BrokerStore(db_path) as store:
                acq = store.acquire(
                    OWNER,
                    PlacementRequest(
                        requester="marc:training",
                        workload_class=WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
                        workload_type=WorkloadType.TRAINING,
                        runtime="python_cuda",
                        est_vram_gib=70.0,
                        requires_exclusive_gpu=True,
                    ),
                    [make_monad(now=BASE_TIME)],
                    BASE_TIME,
                    kind=LeaseKind.PROTECTED,
                    job_instance_id="job-no-completion-marker",
                )
                assert acq.reservation is not None
                prot_id = acq.reservation.reservation_id

                # Hours later with empty GPU and NO completion record -> still protected.
                t_late = BASE_TIME + timedelta(hours=3)
                blocked = store.acquire(
                    SHADOW_CALLER,
                    shadow_req,
                    [make_monad(now=t_late, free_vram_gib=115.0, gpu_processes=())],
                    t_late,
                )
                self.assertFalse(blocked.acquired)
                self.assertEqual(blocked.decision.reason, "protected_workload_active")

                # Owner confirms run died and explicitly releases -> slot immediately available!
                store.owner_override_release(
                    OWNER,
                    prot_id,
                    t_late + timedelta(seconds=10),
                    reason="verified training job terminated manually on monad",
                )
                unblocked = store.acquire(
                    SHADOW_CALLER,
                    shadow_req,
                    [make_monad(now=t_late + timedelta(seconds=15), free_vram_gib=115.0, gpu_processes=())],
                    t_late + timedelta(seconds=15),
                )
                self.assertTrue(unblocked.acquired)
                assert unblocked.reservation is not None
                self.assertEqual(unblocked.reservation.host_id, "monad")


class TestConcurrencyAndStartupMemoryAccounting(unittest.TestCase):
    def test_independent_connections_racing_from_cold_start_for_one_exclusive_slot(self) -> None:
        """Eight independent SQLite connections opening a brand-new DB and racing for one slot produce one winner."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "race.sqlite3"
            num_workers = 8
            open_barrier = threading.Barrier(num_workers)
            acquire_barrier = threading.Barrier(num_workers)
            results: list[tuple[int, bool, DecisionKind]] = []
            errors: list[BaseException] = []
            lock = threading.Lock()

            def worker(idx: int) -> None:
                try:
                    open_barrier.wait()
                    with BrokerStore(db_path) as store:
                        actor = Actor(principal=f"agent:{idx}", role=ActorRole.LEASE_HOLDER)
                        req = PlacementRequest(
                            requester=f"agent:{idx}",
                            workload_class=WorkloadClass.INTERACTIVE,
                            workload_type=WorkloadType.IMAGE_GEN,
                            runtime="shadow_comfy",
                            model_id="sdxl-base",
                            est_vram_gib=25.0,
                            requires_exclusive_gpu=True,
                            shadow_guard_sensitive=True,
                        )
                        host = make_monad(now=BASE_TIME)
                        acquire_barrier.wait()
                        res = store.acquire(actor, req, [host], BASE_TIME)
                        with lock:
                            results.append((idx, res.acquired, res.decision.decision))
                except BaseException as exc:  # pragma: no cover - surfaced by assertion below
                    with lock:
                        errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_workers)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            self.assertEqual(len(results), num_workers)
            winners = [r for r in results if r[1]]
            losers = [r for r in results if not r[1]]
            self.assertEqual(len(winners), 1)
            self.assertEqual(len(losers), num_workers - 1)
            for _, _, dec_kind in losers:
                self.assertEqual(dec_kind, DecisionKind.TEMPORARILY_UNAVAILABLE)

            with BrokerStore(db_path) as check_store:
                active = check_store.list_reservations(include_inactive=False)
                self.assertEqual(len(active), 1)

    def test_concurrent_non_exclusive_startup_memory_accounting_and_no_double_counting(self) -> None:
        """Two independent connections racing for 70 GiB each on 115 GiB host serialize via startup grace;
        after winner attaches PID and materializes 70 GiB, a 40 GiB job fits without double-counting.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "startup_mem.sqlite3"
            with BrokerStore(db_path):
                pass

            barrier = threading.Barrier(2)
            outcomes: list[tuple[str, bool, str | None]] = []
            errors: list[BaseException] = []
            lock = threading.Lock()

            def race_70g(name: str) -> None:
                try:
                    with BrokerStore(db_path) as store:
                        actor = Actor(principal=name, role=ActorRole.LEASE_HOLDER)
                        req = PlacementRequest(
                            requester=name,
                            workload_class=WorkloadClass.INTERACTIVE,
                            workload_type=WorkloadType.LLM_SERVE,
                            runtime="vllm",
                            est_vram_gib=70.0,
                            requires_exclusive_gpu=False,
                        )
                        host = make_monad(now=BASE_TIME, free_vram_gib=115.0, gpu_processes=())
                        barrier.wait()
                        res = store.acquire(actor, req, [host], BASE_TIME, startup_grace_seconds=120)
                        with lock:
                            outcomes.append(
                                (name, res.acquired, res.reservation.reservation_id if res.reservation else None)
                            )
                except BaseException as exc:  # pragma: no cover
                    with lock:
                        errors.append(exc)

            t1 = threading.Thread(target=race_70g, args=("agent:a",))
            t2 = threading.Thread(target=race_70g, args=("agent:b",))
            t1.start()
            t2.start()
            t1.join()
            t2.join()

            self.assertEqual(errors, [])
            winners = [o for o in outcomes if o[1]]
            losers = [o for o in outcomes if not o[1]]
            self.assertEqual(len(winners), 1)
            self.assertEqual(len(losers), 1)
            winner_name, _, winner_res_id = winners[0]
            assert winner_res_id is not None

            # Winner spawns process PID 5555 and attaches anchor via renew; 70 GiB materializes in telemetry.
            with BrokerStore(db_path) as store:
                store.renew(
                    Actor(principal=winner_name, role=ActorRole.LEASE_HOLDER),
                    winner_res_id,
                    BASE_TIME + timedelta(seconds=20),
                    anchor_pids=(5555,),
                )
                monad_loaded = make_monad(
                    now=BASE_TIME + timedelta(seconds=30),
                    free_vram_gib=45.0,
                    gpu_processes=(GpuProcess(pid=5555, name="vllm", vram_mib=70 * 1024),),
                )
                # Still inside startup_grace_until (+120s), 40 GiB job fits because 70 GiB is not double-counted!
                req_40g = PlacementRequest(
                    requester="agent:c",
                    workload_class=WorkloadClass.INTERACTIVE,
                    workload_type=WorkloadType.LLM_SERVE,
                    runtime="vllm",
                    est_vram_gib=40.0,
                    requires_exclusive_gpu=False,
                )
                res_40g = store.acquire(
                    Actor(principal="agent:c", role=ActorRole.LEASE_HOLDER),
                    req_40g,
                    [monad_loaded],
                    BASE_TIME + timedelta(seconds=30),
                )
                self.assertTrue(res_40g.acquired)
                assert res_40g.reservation is not None
                self.assertEqual(res_40g.reservation.host_id, "monad")


class TestOrdinaryExpiryAuthorizationAndRestart(unittest.TestCase):
    def test_ordinary_lease_persists_across_restart_and_auto_expires_after_ttl(self) -> None:
        """Crashed client's ordinary lease blocks until TTL across restarts, then auto-expires cleanly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "ordinary.sqlite3"
            req_a = PlacementRequest(
                requester="agent:a",
                workload_class=WorkloadClass.INTERACTIVE,
                workload_type=WorkloadType.IMAGE_GEN,
                runtime="shadow_comfy",
                model_id="sdxl-base",
                est_vram_gib=25.0,
                requires_exclusive_gpu=True,
                shadow_guard_sensitive=True,
            )
            req_b = PlacementRequest(
                requester="agent:b",
                workload_class=WorkloadClass.INTERACTIVE,
                workload_type=WorkloadType.IMAGE_GEN,
                runtime="shadow_comfy",
                model_id="sdxl-base",
                est_vram_gib=25.0,
                requires_exclusive_gpu=True,
                shadow_guard_sensitive=True,
            )

            with BrokerStore(db_path) as store:
                acq_a = store.acquire(
                    HOLDER_A,
                    req_a,
                    [make_monad(now=BASE_TIME)],
                    BASE_TIME,
                    lease_ttl_seconds=600,
                )
                self.assertTrue(acq_a.acquired)
                assert acq_a.reservation is not None
                res_a_id = acq_a.reservation.reservation_id

            # Restart before TTL -> slot still blocked.
            with BrokerStore(db_path) as store2:
                t_before = BASE_TIME + timedelta(seconds=599)
                acq_b_early = store2.acquire(HOLDER_B, req_b, [make_monad(now=t_before)], t_before)
                self.assertFalse(acq_b_early.acquired)
                self.assertEqual(acq_b_early.decision.decision, DecisionKind.TEMPORARILY_UNAVAILABLE)

                # Restart / time passes TTL -> renewal fails with ReservationStateError and marks EXPIRED.
                t_after = BASE_TIME + timedelta(seconds=601)
                with self.assertRaises(ReservationStateError):
                    store2.renew(HOLDER_A, res_a_id, t_after)

                rec_expired = store2.get(res_a_id)
                assert rec_expired is not None
                self.assertEqual(rec_expired.state, LeaseState.EXPIRED)

                # Competing caller now acquires cleanly!
                acq_b_after = store2.acquire(HOLDER_B, req_b, [make_monad(now=t_after)], t_after)
                self.assertTrue(acq_b_after.acquired)
                assert acq_b_after.reservation is not None
                self.assertEqual(acq_b_after.reservation.requester, "agent:b")

    def test_release_and_override_authorization_boundaries(self) -> None:
        """Enforce read_only, lease_holder self-only ordinary release, and owner-only protected release."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "auth.sqlite3"
            with BrokerStore(db_path) as store:
                monad = make_monad(now=BASE_TIME)
                dyad = make_dyad(now=BASE_TIME, shadow_guard_mode=GuardMode.CO_RESIDENT_ALLOWLIST)

                ord_req = PlacementRequest(
                    requester="agent:a",
                    workload_class=WorkloadClass.INTERACTIVE,
                    workload_type=WorkloadType.LLM_SERVE,
                    runtime="vllm",
                    est_vram_gib=20.0,
                    requires_exclusive_gpu=True,
                )
                prot_req = PlacementRequest(
                    requester="marc:training",
                    workload_class=WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
                    workload_type=WorkloadType.TRAINING,
                    runtime="python_cuda",
                    est_vram_gib=70.0,
                    requires_exclusive_gpu=True,
                )

                # 1. READ_ONLY cannot acquire.
                with self.assertRaises(AuthorizationError):
                    store.acquire(READER, ord_req, [monad], BASE_TIME)

                # 2. LEASE_HOLDER cannot create PROTECTED reservation.
                with self.assertRaises(AuthorizationError):
                    store.acquire(HOLDER_A, prot_req, [dyad], BASE_TIME, kind=LeaseKind.PROTECTED)

                # 3. HOLDER_A acquires ordinary lease on monad; OWNER acquires protected run on dyad.
                acq_ord = store.acquire(HOLDER_A, ord_req, [monad], BASE_TIME)
                self.assertTrue(acq_ord.acquired)
                assert acq_ord.reservation is not None
                ord_id = acq_ord.reservation.reservation_id

                acq_prot = store.acquire(
                    OWNER,
                    prot_req,
                    [dyad],
                    BASE_TIME,
                    kind=LeaseKind.PROTECTED,
                    job_instance_id="job-auth-test",
                )
                self.assertTrue(acq_prot.acquired)
                assert acq_prot.reservation is not None
                prot_id = acq_prot.reservation.reservation_id

                # 4. HOLDER_B cannot renew or release HOLDER_A's ordinary lease; READER cannot either.
                with self.assertRaises(AuthorizationError):
                    store.renew(HOLDER_B, ord_id, BASE_TIME + timedelta(minutes=1))
                with self.assertRaises(AuthorizationError):
                    store.release(HOLDER_B, ord_id, BASE_TIME + timedelta(minutes=1))
                with self.assertRaises(AuthorizationError):
                    store.release(READER, ord_id, BASE_TIME + timedelta(minutes=1))

                # 5. Nobody except OWNER can release a PROTECTED reservation—even the requester wrapper!
                with self.assertRaises(AuthorizationError):
                    store.release(TRAIN_WRAPPER, prot_id, BASE_TIME + timedelta(minutes=1))
                with self.assertRaises(AuthorizationError):
                    store.release(HOLDER_A, prot_id, BASE_TIME + timedelta(minutes=1))
                with self.assertRaises(AuthorizationError):
                    store.owner_override_release(
                        TRAIN_WRAPPER, prot_id, BASE_TIME + timedelta(minutes=1), reason="not owner"
                    )
                # Protected reservation remains intact in DB.
                still_prot = store.get(prot_id)
                assert still_prot is not None
                self.assertEqual(still_prot.state, LeaseState.ACTIVE)

                # 6. OWNER override requires non-empty reason; with reason it releases immediately and audits.
                with self.assertRaises(ValueError):
                    store.owner_override_release(OWNER, prot_id, BASE_TIME + timedelta(minutes=2), reason="   ")

                released_prot = store.owner_override_release(
                    OWNER,
                    prot_id,
                    BASE_TIME + timedelta(minutes=2),
                    reason="Marc cancelled experiment manually",
                )
                self.assertEqual(released_prot.state, LeaseState.RELEASED)

                prot_events = store.list_events(prot_id)
                self.assertEqual(prot_events[-1]["event_type"], "owner_override_released")
                self.assertEqual(prot_events[-1]["actor"], "marc")

                # 7. HOLDER_A can cleanly release its own ordinary lease.
                released_ord = store.release(HOLDER_A, ord_id, BASE_TIME + timedelta(minutes=2))
                self.assertEqual(released_ord.state, LeaseState.RELEASED)

                # 8. Unknown ID raises ReservationNotFoundError.
                with self.assertRaises(ReservationNotFoundError):
                    store.release(OWNER, "does-not-exist", BASE_TIME + timedelta(minutes=3))

    def test_cooperative_backfill_yield_and_shadow_cauldron_eta_from_persisted_store(self) -> None:
        """Unconfirmed yield preserves backfill; confirmed yield atomically hands slot to render;
        Shadow Cauldron evaluate() preserves earliest credible ETA and never leaks lease_expires_at.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "yield_and_eta.sqlite3"
            with BrokerStore(db_path) as store:
                backfill_actor = Actor(principal="in-frame:bulk-backfill", role=ActorRole.LEASE_HOLDER)
                backfill_req = PlacementRequest(
                    requester="in-frame:bulk-backfill",
                    workload_class=WorkloadClass.YIELDABLE_BACKFILL,
                    workload_type=WorkloadType.MEDIA_ANALYSIS,
                    runtime="in_frame",
                    est_vram_gib=8.0,
                    requires_exclusive_gpu=True,
                )
                acq_bf = store.acquire(
                    backfill_actor,
                    backfill_req,
                    [make_monad(now=BASE_TIME)],
                    BASE_TIME,
                    anchor_pids=(9001,),
                )
                self.assertTrue(acq_bf.acquired)
                assert acq_bf.reservation is not None
                bf_id = acq_bf.reservation.reservation_id

                monad_running_bf = make_monad(
                    now=BASE_TIME + timedelta(minutes=1),
                    free_vram_gib=107.0,
                    gpu_processes=(GpuProcess(pid=9001, name="python", vram_mib=8192.0),),
                    active_locks=frozenset({"gpu.lock"}),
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

                # Without confirm_yield_backfill=True, backfill is NOT forcibly deleted.
                unconfirmed = store.acquire(
                    SHADOW_CALLER,
                    render_req,
                    [monad_running_bf],
                    BASE_TIME + timedelta(minutes=1),
                )
                self.assertFalse(unconfirmed.acquired)
                self.assertEqual(unconfirmed.decision.decision, DecisionKind.PLACE_YIELD_BACKFILL)
                self.assertEqual(unconfirmed.decision.yield_reservation_ids, (bf_id,))
                bf_still_active = store.get(bf_id)
                assert bf_still_active is not None
                self.assertEqual(bf_still_active.state, LeaseState.ACTIVE)

                # With confirm_yield_backfill=True, backfill yields and render acquires atomically.
                confirmed = store.acquire(
                    SHADOW_CALLER,
                    render_req,
                    [monad_running_bf],
                    BASE_TIME + timedelta(minutes=1),
                    confirm_yield_backfill=True,
                )
                self.assertTrue(confirmed.acquired)
                self.assertEqual(confirmed.yielded_reservation_ids, (bf_id,))
                bf_released = store.get(bf_id)
                assert bf_released is not None
                self.assertEqual(bf_released.state, LeaseState.RELEASED)

                # Now place protected runs on both Sparks and verify Shadow Cauldron contract via store.evaluate().
                assert confirmed.reservation is not None
                store.release(SHADOW_CALLER, confirmed.reservation.reservation_id, BASE_TIME + timedelta(minutes=2))

                t2 = BASE_TIME + timedelta(minutes=3)
                monad_idle = make_monad(now=t2, shadow_guard_mode=GuardMode.CO_RESIDENT_ALLOWLIST)
                dyad_idle = make_dyad(now=t2, shadow_guard_mode=GuardMode.CO_RESIDENT_ALLOWLIST)
                prot_req_m = PlacementRequest(
                    requester="marc:exp-m",
                    workload_class=WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
                    workload_type=WorkloadType.TRAINING,
                    runtime="python_cuda",
                    est_vram_gib=70.0,
                    requires_exclusive_gpu=True,
                    target_host="monad",
                )
                prot_req_d = PlacementRequest(
                    requester="marc:exp-d",
                    workload_class=WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
                    workload_type=WorkloadType.TRAINING,
                    runtime="python_cuda",
                    est_vram_gib=70.0,
                    requires_exclusive_gpu=True,
                    target_host="dyad",
                )
                store.acquire(
                    OWNER,
                    prot_req_m,
                    [monad_idle],
                    t2,
                    kind=LeaseKind.PROTECTED,
                    lease_ttl_seconds=1800,
                    anchor_pids=(101,),
                    estimated_available_at=t2 + timedelta(hours=5),
                    eta_source=EtaSource.OWNER_ESTIMATE,
                )
                store.acquire(
                    OWNER,
                    prot_req_d,
                    [dyad_idle],
                    t2,
                    kind=LeaseKind.PROTECTED,
                    lease_ttl_seconds=1200,
                    anchor_pids=(202,),
                    estimated_available_at=t2 + timedelta(hours=2),
                    eta_source=EtaSource.JOB_PROGRESS,
                )

                t_eval = t2 + timedelta(minutes=10)
                decision = store.evaluate(
                    render_req,
                    [
                        make_monad(
                            now=t_eval,
                            free_vram_gib=40.0,
                            gpu_processes=(GpuProcess(pid=101, name="train.py", vram_mib=70000.0),),
                            shadow_guard_mode=GuardMode.CO_RESIDENT_ALLOWLIST,
                        ),
                        make_dyad(
                            now=t_eval,
                            free_vram_gib=40.0,
                            extra_processes=(GpuProcess(pid=202, name="train.py", vram_mib=70000.0),),
                            shadow_guard_mode=GuardMode.CO_RESIDENT_ALLOWLIST,
                        ),
                    ],
                    t_eval,
                )
                payload = json.loads(json.dumps(format_shadow_cauldron_response(decision)))
                self.assertEqual(payload["status"], "temporarily_unavailable")
                self.assertFalse(payload["silent_queue"])
                self.assertEqual(payload["eta_source"], "job_progress")
                self.assertEqual(payload["estimated_available_at"], "2026-12-26T23:03:00Z")
                self.assertEqual(payload["retry_after_seconds"], 600)


if __name__ == "__main__":
    unittest.main()
