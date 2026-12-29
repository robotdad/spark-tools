"""Fixture-only tests for the Ambrose-hosted Dyad In Frame preemption controller.

Zero live SSH mutations are performed against Dyad or any other host. All state
changes are tested against temporary SQLite databases, LocalDirHoldMarkerBackend,
and injectable Dyad telemetry fixtures.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path

from gpu_broker.identity import SERVER_PROFILES, resolve_server_profile
from gpu_broker.live_probes import default_fleet_profiles, parse_spark_probe_output
from gpu_broker.mcp import BrokerMcpServer
from gpu_broker.models import (
    Actor,
    ActorRole,
    LeaseKind,
    ObservedWorker,
    PlacementRequest,
    WorkloadClass,
    WorkloadType,
)
from gpu_broker.preemption import (
    DYAD_HOST_ID,
    DYAD_MARKER_FRESH_WINDOW_SECONDS,
    DyadPreemptionController,
    DyadSshHoldMarkerBackend,
    HoldBlockedError,
    LocalDirHoldMarkerBackend,
    PreemptionError,
    PreemptionStore,
    parse_marker_sync_output,
    run_cli,
    validate_hold_id,
    validate_ttl_seconds,
)
from gpu_broker.service import BrokerService
from gpu_broker.store import AuthorizationError, BrokerStore
from gpu_broker.telemetry import (
    FleetTelemetryCollector,
    SparkRawPayload,
    SparkTelemetryAdapter,
)


class MutableClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now = self.now + timedelta(seconds=seconds)
        return self.now


class FakeDyadProbe:
    """Injectable Dyad-only read-only telemetry probe backed by a fixture marker dir."""

    def __init__(
        self,
        clock: MutableClock,
        marker_backend: LocalDirHoldMarkerBackend,
    ) -> None:
        self.clock = clock
        self.marker_backend = marker_backend
        self.prose_vram_mib = 1995
        self.inframe_gpu_vram_mib = 0  # >0 means scan.py active on GPU
        self.inframe_gpu_lock = False
        self.inframe_receiver_cpu_only = False
        self.unrelated_gpu_vram_mib = 0
        self.mem_available_kb = 115 * 1024 * 1024
        self.disk_avail_bytes = 3000 * 1024 * 1024 * 1024
        self.unreachable = False
        self.on_probe_step = None  # optional callable() invoked per probe
        self.probe_calls = 0

    def __call__(self) -> SparkRawPayload:
        self.probe_calls += 1
        if self.on_probe_step is not None:
            self.on_probe_step()
        if self.unreachable:
            raise RuntimeError("simulated ssh unreachable")

        apps_lines = [f"2954, python, {self.prose_vram_mib} MiB"]
        pid_units = {2954: "prose-detector.service"}
        pid_classes: dict[int, str] = {}
        workers: list[ObservedWorker] = []
        locks: list[str] = []

        if self.inframe_gpu_vram_mib > 0:
            apps_lines.append(f"5101, python3, {self.inframe_gpu_vram_mib} MiB")
            pid_classes[5101] = "in_frame_backfill"
            workers.append(
                ObservedWorker(
                    worker_family="in_frame",
                    worker_class="in_frame_backfill",
                    worker_role="scanner",
                    pid=5101,
                    active_on_gpu=True,
                    gpu_vram_mib=self.inframe_gpu_vram_mib,
                    gpu_lock_held=self.inframe_gpu_lock,
                )
            )
        if self.inframe_gpu_lock:
            locks.append("comfyui-worker/gpu.lock")
            if self.inframe_gpu_vram_mib == 0:
                workers.append(
                    ObservedWorker(
                        worker_family="in_frame",
                        worker_class="in_frame_backfill",
                        worker_role="scanner",
                        pid=5102,
                        active_on_gpu=False,
                        gpu_vram_mib=0,
                        gpu_lock_held=True,
                    )
                )
        if self.inframe_receiver_cpu_only:
            workers.append(
                ObservedWorker(
                    worker_family="in_frame",
                    worker_class="in_frame_backfill",
                    worker_role="receiver",
                    pid=5199,
                    active_on_gpu=False,
                    gpu_vram_mib=0,
                    gpu_lock_held=False,
                )
            )
        if self.unrelated_gpu_vram_mib > 0:
            apps_lines.append(f"8800, python, {self.unrelated_gpu_vram_mib} MiB")

        return SparkRawPayload(
            observed_at=self.clock.now,
            nvidia_smi_gpu_csv="NVIDIA GB10, [N/A], [N/A], [N/A], 12",
            nvidia_smi_apps_csv="\n".join(apps_lines),
            proc_meminfo=(
                "MemTotal:       125537676 kB\n"
                f"MemAvailable:   {self.mem_available_kb} kB\n"
            ),
            df_output=(
                "Filesystem 1K-blocks Used Available Use% Mounted on\n"
                f"/dev/nvme0n1p2 4187593113600 966367641600 {self.disk_avail_bytes} 24% /\n"
            ),
            active_locks=tuple(locks),
            lock_probe_ok=True,
            process_probe_ok=True,
            pid_service_units=pid_units,
            pid_worker_classes=pid_classes,
            observed_workers=tuple(workers),
            observed_hold_markers=self.marker_backend.observe_markers(),
        )


class TestDyadPreemptionController(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db_path = self.root / "broker.sqlite3"
        self.hold_dir = self.root / "dyad-inframe-worker" / ".ambrose-holds"
        self.clock = MutableClock(datetime(2026, 12, 26, 23, 0, 0, tzinfo=timezone.utc))
        self.marker_backend = LocalDirHoldMarkerBackend(self.hold_dir, clock=self.clock)
        self.probe = FakeDyadProbe(self.clock, self.marker_backend)
        self.broker_store = BrokerStore(self.db_path)
        self.preemption_store = PreemptionStore(self.db_path)
        dyad_profile = default_fleet_profiles()[DYAD_HOST_ID]
        self.dyad_adapter = SparkTelemetryAdapter(dyad_profile, self.probe)
        self.controller = DyadPreemptionController(
            broker_store=self.broker_store,
            preemption_store=self.preemption_store,
            dyad_adapter=self.dyad_adapter,
            marker_backend=self.marker_backend,
            clock=self.clock,
            sleep_fn=lambda s: self.clock.advance(s),
            refresh_interval_seconds=20,
        )
        self.caller_a = Actor(principal="caller-a", role=ActorRole.LEASE_HOLDER)
        self.caller_b = Actor(principal="caller-b", role=ActorRole.LEASE_HOLDER)
        self.ro_actor = Actor(principal="codex-ducasse-ro", role=ActorRole.READ_ONLY)
        self.owner = Actor(principal="marc", role=ActorRole.OWNER)

    def tearDown(self) -> None:
        self.preemption_store.close()
        self.broker_store.close()
        self._tmp.cleanup()

    def test_begin_wait_verifies_true_gpu_release_ignores_receiver_and_resumes_after_end(self) -> None:
        # Active In Frame GPU scan + gpu.lock + CPU-only receiver + protected prose-detector
        self.probe.inframe_gpu_vram_mib = 18400
        self.probe.inframe_gpu_lock = True
        self.probe.inframe_receiver_cpu_only = True

        # Simulate Dyad worker seeing marker and draining GPU after 2 polls
        # while CPU-only receiver remains running (transfer/upload is ignored)
        steps = {"n": 0}

        def drain_after_hold() -> None:
            if (self.hold_dir / "test-hold-1.hold").exists():
                steps["n"] += 1
                if steps["n"] >= 3:
                    self.probe.inframe_gpu_vram_mib = 0
                    self.probe.inframe_gpu_lock = False

        self.probe.on_probe_step = drain_after_hold

        res = self.controller.begin(
            self.caller_a,
            ttl_seconds=600,
            reason="small CUDA verification",
            hold_id="test-hold-1",
            wait=True,
            wait_timeout_seconds=30,
            poll_interval_seconds=1.0,
        )
        self.assertTrue(res["in_frame_backfill_cleared"])
        self.assertTrue(res["ready"])
        self.assertFalse(res["timed_out"])
        self.assertFalse(res["dyad"]["backfill_allowed_to_resume"])
        self.assertEqual(res["dyad"]["active_hold_count"], 1)
        self.assertTrue((self.hold_dir / "test-hold-1.hold").exists())
        # prose-detector.service remained active and protected
        self.assertTrue(res["dyad"]["protected_services"]["active_on_gpu"])
        self.assertIn("prose-detector.service", res["dyad"]["protected_services"]["units"])
        # CPU-only receiver did NOT block GPU clearance
        self.assertEqual(res["dyad"]["yieldable_backfill"]["roles"], ["receiver"])
        self.assertFalse(res["dyad"]["yieldable_backfill"]["active_on_gpu"])

        # End hold -> marker removed -> backfill allowed to resume
        end_res = self.controller.end(self.caller_a, hold_id="test-hold-1")
        self.assertTrue(end_res["sync_ok"])
        self.assertFalse(end_res["cleanup_pending"])
        self.assertEqual(end_res["remaining_active_hold_count"], 0)
        self.assertFalse((self.hold_dir / "test-hold-1.hold").exists())
        self.assertTrue(end_res["backfill_allowed_to_resume"])

    def test_overlapping_holds_keep_backfill_blocked_until_all_holds_clear(self) -> None:
        h1 = self.controller.begin(self.caller_a, hold_id="hold_alpha", ttl_seconds=600)
        h2 = self.controller.begin(self.caller_b, hold_id="hold_beta", ttl_seconds=900)
        self.assertEqual(h1["hold"]["hold_id"], "hold_alpha")
        self.assertEqual(h2["hold"]["hold_id"], "hold_beta")
        self.assertTrue((self.hold_dir / "hold_alpha.hold").exists())
        self.assertTrue((self.hold_dir / "hold_beta.hold").exists())

        # Caller A cannot end Caller B's hold
        with self.assertRaises(AuthorizationError):
            self.controller.end(self.caller_a, hold_id="hold_beta")

        # Ending hold_alpha removes ONLY hold_alpha.hold; hold_beta stays active
        end1 = self.controller.end(self.caller_a, hold_id="hold_alpha")
        self.assertFalse((self.hold_dir / "hold_alpha.hold").exists())
        self.assertTrue((self.hold_dir / "hold_beta.hold").exists())
        self.assertEqual(end1["remaining_active_hold_count"], 1)
        self.assertFalse(end1["backfill_allowed_to_resume"])

        # Ending hold_beta clears last hold -> backfill allowed
        end2 = self.controller.end(self.caller_b, hold_id="hold_beta")
        self.assertFalse((self.hold_dir / "hold_beta.hold").exists())
        self.assertEqual(end2["remaining_active_hold_count"], 0)
        self.assertTrue(end2["backfill_allowed_to_resume"])

    def test_independent_keeper_refreshes_under_30s_expires_bounded_ttl_and_idle_zero_ssh(self) -> None:
        # Idle keeper tick makes zero SSH/marker sync calls and never creates .ambrose-holds
        started = self.clock.now
        out_idle, hb = self.controller.run_keeper_tick(
            pid=1234, started_at=started, last_heartbeat_at=None
        )
        self.assertFalse(out_idle["synced_with_dyad"])
        self.assertEqual(self.marker_backend.sync_calls, 0)
        self.assertFalse(self.hold_dir.exists())

        # Caller begins a 60s hold and disconnects
        self.controller.begin(self.caller_a, hold_id="long-hold", ttl_seconds=60)
        self.assertEqual(self.marker_backend.sync_calls, 1)

        # Advance 10s -> not yet due for 20s refresh
        self.clock.advance(10)
        out1, hb = self.controller.run_keeper_tick(pid=1234, started_at=started, last_heartbeat_at=hb)
        self.assertFalse(out1["synced_with_dyad"])
        self.assertEqual(self.marker_backend.sync_calls, 1)

        # Advance another 11s (21s total) -> keeper refreshes marker well under 30s
        self.clock.advance(11)
        out2, hb = self.controller.run_keeper_tick(pid=1234, started_at=started, last_heartbeat_at=hb)
        self.assertTrue(out2["synced_with_dyad"])
        self.assertIn("long-hold", out2["touched_ids"])
        self.assertEqual(self.marker_backend.sync_calls, 2)
        markers = self.marker_backend.observe_markers()
        self.assertEqual(len(markers), 1)
        self.assertLessEqual(markers[0].age_seconds, 1.0)
        self.assertTrue(markers[0].fresh_within_window)

        # Advance past bounded 60s TTL -> keeper expires hold and removes marker
        self.clock.advance(45)
        out3, hb = self.controller.run_keeper_tick(pid=1234, started_at=started, last_heartbeat_at=hb)
        self.assertIn("long-hold", out3["expired_hold_ids"])
        self.assertIn("long-hold", out3["removed_ids"])
        self.assertFalse((self.hold_dir / "long-hold.hold").exists())
        self.assertEqual(out3["active_hold_count"], 0)

        # Subsequent idle tick makes zero marker syncs
        calls_before = self.marker_backend.sync_calls
        self.clock.advance(30)
        out4, _ = self.controller.run_keeper_tick(pid=1234, started_at=started, last_heartbeat_at=hb)
        self.assertFalse(out4["synced_with_dyad"])
        self.assertEqual(self.marker_backend.sync_calls, calls_before)

    def test_restart_recovery_and_stale_orphan_marker_pruning(self) -> None:
        self.controller.begin(self.caller_a, hold_id="survives-reboot", ttl_seconds=300)
        self.controller.begin(self.caller_b, hold_id="expires-during-down", ttl_seconds=60)

        # Plant an orphaned stale marker (>120s old) directly in fixture .ambrose-holds
        orphan = self.hold_dir / "orphan-stale.hold"
        orphan.write_text('{"hold_id":"orphan-stale"}\n', encoding="utf-8")
        old_ep = (self.clock.now - timedelta(seconds=180)).timestamp()
        os.utime(orphan, (old_ep, old_ep))

        # Simulate Ambrose crash/restart: close stores, advance 90s, reopen brand-new controller
        self.preemption_store.close()
        self.broker_store.close()
        self.clock.advance(90)

        self.broker_store = BrokerStore(self.db_path)
        self.preemption_store = PreemptionStore(self.db_path)
        restarted = DyadPreemptionController(
            broker_store=self.broker_store,
            preemption_store=self.preemption_store,
            dyad_adapter=self.dyad_adapter,
            marker_backend=self.marker_backend,
            clock=self.clock,
            sleep_fn=lambda s: self.clock.advance(s),
            refresh_interval_seconds=20,
        )
        rec = restarted.reconcile(force_sync=True)
        self.assertTrue(rec["sync_ok"])
        self.assertIn("expires-during-down", rec["expired_hold_ids"])
        self.assertIn("expires-during-down", rec["removed_ids"])
        self.assertIn("survives-reboot", rec["touched_ids"])
        self.assertIn("orphan-stale", rec["pruned_stale_ids"])
        self.assertTrue((self.hold_dir / "survives-reboot.hold").exists())
        self.assertFalse((self.hold_dir / "expires-during-down.hold").exists())
        self.assertFalse(orphan.exists())

    def test_transient_ssh_failure_on_end_retries_and_initial_sync_failure_rolls_back(self) -> None:
        # Initial sync failure rolls back begin cleanly
        self.marker_backend.fail_error = "simulated_ssh_down"
        with self.assertRaises(PreemptionError) as ctx:
            self.controller.begin(self.caller_a, hold_id="will-rollback", ttl_seconds=120)
        self.assertEqual(ctx.exception.code, "MARKER_SYNC_FAILED")
        self.assertEqual(self.preemption_store.count_active_holds(self.clock.now), 0)

        # Recover SSH and create real hold
        self.marker_backend.fail_error = None
        self.controller.begin(self.caller_a, hold_id="sticky-end", ttl_seconds=300)
        self.assertTrue((self.hold_dir / "sticky-end.hold").exists())

        # Fail SSH during end -> SQLite records pending_remove; backfill NOT allowed yet
        self.marker_backend.fail_error = "transient_ssh_timeout"
        end_res = self.controller.end(self.caller_a, hold_id="sticky-end")
        self.assertFalse(end_res["sync_ok"])
        self.assertTrue(end_res["cleanup_pending"])
        self.assertFalse(end_res["backfill_allowed_to_resume"])
        self.assertTrue((self.hold_dir / "sticky-end.hold").exists())

        # SSH recovers -> keeper tick removes marker and clears pending cleanup
        self.marker_backend.fail_error = None
        tick_out, _ = self.controller.run_keeper_tick(
            pid=999, started_at=self.clock.now, last_heartbeat_at=None
        )
        self.assertTrue(tick_out["sync_ok"])
        self.assertIn("sticky-end", tick_out["removed_ids"])
        self.assertEqual(tick_out["pending_cleanup_count"], 0)
        self.assertFalse((self.hold_dir / "sticky-end.hold").exists())

        st = self.controller.status(self.caller_a)
        self.assertTrue(st["dyad"]["backfill_allowed_to_resume"])

    def test_active_protected_reservation_and_unrelated_gpu_work_respected(self) -> None:
        # 1. Unrelated non-backfill GPU process (e.g., Marc's interactive CUDA job)
        self.probe.unrelated_gpu_vram_mib = 12000
        with self.assertRaises(HoldBlockedError) as ctx:
            self.controller.begin(self.caller_a, hold_id="blocked-unrelated")
        self.assertEqual(ctx.exception.code, "UNRELATED_GPU_WORK_ACTIVE")
        self.assertFalse(self.hold_dir.exists())

        # Co-resident hold explicitly allowed with allow_unrelated_gpu=True
        co = self.controller.begin(
            self.caller_a,
            hold_id="coresident-hold",
            ttl_seconds=300,
            allow_unrelated_gpu=True,
        )
        self.assertTrue(co["in_frame_backfill_cleared"])
        self.assertTrue(co["dyad"]["non_backfill_gpu_processes"]["active"])
        self.assertFalse(co["dyad"]["backfill_allowed_to_resume"])
        # Even after ending hold, unrelated GPU process still prevents backfill resume!
        end_co = self.controller.end(self.caller_a, hold_id="coresident-hold")
        self.assertFalse(end_co["backfill_allowed_to_resume"])

        # Clear unrelated GPU process -> backfill allowed again
        self.probe.unrelated_gpu_vram_mib = 0
        self.assertTrue(self.controller.status(self.caller_a)["dyad"]["backfill_allowed_to_resume"])

        # 2. Protected broker reservation on dyad blocks begin & backfill resume
        snap, _ = self.dyad_adapter.collect_host(self.clock.now)
        acq = self.broker_store.acquire(
            self.owner,
            PlacementRequest(
                requester=self.owner.principal,
                workload_class=WorkloadClass.PROTECTED_NON_PREEMPTIBLE,
                workload_type=WorkloadType.TRAINING,
                runtime="cuda",
                est_vram_gib=40.0,
                target_host=DYAD_HOST_ID,
                requires_exclusive_gpu=True,
            ),
            [snap],
            self.clock.now,
            kind=LeaseKind.PROTECTED,
            job_instance_id="train-dyad-001",
            anchor_pids=(9123,),
            reason="protected model training",
        )
        self.assertTrue(acq.acquired)
        with self.assertRaises(HoldBlockedError) as ctx2:
            self.controller.begin(self.caller_a, hold_id="blocked-protected")
        self.assertEqual(ctx2.exception.code, "PROTECTED_RUN_ACTIVE")
        st = self.controller.status(self.caller_a)
        self.assertTrue(st["dyad"]["protected_reservations_active"])
        self.assertFalse(st["dyad"]["backfill_allowed_to_resume"])

    def test_unreachable_dyad_telemetry_fails_closed(self) -> None:
        self.probe.unreachable = True
        with self.assertRaises(HoldBlockedError) as ctx:
            self.controller.begin(self.caller_a, hold_id="stale-fail")
        self.assertEqual(ctx.exception.code, "TELEMETRY_UNAVAILABLE")

        st = self.controller.status(self.caller_a)
        self.assertFalse(st["dyad"]["in_frame_backfill_cleared"])
        self.assertFalse(st["dyad"]["backfill_allowed_to_resume"])

    def test_backfill_coordination_and_scoped_mcp_tools_and_security(self) -> None:
        collector = FleetTelemetryCollector([self.dyad_adapter])
        service = BrokerService(self.broker_store, collector, clock=self.clock)
        mcp = BrokerMcpServer(service, preemption_controller=self.controller)

        # Server-side profile mapping: dyad-preempt-caller is non-owner LEASE_HOLDER,
        # and existing read-only profiles keep strict READ_ONLY scope.
        preempt_actor = resolve_server_profile("dyad-preempt-caller")
        self.assertEqual(preempt_actor.principal, "dyad-preempt-caller")
        self.assertEqual(preempt_actor.role, ActorRole.LEASE_HOLDER)
        self.assertEqual(SERVER_PROFILES["codex-ducasse-ro"].role, ActorRole.READ_ONLY)
        self.assertEqual(SERVER_PROFILES["ssh-readonly"].role, ActorRole.READ_ONLY)

        # READ_ONLY discovers gpu_preempt_status only; cannot call begin/renew/end
        ro_names = [t["name"] for t in mcp.list_tools(self.ro_actor)]
        self.assertIn("gpu_preempt_status", ro_names)
        self.assertNotIn("gpu_preempt_begin", ro_names)
        self.assertNotIn("gpu_preempt_renew", ro_names)
        self.assertNotIn("gpu_preempt_end", ro_names)

        denied = mcp.call_tool(self.ro_actor, "gpu_preempt_begin", {"ttl_seconds": 120})
        self.assertFalse(denied.ok)
        self.assertEqual(denied.error["code"], "UNAUTHORIZED")

        # LEASE_HOLDER (dyad-preempt-caller) discovers preempt begin/status/renew/end (no owner tools!)
        lh_names = [t["name"] for t in mcp.list_tools(preempt_actor)]
        for expected in (
            "gpu_preempt_status",
            "gpu_preempt_begin",
            "gpu_preempt_renew",
            "gpu_preempt_end",
        ):
            self.assertIn(expected, lh_names)
        for forbidden_owner_tool in (
            "gpu_owner_override_release",
            "gpu_acquire_protected_run",
            "gpu_reconcile_fleet",
            "gpu_list_events",
        ):
            self.assertNotIn(forbidden_owner_tool, lh_names)

        # Anti-spoofing & strict host lock
        bad_host = mcp.call_tool(self.caller_a, "gpu_preempt_begin", {"host_id": "monad"})
        self.assertFalse(bad_host.ok)
        spoof = mcp.call_tool(self.caller_a, "gpu_preempt_begin", {"role": "owner"})
        self.assertFalse(spoof.ok)
        self.assertEqual(spoof.error["code"], "FORBIDDEN_ARGUMENT")

        # Begin via MCP -> backfill_coordination reflects active Ambrose hold
        b_res = mcp.call_tool(
            self.caller_a,
            "gpu_preempt_begin",
            {"hold_id": "mcp-hold-1", "ttl_seconds": 300, "reason": "mcp test"},
        )
        self.assertTrue(b_res.ok)
        coord = service.backfill_coordination(self.caller_a, host_id="dyad")
        self.assertEqual(coord["recommended_action"], "hold_yield")
        self.assertFalse(coord["safe_to_resume"])
        self.assertIn("ambrose_preemption_hold_active", coord["reasons"])

        # Another lease_holder cannot renew or end caller_a's hold
        deny_end = mcp.call_tool(self.caller_b, "gpu_preempt_end", {"hold_id": "mcp-hold-1"})
        self.assertFalse(deny_end.ok)
        self.assertEqual(deny_end.error["code"], "UNAUTHORIZED")

        # Renew & end own hold via MCP
        r_res = mcp.call_tool(
            self.caller_a,
            "gpu_preempt_renew",
            {"hold_id": "mcp-hold-1", "ttl_seconds": 600},
        )
        self.assertTrue(r_res.ok)
        e_res = mcp.call_tool(self.caller_a, "gpu_preempt_end", {"hold_id": "mcp-hold-1"})
        self.assertTrue(e_res.ok)
        self.assertTrue(e_res.data["backfill_allowed_to_resume"])

    def test_cli_commands_and_validation_and_wrapper_guards(self) -> None:
        # Strict validation
        for bad_id in ("", "../escape", "bad space", "a;rm -rf /", "a" * 65, "dot.id"):
            with self.assertRaises(ValueError):
                validate_hold_id(bad_id)
        for bad_ttl in (0, 29, 14401, True):
            with self.assertRaises(ValueError):
                validate_ttl_seconds(bad_ttl)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            DyadSshHoldMarkerBackend(host_alias="ducasse")

        # CLI begin -> status -> renew -> end via fixture controller
        def invoke(*args: str) -> tuple[int, dict]:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = run_cli(args, controller=self.controller)
            return rc, json.loads(buf.getvalue())

        rc, out = invoke("begin", "--hold-id", "cli_hold_1", "--ttl", "300", "--wait")
        self.assertEqual(rc, 0)
        self.assertTrue(out["ok"])
        self.assertEqual(out["result"]["hold"]["hold_id"], "cli_hold_1")

        rc, out = invoke("status", "--hold-id", "cli_hold_1")
        self.assertEqual(rc, 0)
        self.assertEqual(out["result"]["dyad"]["active_hold_count"], 1)

        rc, out = invoke("renew", "--hold-id", "cli_hold_1", "--ttl", "600")
        self.assertEqual(rc, 0)
        self.assertEqual(out["result"]["hold"]["ttl_seconds"], 600)

        rc, out = invoke("end", "--hold-id", "cli_hold_1")
        self.assertEqual(rc, 0)
        self.assertTrue(out["result"]["backfill_allowed_to_resume"])

        # Locked wrappers reject unexpected client args
        bin_dir = Path(__file__).resolve().parent.parent / "bin"
        for wrapper in ("mcp-stdio-preempt", "preempt-keeper"):
            proc = subprocess.run(
                [str(bin_dir / wrapper), "--profile", "owner"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)

    def test_parsers_handle_holds_and_marker_sync_output(self) -> None:
        raw_probe = """===TIME===
2026-12-26T23:00:00Z
===GPU===
NVIDIA GB10, [N/A], [N/A], [N/A], 4
===GPU_OK===
1
===APPS===
2954, /home/robotdad/media/ltx-layout/venv/bin/python, 1995
===APPS_OK===
1
===MEMINFO===
MemTotal:       125537676 kB
MemAvailable:   118000000 kB
===DF===
Filesystem     1B-blocks          Used     Available Use% Mounted on
/dev/nvme0n1p2 3934098878464 934098878464 3000000000000 24% /
===LOCK_PIDS===
===LOCK_OK===
1
===PID_META===
2954,prose-detector.service,
===INFRAME_WORKERS===
6001,scanner
6002,receiver
===HOLDS===
hold-abc_1,18
hold-stale,240
../invalid,5
"""
        parsed = parse_spark_probe_output(raw_probe)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.pid_service_units, {2954: "prose-detector.service"})
        self.assertEqual(len(parsed.observed_workers), 2)
        self.assertEqual(len(parsed.observed_hold_markers), 2)
        m0, m1 = parsed.observed_hold_markers
        self.assertEqual(m0.hold_id, "hold-abc_1")
        self.assertTrue(m0.fresh_within_window)
        self.assertEqual(m1.hold_id, "hold-stale")
        self.assertFalse(m1.fresh_within_window)

        sync_parsed = parse_marker_sync_output(
            "TOUCHED,h1\nREMOVED,h2\nPRUNED,old1,300\nPRESENT,h1,0\n"
        )
        self.assertTrue(sync_parsed.ok)
        self.assertEqual(sync_parsed.touched_ids, ("h1",))
        self.assertEqual(sync_parsed.removed_ids, ("h2",))
        self.assertEqual(sync_parsed.pruned_stale_ids, ("old1",))
        self.assertEqual(len(sync_parsed.present_markers), 1)
        self.assertTrue(sync_parsed.present_markers[0].fresh_within_window)


if __name__ == "__main__":
    unittest.main()
