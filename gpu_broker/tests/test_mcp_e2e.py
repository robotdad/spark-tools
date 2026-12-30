"""End-to-end offline tests for Slice 3 scoped MCP server, JSON-RPC 2.0, and telemetry+store integration."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from typing import Any

from gpu_broker.mcp import BrokerMcpServer, MCP_PROTOCOL_VERSION
from gpu_broker.models import Actor, ActorRole, GuardMode
from gpu_broker.service import BrokerService
from gpu_broker.store import BrokerStore
from gpu_broker.telemetry import (
    DucasseRawPayload,
    DucasseTelemetryAdapter,
    FleetTelemetryCollector,
    HostProfile,
    MachenRawPayload,
    MachenTelemetryAdapter,
    SparkRawPayload,
    SparkTelemetryAdapter,
)

OWNER = Actor(principal="marc", role=ActorRole.OWNER)
IN_FRAME = Actor(principal="in-frame-scheduler", role=ActorRole.LEASE_HOLDER)
SHADOW = Actor(principal="shadow-cauldron-app", role=ActorRole.LEASE_HOLDER)
READER = Actor(principal="dashboard-reader", role=ActorRole.READ_ONLY)

_SPARK_CACHED_MODELS = frozenset({"flux-dev", "qwen2.5-72b", "in-frame-clip"})


class MutableClock:
    def __init__(self, start: datetime) -> None:
        self.current = start

    def __call__(self) -> datetime:
        return self.current

    def advance(self, **kwargs: Any) -> datetime:
        self.current = self.current + timedelta(**kwargs)
        return self.current


class MutableFleetHarness:
    """Offline fixture rig wiring injectable raw telemetry -> FleetTelemetryCollector -> BrokerService -> BrokerMcpServer."""

    def __init__(
        self,
        db_path: str,
        start_time: datetime,
        *,
        dyad_guard_mode: GuardMode = GuardMode.ZERO_FOREIGN_PID,
    ) -> None:
        self.db_path = db_path
        self.clock = MutableClock(start_time)
        self.dyad_guard_mode = dyad_guard_mode

        self.monad_payload_fn = self._default_monad
        self.dyad_payload_fn = self._default_dyad
        self.ducasse_payload_fn = self._default_ducasse
        self.machen_payload_fn = self._default_machen

        self.store: BrokerStore
        self.collector: FleetTelemetryCollector
        self.service: BrokerService
        self.mcp: BrokerMcpServer
        self._build_stack()

    def _default_monad(self) -> SparkRawPayload:
        return SparkRawPayload(
            observed_at=self.clock.current - timedelta(seconds=5),
            nvidia_smi_gpu_csv="NVIDIA GB10, [N/A], [N/A], [N/A], 0",
            nvidia_smi_apps_csv="",
            proc_meminfo="MemTotal: 126877696 kB\nMemAvailable: 120586240 kB\n",
            df_output=(
                "Filesystem 1B-blocks Used Available Use% Mounted\n"
                "/dev/nvme0n1 980000000000 891800000000 88200000000 91% /\n"
            ),
            cached_models=_SPARK_CACHED_MODELS,
        )

    def _default_dyad(self) -> SparkRawPayload:
        return SparkRawPayload(
            observed_at=self.clock.current - timedelta(seconds=5),
            nvidia_smi_gpu_csv="NVIDIA GB10, [N/A], [N/A], [N/A], 2",
            nvidia_smi_apps_csv="4102, /usr/bin/python3, 1971",
            proc_meminfo="MemTotal: 126877696 kB\nMemAvailable: 118489088 kB\n",
            df_output=(
                "Filesystem 1B-blocks Used Available Use% Mounted\n"
                "/dev/nvme0n1 3900000000000 1800000000000 2100000000000 46% /\n"
            ),
            pid_service_units={4102: "prose-detector.service"},
            cached_models=_SPARK_CACHED_MODELS,
        )

    def _default_ducasse(self) -> DucasseRawPayload:
        return DucasseRawPayload(
            observed_at=self.clock.current - timedelta(seconds=5),
            nvidia_smi_gpu_csv="NVIDIA GeForce RTX 4080, 16376, 800, 15360, 2",
            nvidia_smi_apps_csv="",
            desktop_gpu_processes=[{"name": "dwm.exe", "vram_mib": 512}],
            windows_memory_json=json.dumps(
                {"TotalVisibleMemorySize": 67108864, "FreePhysicalMemory": 41943040}
            ),
            windows_disk_json=json.dumps({"Size": 2 * (1024**4), "Free": 500 * (1024**3)}),
            ollama_tags_json=json.dumps({"models": [{"name": "qwen2.5:14b"}]}),
        )

    def _default_machen(self) -> MachenRawPayload:
        return MachenRawPayload(
            observed_at=self.clock.current - timedelta(seconds=5),
            reach_liveness_ok=True,
            reach_version="0.6.10",
            readiness_payload_json=None,
            mlx_cached_models=frozenset({"mlx-qwen-72b"}),
        )

    def _build_stack(self) -> None:
        self.store = BrokerStore(self.db_path)
        self.collector = FleetTelemetryCollector(
            [
                SparkTelemetryAdapter(
                    HostProfile(
                        host_id="monad",
                        os="linux",
                        gpu_model="NVIDIA GB10",
                        total_vram_gib=121.0,
                        unified_memory=True,
                        runtimes=frozenset(
                            {"cuda", "comfyui", "vllm", "spark-proxy", "ollama", "python-torch"}
                        ),
                        shadow_guard_mode=GuardMode.CO_RESIDENT_ALLOWLIST,
                        allowed_co_resident_services=frozenset({"prose-detector.service"}),
                        shadow_min_mem_available_gib=64.0,
                        min_disk_free_gib=150.0,
                    ),
                    lambda: self.monad_payload_fn(),
                ),
                SparkTelemetryAdapter(
                    HostProfile(
                        host_id="dyad",
                        os="linux",
                        gpu_model="NVIDIA GB10",
                        total_vram_gib=121.0,
                        unified_memory=True,
                        runtimes=frozenset(
                            {"cuda", "comfyui", "vllm", "spark-proxy", "ollama", "python-torch"}
                        ),
                        shadow_guard_mode=self.dyad_guard_mode,
                        allowed_co_resident_services=(
                            frozenset({"prose-detector.service"})
                            if self.dyad_guard_mode == GuardMode.CO_RESIDENT_ALLOWLIST
                            else frozenset()
                        ),
                        protected_service_units=frozenset({"prose-detector.service"}),
                        shadow_min_mem_available_gib=64.0,
                        min_disk_free_gib=150.0,
                    ),
                    lambda: self.dyad_payload_fn(),
                ),
                DucasseTelemetryAdapter(
                    HostProfile(
                        host_id="ducasse",
                        os="windows",
                        gpu_model="NVIDIA GeForce RTX 4080",
                        total_vram_gib=16.0,
                        unified_memory=False,
                        runtimes=frozenset({"cuda", "ollama", "python-torch", "windows-native-llm"}),
                        is_workstation=True,
                        max_usable_vram_gib=16.0,
                        min_disk_free_gib=40.0,
                    ),
                    lambda: self.ducasse_payload_fn(),
                ),
                MachenTelemetryAdapter(
                    HostProfile(
                        host_id="machen",
                        os="macos",
                        gpu_model="Apple M4 Max",
                        total_vram_gib=128.0,
                        unified_memory=True,
                        runtimes=frozenset({"mlx", "ollama", "metal"}),
                        allow_automatic_spillover=False,
                        is_workstation=True,
                    ),
                    lambda: self.machen_payload_fn(),
                ),
            ]
        )
        self.service = BrokerService(self.store, self.collector, clock=self.clock)
        self.mcp = BrokerMcpServer(self.service)

    def restart_broker(self) -> None:
        self.store.close()
        self._build_stack()

    def close(self) -> None:
        self.store.close()

    def rpc_call_tool(
        self, actor: Actor, name: str, arguments: dict[str, Any] | None = None, req_id: int = 1
    ) -> dict[str, Any]:
        raw_req = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments or {}},
            }
        )
        raw_resp = self.mcp.handle_jsonrpc_raw(raw_req, actor=actor)
        assert raw_resp is not None
        resp = json.loads(raw_resp)
        self.assert_rpc_ok_envelope(resp, req_id)
        return resp["result"]

    @staticmethod
    def assert_rpc_ok_envelope(resp: dict[str, Any], req_id: int) -> None:
        if resp.get("jsonrpc") != "2.0" or resp.get("id") != req_id or "result" not in resp:
            raise AssertionError(f"unexpected JSON-RPC envelope: {resp}")


class TestMcpProtocolDiscoveryAndSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmp.name, "broker.db")
        self.harness = MutableFleetHarness(
            self.db_path, datetime(2026, 12, 26, 23, 0, 0, tzinfo=timezone.utc)
        )

    def tearDown(self) -> None:
        self.harness.close()
        self._tmp.cleanup()

    def test_jsonrpc_lifecycle_and_scoped_tool_discovery(self) -> None:
        # initialize
        init_resp = json.loads(
            self.harness.mcp.handle_jsonrpc_raw(
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                actor=READER,
            )
            or "{}"
        )
        self.assertEqual(init_resp["result"]["protocolVersion"], MCP_PROTOCOL_VERSION)
        self.assertIn("tools", init_resp["result"]["capabilities"])

        # notifications/initialized returns None (notification)
        self.assertIsNone(
            self.harness.mcp.handle_jsonrpc(
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                actor=READER,
            )
        )

        # ping
        ping_resp = self.harness.mcp.handle_jsonrpc(
            {"jsonrpc": "2.0", "id": 2, "method": "ping"}, actor=READER
        )
        self.assertEqual(ping_resp, {"jsonrpc": "2.0", "id": 2, "result": {}})

        # Parse error & unknown method & invalid params
        parse_err = json.loads(
            self.harness.mcp.handle_jsonrpc_raw("{bad json", actor=READER) or "{}"
        )
        self.assertEqual(parse_err["error"]["code"], -32700)

        unknown_m = self.harness.mcp.handle_jsonrpc(
            {"jsonrpc": "2.0", "id": 3, "method": "resources/list"}, actor=READER
        )
        assert unknown_m is not None
        self.assertEqual(unknown_m["error"]["code"], -32601)

        bad_params = self.harness.mcp.handle_jsonrpc(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": 123}},
            actor=READER,
        )
        assert bad_params is not None
        self.assertEqual(bad_params["error"]["code"], -32602)

        # Scoped tools/list for each role
        def _tool_names(actor: Actor) -> set[str]:
            resp = self.harness.mcp.handle_jsonrpc(
                {"jsonrpc": "2.0", "id": 10, "method": "tools/list"}, actor=actor
            )
            assert resp is not None
            tools = resp["result"]["tools"]
            for t in tools:
                self.assertEqual(t["inputSchema"]["additionalProperties"], False)
            return {t["name"] for t in tools}

        self.assertEqual(
            _tool_names(READER),
            {"gpu_fleet_status", "gpu_advise_placement", "gpu_list_reservations", "gpu_backfill_coordination", "gpu_backfill_pool"},
        )
        self.assertEqual(
            _tool_names(IN_FRAME),
            {
                "gpu_fleet_status",
                "gpu_advise_placement",
                "gpu_list_reservations",
                "gpu_backfill_coordination",
                "gpu_backfill_pool",
                "gpu_acquire_lease",
                "gpu_renew_lease",
                "gpu_release_lease",
            },
        )
        self.assertEqual(
            _tool_names(OWNER),
            {
                "gpu_fleet_status",
                "gpu_advise_placement",
                "gpu_list_reservations",
                "gpu_backfill_coordination",
                "gpu_backfill_pool",
                "gpu_acquire_lease",
                "gpu_renew_lease",
                "gpu_release_lease",
                "gpu_acquire_protected_run",
                "gpu_owner_override_release",
                "gpu_reconcile_fleet",
                "gpu_list_events",
            },
        )

    def test_permission_boundaries_anti_spoofing_and_schema_validation(self) -> None:
        # 1. READ_ONLY cannot invoke write or owner tools even directly by name
        for forbidden_tool, args in [
            (
                "gpu_acquire_lease",
                {
                    "workload_class": "interactive",
                    "workload_type": "llm_inference",
                    "runtime": "vllm",
                    "est_vram_gib": 20.0,
                },
            ),
            ("gpu_release_lease", {"reservation_id": "res-1"}),
            ("gpu_owner_override_release", {"reservation_id": "res-1", "reason": "x"}),
            ("gpu_reconcile_fleet", {}),
            ("gpu_list_events", {}),
        ]:
            res = self.harness.rpc_call_tool(READER, forbidden_tool, args)
            self.assertTrue(res["isError"])
            self.assertEqual(res["structuredContent"]["error"]["code"], "UNAUTHORIZED")

        # 2. LEASE_HOLDER cannot invoke owner-only tools
        for owner_tool, args in [
            (
                "gpu_acquire_protected_run",
                {"workload_type": "training", "runtime": "python-torch", "est_vram_gib": 80.0},
            ),
            ("gpu_owner_override_release", {"reservation_id": "res-1", "reason": "forced"}),
            ("gpu_reconcile_fleet", {}),
            ("gpu_list_events", {}),
        ]:
            res = self.harness.rpc_call_tool(IN_FRAME, owner_tool, args)
            self.assertTrue(res["isError"])
            self.assertEqual(res["structuredContent"]["error"]["code"], "UNAUTHORIZED")

        # 3. LEASE_HOLDER cannot request protected_non_preemptible via gpu_acquire_lease
        bad_wc = self.harness.rpc_call_tool(
            IN_FRAME,
            "gpu_acquire_lease",
            {
                "workload_class": "protected_non_preemptible",
                "workload_type": "training",
                "runtime": "python-torch",
                "est_vram_gib": 80.0,
            },
        )
        self.assertTrue(bad_wc["isError"])
        self.assertEqual(bad_wc["structuredContent"]["error"]["code"], "INVALID_ARGUMENT")

        # 4. Caller-supplied identity, role, clock, and host telemetry are explicitly rejected
        for spoof_field, spoof_val in [
            ("role", "owner"),
            ("actor", {"principal": "marc", "role": "owner"}),
            ("requester", "marc"),
            ("hosts", []),
            ("job_observations", []),
            ("now", "2099-01-01T00:00:00Z"),
        ]:
            spoof_res = self.harness.rpc_call_tool(
                READER, "gpu_fleet_status", {spoof_field: spoof_val}
            )
            self.assertTrue(spoof_res["isError"], f"expected rejection for {spoof_field}")
            self.assertEqual(
                spoof_res["structuredContent"]["error"]["code"],
                "FORBIDDEN_ARGUMENT",
            )

        # 5. Strict schema validation (bool-as-int, negative VRAM, bad ISO timestamp, missing eta_source)
        bool_as_num = self.harness.rpc_call_tool(
            IN_FRAME,
            "gpu_acquire_lease",
            {
                "workload_class": "interactive",
                "workload_type": "llm_inference",
                "runtime": "vllm",
                "est_vram_gib": True,
            },
        )
        self.assertTrue(bool_as_num["isError"])
        self.assertEqual(bool_as_num["structuredContent"]["error"]["code"], "INVALID_ARGUMENT")

        bad_eta_src = self.harness.rpc_call_tool(
            IN_FRAME,
            "gpu_acquire_lease",
            {
                "workload_class": "interactive",
                "workload_type": "llm_inference",
                "runtime": "vllm",
                "est_vram_gib": 20.0,
                "estimated_available_at": "2026-12-27T01:00:00Z",
                "eta_source": "unknown",
            },
        )
        self.assertTrue(bad_eta_src["isError"])
        self.assertEqual(bad_eta_src["structuredContent"]["error"]["code"], "INVALID_ARGUMENT")

        bad_iso = self.harness.rpc_call_tool(
            IN_FRAME,
            "gpu_acquire_lease",
            {
                "workload_class": "interactive",
                "workload_type": "llm_inference",
                "runtime": "vllm",
                "est_vram_gib": 20.0,
                "estimated_available_at": "not-a-timestamp",
                "eta_source": "owner_estimate",
            },
        )
        self.assertTrue(bad_iso["isError"])
        self.assertEqual(bad_iso["structuredContent"]["error"]["code"], "INVALID_ARGUMENT")

    def test_safe_result_filtering_by_role_and_ownership(self) -> None:
        # Owner creates protected run on monad; In Frame creates ordinary lease on dyad
        prot_resp = self.harness.rpc_call_tool(
            OWNER,
            "gpu_acquire_protected_run",
            {
                "workload_type": "training",
                "runtime": "python-torch",
                "est_vram_gib": 80.0,
                "target_host": "monad",
                "job_instance_id": "train-secret-42",
                "anchor_pids": [7771],
                "anchor_supervisor_pids": [7700],
                "estimated_available_at": "2026-12-27T05:00:00Z",
                "eta_source": "owner_estimate",
                "reason": "owner private training experiment",
            },
        )
        self.assertFalse(prot_resp["isError"])
        prot_id = prot_resp["structuredContent"]["result"]["reservation"]["reservation_id"]

        inf_resp = self.harness.rpc_call_tool(
            IN_FRAME,
            "gpu_acquire_lease",
            {
                "workload_class": "yieldable_backfill",
                "workload_type": "media_analysis",
                "runtime": "cuda",
                "est_vram_gib": 16.0,
                "target_host": "dyad",
                "anchor_pids": [8801],
                "reason": "in-frame library indexing",
            },
        )
        self.assertFalse(inf_resp["isError"])
        inf_id = inf_resp["structuredContent"]["result"]["reservation"]["reservation_id"]

        # 1. READ_ONLY sees redacted reservations and no raw PIDs / job_observations
        ro_status = self.harness.rpc_call_tool(READER, "gpu_fleet_status")["structuredContent"]["result"]
        for host in ro_status["hosts"]:
            self.assertNotIn("gpu_processes", host)
            self.assertNotIn("job_observations", host)
        for res in ro_status["reservations"]:
            self.assertNotIn("lease_expires_at", res)
            self.assertNotIn("requester", res)
            self.assertNotIn("anchor_pids", res)
            self.assertNotIn("job_instance_id", res)
            self.assertNotIn("reason", res)

        # 2. IN_FRAME (LEASE_HOLDER) sees own lease details, but Marc's protected run is redacted
        lh_list = self.harness.rpc_call_tool(IN_FRAME, "gpu_list_reservations")[
            "structuredContent"
        ]["result"]["reservations"]
        by_id = {r["reservation_id"]: r for r in lh_list}
        self.assertIn("lease_expires_at", by_id[inf_id])
        self.assertEqual(by_id[inf_id]["anchor_pids"], [8801])
        self.assertEqual(by_id[inf_id]["requester"], "in-frame-scheduler")

        self.assertNotIn("lease_expires_at", by_id[prot_id])
        self.assertNotIn("anchor_pids", by_id[prot_id])
        self.assertNotIn("job_instance_id", by_id[prot_id])
        self.assertNotIn("requester", by_id[prot_id])
        self.assertEqual(
            by_id[prot_id]["credible_eta"]["estimated_available_at"],
            "2026-12-27T05:00:00Z",
        )

        # 3. SHADOW cannot renew or release IN_FRAME's lease, and IN_FRAME cannot touch Marc's run
        self.assertEqual(
            self.harness.rpc_call_tool(SHADOW, "gpu_release_lease", {"reservation_id": inf_id})[
                "structuredContent"
            ]["error"]["code"],
            "UNAUTHORIZED",
        )
        self.assertEqual(
            self.harness.rpc_call_tool(
                IN_FRAME, "gpu_release_lease", {"reservation_id": prot_id}
            )["structuredContent"]["error"]["code"],
            "UNAUTHORIZED",
        )
        self.assertEqual(
            self.harness.rpc_call_tool(
                IN_FRAME,
                "gpu_renew_lease",
                {"reservation_id": inf_id, "anchor_supervisor_pids": [1234]},
            )["structuredContent"]["error"]["code"],
            "UNAUTHORIZED",
        )

        # 4. OWNER sees full unredacted host processes, diagnostics, and protected anchors
        own_status = self.harness.rpc_call_tool(OWNER, "gpu_fleet_status")["structuredContent"]["result"]
        dyad_host = next(h for h in own_status["hosts"] if h["host_id"] == "dyad")
        self.assertEqual(len(dyad_host["gpu_processes"]), 1)
        self.assertEqual(dyad_host["gpu_processes"][0]["service_unit"], "prose-detector.service")
        own_prot = next(
            r for r in own_status["reservations"] if r["reservation_id"] == prot_id
        )
        self.assertEqual(own_prot["job_instance_id"], "train-secret-42")
        self.assertEqual(own_prot["anchor_supervisor_pids"], [7700])


class TestEndToEndMcpTelemetrySchedulerStore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmp.name, "broker_e2e.db")
        self.start_time = datetime(2026, 12, 26, 23, 0, 0, tzinfo=timezone.utc)
        self.harness = MutableFleetHarness(
            self.db_path,
            self.start_time,
            dyad_guard_mode=GuardMode.ZERO_FOREIGN_PID,
        )

    def tearDown(self) -> None:
        self.harness.close()
        self._tmp.cleanup()

    def test_e2e_protected_checkpoint_shadow_eta_unreachable_restart_and_supervisor_exit(
        self,
    ) -> None:
        eta_str = "2026-12-27T04:00:00Z"

        # 1. OWNER acquires protected training run on monad via MCP JSON-RPC
        acq = self.harness.rpc_call_tool(
            OWNER,
            "gpu_acquire_protected_run",
            {
                "workload_type": "training",
                "runtime": "python-torch",
                "est_vram_gib": 90.0,
                "requires_exclusive_gpu": True,
                "target_host": "monad",
                "lease_ttl_seconds": 1800,
                "job_instance_id": "train-lora-run-99",
                "anchor_process_name": "train_lora.py",
                "anchor_service_unit": "train-lora.service",
                "estimated_available_at": eta_str,
                "eta_source": "owner_estimate",
                "exit_grace_seconds": 180,
                "reason": "multi-hour LoRA fine-tune",
            },
        )["structuredContent"]["result"]
        self.assertTrue(acq["acquired"])
        prot_id = acq["reservation"]["reservation_id"]

        # 2. Advance 75 minutes past TTL; monad GPU is empty during a 45-min CPU checkpoint,
        # while systemd/supervisor reports CHECKPOINTING + supervisor_alive=True.
        # Meanwhile dyad is blocked for Shadow Cauldron by legacy ZERO_FOREIGN_PID + prose-detector.
        self.harness.clock.advance(minutes=75)
        self.harness.monad_payload_fn = lambda: SparkRawPayload(
            observed_at=self.harness.clock.current - timedelta(seconds=3),
            nvidia_smi_gpu_csv="NVIDIA GB10, [N/A], [N/A], [N/A], 0",
            nvidia_smi_apps_csv="",
            proc_meminfo="MemTotal: 126877696 kB\nMemAvailable: 118489088 kB\n",
            df_output="Filesystem 1B-blocks Used Available Use% Mounted\n/dev/nvme0n1 980000000000 891800000000 88200000000 91% /\n",
            cached_models=_SPARK_CACHED_MODELS,
            supervisor_records=[
                {
                    "job_instance_id": "train-lora-run-99",
                    "reservation_id": prot_id,
                    "state": "checkpointing",
                    "source": "supervisor",
                    "supervisor_alive": True,
                    "observed_at": self.harness.clock.current.isoformat(),
                }
            ],
        )

        # 3. Shadow Cauldron asks gpu_advise_placement in shadow_cauldron contract format
        sc_adv = self.harness.rpc_call_tool(
            READER,
            "gpu_advise_placement",
            {
                "workload_class": "interactive",
                "workload_type": "image_gen",
                "runtime": "comfyui",
                "est_vram_gib": 24.0,
                "model_id": "flux-dev",
                "shadow_guard_sensitive": True,
                "response_format": "shadow_cauldron",
            },
        )["structuredContent"]["result"]
        self.assertEqual(sc_adv["schema_version"], "gpu-broker.availability.v1")
        self.assertEqual(sc_adv["status"], "temporarily_unavailable")
        self.assertFalse(sc_adv["silent_queue"])
        self.assertEqual(sc_adv["estimated_available_at"], eta_str)
        self.assertEqual(sc_adv["eta_source"], "owner_estimate")

        # 4. Shadow Cauldron attempts to acquire anyway -> refused; monad remains protected
        sc_acq = self.harness.rpc_call_tool(
            SHADOW,
            "gpu_acquire_lease",
            {
                "workload_class": "interactive",
                "workload_type": "image_gen",
                "runtime": "comfyui",
                "est_vram_gib": 24.0,
                "model_id": "flux-dev",
                "shadow_guard_sensitive": True,
            },
        )["structuredContent"]["result"]
        self.assertFalse(sc_acq["acquired"])
        self.assertIsNone(sc_acq["reservation"])

        # 5. Simulate broker restart + monad telemetry temporarily unreachable -> reconcile fails closed!
        self.harness.restart_broker()
        self.harness.clock.advance(minutes=10)
        self.harness.monad_payload_fn = lambda: None  # unreachable

        rec_unreach = self.harness.rpc_call_tool(OWNER, "gpu_reconcile_fleet")[
            "structuredContent"
        ]["result"]
        self.assertEqual(rec_unreach["reconciled_count"], 1)
        self.assertTrue(rec_unreach["reservations"][0]["is_blocking"])
        self.assertEqual(
            rec_unreach["telemetry_diagnostics"]["monad"]["confidence"], "unreachable"
        )

        # 6. Real systemd unit reports inactive/dead with exit code 0 (matching job_instance_id)
        self.harness.clock.advance(minutes=2)
        exit_ts = self.harness.clock.current - timedelta(seconds=5)
        self.harness.monad_payload_fn = lambda: SparkRawPayload(
            observed_at=self.harness.clock.current - timedelta(seconds=2),
            nvidia_smi_gpu_csv="NVIDIA GB10, [N/A], [N/A], [N/A], 0",
            nvidia_smi_apps_csv="",
            proc_meminfo="MemTotal: 126877696 kB\nMemAvailable: 120586240 kB\n",
            df_output="Filesystem 1B-blocks Used Available Use% Mounted\n/dev/nvme0n1 980000000000 891800000000 88200000000 91% /\n",
            cached_models=_SPARK_CACHED_MODELS,
            systemd_units=[
                {
                    "unit": "train-lora.service",
                    "job_instance_id": "train-lora-run-99",
                    "reservation_id": prot_id,
                    "active_state": "inactive",
                    "sub_state": "dead",
                    "main_pid": 0,
                    "exec_main_status": 0,
                    "observed_at": self.harness.clock.current.isoformat(),
                    "exited_at": exit_ts.isoformat(),
                }
            ],
        )

        # First reconcile enters EXITING_GRACE (still blocking during 180s grace)
        rec_grace = self.harness.rpc_call_tool(OWNER, "gpu_reconcile_fleet")[
            "structuredContent"
        ]["result"]
        self.assertEqual(rec_grace["reservations"][0]["state"], "exiting_grace")
        self.assertTrue(rec_grace["reservations"][0]["is_blocking"])

        # Advance 185s with fresh completion evidence -> grace expires -> released!
        self.harness.clock.advance(seconds=185)
        rec_done = self.harness.rpc_call_tool(OWNER, "gpu_reconcile_fleet")[
            "structuredContent"
        ]["result"]
        self.assertEqual(rec_done["reservations"][0]["state"], "released")
        self.assertFalse(rec_done["reservations"][0]["is_blocking"])

        # 7. Shadow Cauldron now receives placeable status on monad!
        sc_now = self.harness.rpc_call_tool(
            READER,
            "gpu_advise_placement",
            {
                "workload_class": "interactive",
                "workload_type": "image_gen",
                "runtime": "comfyui",
                "est_vram_gib": 24.0,
                "model_id": "flux-dev",
                "shadow_guard_sensitive": True,
                "response_format": "shadow_cauldron",
            },
        )["structuredContent"]["result"]
        self.assertEqual(sc_now["status"], "place")
        self.assertEqual(sc_now["recommended_host"], "monad")

        # 8. Owner can inspect audit trail via gpu_list_events
        ev = self.harness.rpc_call_tool(
            OWNER, "gpu_list_events", {"reservation_id": prot_id}
        )["structuredContent"]["result"]
        event_types = [e["event_type"] for e in ev["events"]]
        self.assertIn("acquired", event_types)
        self.assertIn("reconciled", event_types)
        self.assertIn("released", event_types)
        self.assertTrue(
            any(
                e["event_type"] == "reconciled"
                and e["to_state"] == "exiting_grace"
                for e in ev["events"]
            )
        )

    def test_e2e_in_frame_backfill_yield_ducasse_spillover_and_machen_gating(self) -> None:
        # 1. In Frame acquires yieldable_backfill on both monad and dyad
        b1 = self.harness.rpc_call_tool(
            IN_FRAME,
            "gpu_acquire_lease",
            {
                "workload_class": "yieldable_backfill",
                "workload_type": "media_analysis",
                "runtime": "cuda",
                "est_vram_gib": 80.0,
                "requires_exclusive_gpu": True,
                "target_host": "monad",
                "reason": "In Frame night backfill",
            },
        )["structuredContent"]["result"]
        self.assertTrue(b1["acquired"])
        b1_id = b1["reservation"]["reservation_id"]

        b2 = self.harness.rpc_call_tool(
            IN_FRAME,
            "gpu_acquire_lease",
            {
                "workload_class": "yieldable_backfill",
                "workload_type": "media_analysis",
                "runtime": "cuda",
                "est_vram_gib": 80.0,
                "requires_exclusive_gpu": True,
                "target_host": "dyad",
                "reason": "In Frame night backfill",
            },
        )["structuredContent"]["result"]
        self.assertTrue(b2["acquired"])

        # 2. Shadow Cauldron asks advice -> gets place_yield_backfill for monad (dyad blocked by legacy guard)
        adv = self.harness.rpc_call_tool(
            SHADOW,
            "gpu_advise_placement",
            {
                "workload_class": "interactive",
                "workload_type": "image_gen",
                "runtime": "comfyui",
                "est_vram_gib": 24.0,
                "model_id": "flux-dev",
                "shadow_guard_sensitive": True,
            },
        )["structuredContent"]["result"]
        self.assertEqual(adv["decision"], "place_yield_backfill")
        self.assertEqual(adv["recommended_host"], "monad")
        self.assertEqual(adv["yield_reservation_ids"], [b1_id])

        # 3. Shadow Cauldron acquires with confirm_yield_backfill=True -> atomically yields In Frame backfill
        sc_acq = self.harness.rpc_call_tool(
            SHADOW,
            "gpu_acquire_lease",
            {
                "workload_class": "interactive",
                "workload_type": "image_gen",
                "runtime": "comfyui",
                "est_vram_gib": 24.0,
                "model_id": "flux-dev",
                "shadow_guard_sensitive": True,
                "requires_exclusive_gpu": True,
                "confirm_yield_backfill": True,
            },
        )["structuredContent"]["result"]
        self.assertTrue(sc_acq["acquired"])
        self.assertEqual(sc_acq["reservation"]["host_id"], "monad")
        self.assertEqual(sc_acq["yielded_reservation_ids"], [b1_id])

        # 4. Without allow_overflow_hosts=True, workstation ducasse is NOT silently used
        duc_no_ovf = self.harness.rpc_call_tool(
            IN_FRAME,
            "gpu_advise_placement",
            {
                "workload_class": "interactive",
                "workload_type": "llm_inference",
                "runtime": "ollama",
                "est_vram_gib": 10.0,
                "model_id": "qwen2.5:14b",
                "required_os": "windows",
                "allow_overflow_hosts": False,
            },
        )["structuredContent"]["result"]
        self.assertEqual(duc_no_ovf["decision"], "no_compatible_host")

        # With allow_overflow_hosts=True, <=16 GiB native Windows Ollama request lands on ducasse!
        duc_acq = self.harness.rpc_call_tool(
            IN_FRAME,
            "gpu_acquire_lease",
            {
                "workload_class": "interactive",
                "workload_type": "llm_inference",
                "runtime": "ollama",
                "est_vram_gib": 10.0,
                "model_id": "qwen2.5:14b",
                "required_os": "windows",
                "allow_overflow_hosts": True,
            },
        )["structuredContent"]["result"]
        self.assertTrue(duc_acq["acquired"])
        self.assertEqual(duc_acq["reservation"]["host_id"], "ducasse")
        duc_res_id = duc_acq["reservation"]["reservation_id"]

        # Renew and release ducasse lease cleanly
        ren = self.harness.rpc_call_tool(
            IN_FRAME,
            "gpu_renew_lease",
            {"reservation_id": duc_res_id, "lease_ttl_seconds": 1200},
        )["structuredContent"]["result"]
        self.assertTrue(ren["renewed"])
        rel = self.harness.rpc_call_tool(
            IN_FRAME, "gpu_release_lease", {"reservation_id": duc_res_id, "reason": "done"}
        )["structuredContent"]["result"]
        self.assertTrue(rel["released"])

        # 5. When ducasse human desktop becomes busy, placement protects the desktop
        self.harness.ducasse_payload_fn = lambda: DucasseRawPayload(
            observed_at=self.harness.clock.current - timedelta(seconds=2),
            nvidia_smi_gpu_csv="NVIDIA GeForce RTX 4080, 16376, 6144, 10000, 70",
            nvidia_smi_apps_csv="",
            desktop_gpu_processes=[
                {"name": "dwm.exe", "vram_mib": 512},
                {"name": "blender.exe", "vram_mib": 5632},
            ],
            windows_memory_json=json.dumps(
                {"TotalVisibleMemorySize": 67108864, "FreePhysicalMemory": 41943040}
            ),
            windows_disk_json=json.dumps({"Size": 2 * (1024**4), "Free": 500 * (1024**3)}),
        )
        duc_busy = self.harness.rpc_call_tool(
            READER,
            "gpu_advise_placement",
            {
                "workload_class": "interactive",
                "workload_type": "llm_inference",
                "runtime": "ollama",
                "est_vram_gib": 8.0,
                "required_os": "windows",
                "allow_overflow_hosts": True,
            },
        )["structuredContent"]["result"]
        self.assertEqual(duc_busy["decision"], "temporarily_unavailable")

        # 6. Machen Reach liveness only -> rejected even when targeted
        mac_liveness = self.harness.rpc_call_tool(
            READER,
            "gpu_advise_placement",
            {
                "workload_class": "interactive",
                "workload_type": "llm_inference",
                "runtime": "mlx",
                "est_vram_gib": 32.0,
                "model_id": "mlx-qwen-72b",
                "target_host": "machen",
            },
        )["structuredContent"]["result"]
        self.assertEqual(mac_liveness["decision"], "temporarily_unavailable")

        # Once Machen supplies fresh zero-SSH readiness payload -> deliberate MLX succeeds!
        self.harness.machen_payload_fn = lambda: MachenRawPayload(
            observed_at=self.harness.clock.current - timedelta(seconds=2),
            reach_liveness_ok=True,
            readiness_payload_json=json.dumps(
                {
                    "observed_at": (self.harness.clock.current - timedelta(seconds=2)).isoformat(),
                    "total_memory_gib": 128.0,
                    "mem_available_gib": 96.0,
                    "memory_pressure": "normal",
                    "disk_free_gib": 700.0,
                    "disk_used_pct": 30.0,
                }
            ),
            mlx_cached_models=frozenset({"mlx-qwen-72b"}),
        )
        mac_ready = self.harness.rpc_call_tool(
            IN_FRAME,
            "gpu_acquire_lease",
            {
                "workload_class": "interactive",
                "workload_type": "llm_inference",
                "runtime": "mlx",
                "est_vram_gib": 32.0,
                "model_id": "mlx-qwen-72b",
                "target_host": "machen",
            },
        )["structuredContent"]["result"]
        self.assertTrue(mac_ready["acquired"])
        self.assertEqual(mac_ready["reservation"]["host_id"], "machen")

        # 7. Owner override release works cleanly with mandatory reason
        ov = self.harness.rpc_call_tool(
            OWNER,
            "gpu_owner_override_release",
            {
                "reservation_id": mac_ready["reservation"]["reservation_id"],
                "reason": "owner reclaimed Mac Studio for manual work",
            },
        )["structuredContent"]["result"]
        self.assertTrue(ov["released"])
        self.assertTrue(ov["override"])


    def test_e2e_stale_and_unreachable_hosts_fail_safely_with_peer_fallback(self) -> None:
        # Make dyad CO_RESIDENT_ALLOWLIST so both Sparks are eligible peers when healthy
        self.harness.close()
        self.harness = MutableFleetHarness(
            self.db_path,
            self.start_time,
            dyad_guard_mode=GuardMode.CO_RESIDENT_ALLOWLIST,
        )

        # 1. monad returns stale telemetry (300s old); dyad is fresh -> placement chooses dyad
        self.harness.monad_payload_fn = lambda: SparkRawPayload(
            observed_at=self.harness.clock.current - timedelta(seconds=300),
            nvidia_smi_gpu_csv="NVIDIA GB10, [N/A], [N/A], [N/A], 0",
            nvidia_smi_apps_csv="",
            proc_meminfo="MemTotal: 126877696 kB\nMemAvailable: 120586240 kB\n",
            cached_models=_SPARK_CACHED_MODELS,
        )
        adv = self.harness.rpc_call_tool(
            SHADOW,
            "gpu_advise_placement",
            {
                "workload_class": "interactive",
                "workload_type": "image_gen",
                "runtime": "comfyui",
                "est_vram_gib": 24.0,
                "model_id": "flux-dev",
                "shadow_guard_sensitive": True,
            },
        )["structuredContent"]["result"]
        self.assertEqual(adv["decision"], "place")
        self.assertEqual(adv["recommended_host"], "dyad")

        # 2. Both monad (unreachable) and dyad (missing process probe -> stale) degraded ->
        # placement refuses both and fails safely!
        self.harness.monad_payload_fn = lambda: None
        self.harness.dyad_payload_fn = lambda: SparkRawPayload(
            observed_at=self.harness.clock.current - timedelta(seconds=2),
            nvidia_smi_gpu_csv="NVIDIA GB10, [N/A], [N/A], [N/A], 0",
            nvidia_smi_apps_csv=None,
            process_probe_ok=False,
            proc_meminfo="MemTotal: 126877696 kB\nMemAvailable: 118489088 kB\n",
            cached_models=_SPARK_CACHED_MODELS,
        )
        acq = self.harness.rpc_call_tool(
            SHADOW,
            "gpu_acquire_lease",
            {
                "workload_class": "interactive",
                "workload_type": "image_gen",
                "runtime": "comfyui",
                "est_vram_gib": 24.0,
                "model_id": "flux-dev",
                "shadow_guard_sensitive": True,
            },
        )["structuredContent"]["result"]
        self.assertFalse(acq["acquired"])
        self.assertIsNone(acq["reservation"])
        self.assertEqual(acq["decision"]["decision"], "temporarily_unavailable")

if __name__ == "__main__":
    unittest.main()
