"""Slice 8 tests: P0.5 Baseline Reconciler + Fleet Model Locator & OpenAI Fleet Router."""

from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

from gpu_broker.baseline_reconciler import (
    BackoffState,
    BaselineReconciler,
    BaselineWorkloadSpec,
    DEFAULT_BASELINE_SPECS,
    EndpointHealth,
    SparkHostObservation,
    plan_baseline_reconciliation,
)
from gpu_broker.coresidency import CapabilityBinding, CoResidencyStore, OperatorOverride
from gpu_broker.mcp import BrokerMcpServer
from gpu_broker.model_router import (
    CandidateEndpoint,
    FleetModelLocator,
    FleetRouterServer,
    is_allowed_client_ip,
    make_router_handler,
)
from gpu_broker.models import Actor, ActorRole
from gpu_broker.service import BrokerService
from gpu_broker.store import BrokerStore
from gpu_broker.telemetry import FleetTelemetryCollector


def _dt(minute: int = 0, second: int = 0) -> datetime:
    return datetime(2026, 12, 30, 8, minute, second, tzinfo=timezone.utc)


def _ep(
    host_id: str,
    spec: BaselineWorkloadSpec,
    *,
    ok: bool,
    running: int = 0,
    waiting: int = 0,
) -> EndpointHealth:
    return EndpointHealth(
        host_id=host_id,
        workload_id=spec.workload_id,
        container_name=spec.container_name,
        url=spec.endpoint_url(host_id),
        http_ok=ok,
        served_models=(spec.served_model_name,) if ok else (),
        requests_running=running,
        requests_waiting=waiting,
        error=None if ok else "connection_refused",
    )


class FakeSparkBackend:
    """In-memory programmable Spark backend for testing reconciler flows without SSH."""

    def __init__(self) -> None:
        self.ssh_inspect_calls: int = 0
        self.start_calls: list[tuple[str, str]] = []
        self.stop_calls: list[tuple[str, str]] = []
        self.fail_starts: set[tuple[str, str]] = set()
        self.fail_health_after_start: set[tuple[str, str]] = set()
        self.live: dict[tuple[str, str], bool] = {}
        self.running_reqs: dict[tuple[str, str], int] = {}
        self.host_mem: dict[str, float] = {"dyad": 115.0, "monad": 115.0}
        self.host_conflicts: dict[str, list[str]] = {"dyad": [], "monad": []}
        self.host_reachable: dict[str, bool] = {"dyad": True, "monad": True}

    def probe_endpoint(self, host_id: str, spec: BaselineWorkloadSpec) -> EndpointHealth:
        ok = self.live.get((host_id, spec.workload_id), False)
        return _ep(
            host_id,
            spec,
            ok=ok,
            running=self.running_reqs.get((host_id, spec.workload_id), 0),
        )

    def inspect_host(
        self, host_id: str, specs: Sequence[BaselineWorkloadSpec]
    ) -> dict[str, Any]:
        self.ssh_inspect_calls += 1
        if not self.host_reachable.get(host_id, True):
            return {"reachable": False, "probe_error": "ssh_timeout"}
        cstates = {
            s.container_name: ("running" if self.live.get((host_id, s.workload_id)) else "exited")
            for s in specs
        }
        return {
            "reachable": True,
            "mem_available_gib": self.host_mem.get(host_id, 115.0),
            "mem_total_gib": 121.7,
            "container_states": cstates,
            "conflicting_processes": list(self.host_conflicts.get(host_id, [])),
        }

    def ensure_started(self, host_id: str, spec: BaselineWorkloadSpec) -> tuple[bool, str]:
        self.start_calls.append((host_id, spec.workload_id))
        if (host_id, spec.workload_id) in self.fail_starts:
            return False, "simulated_docker_error"
        if (host_id, spec.workload_id) not in self.fail_health_after_start:
            self.live[(host_id, spec.workload_id)] = True
        return True, f"started:{spec.container_name}"

    def stop_container(self, host_id: str, spec: BaselineWorkloadSpec) -> tuple[bool, str]:
        self.stop_calls.append((host_id, spec.workload_id))
        self.live[(host_id, spec.workload_id)] = False
        return True, f"stopped:{spec.container_name}"


class FakeHoldCoordinator:
    def __init__(self) -> None:
        self.acquired: list[str] = []
        self.released: list[tuple[str, str]] = []
        self._seq = 0

    def acquire_startup_hold(self, host_id: str, reason: str, ttl_seconds: int) -> str | None:
        self._seq += 1
        hid = f"hold-{host_id}-{self._seq}"
        self.acquired.append(host_id)
        return hid

    def release_startup_hold(self, host_id: str, hold_id: str, reason: str) -> None:
        self.released.append((host_id, hold_id))


class TestBaselineReconcilerPlanner(unittest.TestCase):
    def test_starts_on_primary_when_down_and_clear(self) -> None:
        qwen, inkling = DEFAULT_BASELINE_SPECS
        hosts = {
            "dyad": SparkHostObservation(
                host_id="dyad",
                reachable=True,
                mem_available_gib=115.0,
                container_states={"vllm-qwen4": "exited", "vllm-inkling": "exited"},
                endpoints={"qwen4-35b": _ep("dyad", qwen, ok=False), "inkling-2-mini": _ep("dyad", inkling, ok=False)},
            ),
            "monad": SparkHostObservation(
                host_id="monad",
                reachable=True,
                mem_available_gib=115.0,
                endpoints={"qwen4-35b": _ep("monad", qwen, ok=False), "inkling-2-mini": _ep("monad", inkling, ok=False)},
            ),
        }
        actions = plan_baseline_reconciliation(DEFAULT_BASELINE_SPECS, hosts, now=_dt(0))
        self.assertEqual([(a.workload_id, a.action, a.target_host) for a in actions], [
            ("qwen4-35b", "start_on_primary", "dyad"),
            ("inkling-2-mini", "start_on_primary", "dyad"),
        ])

    def test_failover_to_monad_when_dyad_held_or_overridden(self) -> None:
        qwen, inkling = DEFAULT_BASELINE_SPECS
        hosts = {
            "dyad": SparkHostObservation(
                host_id="dyad",
                reachable=True,
                mem_available_gib=115.0,
                active_holds=("p0-training-1",),
                endpoints={"qwen4-35b": _ep("dyad", qwen, ok=False), "inkling-2-mini": _ep("dyad", inkling, ok=False)},
            ),
            "monad": SparkHostObservation(
                host_id="monad",
                reachable=True,
                mem_available_gib=112.0,
                endpoints={"qwen4-35b": _ep("monad", qwen, ok=False), "inkling-2-mini": _ep("monad", inkling, ok=False)},
            ),
        }
        actions = plan_baseline_reconciliation(DEFAULT_BASELINE_SPECS, hosts, now=_dt(0))
        self.assertEqual([(a.workload_id, a.action, a.target_host) for a in actions], [
            ("qwen4-35b", "failover_to_secondary", "monad"),
            ("inkling-2-mini", "failover_to_secondary", "monad"),
        ])

    def test_defers_when_both_sparks_blocked(self) -> None:
        qwen, inkling = DEFAULT_BASELINE_SPECS
        hosts = {
            "dyad": SparkHostObservation(
                host_id="dyad",
                reachable=True,
                mem_available_gib=115.0,
                operator_overrides=(OperatorOverride("ov-1", "dyad", "reserve_host", "training", "marc", None, "2026-12-30T00:00:00Z"),),
                endpoints={"qwen4-35b": _ep("dyad", qwen, ok=False), "inkling-2-mini": _ep("dyad", inkling, ok=False)},
            ),
            "monad": SparkHostObservation(
                host_id="monad",
                reachable=True,
                mem_available_gib=90.0,
                conflicting_processes=("comfyui-ideogram",),
                endpoints={"qwen4-35b": _ep("monad", qwen, ok=False), "inkling-2-mini": _ep("monad", inkling, ok=False)},
            ),
        }
        actions = plan_baseline_reconciliation(DEFAULT_BASELINE_SPECS, hosts, now=_dt(0))
        self.assertTrue(all(a.action == "defer" for a in actions))

    def test_blue_green_failback_respects_cooldown_and_in_flight_drain(self) -> None:
        qwen = DEFAULT_BASELINE_SPECS[0]
        hosts_failover = {
            "dyad": SparkHostObservation(
                host_id="dyad",
                reachable=True,
                mem_available_gib=115.0,
                endpoints={"qwen4-35b": _ep("dyad", qwen, ok=False)},
            ),
            "monad": SparkHostObservation(
                host_id="monad",
                reachable=True,
                mem_available_gib=60.0,
                container_states={"vllm-qwen4": "running"},
                endpoints={"qwen4-35b": _ep("monad", qwen, ok=True)},
            ),
        }
        # Before cooldown expires -> noop on monad
        a_early = plan_baseline_reconciliation(
            (qwen,), hosts_failover, now=_dt(1), primary_clear_since={"dyad": _dt(0)}, failback_cooldown_s=180
        )
        self.assertEqual(a_early[0].action, "noop")
        self.assertEqual(a_early[0].target_host, "monad")

        # After cooldown expires -> failback_to_primary
        a_ready = plan_baseline_reconciliation(
            (qwen,), hosts_failover, now=_dt(5), primary_clear_since={"dyad": _dt(0)}, failback_cooldown_s=180
        )
        self.assertEqual(a_ready[0].action, "failback_to_primary")
        self.assertEqual(a_ready[0].target_host, "dyad")
        self.assertEqual(a_ready[0].secondary_host, "monad")

        # Once both are healthy, busy failover is deferred until drained, idle failover is stopped
        hosts_both_busy = {
            "dyad": SparkHostObservation(
                host_id="dyad", reachable=True, mem_available_gib=55.0,
                endpoints={"qwen4-35b": _ep("dyad", qwen, ok=True)},
            ),
            "monad": SparkHostObservation(
                host_id="monad", reachable=True, mem_available_gib=55.0,
                endpoints={"qwen4-35b": _ep("monad", qwen, ok=True, running=2)},
            ),
        }
        a_busy = plan_baseline_reconciliation((qwen,), hosts_both_busy, now=_dt(6))
        self.assertEqual(a_busy[0].action, "defer")

        hosts_both_idle = {
            "dyad": hosts_both_busy["dyad"],
            "monad": SparkHostObservation(
                host_id="monad", reachable=True, mem_available_gib=55.0,
                endpoints={"qwen4-35b": _ep("monad", qwen, ok=True, running=0)},
            ),
        }
        a_idle = plan_baseline_reconciliation((qwen,), hosts_both_idle, now=_dt(6))
        self.assertEqual(a_idle[0].action, "stop_failover")
        self.assertEqual(a_idle[0].secondary_host, "monad")

    def test_paused_and_backoff_defer(self) -> None:
        qwen = DEFAULT_BASELINE_SPECS[0]
        hosts = {
            "dyad": SparkHostObservation(
                host_id="dyad", reachable=True, mem_available_gib=115.0,
                endpoints={"qwen4-35b": _ep("dyad", qwen, ok=False)},
            ),
        }
        paused = plan_baseline_reconciliation((qwen,), hosts, now=_dt(0), paused=True)
        self.assertEqual(paused[0].action, "defer")
        self.assertIn("reconciler_paused", paused[0].reasons)

        backed_off = plan_baseline_reconciliation(
            (qwen,),
            hosts,
            now=_dt(0),
            backoffs={"qwen4-35b": BackoffState(consecutive_failures=2, next_retry_at=_dt(3))},
        )
        self.assertEqual(backed_off[0].action, "defer")
        self.assertTrue(any("backoff_active" in r for r in backed_off[0].reasons))


class TestBaselineReconcilerController(unittest.TestCase):
    def test_reconciler_recovers_primary_acquires_and_releases_hold_then_zero_ssh_steady_state(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "broker.sqlite3"
            pause = Path(td) / "reconciler.pause"
            backend = FakeSparkBackend()
            holds = FakeHoldCoordinator()
            now_ref = [_dt(0)]

            rec = BaselineReconciler(
                db_path=db,
                pause_path=pause,
                backend=backend,
                holds=holds,
                clock=lambda: now_ref[0],
                sleeper=lambda _: None,
            )

            # Tick 1: both models down on dyad -> reconciler acquires 1 hold on dyad, starts both, releases hold
            r1 = rec.reconcile_once()
            self.assertTrue(r1["ssh_used"])
            self.assertEqual(holds.acquired, ["dyad"])
            self.assertEqual(len(holds.released), 1)
            self.assertEqual(backend.start_calls, [("dyad", "qwen4-35b"), ("dyad", "inkling-2-mini")])

            # CoResidencyStore now has both P0.5 residents recorded
            residents = CoResidencyStore(db).list_residents(host_id="dyad")
            self.assertEqual({r.workload_id for r in residents}, {"qwen4-35b", "inkling-2-mini"})

            # Tick 2: steady state -> ZERO SSH calls!
            prev_ssh = backend.ssh_inspect_calls
            now_ref[0] = _dt(1)
            r2 = rec.reconcile_once()
            self.assertFalse(r2["ssh_used"])
            self.assertEqual(backend.ssh_inspect_calls, prev_ssh)
            self.assertTrue(all(a["action"] == "noop" for a in r2["actions"]))

    def test_reconciler_backoff_on_failure_and_pause_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "broker.sqlite3"
            pause = Path(td) / "reconciler.pause"
            backend = FakeSparkBackend()
            backend.fail_starts.add(("dyad", "qwen4-35b"))
            holds = FakeHoldCoordinator()
            now_ref = [_dt(0)]

            rec = BaselineReconciler(
                db_path=db,
                pause_path=pause,
                specs=(DEFAULT_BASELINE_SPECS[0],),
                backend=backend,
                holds=holds,
                clock=lambda: now_ref[0],
                sleeper=lambda _: None,
            )

            r1 = rec.reconcile_once()
            self.assertEqual(r1["actions"][0]["outcome"], "error")
            self.assertEqual(len(holds.released), 1)  # hold ALWAYS released even on error

            # Next tick 10s later -> deferred by backoff (no duplicate start attempt!)
            now_ref[0] = _dt(0, 10)
            r2 = rec.reconcile_once()
            self.assertEqual(r2["actions"][0]["action"], "defer")
            self.assertEqual(len(backend.start_calls), 1)

            # Pause switch blocks even after backoff expires
            pause.write_text("paused\n", encoding="utf-8")
            now_ref[0] = _dt(5)
            r3 = rec.reconcile_once()
            self.assertTrue(r3["paused"])
            self.assertEqual(r3["actions"][0]["action"], "defer")


class TestModelLocatorAndRouter(unittest.TestCase):
    def test_locator_aliases_machen_loopback_gate_and_hosted_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "broker.sqlite3"
            cstore = CoResidencyStore(db)
            cstore.upsert_capability(
                CapabilityBinding(
                    capability="frontier-only",
                    local_workload_id="frontier-only",
                    local_model_id="frontier-only",
                    allow_hosted_fallback=True,
                    hosted_gateway_url="https://hosted.example/v1",
                    hosted_model_id="claude-sonnet",
                    hosted_token_scope="fleet:hosted",
                )
            )

            cands = (
                CandidateEndpoint(
                    host_id="machen",
                    base_url="http://machen.home.lan:8000/v1",
                    runtime="omlx",
                    host_rank=10,
                    requires_readiness_gate=True,
                    local_only_url="http://127.0.0.1:8000/v1",
                ),
                CandidateEndpoint(
                    host_id="dyad",
                    base_url="http://dyad.home.lan:8001/v1",
                    runtime="vllm",
                    host_rank=20,
                ),
                CandidateEndpoint(
                    host_id="monad",
                    base_url="http://monad.home.lan:8001/v1",
                    runtime="vllm",
                    host_rank=30,
                ),
            )

            def fake_fetch(url: str, _timeout: float) -> tuple[bool, tuple[str, ...], str | None]:
                if "dyad" in url:
                    return True, ("qwen4-35b",), None
                if "monad" in url:
                    return True, ("qwen4-35b",), None
                return False, (), "unreachable"

            def fake_machen() -> dict[str, Any]:
                return {
                    "ready_for_fleet": True,
                    "power_source": "ac",
                    "mlx_warm_models": ["qwen4-35b"],
                    "mlx_warm_endpoints": {"qwen4-35b": "http://127.0.0.1:8000/v1"},
                }

            locator = FleetModelLocator(
                db_path=db,
                candidates=cands,
                models_fetcher=fake_fetch,
                machen_readiness_fetcher=fake_machen,
            )

            # Remote LAN caller must NOT get machen's 127.0.0.1 loopback -> picks dyad over monad
            lan_res = locator.locate("fleet/qwen")
            self.assertTrue(lan_res.ok)
            self.assertEqual(lan_res.host_id, "dyad")
            self.assertEqual(lan_res.resolved_model, "qwen4-35b")
            self.assertEqual(lan_res.base_url, "http://dyad.home.lan:8001/v1")

            # Caller ON machen gets zero-hop local 127.0.0.1 oMLX endpoint!
            local_res = locator.locate("fleet/qwen", caller_host="machen")
            self.assertTrue(local_res.ok)
            self.assertEqual(local_res.host_id, "machen")
            self.assertEqual(local_res.base_url, "http://127.0.0.1:8000/v1")
            self.assertEqual(local_res.tier, "local_self")

            # In-flight tie-break: when dyad is busy, prefer idle monad
            locator.track_request_start("http://dyad.home.lan:8001/v1")
            busy_res = locator.locate("qwen4-35b")
            self.assertEqual(busy_res.host_id, "monad")
            locator.track_request_end("http://dyad.home.lan:8001/v1")

            # Hosted fallback surfaced cleanly when local fleet doesn't serve model
            fb_res = locator.locate("frontier-only")
            self.assertTrue(fb_res.ok)
            self.assertEqual(fb_res.tier, "managed_hosted")
            self.assertEqual(fb_res.base_url, "https://hosted.example/v1")

    def test_http_router_streaming_status_preservation_failover_and_acl(self) -> None:
        # Spin up two lightweight local mock OpenAI upstreams (primary + secondary)
        received_models: list[tuple[str, str]] = []
        primary_mode = {"mode": "ok"}

        def make_mock_upstream(label: str) -> ThreadingHTTPServer:
            class MockUpstream(BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, fmt: str, *args: Any) -> None:
                    return

                def do_GET(self) -> None:  # noqa: N802
                    if self.path == "/v1/models":
                        body = json.dumps({"object": "list", "data": [{"id": "qwen4-35b"}]}).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    self.send_response(404)
                    self.end_headers()

                def do_POST(self) -> None:  # noqa: N802
                    length = int(self.headers.get("Content-Length", "0"))
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                    received_models.append((label, str(payload.get("model"))))

                    if label == "primary" and primary_mode["mode"] == "400":
                        err = json.dumps({"error": {"message": "bad prompt"}}).encode()
                        self.send_response(400)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                        return

                    if payload.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        for chunk in (
                            b'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n',
                            f'data: {{"choices":[{{"delta":{{"content":"from {label}"}}}}]}}\n\n'.encode(),
                            b"data: [DONE]\n\n",
                        ):
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        return

                    body = json.dumps({
                        "id": f"chatcmpl-{label}",
                        "model": payload["model"],
                        "choices": [{"message": {"role": "assistant", "content": f"ok:{label}"}}],
                    }).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            return srv

        up1 = make_mock_upstream("primary")
        up2 = make_mock_upstream("secondary")
        router: FleetRouterServer | None = None
        try:
            with tempfile.TemporaryDirectory() as td:
                db = Path(td) / "broker.sqlite3"
                cands = (
                    CandidateEndpoint("dyad", f"http://127.0.0.1:{up1.server_port}/v1", "vllm", 20),
                    CandidateEndpoint("monad", f"http://127.0.0.1:{up2.server_port}/v1", "vllm", 30),
                )
                locator = FleetModelLocator(db_path=db, candidates=cands, cache_ttl_s=30.0)
                handler = make_router_handler(locator, db_path=db)
                router = FleetRouterServer(("127.0.0.1", 0), handler)
                threading.Thread(target=router.serve_forever, daemon=True).start()
                rport = router.server_port

                # 1. GET /v1/models lists concrete model + fleet aliases
                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                conn.request("GET", "/v1/models")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                models_data = json.loads(resp.read().decode())
                ids = {m["id"] for m in models_data["data"]}
                self.assertIn("qwen4-35b", ids)
                self.assertIn("fleet/qwen", ids)
                conn.close()

                # 2. Non-streaming POST rewrites alias fleet/qwen -> qwen4-35b and routes to dyad
                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                req_body = json.dumps({"model": "fleet/qwen", "messages": [{"role": "user", "content": "hi"}]})
                conn.request("POST", "/v1/chat/completions", body=req_body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.getheader("X-Fleet-Host"), "dyad")
                self.assertEqual(resp.getheader("X-Fleet-Model"), "qwen4-35b")
                body = json.loads(resp.read().decode())
                self.assertEqual(body["choices"][0]["message"]["content"], "ok:primary")
                conn.close()
                self.assertEqual(received_models[-1], ("primary", "qwen4-35b"))

                # 3. Streaming SSE passes chunks through cleanly
                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                s_body = json.dumps({"model": "fleet/reasoning", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
                conn.request("POST", "/v1/chat/completions", body=s_body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertIn("text/event-stream", resp.getheader("Content-Type", ""))
                sse = resp.read().decode()
                self.assertIn("from primary", sse)
                self.assertIn("[DONE]", sse)
                conn.close()

                # 4. Upstream 400 status is preserved verbatim (NEVER masked as 200!)
                primary_mode["mode"] = "400"
                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                conn.request("POST", "/v1/chat/completions", body=req_body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 400)
                self.assertIn("bad prompt", resp.read().decode())
                conn.close()
                primary_mode["mode"] = "ok"

                # 5. Pre-header failover: shut down primary while cache still thinks it's healthy -> fails over to secondary!
                up1.shutdown()
                up1.server_close()
                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                conn.request("POST", "/v1/chat/completions", body=req_body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.getheader("X-Fleet-Host"), "monad")
                body = json.loads(resp.read().decode())
                self.assertEqual(body["choices"][0]["message"]["content"], "ok:secondary")
                conn.close()

                # 6. GET /api/locate/fleet/qwen now points directly to monad
                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                conn.request("GET", "/api/locate/fleet/qwen")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                loc = json.loads(resp.read().decode())
                self.assertEqual(loc["host_id"], "monad")
                conn.close()

                # 7. Private-LAN ACL check
                self.assertTrue(is_allowed_client_ip("192.168.1.113"))
                self.assertTrue(is_allowed_client_ip("100.102.163.34"))
                self.assertFalse(is_allowed_client_ip("8.8.8.8"))

                # 8. MCP tool gpu_locate_model works for READ_ONLY actor
                store = BrokerStore(str(db))
                try:
                    service = BrokerService(store, FleetTelemetryCollector(adapters=[]))
                    mcp = BrokerMcpServer(service, model_locator=locator)
                    reader = Actor(principal="constellation-agent", role=ActorRole.READ_ONLY)
                    tlist = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, actor=reader)
                    assert tlist is not None
                    self.assertIn("gpu_locate_model", {t["name"] for t in tlist["result"]["tools"]})
                    tcall = mcp.handle_jsonrpc(
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "tools/call",
                            "params": {"name": "gpu_locate_model", "arguments": {"model": "fleet/qwen"}},
                        },
                        actor=reader,
                    )
                    assert tcall is not None
                    payload = json.loads(tcall["result"]["content"][0]["text"])
                    self.assertTrue(payload["ok"])
                    self.assertEqual(payload["result"]["host_id"], "monad")
                finally:
                    store.close()
        finally:
            if router is not None:
                router.shutdown()
                router.server_close()
            try:
                up1.shutdown()
                up1.server_close()
            except Exception:
                pass
            up2.shutdown()
            up2.server_close()


    def test_coding_aliases_metadata_tokenize_reasoning_norm_and_llms_txt(self) -> None:
        seen_posts: list[tuple[str, dict[str, Any]]] = []

        class RichMockVllm(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    body = json.dumps({
                        "object": "list",
                        "data": [
                            {
                                "id": "qwen4-35b",
                                "object": "model",
                                "root": "RedHatAI/Qwen4-35B-A3B-NVFP4",
                                "max_model_len": 65536,
                            }
                        ],
                    }).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_posts.append((self.path, payload))

                if self.path == "/tokenize":
                    body = json.dumps({
                        "count": 7,
                        "max_model_len": 65536,
                        "tokens": [1, 2, 3, 4, 5, 6, 7],
                    }).encode()
                else:
                    body = json.dumps({
                        "id": "resp-ok",
                        "model": payload.get("model"),
                        "echo_reasoning": payload.get("reasoning"),
                        "echo_reasoning_effort": payload.get("reasoning_effort"),
                    }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        up = ThreadingHTTPServer(("127.0.0.1", 0), RichMockVllm)
        threading.Thread(target=up.serve_forever, daemon=True).start()
        router: FleetRouterServer | None = None
        try:
            with tempfile.TemporaryDirectory() as td:
                db = Path(td) / "broker.sqlite3"
                cands = (
                    CandidateEndpoint("dyad", f"http://127.0.0.1:{up.server_port}/v1", "vllm", 20),
                )
                locator = FleetModelLocator(db_path=db, candidates=cands, cache_ttl_s=30.0)
                handler = make_router_handler(locator, db_path=db)
                router = FleetRouterServer(("127.0.0.1", 0), handler)
                threading.Thread(target=router.serve_forever, daemon=True).start()
                rport = router.server_port

                # 1. GET /v1/models preserves max_model_len + root on both concrete & coding aliases
                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                conn.request("GET", "/v1/models")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                cards = {m["id"]: m for m in json.loads(resp.read().decode())["data"]}
                conn.close()
                self.assertEqual(cards["qwen4-35b"]["max_model_len"], 65536)
                self.assertEqual(cards["qwen4-35b"]["root"], "RedHatAI/Qwen4-35B-A3B-NVFP4")
                self.assertEqual(cards["fleet/coding"]["resolves_to"], "qwen4-35b")
                self.assertEqual(cards["fleet/coding"]["max_model_len"], 65536)
                self.assertEqual(cards["fleet/coding-heavy"]["resolves_to"], "qwen4-35b")

                # 2. GET /v1/models/fleet/coding returns single model card; unknown returns 404
                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                conn.request("GET", "/v1/models/fleet/coding")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                card = json.loads(resp.read().decode())
                self.assertEqual(card["id"], "fleet/coding")
                self.assertEqual(card["max_model_len"], 65536)
                conn.close()

                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                conn.request("GET", "/v1/models/does-not-exist")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 404)
                resp.read()
                conn.close()

                # 3. POST /tokenize hits upstream root /tokenize and rewrites fleet/coding -> qwen4-35b
                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                tok_body = json.dumps({
                    "model": "fleet/coding",
                    "messages": [{"role": "user", "content": "count me"}],
                })
                conn.request("POST", "/tokenize", body=tok_body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.getheader("X-Fleet-Model"), "qwen4-35b")
                tok_data = json.loads(resp.read().decode())
                self.assertEqual(tok_data["count"], 7)
                conn.close()
                self.assertEqual(seen_posts[-1][0], "/tokenize")
                self.assertEqual(seen_posts[-1][1]["model"], "qwen4-35b")

                # 4. reasoning.effort="medium" on /v1/responses normalizes to "low" for qwen4-35b
                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                r_body = json.dumps({
                    "model": "fleet/coding",
                    "input": "hi",
                    "reasoning": {"effort": "medium"},
                })
                conn.request("POST", "/v1/responses", body=r_body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.getheader("X-Fleet-Reasoning-Mapped"), "medium->low")
                out = json.loads(resp.read().decode())
                self.assertEqual(out["echo_reasoning"], {"effort": "low"})
                conn.close()

                # 5. reasoning_effort="off" on /v1/chat/completions normalizes to "none"
                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                c_body = json.dumps({
                    "model": "fleet/coding",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "off",
                })
                conn.request("POST", "/v1/chat/completions", body=c_body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.getheader("X-Fleet-Reasoning-Mapped"), "off->none")
                out = json.loads(resp.read().decode())
                self.assertEqual(out["echo_reasoning_effort"], "none")
                conn.close()

                # 6. GET /llms.txt, GET /fleet/status, and OPTIONS CORS preflight work
                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                conn.request("GET", "/llms.txt")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                guide = resp.read().decode()
                conn.close()
                self.assertIn("fleet/coding", guide)
                self.assertIn("65536", guide)
                self.assertIn("~/.codex/fleet.config.toml", guide)
                self.assertIn("requires_openai_auth = false", guide)
                self.assertIn("model_context_window = 65536", guide)
                self.assertIn("provider-vllm", guide)
                self.assertNotIn("Tailscale Base URL", guide)

                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                conn.request("GET", "/fleet/status")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertIn("qwen4-35b", json.loads(resp.read().decode())["live_models"])
                conn.close()

                conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
                conn.request("OPTIONS", "/v1/chat/completions")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 204)
                self.assertEqual(resp.getheader("Access-Control-Allow-Origin"), "*")
                resp.read()
                conn.close()

                # 7. fleet/coding never falls back to inkling-2-mini when only inkling is live
                inkling_only_locator = FleetModelLocator(
                    db_path=db,
                    candidates=(CandidateEndpoint("dyad", "http://dyad.home.lan:8002/v1", "vllm", 20),),
                    models_fetcher=lambda _u, _t: (True, ("inkling-2-mini",), None),
                )
                coding_loc = inkling_only_locator.locate("fleet/coding")
                self.assertFalse(coding_loc.ok)
                self.assertEqual(coding_loc.tier, "unavailable")
                fast_loc = inkling_only_locator.locate("fleet/fast")
                self.assertTrue(fast_loc.ok)
                self.assertEqual(fast_loc.resolved_model, "inkling-2-mini")
        finally:
            if router is not None:
                router.shutdown()
                router.server_close()
            up.shutdown()
            up.server_close()

if __name__ == "__main__":
    unittest.main()
