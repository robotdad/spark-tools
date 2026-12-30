"""Tests for GPU Fleet Control Plane Dashboard + CLI argparse regression."""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

from gpu_broker.coresidency import CoResidencyStore
from gpu_broker.dashboard import collect_fleet_snapshot
from gpu_broker.media_lifecycle import run_cli


def test_collect_fleet_snapshot_classifies_active_warm_staged(tmp_path: Path) -> None:
    db_path = tmp_path / "broker.sqlite3"
    store = CoResidencyStore(db_path)
    store.record_sample(
        workload_id="ideogram-4.6",
        host_id="monad",
        host_arch="spark-gb10",
        peak_gib=38.4,
        startup_seconds=44.2,
        workload_kind="image",
        notes="live-test",
    )

    media_log = tmp_path / "media_benchmarks.jsonl"
    media_log.write_text(
        json.dumps(
            {
                "recorded_at": "2026-12-29T22:50:00+00:00",
                "host_id": "monad",
                "workload_id": "ideogram-4.6",
                "workload_kind": "image",
                "status": "ok",
                "startup_s": 44.2,
                "duration_s": 148.5,
                "peak_gib": 38.4,
                "notes": "live-test",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def fake_fetcher(url: str, timeout: float = 2.0):
        if "machen" in url and "/readiness" in url:
            return {
                "total_memory_gib": 128.0,
                "mem_available_gib": 74.0,
                "memory_pressure": "normal",
                "power_source": "ac",
                "on_home_lan": True,
                "ready_for_fleet": True,
                "mlx_cached_models": ["qwen4-35b", "inkling-2-mini"],
                "mlx_warm_models": ["qwen4-35b"],
                "omlx_active_requests": 0,
                "omlx_waiting_requests": 0,
                "omlx_memory_used_gib": 34.4,
                "omlx_loaded_details": {"qwen4-35b": {"estimated_gib": 12.9}},
            }
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        q = (qs.get("query") or [""])[0]
        if q == "fleet_host_reachable":
            return {
                "status": "success",
                "data": {
                    "result": [
                        {"metric": {"host": "dyad"}, "value": [0, "1"]},
                        {"metric": {"host": "monad"}, "value": [0, "1"]},
                        {"metric": {"host": "machen"}, "value": [0, "1"]},
                        {"metric": {"host": "ducasse"}, "value": [0, "1"]},
                    ]
                },
            }
        if q == "fleet_host_ready":
            return {
                "status": "success",
                "data": {"result": [{"metric": {"host": "ducasse"}, "value": [0, "0"]}]},
            }
        if q == "fleet_host_ollama_exposed":
            return {
                "status": "success",
                "data": {"result": [{"metric": {"host": "ducasse"}, "value": [0, "0"]}]},
            }
        if q == "fleet_workload_active":
            return {
                "status": "success",
                "data": {
                    "result": [
                        {
                            "metric": {"host": "dyad", "workload": "qwen4-35b", "kind": "llm", "runtime": "vllm", "unit": "vllm-qwen4"},
                            "value": [0, "1"],
                        },
                        {
                            "metric": {"host": "dyad", "workload": "inkling-2-mini", "kind": "llm", "runtime": "vllm", "unit": "vllm-inkling"},
                            "value": [0, "1"],
                        },
                        {
                            "metric": {"host": "monad", "workload": "inframe", "kind": "backfill", "runtime": "onnx", "unit": "inframe-worker"},
                            "value": [0, "1"],
                        },
                        {
                            "metric": {"host": "machen", "workload": "qwen4-35b", "kind": "llm", "runtime": "omlx", "unit": "omlx"},
                            "value": [0, "1"],
                        },
                    ]
                },
            }
        if q == "vllm:num_requests_running":
            return {
                "status": "success",
                "data": {
                    "result": [
                        {"metric": {"host": "dyad", "model": "qwen4-35b"}, "value": [0, "1"]},
                        {"metric": {"host": "dyad", "model": "inkling-2-mini"}, "value": [0, "0"]},
                    ]
                },
            }
        return {"status": "success", "data": {"result": []}}

    snap = collect_fleet_snapshot(
        db_path=db_path,
        media_log_path=media_log,
        fetcher=fake_fetcher,
    )
    assert snap["summary"]["hosts_online"] == 4
    hosts = {h["id"]: h for h in snap["hosts"]}

    # dyad: qwen4-35b has 1 running req -> active; inkling-2-mini idle -> warm
    assert [w["id"] for w in hosts["dyad"]["workloads"]["active"]] == ["qwen4-35b"]
    assert [w["id"] for w in hosts["dyad"]["workloads"]["warm"]] == ["inkling-2-mini"]
    assert "qwen4-35b" not in [w["id"] for w in hosts["dyad"]["workloads"]["staged"]]

    # monad: inframe active backfill; ideogram-4.6 staged
    assert [w["id"] for w in hosts["monad"]["workloads"]["active"]] == ["inframe"]
    assert "ideogram-4.6" in [w["id"] for w in hosts["monad"]["workloads"]["staged"]]

    # machen: qwen4-35b warm; inkling-2-mini + qwen-image-lightning-8 staged
    assert [w["id"] for w in hosts["machen"]["workloads"]["warm"]] == ["qwen4-35b"]
    staged_machen = {w["id"] for w in hosts["machen"]["workloads"]["staged"]}
    assert "inkling-2-mini" in staged_machen
    assert "qwen-image-lightning-8" in staged_machen

    # ducasse: reachable=True, ready=False
    assert hosts["ducasse"]["reachable"] is True
    assert hosts["ducasse"]["ready"] is False

    # media run & profile captured
    assert len(snap["media_runs"]) == 1
    assert snap["profiles"][0]["workload_id"] == "ideogram-4.6"


def test_media_lifecycle_cli_run_subcommand_no_cmd_collision(tmp_path: Path, monkeypatch) -> None:
    """Regression: --cmd flag must not overwrite subparser dest."""
    db_path = tmp_path / "broker.sqlite3"
    called = {}

    def fake_ssh(host_id: str, remote_cmd: str, timeout_s: float):
        from gpu_broker.media_lifecycle import MediaExecutionOutcome

        called["host"] = host_id
        called["cmd"] = remote_cmd
        return MediaExecutionOutcome(returncode=0, duration_s=1.2, peak_gib=12.3, status="ok")

    monkeypatch.setattr("gpu_broker.media_lifecycle._run_ssh_command", fake_ssh)
    rc = run_cli(
        [
            "--db",
            str(db_path),
            "run",
            "--workload",
            "qwen-image-lightning-8",
            "--host",
            "machen",
            "--kind",
            "image",
            "--cmd",
            "echo ok",
        ]
    )
    assert rc == 0
    assert called == {"host": "machen", "cmd": "echo ok"}
