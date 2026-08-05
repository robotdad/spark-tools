"""Sandboxed black-box tests for split-topology node-local commands."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest
from helpers import REPO_ROOT

BIN = Path(REPO_ROOT) / "bin"


def create_hf_cache(home: Path, model: str) -> tuple[list[Path], list[Path]]:
    """Create the symlinked layout emitted by the Hugging Face Hub cache."""
    model_cache = (
        home / ".cache/huggingface/hub" / f"models--{model.replace('/', '--')}"
    )
    snapshot = model_cache / "snapshots/revision"
    blobs_dir = model_cache / "blobs"
    blobs_dir.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    weights = [
        snapshot / "model-00001-of-00002.safetensors",
        snapshot / "model-00002-of-00002.bin",
    ]
    blobs = [blobs_dir / "payload-1", blobs_dir / "payload-2"]
    for weight, blob in zip(weights, blobs, strict=True):
        blob.write_text("x")
        weight.symlink_to(Path("../../blobs") / blob.name)
    return weights, blobs


@pytest.fixture
def sandbox(tmp_path):
    config = tmp_path / "config with spaces"
    config.mkdir()
    (config / "cluster.env").write_text(
        "SPARK_MODE=ray\nSPARK_ENGINE=vllm\nSPARK_PRIMARY_HOST=alpha\n"
        "SPARK_SECONDARY_HOST=beta\nSPARK_PORT=8000\n"
    )
    (config / "model.env").write_text("MODEL_NAME=shared/model\n")
    (config / "topology").write_text("split\n")
    complete = (
        "MODEL_NAME=nvidia/Qwen3-14B-FP4\nVLLM_IMAGE=image\n"
        "VLLM_SERVE_CMD=vllm\\ serve\nVLLM_EXTRA_ARGS=--trust-remote-code\n"
        "TP_SIZE=1\nMAX_MODEL_LEN=4096\nGPU_MEM_UTIL=0.75\n"
        "SERVED_MODEL_NAME=test\n"
    )
    (config / "node.env.alpha").write_text(complete)
    (config / "node.env.beta").write_text(complete)
    (config / "node.env").write_text(complete)
    create_hf_cache(tmp_path / "home", "nvidia/Qwen3-14B-FP4")
    log = tmp_path / "commands.log"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake = textwrap.dedent(
        """\
        #!/usr/bin/env bash
        echo "$(basename "$0") $*" >> "$SPARK_TEST_LOG"
        case "$(basename "$0")" in
          hostname) echo alpha ;;
          sudo)
            [[ "$1" == "-u" ]] && shift 2
            "$@"
            exit $?
            ;;
          systemctl)
            [[ "$*" == *"is-active"* ]] && exit 0
            [[ "$*" == *"show"* ]] && printf 'ActiveState=%s\\nSubState=%s\\nResult=%s\\nExecMainStatus=%s\\nNRestarts=%s\\n' "${SERVICE_ACTIVE:-active}" "${SERVICE_SUB:-running}" "${SERVICE_RESULT:-success}" "${SERVICE_STATUS:-0}" "${SERVICE_RESTARTS:-0}"
            [[ "$*" == *"restart"* && "${FAIL_RESTART:-0}" == 1 ]] && exit 1 ;;
          ssh)
            shift
            [[ "$*" == *"cat >"* && "${FAIL_TRANSFER:-0}" == 1 ]] && exit 1
            [[ "$*" == *"spark-train.pid"* ]] && exit 1
            [[ "$*" == *"find "*"snapshots"* && "${REMOTE_CACHE_INCOMPLETE:-0}" == 1 ]] && exit 1
            if [[ "$*" == *"find "*"snapshots"* ]]; then
              bash -c "${@: -1}"
              exit $?
            fi
            [[ "$*" == *"MODEL_NAME=%s"* ]] && printf 'MODEL_NAME=nvidia/Qwen3-14B-FP4\nSERVED_MODEL_NAME=test\n'
            [[ "$*" == *"is-active"* ]] && exit 0
            [[ "$*" == *"systemctl show"* ]] && printf 'ActiveState=%s\\nSubState=%s\\nResult=%s\\nExecMainStatus=%s\\nNRestarts=%s\\n' "${SERVICE_ACTIVE:-active}" "${SERVICE_SUB:-running}" "${SERVICE_RESULT:-success}" "${SERVICE_STATUS:-0}" "${SERVICE_RESTARTS:-0}"
            [[ "$*" == *"/health"* ]] && printf "${HEALTH_CODE:-200}"
            [[ "$*" == *"/v1/models"* ]] && printf '{"data":[{"id":"remote/live"}]}'
            [[ "$*" == *"nvidia-smi"* ]] && printf '0, GPU, 1, 128, 2, 40\\n' ;;
          scp) [[ "${FAIL_SCP:-0}" == 1 ]] && exit 1 ;;
          curl) [[ "$*" == *"/v1/models"* ]] && printf '{"data":[{"id":"local/live"}]}' || printf "${HEALTH_CODE:-200}" ;;
          nvidia-smi) printf '0, GPU, 1, 128, 2, 40\\n' ;;
        esac
        exit 0
        """
    )
    for name in ("ssh", "scp", "sudo", "systemctl", "curl", "hostname", "nvidia-smi"):
        path = fake_bin / name
        path.write_text(fake)
        path.chmod(0o755)
    env = os.environ | {
        "SPARK_CONFIG_DIR": str(config),
        "HOME": str(tmp_path / "home"),
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "SPARK_TEST_LOG": str(log),
    }
    return config, env, log


def invoke(sandbox, command, *args):
    return subprocess.run(
        [str(BIN / command), *args],
        text=True,
        capture_output=True,
        check=False,
        env=sandbox[1],
    )


def action_log(sandbox):
    return sandbox[2].read_text() if sandbox[2].exists() else ""


@pytest.mark.parametrize("target", ("alpha", "beta"))
def test_set_model_accepts_canonical_hugging_face_cache_on_each_node(sandbox, target):
    before = {
        path.name: path.read_bytes()
        for path in (
            sandbox[0] / "node.env.alpha",
            sandbox[0] / "node.env.beta",
            sandbox[0] / "node.env",
        )
    }
    result = invoke(
        sandbox,
        "spark-set-model",
        "nvidia/Qwen3-14B-FP4",
        "--node",
        target,
    )
    assert result.returncode == 0, result.stderr
    assert "spark-vllm-standalone" in action_log(sandbox)
    if target == "alpha":
        assert (sandbox[0] / "node.env.beta").read_bytes() == before["node.env.beta"]


def test_set_model_is_profile_backed_targeted_and_preserves_shared_env(sandbox):
    before = (sandbox[0] / "model.env").read_text()
    result = invoke(
        sandbox,
        "spark-set-model",
        "nvidia/Qwen3-14B-FP4",
        "--node",
        "beta",
        "--tp",
        "1",
        "--ctx",
        "4096",
        "--mem",
        "0.75",
        "--served",
        "beta-model",
    )
    assert result.returncode == 0, result.stderr
    assert (sandbox[0] / "model.env").read_text() == before
    assert "VLLM_IMAGE" in result.stdout
    assert "Rollback: spark-set-model --rollback " in result.stdout
    assert " beta " in action_log(sandbox)
    assert "spark-vllm-standalone" in action_log(sandbox)
    assert "spark-proxy" not in action_log(sandbox)


@pytest.mark.parametrize("target", ("alpha", "beta"))
def test_set_model_dry_run_handles_both_targets_with_no_actions(sandbox, target):
    result = invoke(
        sandbox,
        "spark-set-model",
        "nvidia/Qwen3-14B-FP4",
        "--node",
        target,
        "--dry-run",
    )
    assert result.returncode == 0, result.stderr
    assert f"node.env.{target}" in result.stdout
    assert (
        f"[dry-run] Completed cache validation for nvidia/Qwen3-14B-FP4 on {target}"
        in result.stdout
    )
    if target == "alpha":
        assert "ssh " not in action_log(sandbox)
    else:
        assert "ssh " in action_log(sandbox)
        assert " beta " in action_log(sandbox)
        assert "find " in action_log(sandbox)
    assert "systemctl " not in action_log(sandbox)
    assert "scp " not in action_log(sandbox)
    assert "cat >" not in action_log(sandbox)
    assert not (sandbox[0] / "node-changes").exists()


@pytest.mark.parametrize("sudo_user", (None, "operator"))
def test_remote_dry_run_uses_readonly_nonpersisting_ssh(sandbox, sudo_user):
    home = Path(sandbox[1]["HOME"])
    known_hosts = home / ".ssh/known_hosts"
    known_hosts.parent.mkdir()
    known_hosts.write_bytes(b"existing-host-key\n")
    known_hosts_before = known_hosts.read_bytes()
    config_before = {
        path.name: path.read_bytes()
        for path in (
            sandbox[0] / "node.env.alpha",
            sandbox[0] / "node.env.beta",
            sandbox[0] / "node.env",
        )
    }
    env = sandbox[1].copy()
    if sudo_user is None:
        env.pop("SUDO_USER", None)
    else:
        env["SUDO_USER"] = sudo_user
    isolated = sandbox[0], env, sandbox[2]

    result = invoke(
        isolated,
        "spark-set-model",
        "nvidia/Qwen3-14B-FP4",
        "--node",
        "beta",
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    actions = action_log(isolated)
    ssh_actions = [line for line in actions.splitlines() if line.startswith("ssh ")]
    assert len(ssh_actions) == 1
    ssh_action = ssh_actions[0]
    assert "-o ConnectTimeout=5" in ssh_action
    assert "-o BatchMode=yes" in ssh_action
    assert "-o StrictHostKeyChecking=no" in ssh_action
    assert "-o UserKnownHostsFile=/dev/null" in ssh_action
    if sudo_user is None:
        assert not any(line.startswith("sudo ") for line in actions.splitlines())
    else:
        assert f"sudo -u {sudo_user} ssh " in actions
    assert known_hosts.read_bytes() == known_hosts_before
    assert {
        path.name: path.read_bytes()
        for path in (
            sandbox[0] / "node.env.alpha",
            sandbox[0] / "node.env.beta",
            sandbox[0] / "node.env",
        )
    } == config_before
    assert not (sandbox[0] / "node-changes").exists()
    assert "cat >" not in actions
    assert "systemctl" not in actions


def test_remote_real_activation_keeps_normal_ssh_path(sandbox):
    result = invoke(
        sandbox,
        "spark-set-model",
        "nvidia/Qwen3-14B-FP4",
        "--node",
        "beta",
    )

    assert result.returncode == 0, result.stderr
    actions = action_log(sandbox)
    assert "UserKnownHostsFile=/dev/null" not in actions
    assert "BatchMode=yes" not in actions
    assert "spark-vllm-standalone" in actions


def test_set_model_renders_conservative_bf16_gemma_profile(sandbox):
    create_hf_cache(Path(sandbox[1]["HOME"]), "google/gemma-4-26B-A4B-it")
    result = invoke(
        sandbox,
        "spark-set-model",
        "google/gemma-4-26B-A4B-it",
        "--node",
        "alpha",
        "--dry-run",
    )
    assert result.returncode == 0, result.stderr
    rendered = result.stdout
    assert "VLLM_IMAGE=vllm/vllm-openai:gemma4" in rendered
    assert "VLLM_SERVE_CMD=''" in rendered
    assert "TP_SIZE=1" in rendered
    assert "GPU_MEM_UTIL=0.70" in rendered
    assert "MAX_MODEL_LEN=65536" in rendered
    rendered_env = {
        assignment.split("=", 1)[0]: assignment.split("=", 1)[1]
        for line in rendered.splitlines()
        if "=" in line
        for assignment in shlex.split(line)
    }
    extra_args = rendered_env["VLLM_EXTRA_ARGS"]
    assert "--tool-call-parser gemma4" in extra_args
    assert "--max-num-batched-tokens 4096" in extra_args
    assert "--max-num-seqs 16" in extra_args
    assert "--attention-backend" not in extra_args
    assert "--block-size" not in extra_args
    assert "systemctl " not in action_log(sandbox)


def test_set_model_discovers_and_renders_exact_nvfp4_gemma_profile(sandbox):
    model = "nvidia/Gemma-4-26B-A4B-NVFP4"
    create_hf_cache(Path(sandbox[1]["HOME"]), model)
    result = invoke(
        sandbox,
        "spark-set-model",
        model,
        "--node",
        "alpha",
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    rendered = result.stdout
    assert (
        "VLLM_IMAGE=vllm/vllm-openai@sha256:"
        "871fc9b75a97dc6f58449bfb2aa30cab685c87a8bf6b4519a75c4760c1f8bcd8"
    ) in rendered
    assert "VLLM_SERVE_CMD=''" in rendered
    assert "TP_SIZE=1" in rendered
    assert "GPU_MEM_UTIL=0.44" in rendered
    assert "MAX_MODEL_LEN=262144" in rendered
    rendered_env = {
        assignment.split("=", 1)[0]: assignment.split("=", 1)[1]
        for line in rendered.splitlines()
        if "=" in line
        for assignment in shlex.split(line)
    }
    extra_args = rendered_env["VLLM_EXTRA_ARGS"]
    for required in (
        "--enable-prefix-caching",
        "--kv-cache-dtype fp8",
        "--enable-auto-tool-choice",
        "--tool-call-parser gemma4",
        "--reasoning-parser gemma4",
        "--max-num-batched-tokens 4096",
        "--max-num-seqs 2",
        "--trust-remote-code",
        "--moe-backend marlin",
        "--compilation-config.cudagraph_mode NONE",
    ):
        assert required in extra_args
    for excluded in ("--quantization", "--attention-backend", "--block-size"):
        assert excluded not in extra_args
    assert "--enforce-eager" not in extra_args
    assert "systemctl " not in action_log(sandbox)


def test_set_model_nvfp4_cli_memory_override_wins_over_graph_only_profile(sandbox):
    model = "nvidia/Gemma-4-26B-A4B-NVFP4"
    create_hf_cache(Path(sandbox[1]["HOME"]), model)
    result = invoke(
        sandbox,
        "spark-set-model",
        model,
        "--node",
        "alpha",
        "--mem",
        "0.42",
        "--dry-run",
    )

    assert result.returncode == 0, result.stderr
    assert "GPU_MEM_UTIL=0.42" in result.stdout
    assert "MAX_MODEL_LEN=262144" in result.stdout
    rendered_env = {
        assignment.split("=", 1)[0]: assignment.split("=", 1)[1]
        for line in result.stdout.splitlines()
        if "=" in line
        for assignment in shlex.split(line)
    }
    assert "--max-num-seqs 2" in rendered_env["VLLM_EXTRA_ARGS"]
    assert "--compilation-config.cudagraph_mode NONE" in rendered_env["VLLM_EXTRA_ARGS"]
    assert "--enforce-eager" not in rendered_env["VLLM_EXTRA_ARGS"]


def test_set_model_rejects_invalid_node_and_topology_before_actions(sandbox):
    result = invoke(sandbox, "spark-set-model", "nvidia/Qwen3-14B-FP4", "--node", "bad")
    assert result.returncode != 0
    assert "ssh " not in action_log(sandbox)
    assert "systemctl " not in action_log(sandbox)
    (sandbox[0] / "topology").write_text("cluster\n")
    result = invoke(
        sandbox, "spark-set-model", "nvidia/Qwen3-14B-FP4", "--node", "alpha"
    )
    assert result.returncode != 0
    assert "split topology" in result.stderr


def test_set_model_rejects_missing_profile_and_remote_incomplete_cache(sandbox):
    result = invoke(sandbox, "spark-set-model", "missing/model", "--node", "alpha")
    assert result.returncode != 0
    assert "No model profile" in result.stderr
    sandbox[1]["REMOTE_CACHE_INCOMPLETE"] = "1"
    before = {
        path.name: path.read_bytes()
        for path in (
            sandbox[0] / "node.env.alpha",
            sandbox[0] / "node.env.beta",
            sandbox[0] / "node.env",
        )
    }
    result = invoke(
        sandbox, "spark-set-model", "nvidia/Qwen3-14B-FP4", "--node", "beta"
    )
    assert result.returncode != 0
    assert "incomplete" in result.stderr
    assert {
        path.name: path.read_bytes()
        for path in (
            sandbox[0] / "node.env.alpha",
            sandbox[0] / "node.env.beta",
            sandbox[0] / "node.env",
        )
    } == before
    assert "systemctl restart" not in action_log(sandbox)


def test_local_change_can_rollback(sandbox):
    original = (sandbox[0] / "node.env.alpha").read_text()
    result = invoke(
        sandbox,
        "spark-set-model",
        "nvidia/Qwen3-14B-FP4",
        "--node",
        "alpha",
        "--ctx",
        "8192",
    )
    assert result.returncode == 0, result.stderr
    change_id = result.stdout.split("spark-set-model --rollback ", 1)[1].split()[0]
    result = invoke(
        sandbox, "spark-set-model", "--rollback", change_id, "--node", "alpha"
    )
    assert result.returncode == 0, result.stderr
    assert (sandbox[0] / "node.env.alpha").read_text() == original


def test_local_restart_failure_restores_generated_backup(sandbox):
    durable = sandbox[0] / "node.env.alpha"
    active = sandbox[0] / "node.env"
    before_durable = durable.read_bytes()
    before_active = active.read_bytes()
    sandbox[1]["FAIL_RESTART"] = "1"

    result = invoke(
        sandbox,
        "spark-set-model",
        "nvidia/Qwen3-14B-FP4",
        "--node",
        "alpha",
        "--ctx",
        "8192",
    )

    assert result.returncode != 0
    assert "Restart failed; backup restored" in result.stderr
    assert durable.read_bytes() == before_durable
    assert active.read_bytes() == before_active


def test_rollback_dry_run_is_non_mutating(sandbox):
    change_id = "20260804T120000Z-alpha-1234"
    backup = sandbox[0] / f"node-changes/{change_id}"
    backup.mkdir(parents=True)
    before_d = (sandbox[0] / "node.env.alpha").read_bytes()
    before_a = (sandbox[0] / "node.env").read_bytes()
    result = invoke(
        sandbox,
        "spark-set-model",
        "--rollback",
        change_id,
        "--node",
        "alpha",
        "--dry-run",
    )
    assert result.returncode == 0, result.stderr
    assert (sandbox[0] / "node.env.alpha").read_bytes() == before_d
    assert (sandbox[0] / "node.env").read_bytes() == before_a
    assert "systemctl" not in action_log(sandbox)


@pytest.mark.parametrize("node", ("alpha", "beta"))
@pytest.mark.parametrize(
    "bad_id", ("review'id;touch /tmp/pwned", "x$(touch /tmp/pwned)", "../review-id")
)
def test_rollback_rejects_metacharacters_before_any_action(sandbox, node, bad_id):
    before_d = (sandbox[0] / f"node.env.{node}").read_bytes()
    before_a = (sandbox[0] / "node.env").read_bytes()
    result = invoke(
        sandbox, "spark-set-model", "--rollback", bad_id, "--node", node, "--dry-run"
    )
    assert result.returncode != 0
    assert "Invalid rollback change ID" in result.stderr
    assert (sandbox[0] / f"node.env.{node}").read_bytes() == before_d
    assert (sandbox[0] / "node.env").read_bytes() == before_a
    assert "ssh " not in action_log(sandbox)
    assert "systemctl" not in action_log(sandbox)


@pytest.mark.parametrize("extra", ("model/id", "--bogus"))
def test_node_serve_rejects_every_extra_argument(sandbox, extra):
    result = invoke(sandbox, "spark-serve", "--node", "beta", extra)
    assert result.returncode != 0
    assert "systemctl" not in action_log(sandbox)


@pytest.mark.parametrize("target", ("alpha", "beta"))
@pytest.mark.parametrize(
    "defect",
    (
        "metadata-only",
        "incomplete",
        "valid-plus-dangling",
        "out-of-cache",
        "only-dangling",
    ),
)
def test_invalid_canonical_cache_fails_before_any_config_or_service_action(
    sandbox, target, defect
):
    model_cache = (
        Path(sandbox[1]["HOME"])
        / ".cache/huggingface/hub/models--nvidia--Qwen3-14B-FP4"
    )
    weights = sorted((model_cache / "snapshots/revision").iterdir())
    blobs = sorted((model_cache / "blobs").iterdir())
    if defect == "metadata-only":
        for weight in weights:
            weight.unlink()
    elif defect == "incomplete":
        (model_cache / "blobs/partial.incomplete").write_text("partial")
    elif defect == "valid-plus-dangling":
        blobs[-1].unlink()
    elif defect == "out-of-cache":
        outside = Path(sandbox[1]["HOME"]) / "outside-weight.bin"
        outside.write_text("outside")
        weights[-1].unlink()
        weights[-1].symlink_to(outside)
    else:
        for blob in blobs:
            blob.unlink()
    before = {
        path.name: path.read_bytes()
        for path in (
            sandbox[0] / "node.env.alpha",
            sandbox[0] / "node.env.beta",
            sandbox[0] / "node.env",
        )
    }
    result = invoke(
        sandbox, "spark-set-model", "nvidia/Qwen3-14B-FP4", "--node", target
    )
    assert result.returncode != 0
    assert "incomplete" in result.stderr
    assert {
        path.name: path.read_bytes()
        for path in (
            sandbox[0] / "node.env.alpha",
            sandbox[0] / "node.env.beta",
            sandbox[0] / "node.env",
        )
    } == before
    assert "systemctl restart" not in action_log(sandbox)


@pytest.mark.parametrize("target", ("alpha", "beta"))
@pytest.mark.parametrize(
    "defect",
    ("metadata-only", "incomplete", "valid-plus-dangling", "missing"),
)
def test_dry_run_rejects_invalid_target_cache_without_mutation(sandbox, target, defect):
    model_cache = (
        Path(sandbox[1]["HOME"])
        / ".cache/huggingface/hub/models--nvidia--Qwen3-14B-FP4"
    )
    weights = sorted((model_cache / "snapshots/revision").iterdir())
    blobs = sorted((model_cache / "blobs").iterdir())
    if defect == "metadata-only":
        for weight in weights:
            weight.unlink()
    elif defect == "incomplete":
        (model_cache / "blobs/partial.incomplete").write_text("partial")
    elif defect == "valid-plus-dangling":
        blobs[-1].unlink()
    else:
        shutil.rmtree(model_cache)

    before = {
        path.name: path.read_bytes()
        for path in (
            sandbox[0] / "node.env.alpha",
            sandbox[0] / "node.env.beta",
            sandbox[0] / "node.env",
        )
    }
    result = invoke(
        sandbox,
        "spark-set-model",
        "nvidia/Qwen3-14B-FP4",
        "--node",
        target,
        "--dry-run",
    )

    assert result.returncode != 0
    assert "incomplete" in result.stderr
    assert {
        path.name: path.read_bytes()
        for path in (
            sandbox[0] / "node.env.alpha",
            sandbox[0] / "node.env.beta",
            sandbox[0] / "node.env",
        )
    } == before
    assert not (sandbox[0] / "node-changes").exists()
    actions = action_log(sandbox)
    if target == "alpha":
        assert "ssh " not in actions
    else:
        assert "ssh " in actions
        assert " beta " in actions
        assert "find " in actions
    assert "cat >" not in actions
    assert "mkdir " not in actions
    assert " mv " not in actions
    assert "systemctl" not in actions


def test_remote_change_is_atomic_and_remote_rollback_is_targeted(sandbox):
    result = invoke(
        sandbox, "spark-set-model", "nvidia/Qwen3-14B-FP4", "--node", "beta"
    )
    assert result.returncode == 0, result.stderr
    logged = action_log(sandbox)
    assert "cat >" in logged
    assert "node.env.beta.tmp" in logged
    assert "mv " in logged
    change_id = result.stdout.split("spark-set-model --rollback ", 1)[1].split()[0]
    result = invoke(
        sandbox, "spark-set-model", "--rollback", change_id, "--node", "beta"
    )
    assert result.returncode == 0, result.stderr
    assert " beta " in action_log(sandbox)


def test_remote_transfer_failure_attempts_rollback_and_preserves_non_target(sandbox):
    alpha_before = (sandbox[0] / "node.env.alpha").read_bytes()
    beta_before = (sandbox[0] / "node.env.beta").read_bytes()
    active_before = (sandbox[0] / "node.env").read_bytes()
    sandbox[1]["FAIL_TRANSFER"] = "1"
    result = invoke(
        sandbox, "spark-set-model", "nvidia/Qwen3-14B-FP4", "--node", "beta"
    )
    assert result.returncode != 0
    assert "backup restored" in result.stderr
    assert (sandbox[0] / "node.env.alpha").read_bytes() == alpha_before
    assert (sandbox[0] / "node.env.beta").read_bytes() == beta_before
    assert (sandbox[0] / "node.env").read_bytes() == active_before


def test_no_node_split_stop_keeps_legacy_whole_topology_behavior(sandbox):
    result = invoke(sandbox, "spark-stop")
    assert result.returncode == 0, result.stderr
    logged = action_log(sandbox)
    assert "spark-proxy" in logged
    assert " beta " in logged


def test_legacy_set_model_and_serve_still_use_whole_topology(sandbox):
    result = invoke(sandbox, "spark-set-model", "nvidia/Qwen3-14B-FP4", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "[4/4]" in result.stdout and "beta" in result.stdout
    result = invoke(sandbox, "spark-serve")
    assert result.returncode == 0, result.stderr
    logged = action_log(sandbox)
    assert "spark-proxy" in logged
    assert " beta " in logged


@pytest.mark.parametrize("command", ("spark-serve", "spark-stop"))
def test_node_lifecycle_touches_only_target_standalone(sandbox, command):
    result = invoke(sandbox, command, "--node", "beta")
    assert result.returncode == 0, result.stderr
    assert " beta " in action_log(sandbox)
    assert "spark-vllm-standalone" in action_log(sandbox)
    assert "spark-proxy" not in action_log(sandbox)


@pytest.mark.parametrize(
    "args", (("--node", "beta", "--json"), ("--json", "--node", "beta"))
)
def test_node_check_json_is_target_only_and_accepts_option_order(sandbox, args):
    result = invoke(sandbox, "spark-check", *args)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["target"] == "beta"
    assert report["service"]["ActiveState"] == "active"
    assert report["live_model"] == "remote/live"
    assert "spark-proxy" not in action_log(sandbox)
    assert " alpha " not in action_log(sandbox)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("SERVICE_ACTIVE", "inactive"),
        ("SERVICE_RESULT", "exit-code"),
        ("SERVICE_STATUS", "1"),
        ("SERVICE_SUB", "failed"),
        ("SERVICE_RESTARTS", "1"),
        ("HEALTH_CODE", "500"),
    ),
)
def test_node_check_requires_clean_service_state(sandbox, field, value):
    sandbox[1][field] = value
    result = invoke(sandbox, "spark-check", "--node", "beta", "--json")
    report = json.loads(result.stdout)
    assert result.returncode != 0
    assert report["healthy"] is False


def test_help_foregrounds_node_local_and_docs_have_no_manual_split_workaround(sandbox):
    help_text = invoke(sandbox, "spark-help", "-h").stdout
    assert "spark-set-model ID --node HOST" in help_text
    docs = (Path(REPO_ROOT) / "docs/TROUBLESHOOTING.md").read_text()
    split_fix = docs[docs.index("- **Split mode:**") : docs.index("Check current GPU")]
    assert "spark-set-model" in split_fix
    assert "systemctl" not in split_fix


def test_public_docs_and_help_have_no_manual_standalone_operator_commands():
    paths = [
        Path(REPO_ROOT) / "README.md",
        Path(REPO_ROOT) / "INSTALL.md",
        *(Path(REPO_ROOT) / "docs").glob("*.md"),
        Path(REPO_ROOT) / "bin/spark-help",
    ]
    public = "\n".join(
        path.read_text() for path in paths if "macos-extension" not in path.name
    )
    prohibited = (
        "sudo systemctl restart spark-vllm-standalone",
        "systemctl status spark-vllm-standalone",
        "ssh dyad sudo systemctl restart spark-vllm-standalone",
    )
    for command in prohibited:
        assert command not in public


def test_public_help_and_standalone_template_use_canonical_control_plane():
    for command in ("spark-set-model", "spark-serve", "spark-stop", "spark-check"):
        result = subprocess.run(
            [str(BIN / command), "--help"],
            text=True,
            capture_output=True,
            check=False,
        )
        assert "--node HOST" in result.stdout
        assert "spark-vllm-standalone" in result.stdout
    template = (
        Path(REPO_ROOT) / "systemd/spark-vllm-standalone.service.template"
    ).read_text()
    assert "node.env" in template
    assert ".cache/huggingface" in template
    set_model = (Path(REPO_ROOT) / "bin/spark-set-model").read_text()
    implementation = set_model.split("spark_load_config", 1)[1]
    assert "systemctl restart vllm-standalone" not in implementation
    assert "systemctl status vllm-standalone" not in implementation
