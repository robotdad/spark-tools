"""Separate-host filesystem simulation for split environment activation."""

import os
import subprocess
import textwrap
from pathlib import Path

from helpers import REPO_ROOT


def _create_hf_cache(home: Path, model: str) -> tuple[list[Path], list[Path]]:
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


def _render_split_candidate(tmp_path, source_text, model="google/gemma-4-26B-A4B-it"):
    source = tmp_path / "node.env.monad"
    output = tmp_path / "candidate.env"
    source.write_text(source_text)
    command = (
        f"source {Path(REPO_ROOT) / 'lib/spark-common.sh'}; "
        f"spark_render_split_candidate {source} "
        f"{model} {output}"
    )
    result = subprocess.run(
        ["bash", "-c", command],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    values = {}
    for line in output.read_text().splitlines():
        key, value = line.split("=", 1)
        values[key] = value
    return values


def test_spark_mode_split_candidate_renders_conservative_bf16_gemma_defaults(tmp_path):
    template = (Path(REPO_ROOT) / "config/node.env.monad.example").read_text()
    candidate = _render_split_candidate(tmp_path, template)

    assert candidate["TP_SIZE"] == "1"
    assert candidate["GPU_MEM_UTIL"] == "0.70"
    assert candidate["MAX_MODEL_LEN"] == "65536"
    mode = (Path(REPO_ROOT) / "bin/spark-mode").read_text()
    assert "spark_render_split_candidate" in mode


def test_spark_mode_split_candidate_uses_nvfp4_defaults_without_generic_overrides(
    tmp_path,
):
    template = (Path(REPO_ROOT) / "config/node.env.monad.example").read_text()
    candidate = _render_split_candidate(
        tmp_path,
        template,
        "nvidia/Gemma-4-26B-A4B-NVFP4",
    )

    assert candidate["TP_SIZE"] == "1"
    assert candidate["GPU_MEM_UTIL"] == "0.50"
    assert candidate["MAX_MODEL_LEN"] == "262144"


def test_spark_mode_split_candidate_honors_deliberate_operator_overrides(tmp_path):
    template = (Path(REPO_ROOT) / "config/node.env.monad.example").read_text()
    candidate = _render_split_candidate(
        tmp_path,
        template + "\nGPU_MEM_UTIL=0.66\nMAX_MODEL_LEN=32768\n",
    )

    assert candidate["TP_SIZE"] == "1"
    assert candidate["GPU_MEM_UTIL"] == "0.66"
    assert candidate["MAX_MODEL_LEN"] == "32768"


def test_spark_mode_split_installs_complete_durable_and_active_env_on_remote(tmp_path):
    local_config = tmp_path / "local config"
    remote_config = tmp_path / "remote config"
    fake_bin = tmp_path / "bin"
    local_config.mkdir()
    remote_config.mkdir()
    fake_bin.mkdir()
    operator_log = tmp_path / "operator.log"
    source = local_config / "node.env.beta"
    expected = (
        "MODEL_NAME=org/model\nVLLM_IMAGE=image\nVLLM_SERVE_CMD=vllm\\ serve\n"
        "VLLM_EXTRA_ARGS=--flag\nTP_SIZE=1\nMAX_MODEL_LEN=4096\n"
        "GPU_MEM_UTIL=0.8\nSERVED_MODEL_NAME=model\n"
    )
    source.write_text(expected)
    (local_config / "node.env.alpha").write_text("alpha-sentinel\n")
    (remote_config / "node.env.beta").write_text("old-durable\n")
    (remote_config / "node.env").write_text("old-active\n")

    (fake_bin / "hostname").write_text("#!/bin/sh\necho alpha\n")
    (fake_bin / "scp").write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env bash
            src="${@: -2:1}"; dest="${@: -1}"
            path="${dest#*:}"
            cp "$src" "$REMOTE_CONFIG/${path##*/}"
            """
        )
    )
    (fake_bin / "ssh").write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env bash
            cmd="${@: -1}"
            cmd="${cmd//"$SPARK_CONFIG_DIR"/"$REMOTE_CONFIG"}"
            bash -c "$cmd"
            """
        )
    )
    (fake_bin / "sudo").write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env bash
            echo "$*" >> "$OPERATOR_LOG"
            [[ "$1" == "-u" ]] && shift 2
            exec "$@"
            """
        )
    )
    for path in fake_bin.iterdir():
        path.chmod(0o755)

    env = os.environ | {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "SPARK_CONFIG_DIR": str(local_config),
        "REMOTE_CONFIG": str(remote_config),
        "SPARK_PRIMARY_HOST": "alpha",
        "SPARK_SECONDARY_HOST": "beta",
        "SUDO_USER": "operator",
        "OPERATOR_LOG": str(operator_log),
    }
    command = (
        f"source {Path(REPO_ROOT) / 'lib/spark-common.sh'}; "
        'spark_install_node_env_pair beta "$SPARK_CONFIG_DIR/node.env.beta"'
    )
    result = subprocess.run(
        ["bash", "-c", command], env=env, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stderr
    assert (remote_config / "node.env.beta").read_text() == expected
    assert (remote_config / "node.env").read_text() == expected
    assert (local_config / "node.env.alpha").read_text() == "alpha-sentinel\n"
    operator_actions = operator_log.read_text().splitlines()
    assert sum("operator ssh" in line for line in operator_actions) >= 2

    mode = (Path(REPO_ROOT) / "bin/spark-mode").read_text()
    assert 'spark_install_node_env_pair "$_DYAD" "$dyad_node_env"' in mode


def test_remote_restart_failure_restores_generated_backup_and_reports_restore_failure(
    tmp_path,
):
    local_config = tmp_path / "local"
    remote_config = tmp_path / "remote"
    home = tmp_path / "home"
    fake_bin = tmp_path / "bin"
    local_config.mkdir()
    remote_config.mkdir()
    fake_bin.mkdir()
    original_durable = b"remote durable before\n"
    original_active = b"remote active before\n"
    (local_config / "cluster.env").write_text(
        "SPARK_MODE=ray\nSPARK_ENGINE=vllm\nSPARK_PRIMARY_HOST=alpha\n"
        "SPARK_SECONDARY_HOST=beta\nSPARK_PORT=8000\n"
    )
    (local_config / "model.env").write_text("MODEL_NAME=shared/model\n")
    (local_config / "topology").write_text("split\n")
    (local_config / "node.env").write_text("local active\n")
    (remote_config / "node.env.beta").write_bytes(original_durable)
    (remote_config / "node.env").write_bytes(original_active)
    _create_hf_cache(home, "nvidia/Qwen3-14B-FP4")

    (fake_bin / "hostname").write_text("#!/bin/sh\necho alpha\n")
    (fake_bin / "sudo").write_text('#!/bin/sh\nexec "$@"\n')
    (fake_bin / "systemctl").write_text(
        '#!/bin/sh\nif [ "$1" = restart ]; then exit 1; fi\n'
    )
    (fake_bin / "ssh").write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env bash
            command="${@: -1}"
            escaped_local="${LOCAL_CONFIG// /\\ }"
            escaped_remote="${REMOTE_CONFIG// /\\ }"
            command="${command//"$escaped_local"/"$escaped_remote"}"
            command="${command//"$LOCAL_CONFIG"/"$REMOTE_CONFIG"}"
            if [[ "$command" == *"cat >"* && "${FAIL_TRANSFER:-0}" == 1 ]]; then
              exit 1
            fi
            if [[ "$command" == *"d="* && "$command" == *"node-changes"* && "${FAIL_RESTORE:-0}" == 1 ]]; then
              exit 1
            fi
            exec bash -c "$command"
            """
        )
    )
    for path in fake_bin.iterdir():
        path.chmod(0o755)

    env = os.environ | {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "SPARK_CONFIG_DIR": str(local_config),
        "LOCAL_CONFIG": str(local_config),
        "REMOTE_CONFIG": str(remote_config),
        "HOME": str(home),
        "FAIL_RESTART": "1",
    }
    command = [
        str(Path(REPO_ROOT) / "bin/spark-set-model"),
        "nvidia/Qwen3-14B-FP4",
        "--node",
        "beta",
        "--ctx",
        "8192",
    ]

    result = subprocess.run(command, env=env, text=True, capture_output=True)

    assert result.returncode != 0
    assert "Restart failed; backup restored" in result.stderr
    assert (remote_config / "node.env.beta").read_bytes() == original_durable
    assert (remote_config / "node.env").read_bytes() == original_active

    failed_transfer = subprocess.run(
        command,
        env=env | {"FAIL_TRANSFER": "1"},
        text=True,
        capture_output=True,
    )

    assert failed_transfer.returncode != 0
    assert "Transfer failed; backup restored" in failed_transfer.stderr
    assert (remote_config / "node.env.beta").read_bytes() == original_durable
    assert (remote_config / "node.env").read_bytes() == original_active

    failed_restore = subprocess.run(
        command,
        env=env | {"FAIL_RESTORE": "1"},
        text=True,
        capture_output=True,
    )

    assert failed_restore.returncode != 0
    assert "backup restoration failed" in failed_restore.stderr
    assert "backup restored" not in failed_restore.stderr
