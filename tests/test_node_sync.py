"""Separate-host filesystem simulation for split environment activation."""

from pathlib import Path
import os
import subprocess
import textwrap

from helpers import REPO_ROOT


def test_spark_mode_split_installs_complete_durable_and_active_env_on_remote(tmp_path):
    local_config = tmp_path / "local config"
    remote_config = tmp_path / "remote config"
    fake_bin = tmp_path / "bin"
    local_config.mkdir()
    remote_config.mkdir()
    fake_bin.mkdir()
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
    for path in fake_bin.iterdir():
        path.chmod(0o755)

    env = os.environ | {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "SPARK_CONFIG_DIR": str(local_config),
        "REMOTE_CONFIG": str(remote_config),
        "SPARK_PRIMARY_HOST": "alpha",
        "SPARK_SECONDARY_HOST": "beta",
    }
    command = (
        f"source {Path(REPO_ROOT) / 'lib/spark-common.sh'}; "
        "spark_install_node_env_pair beta \"$SPARK_CONFIG_DIR/node.env.beta\""
    )
    result = subprocess.run(["bash", "-c", command], env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert (remote_config / "node.env.beta").read_text() == expected
    assert (remote_config / "node.env").read_text() == expected
    assert (local_config / "node.env.alpha").read_text() == "alpha-sentinel\n"

    mode = (Path(REPO_ROOT) / "bin/spark-mode").read_text()
    assert 'spark_install_node_env_pair "$_DYAD" "$dyad_node_env"' in mode