"""Black-box tests for foreground, target-local Hugging Face downloads."""

from __future__ import annotations

import json
import os
import subprocess
import textwrap
from base64 import b64encode
from pathlib import Path

import pytest
from helpers import REPO_ROOT

BIN = Path(REPO_ROOT) / "bin"
MODEL = "org/model-1.2"


def cache_path(home: Path, model: str = MODEL, hf_home: Path | None = None) -> Path:
    hub = (hf_home or home / ".cache/huggingface") / "hub"
    return hub / f"models--{model.replace('/', '--')}"


def create_complete_cache(
    home: Path, model: str = MODEL, hf_home: Path | None = None
) -> Path:
    """Create the canonical cache shape required by foreground download."""
    cache = cache_path(home, model, hf_home)
    blobs = cache / "blobs"
    snapshot = cache / "snapshots/revision-1"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    (cache / "refs").mkdir()
    (cache / "refs/main").write_text("revision-1\n")
    for name in (
        "config.json",
        "tokenizer_config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ):
        blob = blobs / name
        blob.write_text("{}" if name.endswith(".json") else "weights")
        (snapshot / name).symlink_to(Path("../../blobs") / name)
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                }
            }
        )
    )
    return cache


@pytest.fixture
def sandbox(tmp_path: Path):
    config = tmp_path / "config"
    local_home = tmp_path / "local home"
    remote_home = tmp_path / "remote home"
    local_hf_home = tmp_path / "local hf"
    remote_hf_home = tmp_path / "remote hf"
    fake_bin = tmp_path / "bin"
    remote_local_bin = remote_home / ".local/bin"
    log = tmp_path / "commands.log"
    config.mkdir()
    fake_bin.mkdir()
    local_home.mkdir()
    remote_local_bin.mkdir(parents=True)
    (config / "cluster.env").write_text(
        "SPARK_MODE=ray\n"
        "SPARK_ENGINE=vllm\n"
        "SPARK_PRIMARY_HOST=alpha\n"
        "SPARK_SECONDARY_HOST=beta\n"
    )
    (config / "model.env").write_text(f"MODEL_NAME={MODEL}\n")

    hf = textwrap.dedent(
        r"""
        #!/usr/bin/env bash
        set -eu
        printf 'hf[%s] %s\n' "${HOST_ROLE:-local}" "$*" >> "$SPARK_TEST_LOG"
        printf 'hf-token[%s]=%s\n' "${HOST_ROLE:-local}" "${HF_TOKEN:-<unset>}" >> "$SPARK_TEST_LOG"
        if [[ "${HF_EXIT:-0}" != 0 ]]; then
          exit "$HF_EXIT"
        fi
        [[ "$1" == download ]]
        model="$2"
        shift 2
        force=
        while [[ $# -gt 0 ]]; do
          case "$1" in
            --cache-dir) hub="$2"; shift 2 ;;
            --force-download) force=1; shift ;;
            *) echo "unexpected hf argument: $1" >&2; exit 97 ;;
          esac
        done
        [[ -n "${hub:-}" ]]
        cache="$hub/models--${model//\//--}"
        if [[ "${HF_NO_PAYLOAD:-0}" == 1 ]]; then exit 0; fi
        rm -rf "$cache/snapshots/revision-1"
        mkdir -p "$cache/blobs" "$cache/snapshots/revision-1" "$cache/refs"
        printf 'revision-1\n' > "$cache/refs/main"
        for name in config.json tokenizer_config.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
          printf '%s' "$name" > "$cache/blobs/$name"
          ln -sfn "../../blobs/$name" "$cache/snapshots/revision-1/$name"
        done
        cat > "$cache/snapshots/revision-1/model.safetensors.index.json" <<'JSON'
        {"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}
        JSON
        """
    ).lstrip()
    for path in (fake_bin / "hf", remote_local_bin / "hf"):
        path.write_text(hf)
        path.chmod(0o755)

    (fake_bin / "hostname").write_text("#!/bin/sh\necho alpha\n")
    (fake_bin / "ssh").write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env bash
            set -eu
            printf 'ssh-token=%s\n' "${HF_TOKEN:-<unset>}" >> "$SPARK_TEST_LOG"
            printf 'ssh %s\n' "$*" >> "$SPARK_TEST_LOG"
            command="${@: -1}"
            if [[ "${SSH_FAIL:-0}" == 1 ]]; then exit 255; fi
            PATH="$REMOTE_PATH" HOME="$REMOTE_HOME" HF_HOME="$REMOTE_HF_HOME" \
              HF_TOKEN="$REMOTE_TARGET_HF_TOKEN" HOST_ROLE=remote \
              SPARK_TEST_LOG="$SPARK_TEST_LOG" bash -c "$command"
            """
        )
    )
    for path in fake_bin.iterdir():
        path.chmod(0o755)

    env = os.environ | {
        "SPARK_CONFIG_DIR": str(config),
        "HOME": str(local_home),
        "HF_HOME": str(local_hf_home),
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "SPARK_TEST_LOG": str(log),
        "REMOTE_HOME": str(remote_home),
        "REMOTE_HF_HOME": str(remote_hf_home),
        "REMOTE_PATH": "/usr/bin:/bin",
        "REMOTE_TARGET_HF_TOKEN": "remote-independent-credential",
        "HF_TOKEN": "controller-secret-must-not-leak",
    }
    return {
        "config": config,
        "env": env,
        "local_home": local_home,
        "remote_home": remote_home,
        "local_hf_home": local_hf_home,
        "remote_hf_home": remote_hf_home,
        "log": log,
    }


def invoke(sandbox, *args: str):
    return subprocess.run(
        [str(BIN / "spark-download"), *args],
        text=True,
        capture_output=True,
        check=False,
        env=sandbox["env"],
    )


def log(sandbox) -> str:
    return sandbox["log"].read_text() if sandbox["log"].exists() else ""


def test_foreground_download_uses_target_hf_and_validates_local_payload(sandbox):
    result = invoke(sandbox, MODEL, "--node", "alpha")

    assert result.returncode == 0, result.stderr
    assert "COMPLETE" in result.stdout
    assert "hf[local] download org/model-1.2 --cache-dir" in log(sandbox)
    assert "hf-token[local]=controller-secret-must-not-leak" in log(sandbox)
    assert cache_path(sandbox["local_home"], hf_home=sandbox["local_hf_home"]).is_dir()


def test_remote_download_uses_remote_fallback_without_forwarding_controller_token(
    sandbox,
):
    result = invoke(sandbox, MODEL, "--node", "beta")

    assert result.returncode == 0, result.stderr
    commands = log(sandbox)
    assert "hf[remote] download org/model-1.2 --cache-dir" in commands
    encoded = b64encode(sandbox["env"]["HF_TOKEN"].encode()).decode()
    assert sandbox["env"]["HF_TOKEN"] not in commands
    assert encoded not in commands
    assert "ssh-token=<unset>" in commands
    assert "hf-token[remote]=remote-independent-credential" in commands
    assert cache_path(
        sandbox["remote_home"], hf_home=sandbox["remote_hf_home"]
    ).is_dir()


def test_remote_status_removes_controller_token_from_ssh_transport(sandbox):
    create_complete_cache(sandbox["remote_home"], hf_home=sandbox["remote_hf_home"])

    result = invoke(sandbox, "--status", MODEL, "--node", "beta", "--json")

    assert result.returncode == 0, result.stderr
    commands = log(sandbox)
    encoded = b64encode(sandbox["env"]["HF_TOKEN"].encode()).decode()
    assert sandbox["env"]["HF_TOKEN"] not in commands
    assert encoded not in commands
    assert "ssh-token=<unset>" in commands
    assert "hf[remote]" not in commands


def test_non_force_skips_only_a_strictly_complete_cache_and_force_runs_hf(sandbox):
    create_complete_cache(sandbox["local_home"], hf_home=sandbox["local_hf_home"])

    skipped = invoke(sandbox, MODEL, "--node", "alpha")
    assert skipped.returncode == 0, skipped.stderr
    assert "Already COMPLETE" in skipped.stdout
    assert "hf[local]" not in log(sandbox)

    forced = invoke(sandbox, MODEL, "--node", "alpha", "--force")
    assert forced.returncode == 0, forced.stderr
    assert "--force-download" in log(sandbox)


@pytest.mark.parametrize(
    "kind", ("missing-shard", "dangling", "escaped", "metadata-only")
)
def test_status_rejects_invalid_payloads(sandbox, kind):
    cache = create_complete_cache(
        sandbox["local_home"], hf_home=sandbox["local_hf_home"]
    )
    snapshot = cache / "snapshots/revision-1"
    if kind == "missing-shard":
        (snapshot / "model-00002-of-00002.safetensors").unlink()
    elif kind == "dangling":
        (snapshot / "model-00002-of-00002.safetensors").unlink()
        (snapshot / "model-00002-of-00002.safetensors").symlink_to(
            "../../blobs/missing"
        )
    elif kind == "escaped":
        outside = sandbox["local_home"] / "outside.safetensors"
        outside.write_text("outside")
        (snapshot / "model-00002-of-00002.safetensors").unlink()
        (snapshot / "model-00002-of-00002.safetensors").symlink_to(outside)
    else:
        for path in snapshot.glob("*safetensors"):
            path.unlink()

    result = invoke(sandbox, "--status", MODEL, "--node", "alpha", "--json")
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["ready"] is False
    assert payload["nodes"][0]["status"] == "INCOMPLETE"


def test_hf_failure_is_foreground_and_exact_without_false_success(sandbox):
    sandbox["env"]["HF_EXIT"] = "23"

    result = invoke(sandbox, MODEL, "--node", "alpha")

    assert result.returncode == 23
    assert "no valid payload" not in result.stderr
    assert "huggingface-cli" not in log(sandbox)


def test_zero_exit_without_payload_fails_validation(sandbox):
    sandbox["env"]["HF_NO_PAYLOAD"] = "1"

    result = invoke(sandbox, MODEL, "--node", "alpha")

    assert result.returncode == 1
    assert "no valid payload" in result.stderr


def test_incomplete_cache_is_repaired_instead_of_skipped(sandbox):
    cache = create_complete_cache(
        sandbox["local_home"], hf_home=sandbox["local_hf_home"]
    )
    (cache / "snapshots/revision-1/model-00002-of-00002.safetensors").unlink()

    result = invoke(sandbox, MODEL, "--node", "alpha")

    assert result.returncode == 0, result.stderr
    assert "hf[local] download" in log(sandbox)
    checked = invoke(sandbox, "--status", MODEL, "--node", "alpha", "--json")
    assert checked.returncode == 0
    assert json.loads(checked.stdout)["nodes"][0]["status"] == "COMPLETE"


@pytest.mark.parametrize("target", ("alpha", "beta"))
@pytest.mark.parametrize(
    ("kind", "index_value"),
    (
        ("malformed-json", "{"),
        ("non-object-json", "[]"),
        ("empty-weight-map", '{"weight_map": {}}'),
        ("invalid-weight-map", '{"weight_map": {"a": 7}}'),
        (
            "empty-weight-map-key",
            '{"weight_map": {"": "model-00001-of-00002.safetensors"}}',
        ),
        ("multiple-no-index-weights", None),
    ),
)
def test_invalid_index_proof_is_incomplete_and_nonforce_repairs(
    sandbox, target, kind, index_value
):
    home_key = "local_home" if target == "alpha" else "remote_home"
    hf_key = "local_hf_home" if target == "alpha" else "remote_hf_home"
    cache = create_complete_cache(sandbox[home_key], hf_home=sandbox[hf_key])
    snapshot = cache / "snapshots/revision-1"
    index = snapshot / "model.safetensors.index.json"
    if index_value is not None:
        index.write_text(index_value)
    else:
        index.unlink()

    status = invoke(sandbox, "--status", MODEL, "--node", target, "--json")
    assert status.returncode == 1
    assert json.loads(status.stdout)["nodes"][0]["status"] == "INCOMPLETE"

    repaired = invoke(sandbox, MODEL, "--node", target)
    assert repaired.returncode == 0, repaired.stderr
    assert f"hf[{'local' if target == 'alpha' else 'remote'}] download" in log(sandbox)


@pytest.mark.parametrize("target", ("alpha", "beta"))
@pytest.mark.parametrize(
    ("kind", "complete"),
    (
        ("dual-unsharded", True),
        ("training-args-only", False),
        ("indexed-with-alternate", True),
        ("missing-indexed-with-alternate", False),
        ("optimizer-only", False),
        ("random-safetensors-only", False),
        ("both-index-families", True),
        ("indexed-with-unlisted-numbered-file", True),
    ),
)
def test_validator_recognizes_only_model_weight_artifacts(
    sandbox, target, kind, complete
):
    home_key = "local_home" if target == "alpha" else "remote_home"
    hf_key = "local_hf_home" if target == "alpha" else "remote_hf_home"
    cache = create_complete_cache(sandbox[home_key], hf_home=sandbox[hf_key])
    snapshot = cache / "snapshots/revision-1"

    def add_weight(name):
        blob = cache / "blobs" / name
        blob.write_text(name)
        (snapshot / name).symlink_to(Path("../../blobs") / name)

    if kind in {
        "dual-unsharded",
        "training-args-only",
        "optimizer-only",
        "random-safetensors-only",
    }:
        (snapshot / "model.safetensors.index.json").unlink()
        for shard in snapshot.glob("model-*.safetensors"):
            shard.unlink()
    if kind == "dual-unsharded":
        add_weight("model.safetensors")
        add_weight("pytorch_model.bin")
    elif kind == "training-args-only":
        add_weight("training_args.bin")
    elif kind == "indexed-with-alternate":
        add_weight("pytorch_model.bin")
    elif kind == "missing-indexed-with-alternate":
        (snapshot / "model-00002-of-00002.safetensors").unlink()
        add_weight("pytorch_model.bin")
    elif kind == "optimizer-only":
        add_weight("optimizer.bin")
    elif kind == "random-safetensors-only":
        add_weight("random.safetensors")
    elif kind == "both-index-families":
        add_weight("pytorch_model-00001-of-00002.bin")
        add_weight("pytorch_model-00002-of-00002.bin")
        (snapshot / "pytorch_model.bin.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "a": "pytorch_model-00001-of-00002.bin",
                        "b": "pytorch_model-00002-of-00002.bin",
                    }
                }
            )
        )
    else:
        add_weight("model-00003-of-00003.safetensors")

    status = invoke(sandbox, "--status", MODEL, "--node", target, "--json")
    assert status.returncode == (0 if complete else 1)
    assert json.loads(status.stdout)["nodes"][0]["status"] == (
        "COMPLETE" if complete else "INCOMPLETE"
    )

    result = invoke(sandbox, MODEL, "--node", target)
    assert result.returncode == 0, result.stderr
    hf_marker = f"hf[{'local' if target == 'alpha' else 'remote'}] download"
    assert (hf_marker in log(sandbox)) is (not complete)


@pytest.mark.parametrize("target", ("alpha", "beta"))
@pytest.mark.parametrize(
    "kind",
    (
        "nested-unsharded",
        "safetensors-index-config",
        "safetensors-index-bin",
        "pytorch-index-safetensors",
    ),
)
def test_validator_binds_artifacts_to_root_and_index_family(sandbox, target, kind):
    home_key = "local_home" if target == "alpha" else "remote_home"
    hf_key = "local_hf_home" if target == "alpha" else "remote_hf_home"
    cache = create_complete_cache(sandbox[home_key], hf_home=sandbox[hf_key])
    snapshot = cache / "snapshots/revision-1"
    index = snapshot / "model.safetensors.index.json"

    def add_weight(relative):
        blob = cache / "blobs" / relative.name
        blob.write_text(relative.name)
        relative.parent.mkdir(parents=True, exist_ok=True)
        relative.symlink_to(Path("../../blobs") / blob.name)

    if kind == "nested-unsharded":
        index.unlink()
        for shard in snapshot.glob("model-*.safetensors"):
            shard.unlink()
        nested = snapshot / "export/model.safetensors"
        blob = cache / "blobs/nested-model"
        blob.write_text("nested")
        nested.parent.mkdir()
        nested.symlink_to(os.path.relpath(blob, nested.parent))
        assert nested.resolve(strict=True) == blob.resolve()
    elif kind == "safetensors-index-config":
        index.write_text(json.dumps({"weight_map": {"a": "config.json"}}))
    elif kind == "safetensors-index-bin":
        add_weight(snapshot / "pytorch_model.bin")
        index.write_text(json.dumps({"weight_map": {"a": "pytorch_model.bin"}}))
    else:
        (snapshot / "pytorch_model.bin.index.json").write_text(
            json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors"}})
        )

    status = invoke(sandbox, "--status", MODEL, "--node", target, "--json")
    assert status.returncode == 1
    assert json.loads(status.stdout)["nodes"][0]["status"] == "INCOMPLETE"

    repaired = invoke(sandbox, MODEL, "--node", target)
    assert repaired.returncode == 0, repaired.stderr
    assert f"hf[{'local' if target == 'alpha' else 'remote'}] download" in log(sandbox)


def test_invalid_model_and_arbitrary_node_fail_before_ssh_or_path_use(sandbox):
    model = "org/model;touch bad"
    result = invoke(sandbox, model, "--node", "not-configured")

    assert result.returncode == 1
    assert "Invalid model" in result.stderr
    assert not sandbox["log"].exists()


def test_status_human_and_json_use_only_complete_incomplete_or_not_found(sandbox):
    human = invoke(sandbox, "--status", MODEL, "--node", "alpha")
    assert human.returncode == 1
    assert "Status:     NOT_FOUND" in human.stdout
    assert "IN_PROGRESS" not in human.stdout

    machine = invoke(sandbox, "--status", MODEL, "--node", "alpha", "--json")
    assert machine.returncode == 1
    assert json.loads(machine.stdout)["nodes"][0]["status"] == "NOT_FOUND"


def test_download_surface_has_no_background_protocol():
    source = (BIN / "spark-download").read_text()
    for forbidden in (
        "nohup",
        "huggingface-cli",
        "IN_PROGRESS",
        "PID",
        "lease",
        "lock",
    ):
        assert forbidden not in source
