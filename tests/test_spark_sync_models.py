import json
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "bin" / "spark-sync-models"


def test_help_exits_zero():
    proc = subprocess.run(
        [str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--check" in proc.stdout
    assert "--inventory" in proc.stdout


def test_no_args_exits_two():
    proc = subprocess.run(
        [str(SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2


def test_conflicting_actions_exit_two():
    proc = subprocess.run(
        [str(SCRIPT), "--check", "--push"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2


def test_inventory_generates_valid_manifest(tmp_path):
    models_root = tmp_path / "models"
    suite_dir = models_root / "image-gen" / "demo-suite"
    suite_dir.mkdir(parents=True)
    weight = suite_dir / "model.safetensors"
    weight.write_bytes(b"\x00" * 4096)

    hf_home = tmp_path / "hf"
    snap = hf_home / "hub" / "models--acme--demo-llm" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "weights.safetensors").write_bytes(b"\x01" * 2048)

    out_path = tmp_path / "out" / "inventory.json"
    env = os.environ.copy()
    env["SPARK_MODELS_ROOT"] = str(models_root)
    env["HF_HOME"] = str(hf_home)

    proc = subprocess.run(
        [str(SCRIPT), "--inventory", "--output", str(out_path)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_path.is_file()

    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "spark-model-inventory.v1"
    assert "demo-suite" in data["image_gen_suites"]
    suite = data["image_gen_suites"]["demo-suite"]
    assert suite["bytes"] == 4096
    assert suite["file_count"] == 1
    assert suite["weights"] == [{"path": "model.safetensors", "bytes": 4096}]

    repos = {m["repo_id"]: m for m in data["hf_models"]}
    assert "acme/demo-llm" in repos
    assert repos["acme/demo-llm"]["bytes"] == 2048
    assert repos["acme/demo-llm"]["revisions"] == ["abc123"]


def test_check_propagates_rsync_failure(tmp_path):
    fake_bin = tmp_path / "fakebin"
    fake_bin.mkdir()
    fake_rsync = fake_bin / "rsync"
    fake_rsync.write_text("#!/usr/bin/env bash\nexit 255\n", encoding="utf-8")
    fake_rsync.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env["SPARK_MODELS_ROOT"] = str(tmp_path / "models")

    proc = subprocess.run(
        [str(SCRIPT), "--check", "--peer", "169.254.0.1", "--no-qsfp"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 255
    assert "[OK]" not in proc.stdout
    assert "[ERROR]" in proc.stderr
