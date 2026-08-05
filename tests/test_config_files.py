"""Tests for spark-tools per-node and model configuration files.

Adapted from Brian's dgx-spark-cluster test_config_files.py.

Brian's setup                          spark-tools equivalent
─────────────────────────────────────  ───────────────────────────────────────
~/spark-cluster/config/                config/ (repo-relative)
node.env.spark-1 (moderate, 0.80)     node.env.monad.example (generic fallback)
node.env.spark-2 (aggressive, 0.90)   node.env.dyad.example  (aggressive, 0.90)
GPU_MEMORY_UTILIZATION key             GPU_MEM_UTIL key
MAX_NUM_SEQS top-level key             max-num-seqs inside VLLM_EXTRA_ARGS
TP_SIZE=2 in model.env (shared)       TP_SIZE=2 in model.env.example (shared)
No SERVED_MODEL_NAME field             SERVED_MODEL_NAME= (separate field)
No TRT-LLM keys                        TRTLLM_* keys present in model.env

Key invariants tested:
- monad node  : GPU_MEM_UTIL=0.80, MAX_MODEL_LEN=131072, TP_SIZE=1
- dyad node   : GPU_MEM_UTIL=0.90, MAX_MODEL_LEN=262144, TP_SIZE=1
- model shared: FP8 KV cache, tool calling, prefix caching in VLLM_EXTRA_ARGS
- enforce-eager present in model.env (multi-node TP=2), absent in per-node files
"""

import os
import re
from pathlib import Path

import pytest
from helpers import REPO_ROOT, parse_env_file

# ---------------------------------------------------------------------------
# Config paths
# ---------------------------------------------------------------------------

CONFIG_DIR = os.path.join(REPO_ROOT, "config")

MODEL_ENV = os.path.join(CONFIG_DIR, "model.env.example")
MONAD_ENV = os.path.join(CONFIG_DIR, "node.env.monad.example")
DYAD_ENV = os.path.join(CONFIG_DIR, "node.env.dyad.example")
GEMMA_PROFILE = os.path.join(REPO_ROOT, "profiles", "google--gemma-4-26B-A4B-it.env")
NVFP4_GEMMA_PROFILE = os.path.join(
    REPO_ROOT, "profiles", "nvidia--Gemma-4-26B-A4B-NVFP4.env"
)
MODEL_METADATA_PLAN = os.path.join(
    REPO_ROOT, "docs", "plans", "vllm-provider-model-metadata.md"
)

ALL_CONFIG_FILES = [MODEL_ENV, MONAD_ENV, DYAD_ENV]


# ---------------------------------------------------------------------------
# 1. All three config files exist
# ---------------------------------------------------------------------------


class TestAllFilesExist:
    @pytest.mark.parametrize(
        "path,label",
        [
            (MODEL_ENV, "model.env.example"),
            (MONAD_ENV, "node.env.monad.example"),
            (DYAD_ENV, "node.env.dyad.example"),
        ],
    )
    def test_file_exists(self, path, label):
        assert os.path.isfile(path), f"{label} must exist at {path}"


# ---------------------------------------------------------------------------
# Gemma 4 BF16 profile — conservative baseline
# ---------------------------------------------------------------------------


class TestGemmaProfile:
    @pytest.fixture
    def config(self):
        assert os.path.isfile(GEMMA_PROFILE), f"Must exist: {GEMMA_PROFILE}"
        return parse_env_file(GEMMA_PROFILE)

    def test_bf16_profile_retains_conservative_baseline_defaults(self, config):
        assert config["PROFILE_DEFAULT_TP_SIZE"] == "1"
        assert config["PROFILE_DEFAULT_GPU_MEM_UTIL"] == "0.70"
        assert config["PROFILE_DEFAULT_MAX_MODEL_LEN"] == "65536"

    def test_complete_gemma_compatibility_arguments(self, config):
        assert config["VLLM_EXTRA_ARGS"] == (
            "--enable-prefix-caching --kv-cache-dtype fp8 "
            "--enable-auto-tool-choice --tool-call-parser gemma4 "
            "--max-num-batched-tokens 4096 --max-num-seqs 16 "
            "--trust-remote-code"
        )

    def test_omits_incompatible_attention_and_block_size(self, config):
        assert "--attention-backend" not in config["VLLM_EXTRA_ARGS"]
        assert "--block-size" not in config["VLLM_EXTRA_ARGS"]


class TestNvfp4GemmaProfile:
    @pytest.fixture
    def config(self):
        assert os.path.isfile(NVFP4_GEMMA_PROFILE), f"Must exist: {NVFP4_GEMMA_PROFILE}"
        return parse_env_file(NVFP4_GEMMA_PROFILE)

    def test_exact_official_full_context_profile(self, config):
        assert config["VLLM_IMAGE"] == (
            "vllm/vllm-openai@sha256:"
            "871fc9b75a97dc6f58449bfb2aa30cab685c87a8bf6b4519a75c4760c1f8bcd8"
        )
        assert config["VLLM_SERVE_CMD"] == ""
        assert config["PROFILE_DEFAULT_TP_SIZE"] == "1"
        assert config["PROFILE_DEFAULT_GPU_MEM_UTIL"] == "0.44"
        assert config["PROFILE_DEFAULT_MAX_MODEL_LEN"] == "262144"

    def test_complete_nvfp4_compatibility_arguments_and_exclusions(self, config):
        args = config["VLLM_EXTRA_ARGS"]
        assert args == (
            "--enable-prefix-caching --kv-cache-dtype fp8 "
            "--enable-auto-tool-choice --tool-call-parser gemma4 "
            "--reasoning-parser gemma4 --max-num-batched-tokens 4096 "
            "--max-num-seqs 2 --trust-remote-code --moe-backend marlin "
            "--compilation-config.cudagraph_mode NONE"
        )
        for excluded in (
            "--quantization",
            "--attention-backend",
            "--block-size",
        ):
            assert excluded not in args
        assert "--compilation-config.cudagraph_mode NONE" in args
        assert "--enforce-eager" not in args
        assert "--cuda-graph" not in args

    def test_graph_only_profile_documents_disabled_cuda_graph_capture(self):
        profile = Path(NVFP4_GEMMA_PROFILE).read_text(encoding="utf-8")
        notes = (Path(REPO_ROOT) / "docs/MODEL-NOTES.md").read_text(encoding="utf-8")
        normalized_notes = " ".join(notes.split())

        assert "--compilation-config.cudagraph_mode NONE" in profile
        assert "--enforce-eager" not in profile
        assert "vLLM 0.20" in notes
        assert "cudagraph_mode NONE" in notes
        assert "CUDA graph capture is disabled" in normalized_notes
        assert "normal `torch.compile`" in normalized_notes

    def test_marlin_is_our_unvalidated_choice_not_an_nvidia_requirement(self):
        profile = Path(NVFP4_GEMMA_PROFILE).read_text(encoding="utf-8")
        notes = (Path(REPO_ROOT) / "docs/MODEL-NOTES.md").read_text(encoding="utf-8")
        normalized_notes = " ".join(notes.split())

        assert "deployment choice" in profile
        assert "automatic/VLLM_CUTLASS or Marlin" in normalized_notes
        assert "official command omits `--moe-backend`" in normalized_notes
        assert (
            "unvalidated conservative GB10 correctness hypothesis" in normalized_notes
        )
        assert (
            "vLLM 0.20 predates later native SM121 FP4 backend work" in normalized_notes
        )
        assert "Required by NVIDIA" not in notes

    def test_provider_examples_match_the_nvfp4_deployed_context_exactly(self, config):
        with open(MODEL_METADATA_PLAN) as plan_file:
            plan = plan_file.read()
        blocks = plan.split('"nvidia/Gemma-4-26B-A4B-NVFP4":')[1:]
        advertised = [
            int(re.search(r"context_window:\s*(\d+)", block).group(1))
            for block in blocks
        ]
        deployed = int(config["PROFILE_DEFAULT_MAX_MODEL_LEN"])

        assert deployed == 262144
        assert advertised == [deployed, deployed] == [262144, 262144]

    def test_documentation_recommends_nvfp4_and_rejects_bf16_for_this_role(self):
        documents = {
            path: (Path(REPO_ROOT) / path).read_text(encoding="utf-8")
            for path in (
                "README.md",
                "docs/MODEL-NOTES.md",
                "docs/ARCHITECTURE.md",
                "docs/plans/vllm-provider-model-metadata.md",
            )
        }
        combined = "\n".join(documents.values())

        assert "nvidia/Gemma-4-26B-A4B-NVFP4" in combined
        assert "17.50 GiB" in combined
        assert "Blackwell" in combined
        assert "0.44" in combined
        assert "281,328" in combined
        assert "graph-capture" in combined
        assert "cudagraph_mode NONE" in combined
        assert "normal `torch.compile`" in combined
        assert "unvalidated" in combined
        assert "BF16" in combined
        assert "not recommended" in combined


# ---------------------------------------------------------------------------
# 2. node.env.monad.example — generic fallback resources (primary node)
# ---------------------------------------------------------------------------


class TestNodeEnvMonad:
    @pytest.fixture
    def config(self):
        assert os.path.isfile(MONAD_ENV), f"Must exist: {MONAD_ENV}"
        return parse_env_file(MONAD_ENV)

    @pytest.fixture
    def raw(self):
        with open(MONAD_ENV) as f:
            return f.read()

    # Parallelism

    def test_tp_size_is_1(self, config):
        """Split-node mode: each GB10 serves independently at TP=1."""
        assert config.get("TP_SIZE") == "1", "monad must have TP_SIZE=1"

    # Memory

    def test_gpu_mem_util_conservative(self, config):
        """The generic template must not override profile memory defaults."""
        assert "GPU_MEM_UTIL" not in config

    def test_max_model_len(self, config):
        """The generic template must not override profile context defaults."""
        assert "MAX_MODEL_LEN" not in config

    def test_has_no_model_compatibility_policy(self, config, raw):
        """Profiles own parsers, images, attention, and VLLM argument policy."""
        assert "VLLM_EXTRA_ARGS" not in config
        for model_specific in (
            "qwen",
            "gemma",
            "vllm_image",
            "--tool-call-parser",
            "--attention-backend",
            "--block-size",
        ):
            assert model_specific not in raw.lower()

    def test_key_uses_gpu_mem_util_not_gpu_memory_utilization(self, raw):
        """Must use GPU_MEM_UTIL (spark-tools convention), not GPU_MEMORY_UTILIZATION."""
        assert "GPU_MEM_UTIL=" in raw
        assert "GPU_MEMORY_UTILIZATION=" not in raw


# ---------------------------------------------------------------------------
# 3. node.env.dyad.example — aggressive profile (secondary node)
#    Mirrors Brian's node.env.spark-2: higher utilization, 256K context
# ---------------------------------------------------------------------------


class TestNodeEnvDyad:
    @pytest.fixture
    def config(self):
        assert os.path.isfile(DYAD_ENV), f"Must exist: {DYAD_ENV}"
        return parse_env_file(DYAD_ENV)

    @pytest.fixture
    def raw(self):
        with open(DYAD_ENV) as f:
            return f.read()

    # Parallelism

    def test_tp_size_is_1(self, config):
        """Split-node mode: each GB10 serves independently at TP=1."""
        assert config.get("TP_SIZE") == "1", "dyad must have TP_SIZE=1"

    # Memory

    def test_gpu_mem_util_aggressive(self, config):
        """Aggressive utilization when dyad is dedicated to inference."""
        assert config.get("GPU_MEM_UTIL") == "0.90"

    def test_max_model_len(self, config):
        """262144 (256K) tokens achievable at 0.90 util + FP8 KV on GB10."""
        assert config.get("MAX_MODEL_LEN") == "262144"

    # VLLM_EXTRA_ARGS: what should be present

    def test_extra_args_has_prefix_caching(self, config):
        assert "--enable-prefix-caching" in config["VLLM_EXTRA_ARGS"]

    def test_extra_args_has_block_size_128(self, config):
        assert "--block-size 128" in config["VLLM_EXTRA_ARGS"]

    def test_extra_args_has_flashinfer_backend(self, config):
        assert "--attention-backend flashinfer" in config["VLLM_EXTRA_ARGS"]

    def test_extra_args_has_fp8_kv_cache(self, config):
        assert "--kv-cache-dtype fp8" in config["VLLM_EXTRA_ARGS"]

    def test_extra_args_has_tool_calling(self, config):
        assert "--enable-auto-tool-choice" in config["VLLM_EXTRA_ARGS"]

    def test_extra_args_has_trust_remote_code(self, config):
        assert "--trust-remote-code" in config["VLLM_EXTRA_ARGS"]

    def test_extra_args_has_max_num_seqs(self, config):
        """dyad runs longer contexts → lower max-num-seqs to stay in VRAM budget."""
        assert "--max-num-seqs" in config["VLLM_EXTRA_ARGS"]
        assert "--max-num-seqs 32" in config["VLLM_EXTRA_ARGS"]

    # VLLM_EXTRA_ARGS: what should NOT be present

    def test_extra_args_no_enforce_eager(self, config):
        """enforce-eager is only needed for multi-node TP=2; remove it at TP=1."""
        assert "--enforce-eager" not in config["VLLM_EXTRA_ARGS"], (
            "dyad (TP=1) must NOT have --enforce-eager in VLLM_EXTRA_ARGS"
        )

    def test_key_uses_gpu_mem_util_not_gpu_memory_utilization(self, raw):
        assert "GPU_MEM_UTIL=" in raw
        assert "GPU_MEMORY_UTILIZATION=" not in raw

    # Dyad vs monad differences

    def test_dyad_has_higher_gpu_util_than_nvfp4_gemma_monad_profile(self):
        gemma = parse_env_file(NVFP4_GEMMA_PROFILE)
        dyad = parse_env_file(DYAD_ENV)
        assert float(dyad["GPU_MEM_UTIL"]) > float(
            gemma["PROFILE_DEFAULT_GPU_MEM_UTIL"]
        )

    def test_dyad_and_nvfp4_gemma_profiles_both_advertise_full_native_context(self):
        gemma = parse_env_file(NVFP4_GEMMA_PROFILE)
        dyad = parse_env_file(DYAD_ENV)
        assert (
            int(dyad["MAX_MODEL_LEN"])
            == int(gemma["PROFILE_DEFAULT_MAX_MODEL_LEN"])
            == 262144
        )

    def test_dyad_has_model_specific_extra_args(self):
        """The dyad fallback remains a model-specific example; monad is generic."""
        dyad = parse_env_file(DYAD_ENV)
        assert "--max-num-seqs 32" in dyad["VLLM_EXTRA_ARGS"]


# ---------------------------------------------------------------------------
# 4. model.env.example — shared model configuration (multi-node TP=2 defaults)
# ---------------------------------------------------------------------------


class TestModelEnvExample:
    @pytest.fixture
    def config(self):
        assert os.path.isfile(MODEL_ENV), f"Must exist: {MODEL_ENV}"
        return parse_env_file(MODEL_ENV)

    @pytest.fixture
    def raw(self):
        with open(MODEL_ENV) as f:
            return f.read()

    # Core identity fields

    def test_has_model_name(self, config):
        assert "MODEL_NAME" in config
        assert config["MODEL_NAME"], "MODEL_NAME must be non-empty"

    def test_has_served_model_name_field(self, config):
        """User's model.env has SERVED_MODEL_NAME as a separate top-level field."""
        assert "SERVED_MODEL_NAME" in config

    def test_has_vllm_extra_args(self, config):
        assert "VLLM_EXTRA_ARGS" in config
        assert config["VLLM_EXTRA_ARGS"], "VLLM_EXTRA_ARGS must be non-empty"

    # Parallelism & memory (multi-node defaults)

    def test_tp_size_is_2(self, config):
        """Shared model.env defaults to TP=2 (multi-node); per-node files override."""
        assert config.get("TP_SIZE") == "2"

    def test_has_max_model_len(self, config):
        assert "MAX_MODEL_LEN" in config
        assert config["MAX_MODEL_LEN"].isdigit()

    def test_has_gpu_mem_util(self, config):
        assert "GPU_MEM_UTIL" in config

    def test_key_uses_gpu_mem_util_not_gpu_memory_utilization(self, raw):
        assert "GPU_MEM_UTIL=" in raw
        assert "GPU_MEMORY_UTILIZATION=" not in raw

    # TRT-LLM settings (multi-backend architecture)

    def test_has_trtllm_port(self, config):
        """spark-tools supports TRT-LLM; TRTLLM_PORT must be defined."""
        assert "TRTLLM_PORT" in config

    def test_has_trtllm_max_batch_size(self, config):
        assert "TRTLLM_MAX_BATCH_SIZE" in config

    def test_has_trtllm_max_num_tokens(self, config):
        assert "TRTLLM_MAX_NUM_TOKENS" in config

    def test_has_trtllm_gpu_mem_fraction(self, config):
        assert "TRTLLM_GPU_MEM_FRACTION" in config

    # VLLM_EXTRA_ARGS: flags that MUST be present

    def test_extra_args_has_fp8_kv_cache(self, config):
        """--kv-cache-dtype fp8 saves ~40% KV memory; required for large models."""
        assert "--kv-cache-dtype fp8" in config["VLLM_EXTRA_ARGS"]

    def test_extra_args_has_auto_tool_choice(self, config):
        assert "--enable-auto-tool-choice" in config["VLLM_EXTRA_ARGS"]

    def test_extra_args_has_tool_call_parser(self, config):
        assert "--tool-call-parser" in config["VLLM_EXTRA_ARGS"]

    def test_extra_args_has_prefix_caching(self, config):
        assert "--enable-prefix-caching" in config["VLLM_EXTRA_ARGS"]

    def test_extra_args_has_trust_remote_code(self, config):
        assert "--trust-remote-code" in config["VLLM_EXTRA_ARGS"]

    def test_extra_args_has_block_size_128(self, config):
        assert "--block-size 128" in config["VLLM_EXTRA_ARGS"]

    def test_extra_args_has_flashinfer_attention_backend(self, config):
        assert "--attention-backend flashinfer" in config["VLLM_EXTRA_ARGS"]

    def test_extra_args_has_enforce_eager(self, config):
        """--enforce-eager is required for multi-node TP=2 on GB10 (avoids Triton
        allocator crash during CUDA graph capture). Per-node files remove it."""
        assert "--enforce-eager" in config["VLLM_EXTRA_ARGS"], (
            "model.env (multi-node TP=2 default) must include --enforce-eager"
        )

    def test_extra_args_has_max_num_seqs(self, config):
        assert "--max-num-seqs" in config["VLLM_EXTRA_ARGS"]

    # VLLM_EXTRA_ARGS: flags that must NOT be present (moved to proper keys)

    def test_extra_args_no_gpu_memory_utilization_flag(self, config):
        """GPU utilization is a first-class key (GPU_MEM_UTIL) not an extra arg."""
        assert "--gpu-memory-utilization" not in config["VLLM_EXTRA_ARGS"]

    def test_extra_args_no_distributed_executor_backend(self, config):
        """Distributed executor is set per-template; not hardcoded in model.env."""
        assert "--distributed-executor-backend" not in config["VLLM_EXTRA_ARGS"]

    def test_extra_args_no_max_num_batched_tokens(self, config):
        assert "--max-num-batched-tokens" not in config["VLLM_EXTRA_ARGS"]

    def test_extra_args_no_served_model_name_flag(self, config):
        """SERVED_MODEL_NAME is its own top-level key; must not duplicate in args."""
        assert "--served-model-name" not in config["VLLM_EXTRA_ARGS"]


# ---------------------------------------------------------------------------
# 5. Cross-file invariants
# ---------------------------------------------------------------------------


class TestCrossFileInvariants:
    def test_all_three_files_exist(self):
        for path in ALL_CONFIG_FILES:
            assert os.path.isfile(path), f"Config file must exist: {path}"

    def test_both_node_files_have_tp_size_1(self):
        """Split-node invariant: every node file must override TP to 1."""
        for path, label in [(MONAD_ENV, "monad"), (DYAD_ENV, "dyad")]:
            cfg = parse_env_file(path)
            assert cfg.get("TP_SIZE") == "1", f"{label} must have TP_SIZE=1"

    def test_node_files_do_not_set_tp_size_2(self):
        for path, label in [(MONAD_ENV, "monad"), (DYAD_ENV, "dyad")]:
            cfg = parse_env_file(path)
            assert cfg.get("TP_SIZE") != "2", (
                f"{label} must not use TP_SIZE=2 (that's the multi-node shared default)"
            )

    def test_node_files_both_drop_enforce_eager(self):
        """Both per-node files must omit --enforce-eager (single-node TP=1 mode)."""
        for path, label in [(MONAD_ENV, "monad"), (DYAD_ENV, "dyad")]:
            cfg = parse_env_file(path)
            assert "--enforce-eager" not in cfg.get("VLLM_EXTRA_ARGS", ""), (
                f"{label} must not have --enforce-eager in VLLM_EXTRA_ARGS"
            )

    def test_model_env_has_enforce_eager_and_monad_is_profile_agnostic(self):
        """Multi-node policy stays shared while monad leaves compatibility to profiles."""
        model_cfg = parse_env_file(MODEL_ENV)
        monad_cfg = parse_env_file(MONAD_ENV)
        assert "--enforce-eager" in model_cfg["VLLM_EXTRA_ARGS"]
        assert "VLLM_EXTRA_ARGS" not in monad_cfg

    def test_nvfp4_gemma_profile_has_fp8_kv_cache_and_tool_calling(self):
        """Gemma's profile supplies split-compatible KV-cache and tool policy."""
        gemma_cfg = parse_env_file(NVFP4_GEMMA_PROFILE)
        assert "--kv-cache-dtype fp8" in gemma_cfg["VLLM_EXTRA_ARGS"]
        assert "--enable-auto-tool-choice" in gemma_cfg["VLLM_EXTRA_ARGS"]

    def test_model_env_tp_size_higher_than_node_envs(self):
        """model.env defaults to TP=2 for multi-node; node files override to 1."""
        model_cfg = parse_env_file(MODEL_ENV)
        monad_cfg = parse_env_file(MONAD_ENV)
        dyad_cfg = parse_env_file(DYAD_ENV)
        assert int(model_cfg["TP_SIZE"]) > int(monad_cfg["TP_SIZE"])
        assert int(model_cfg["TP_SIZE"]) > int(dyad_cfg["TP_SIZE"])

    def test_dyad_has_higher_util_than_nvfp4_gemma_profile(self):
        gemma_cfg = parse_env_file(NVFP4_GEMMA_PROFILE)
        dyad_cfg = parse_env_file(DYAD_ENV)
        assert float(dyad_cfg["GPU_MEM_UTIL"]) > float(
            gemma_cfg["PROFILE_DEFAULT_GPU_MEM_UTIL"]
        )

    def test_dyad_and_nvfp4_gemma_profiles_both_use_full_native_context(self):
        gemma_cfg = parse_env_file(NVFP4_GEMMA_PROFILE)
        dyad_cfg = parse_env_file(DYAD_ENV)
        assert (
            int(dyad_cfg["MAX_MODEL_LEN"])
            == int(gemma_cfg["PROFILE_DEFAULT_MAX_MODEL_LEN"])
            == 262144
        )
