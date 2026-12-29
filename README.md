# spark-tools

A small collection of scripts I use to poke at NVIDIA DGX Spark nodes.

This includes utilities for running LLM inference on DGX Spark hardware using both [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) (multi-node clusters) and [vLLM](https://github.com/vllm-project/vllm) (single-node inference with multimodal support).

## Layout

```text
spark-tools/
  README.md          # this file

  trtllm/            # TensorRT-LLM cluster helpers (multi-node)
    README.md
    trtllm-container.sh
    trtllm-download.sh
    cluster-download.sh
    trtllm-model-status.sh
    trtllm-serve.sh
    trtllm-validate.sh
    trtllm-bench.sh
    trtllm-stop.sh

  vllm/              # vLLM single-node helpers (multimodal/vision)
    README.md
    vllm-serve.sh
    vllm-stop.sh
    vllm-validate.sh
    vllm-test.py
```

## Tool Selection Guide

### Use TensorRT-LLM (`trtllm/`) when:
- Running **multi-node** inference (tensor parallelism across 2+ DGX Sparks)
- Need absolute minimum latency for production workloads
- Working with very large models (200B+ parameters)
- Have existing TensorRT-LLM setup/infrastructure

### Use vLLM (`vllm/`) when:
- Running **single-node** inference
- Need **multimodal/vision** capabilities (image analysis)
- Want OpenAI-compatible API out of the box
- Need to experiment with different models quickly
- Prefer higher throughput over absolute minimum latency

## Quick Start Examples

### vLLM (Vision Model)
```bash
export PATH="$HOME/spark-tools/vllm:$PATH"
docker pull nvcr.io/nvidia/vllm:25.09-py3
vllm-serve.sh
vllm-validate.sh
vllm-test.py photo.jpg
```

### TensorRT-LLM (Multi-Node)
```bash
export PATH="$HOME/spark-tools/trtllm:$PATH"
export HF_TOKEN=hf_...
trtllm-new-model.sh nvidia/Qwen3-235B-A22B-FP4 8355 2
trtllm-model-status.sh nvidia/Qwen3-235B-A22B-FP4
trtllm-serve.sh nvidia/Qwen3-235B-A22B-FP4 8355 2
```

## TensorRT-LLM Setup (Multi-Node)

These scripts are written around a two-node DGX Spark setup, but are configurable:

- Two Spark nodes:
  - **Primary node** (Swarm manager) – defaults to the local hostname
  - **Secondary node** (Swarm worker) – defaults to `dyad`

- Hostnames:
  - By default, the scripts assume:
    - `PRIMARY_HOST = $(hostname)`
    - `SECONDARY_HOST = dyad`
  - You can override this via environment variables:
    - `export SPARK_PRIMARY_HOST=<your-primary-host>`
    - `export SPARK_SECONDARY_HOST=<your-secondary-host>`

- Layout on each node:
  - Scripts live in: `~/spark-tools/trtllm`
  - (Recommended) add to your PATH on **both** nodes:
    - `export PATH="$HOME/spark-tools/trtllm:$PATH"`

- Docker / Swarm expectations:
  - Docker Swarm configured with a TRT-LLM multinode stack:
    - Stack name: `trtllm-multinode`
    - Service name: `trtllm`
  - The TRT-LLM service is the one running the container we exec into.

- Connectivity:
  - Passwordless SSH from **primary → secondary** is required
    - e.g. from `$SPARK_PRIMARY_HOST` you can run:
      - `ssh $SPARK_SECONDARY_HOST hostname`

- Hugging Face auth:
  - `HF_TOKEN` must be exported in your shell on **both** nodes:
    - `export HF_TOKEN=hf_...`
  - The download scripts pass this into the TRT-LLM container.

If your topology is different (more nodes, different hostnames, different stack name), you can still use these scripts as a starting point — just update the host env vars, stack name, and paths to match your environment.

## Documentation

For detailed documentation on each tool:

- **TensorRT-LLM**: See [`trtllm/README.md`](trtllm/README.md)
- **vLLM**: See [`vllm/README.md`](vllm/README.md)

## Split node operations

In split topology, `spark-tools` is the operator control plane for either
configured hostname. The canonical service is `spark-vllm-standalone`.

```bash
spark-set-model nvidia/Qwen3-14B-FP4 --node monad --ctx 131072
spark-set-model Qwen/Qwen3.6-35B-A3B-FP8 --node dyad --served qwen36
spark-serve --node dyad
spark-check --node dyad --json
spark-stop --node monad
```

`spark-set-model --node` validates topology, profile, and the target cache
before writing. It creates a sortable backup/manifest, atomically replaces the
target's durable `node.env.<host>` and active `node.env`, and restarts only the
target. Use the printed command to roll back:

```bash
spark-set-model --rollback 20260804T120000Z-dyad-1234 --node dyad
```

Commands without `--node` retain their existing whole-topology behavior.

## Model downloads

`spark-download` is a blocking foreground operation. It returns success only
after every target has a complete, validated Hugging Face cache, and propagates
an `hf download` failure directly:

```bash
spark-download nvidia/Gemma-4-26B-A4B-NVFP4 --node monad
spark-download --status nvidia/Gemma-4-26B-A4B-NVFP4 --node monad --json
```

`--status` is read-only and reports only `COMPLETE`, `INCOMPLETE`, or
`NOT_FOUND`. Local downloads inherit the caller's Hugging Face environment.
Remote downloads use the remote host's existing Hugging Face authentication;
authenticate on that host before requesting a gated model.

The recommended monad full-context Gemma profile is the official public
Blackwell checkpoint `nvidia/Gemma-4-26B-A4B-NVFP4`. Its 17.50 GiB NVFP4
weights use `GPU_MEM_UTIL=0.44`, `--max-num-seqs 2`, and
`--compilation-config.cudagraph_mode NONE` to target the native 256K context
without CUDA graph capture while retaining normal `torch.compile`. The 0.44
trial provided 281,328 KV tokens, so full context fits; earlier 0.50 and 0.44
trials instead exposed repeatable graph-capture NVIDIA allocation failures.
This graph-only workaround remains unvalidated until it passes the documented
acceptance gates. The 49 GB BF16
`google/gemma-4-26B-A4B-it` trial exhausted host headroom at 0.70 and is not
recommended for this monad role. See
[`docs/MODEL-NOTES.md`](docs/MODEL-NOTES.md) for details.

## Fleet GPU Broker & Model Mirroring

- **`gpu_broker/`** — Pure Python stdlib fleet GPU coordination broker (Slices 1–5): peer-symmetric DGX Spark (`monad`/`dyad`) + Windows NVIDIA (`ducasse`) + zero-SSH macOS (`machen`) placement scheduling, WAL SQLite reservation ledger, live read-only telemetry adapters, host-scoped In Frame backfill coordination & preemption controller, and least-privilege MCP stdio entrypoints. See [`gpu_broker/README.md`](gpu_broker/README.md).
- **`bin/spark-sync-models`** — Mirrors canonical `~/models/image-gen/` (and optionally `~/.cache/huggingface/hub/`) across Sparks over the 200Gb/s ConnectX-7 QSFP link (`--check`, `--push`, `--pull`) and emits a live-verified `~/models/inventory.json` (`--inventory`).
- **`docs/model-inventory.md`** — Canonical fleet inventory of mirrored image/video generation weights, HuggingFace LLM caches, pre-pulled vLLM Docker images, and consumer symlink bindings.
