# spark-tools

A reference toolkit, evaluation suite, GPU fleet broker, and telemetry stack for running local AI workloads across **NVIDIA DGX Spark (GB10)** nodes alongside heterogeneous workstation hardware (Apple Silicon M4 Max + discrete-GPU desktops).

> **Note on evolution:** This repository began as a small collection of vLLM and TensorRT-LLM helper scripts for a two-node DGX Spark setup. Over time it evolved into a broader home-lab inference fleet reference — covering multi-suite model evaluations, memory-aware workload co-residency and preemption, zero-SSH macOS readiness gating, and unified LLM + image/video memory telemetry. It is kept public primarily as working material that other people (and their agents) can study and adapt when building their own bespoke local-AI fleet.

## Real-World Workload Context

Several of the evaluation suites and placement decisions in this repo were built directly around real downstream workloads from two public repositories:

- **[`robotdad/shadow-cauldron`](https://github.com/robotdad/shadow-cauldron)** — Visual / SVG spatial geometry generation and image-generation workflows (basis for `evals/run_cauldron_geometry_eval.py` and the `basin-02` creative comparisons).
- **[`robotdad/amplifier-smart-tool-twice-told`](https://github.com/robotdad/amplifier-smart-tool-twice-told)** — Structured-output and local sidecar agent workflows (basis for `evals/run_sidecar_eval.py` and tool-calling / schema adherence checks).

## Repository Layout

```text
spark-tools/
  README.md          # this file
  benchmarks/        # consolidated fleet benchmark reports & rankings (Spark GB10 vs M4 Max vs RTX 4080)
  evals/             # reproducible eval harnesses (core tool-calling, spatial SVG geometry, web search, sidecar) + results
  gpu_broker/        # stdlib-only Fleet GPU Broker (leases, telemetry adapters, preemption, co-residency planning, MCP)
  telemetry/         # stdlib-only Prometheus exporters for Spark GB10 + zero-SSH macOS/desktop LLM & image/video memory
  vllm/              # single-node vLLM container helpers
  trtllm/            # multi-node TensorRT-LLM cluster helpers
  proxy/             # lightweight OpenAI-compatible routing proxy
  profiles/          # per-model serving profiles
  bin/ & config/     # legacy node lifecycle scripts & example env templates
```

## Anonymized Fleet Conventions

Going forward, benchmark reports, eval artifacts, documentation, and telemetry templates use generic hardware-role names instead of private hostnames or tailnet addresses:

| Role Label | Hardware Class | Typical Role |
|---|---|---|
| `spark-1` | NVIDIA DGX Spark (GB10, 128 GiB unified) | Image/video diffusion (`ideogram-4.6`, `ltx-2.5`, `minimax-h3`, ComfyUI) + heavy batch / burst LLM |
| `spark-2` | NVIDIA DGX Spark (GB10, 128 GiB unified) | 24/7 always-on local LLM serving (`vLLM`) |
| `mac-m4max` | Apple M4 Max (128 GiB unified, `oMLX`) | Fast interactive LLM serving when docked on AC + home LAN (`60–64 GiB` MLX ceiling) |
| `win-4080` | Windows Desktop (RTX 4080 16 GiB) | Local workstation / Ollama spillover when idle |
| `control-plane` | Raspberry Pi 4 (always-on) | Prometheus, Grafana, Frontdoor reverse proxy, agent host |

*(Legacy scripts under `bin/` and older `gpu_broker/` fixtures may still carry original default host labels; override them via environment variables such as `SPARK_PRIMARY_HOST`, `SPARK_SECONDARY_HOST`, `MAC_READINESS_URL`, and `EXPORTER_HOST_LABEL`.)*

## Highlights to Explore

- **DGX Spark GB10 vs. Apple M4 Max vs. RTX 4080 Report:** [`benchmarks/report-20261229-fleet-eval.md`](benchmarks/report-20261229-fleet-eval.md) — Complete 4-model × 4-suite matrix covering core tool-calling, `shadow-cauldron` spatial geometry, live web search, and `twice-told` sidecar tasks, plus `oMLX` headroom and unified-memory bandwidth takeaways.
- **Eval Harnesses:** [`evals/README.md`](evals/README.md) — Run any suite against an OpenAI-compatible vLLM, oMLX, or Ollama endpoint.
- **Fleet GPU Broker:** [`gpu_broker/README.md`](gpu_broker/README.md) — Lease ledger, fail-closed host telemetry adapters (including zero-SSH macOS HTTP readiness), co-residency modeling, and MCP tools (`72` unit tests).
- **LLM + Image/Video Memory Telemetry:** [`telemetry/README.md`](telemetry/README.md) — Track exact active LLM, image, and video models alongside live RSS/VRAM, peak memory, and completed render receipts in Prometheus/Grafana.

## Quick Start

### Run the Broker Test Suite
```bash
pytest gpu_broker/tests
```

### Run an Eval Against Any OpenAI-Compatible Endpoint
```bash
python3 evals/run_eval.py --base-url http://127.0.0.1:8001/v1 --model qwen4-35b
python3 evals/run_sidecar_eval.py --target custom --label "my-node" --base-url http://127.0.0.1:8001/v1 --model inkling-2-mini
```

### Single-Node vLLM Serving
```bash
export PATH="$HOME/spark-tools/vllm:$PATH"
vllm-serve.sh
vllm-validate.sh
```
