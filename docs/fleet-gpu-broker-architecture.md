# Fleet GPU Broker & Capability Coordinator Architecture

This document records the locked-in architecture for `robotdad/spark-tools/gpu_broker/`, coordinating local GPU workloads across **`spark-1`**, **`spark-2`**, **`win-4080`**, and **`mac-m4max`** from a lightweight control plane (hosted on **`control-plane`**).

## Core Principles

1. **Pure Control Plane — Zero Proxy in the Local Data Path**
   - Applications and agents ask the broker *where* to run or connect for a logical capability (for example, `llm:tools-fast`, `llm:reasoning`, `image:ltx-2.5`).
   - For local fleet workloads, the broker returns `{mode: "direct", host_id, base_url, model_id}` and callers talk directly to the GPU host over LAN/Tailscale.
   - Primary operational goal: stop idle image/video-generation models from squatting on unified GPU memory and automatically unload or move them when higher-priority work needs capacity.

2. **On-Demand Lifecycle With First-Class Operator Overrides**
   - Ordinary calls reuse warm endpoints first, co-reside where empirical budgets fit, or evict idle / lower-priority residents cleanly.
   - Operator overrides (`P0`) let the owner explicitly reserve a host (or a memory slice) — e.g. *"reserve `spark-1` for training prep"* — blocking new placements, evicting lower-priority residents, and migrating any `P0.5` Always-Available Baseline to a healthy peer before draining.

3. **Empirical Co-Residency Profiles (Measure, Don't Guess)**
   - Each GB10 Spark provides `~121.7 GiB` usable unified RAM with `~5.3–5.5 GiB` idle OS + resident daemon baseline; reserving **`16 GiB`** for OS/kernel/driver headroom leaves **`~105.7 GiB` schedulable per Spark**.
   - Instead of hardcoding exclusivity from on-disk checkpoint sizes, `gpu_broker/coresidency.py` records real per-run samples (`idle_gib`, `peak_gib`, `startup_seconds`, `tokens_per_sec`) in WAL SQLite (`workload_profiles` + `workload_samples`) and schedules against observed `max(peak, p95)` budgets.

4. **Priority & Eviction Lattice**
   | Tier | Numeric | Workloads | Preemption / Migration Rule |
   |---|---:|---|---|
   | **`P0` Protected** | `0` | Active training/checkpoints, operator overrides, host-pinned critical daemons (`prose-detector`) | Never auto-evicted |
   | **`P0.5` Baseline** | `5` | Always-Available local default LLM(s) relied on by home/lab apps | Never auto-evicted by ordinary traffic; **live-migrated** to healthy peer before `P0` host drain |
   | **`P1` Interactive** | `10` | Live chat/agent LLM calls, interactive Shadow Cauldron renders | Evicts idle residents, `P2`, and `P3` |
   | **`P2` Batch** | `20` | Batch image/video generation queues, offline evals | Yields to `P0`/`P1`; co-resides opportunistically when memory fits |
   | **`P3` Backfill** | `30` | In Frame workers (`spark-2` / `spark-1`), idle-harvest jobs | Yields immediately to `P0`–`P2` |

5. **Heterogeneous Fleet Reach**
   - **`spark-1` & `spark-2` (DGX Spark GB10, 128 GB unified):** Peer-symmetric model mirrors (`~/models/image-gen/` and `~/.cache/huggingface/hub/`), `~105.7 GiB` schedulable each.
   - **`win-4080` (Windows, RTX 4080 16 GiB):** First-class placement target for small LLMs, embeddings, and light tasks; desktop-session aware (`desktop_busy` steers `P2`/`P3` away automatically).
   - **`mac-m4max` (macOS Apple Silicon / MLX):** Zero-SSH contract preserved — reports live free unified memory and loaded MLX/Ollama runtimes via a lightweight push-heartbeat / readiness payload (see `docs/macos-extension-plan.md`).

## App Integration & Central Managed Hosted Tier

Once model evaluations select the default local model(s) for routine `LLM + tools + search` workflows:

1. **Standard App Discovery Pattern:** Home and lab apps stop hardcoding `http://spark-1:8000` or `http://spark-2:8000` and resolve logical capabilities through the broker (`resolve_capability`):
   - `mode: "direct"` → connect directly to `base_url` on the winning LAN host.
   - `mode: "managed_hosted"` → connect to the central managed hosted gateway using the app's **scoped token reference** (used for explicit hosted capabilities such as `llm:frontier` / `search:web`, or automatic overflow when all local GPUs are locked in `P0` training).
2. **Central Credential Hygiene (Planned Slice 8/9):**
   - Master cloud provider API keys (Anthropic, OpenAI, Google, Search APIs) live in **one** central managed credential/gateway service (on `control-plane` or `nas-1`) rather than sprawling across `.env` files on every host.
   - Individual apps receive scoped, revocable per-app tokens with basic per-app spend and rate accounting.

## Operational Performance Note (GB10 Sparks)

When launching vLLM containers on `spark-1` and `spark-2`, bind-mounting a persistent FlashInfer/Inductor cache directory (`~/.cache/flashinfer` and `~/.cache/vllm`) alongside `~/.cache/huggingface` eliminates multi-minute first-use JIT kernel compilation on container restarts.

### Empirical GB10 Unified-Memory Operational Findings (2026-12-28)

1. **Pre-Launch Page-Cache Reclaim (`flush_model_page_cache`):** Loading large checkpoints populates `35–55 GiB` of Linux file page cache (`buff/cache`), which can cause a co-resident second CUDA container to fail `cuDevicePrimaryCtxRetain` with `CUDA_ERROR_OUT_OF_MEMORY` even while `MemAvailable` exceeds `40–55 GiB`. Calling unprivileged `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` across `~/.cache/huggingface/hub` and `~/models/image-gen` moves clean file cache back to `MemFree` in under one second with zero `sudo`, unlocking multi-model co-residency.
2. **Accurate GB10 Memory Accounting (Never Trust `docker stats` Alone):** On GB10 unified memory, pure-CUDA allocations (model weights + KV cache) are invisible to Docker cgroup RSS (`docker stats` reported `14.2 GiB` for `NemoChonk-Nano-95B` while actual host unified memory rose `+74.4 GiB` and `nvidia-smi` reported `71.1 GiB`). Always track host-level `MemTotal - MemAvailable` delta alongside `nvidia-smi --query-compute-apps=pid,process_name,used_memory`.

## CLI Quick Reference (`gpu_broker/bin/fleet-broker`)

```bash
# Record an observed empirical sample for a model on a host
./gpu_broker/bin/fleet-broker record-sample \
  --workload qwen4-35b --host spark-2 --idle-gib 52.0 --peak-gib 58.4 --startup-s 140 --tps 48.2

# Inspect all empirical profiles
./gpu_broker/bin/fleet-broker profiles

# Create / inspect / release a P0 operator reservation
./gpu_broker/bin/fleet-broker reserve --host spark-1 --reason "prep for training" --owner marc
./gpu_broker/bin/fleet-broker overrides
./gpu_broker/bin/fleet-broker release-override --id ov-xxxxxxxxxxxx
```
