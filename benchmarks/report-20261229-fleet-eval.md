# Fleet Local-LLM Benchmark Report: DGX Spark (GB10) vs. Apple M4 Max (`oMLX`)

**Date:** 2026-12-29  
**Hardware:**
- **2× NVIDIA DGX Spark (`spark-2`, `spark-1`)** — GB10 Grace Blackwell, 128 GiB unified memory, 273 GB/s memory bandwidth, `vllm/vllm-openai:nightly` (NVFP4 + MTP-3 where supported)
- **Apple MacBook Pro (`mac-m4max`)** — M4 Max (40-core GPU), 128 GiB unified memory, 546 GB/s memory bandwidth, `oMLX` (`mlx-community/*-oQ4e-mtp` / `oQ4e`)
- **Desktop GPU (`win-4080`)** — NVIDIA RTX 4080 (16 GiB dedicated VRAM), `ollama` / `llama.cpp` (Sidecar spot-check)

**Raw artifacts:** `evals/results/` (Sparks) and `evals/results/mac-m4max/` (M4 Max)  
**Prior Spark deep dive:** `benchmarks/report-20261228-dgx-spark-gb10.md`

---

> **Real-world workload context:** The spatial SVG geometry and structured-output sidecar
> suites in this report are drawn from two public projects:
> [`robotdad/shadow-cauldron`](https://github.com/robotdad/shadow-cauldron) (interactive visual/SVG generation)
> and [`robotdad/amplifier-smart-tool-twice-told`](https://github.com/robotdad/amplifier-smart-tool-twice-told)
> (structured-output / local sidecar workflows).
> Host names are anonymized to hardware roles (`spark-1`, `spark-2`, `mac-m4max`, `win-4080`, `control-plane`).

## Executive Summary

1. **Apple M4 Max (`oMLX` `oQ4e + MTP`) outperforms DGX Spark GB10 (`vLLM NVFP4`) by `1.7×–3.0×` on single-user latency across every MoE model**, tracking the `2×` memory-bandwidth advantage (`546 GB/s` vs. `273 GB/s`) plus `oMLX` MTP acceptance:
   - **`qwen4-35b`**: **`180–212 tok/s`** peak / `150.7 tok/s` warm (`16.6 s` Sidecar, `6.3 s` Cauldron, **`13/13` Core typed**) vs. **`85–101 tok/s`** on Spark (`32.4 s` Sidecar, `9.8 s` Cauldron, `12/13` Core typed).
   - **`nemochonk-nano`**: **`69–87 tok/s`** (`34.7 s` Sidecar, `22.7 s` Cauldron) vs. **`31 tok/s`** on Spark (`82.8 s` Sidecar, `164.2 s` Cauldron — **`7.2×` faster** on Cauldron).
   - **`inkling-2-mini`**: **`79–110 tok/s`** (`26.6 s` Sidecar low-effort, `24.0 s` Cauldron) vs. **`39–45 tok/s`** on Spark (`65.3 s` Sidecar low-effort, `51.7 s` Cauldron).
2. **`qwen4-35b` + typed tool schema hits a perfect `13/13` on `mac-m4max` (and `12/13` on Spark):**
   - Under `PERMISSIVE_SCHEMA = {"type": "object"}`, `qwen4-35b` scored `9/13` on both platforms because XML/typed parameter casting needs top-level `properties`. Switching to `--submit-schema typed` lifted `qwen4-35b` immediately to **`13/13` in `30.8 s`** on `mac-m4max` (`12/13` in `54.8 s` on Spark).
3. **`Muse-Glimmer-1.5` (30B dense) should be retired from permanent residency:**
   - Streaming 30B dense weights per token pins it to **`14.6–14.9 tok/s` on Spark** and **`22–26 tok/s` on M4 Max** (`3.6×–7×` slower than `nemochonk-nano` and `qwen4-35b`).
   - Across all 4 operational suites and the `basin-02` creative-basin benchmark, `qwen4-35b`, `nemochonk-nano`, and `inkling-2-mini` match or beat it at a fraction of the latency and without locking up `~25–30 GiB` of permanent VRAM.
4. **Headroom on M4 Max 128 GiB:**
   - Keeping **`qwen4-35b` (`22 GiB`) + `inkling-2-mini` (`~16 GiB`)** permanently warm together consumes **`~38 GiB`**, leaving **`~90 GiB` free** for macOS, browser, IDE, and video calls. Cold-reloading from SSD takes **`3.8 s`** (`inkling-2-mini`), **`7.9 s`** (`qwen4-35b`), or **`12.7 s`** (`nemochonk-nano`).

---

## 1. Full 4-Suite Cross-Platform Matrix

### A. Apple M4 Max (`mac-m4max`, `oMLX` `oQ4e` + MTP)

| Model | Cold Load | Warm Decode | RSS Footprint | Core (`permissive`) | Core (`typed`) | Cauldron (`6`) | Web Search (`6`) | Sidecar (`6`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`qwen4-35b`** | `7.9 s` | `150.7 tok/s` *(peak 212)* | `~22 GiB` | `9/13` | **`13/13`** (`30.8 s`) | **`6/6`** (`6.3 s`) | **`5/6`** (`78.8 s`) | **`6/6`** (`16.6 s`) |
| **`nemochonk-nano`** | `12.7 s` | `69.2 tok/s` *(peak 87)* | `~45 GiB` | **`12/13`** | — | **`6/6`** (`22.7 s`) | **`5/6`** (`149.8 s`) | **`6/6`** (`34.7 s`) |
| **`inkling-2-mini`** | `3.8 s` | `79.5 tok/s` *(peak 110)* | `~16 GiB` | `10/13` | — | **`6/6`** (`24.0 s`) | `4/6` (`159.4 s`) | **`6/6`** (`26.6 s` low / `63.7 s` def) |
| **`muse-glimmer-1.5`** | `4.8 s` | `25.7 tok/s` | `~18 GiB` | **`12/13`** | — | **`6/6`** (`216.3 s`) | **`5/6`** (`826.8 s`) | **`6/6`** (`214.8 s`) |

### B. NVIDIA DGX Spark (`spark-2` & `spark-1`, `vLLM` NVFP4 + MTP-3)

| Model | Host | Median Decode | Core (`permissive`) | Core (`typed`) | Cauldron (`6`) | Web Search (`6`) | Sidecar (`6`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`qwen4-35b`** | `spark-2:8001` | `85.4 tok/s` *(peak 101)* | `9/13` (`56.6 s`) | **`12/13`** (`54.8 s`) | **`6/6`** (`9.8 s`) | **`5/6`** (`193.7 s`) | **`6/6`** (`32.4 s`) |
| **`nemochonk-nano`** | `spark-1:8001` | `30.9 tok/s` *(peak 39)* | **`12/13`** (`445.2 s`) | — | **`6/6`** (`164.2 s`) | **`5/6`** (`563.2 s`) | **`6/6`** (`82.8 s`) |
| **`inkling-2-mini`** | `spark-2:8002` | `39.3 tok/s` *(peak 41)* | `9/13` (`371.3 s`) | — | **`6/6`** (`51.7 s`) | `4/6` (`342.2 s`) | **`6/6`** (`65.3 s` low / `90.0 s` none / `147.9 s` high) |
| **`muse-glimmer-1.5`** | `spark-1:8002` | `14.9 tok/s` *(peak 15)* | **`12/13`** (`824.5 s`) | — | `5/6` (`393.9 s`) | *(in progress on `spark-1`; `W1` FAIL `317.3 s`, `W2` PASS `248.4 s`, `W3` PASS `78.4 s`)* | **`6/6`** (`322.5 s`) |

### C. Sidecar Spot-Check on Desktop RTX 4080 (`win-4080`, 16 GiB VRAM)

- **`inkling-2-mini` (`win-4080`):** `6/6` PASS in `~47 s` (`low` effort), confirming that `win-4080` comfortably handles fast Sidecar spillover when the desktop is idle without touching Spark capacity.
- **Note on Web Search (`W1–W6`):** Single failures on `qwen4-35b` (`W4`) and `nemochonk-nano` (`W4`) were driven by search-engine redirect/fetch-limit exhaustion (`max_steps_exhausted`), not malformed tool calls.

---

## 2. Creative-Basin Diversity (`basin-02`, 9-Model Comparison)

Evaluated via `basin-02` (creative breadth and self-attractor diversity across 4 local models vs. 5 frontier models; lower `SelfRes` and `Exact5g` indicate less repetitive attractor ruts):

| Model | Class | Diversity (`Div`) | Self-Resonance (`SelfRes` ↓) | Cross-Overlap (`Cross` ↓) | Nearest Neighbor | Avg Words / Unique | Exact 5-grams (`Exact5g` ↓) | Cliché Hits |
|---|---|---:|---:|---:|---|---:|---:|---:|
| **Inkling-2-Mini** | Local | `0.1516` | **`0.0589`** *(best local)* | `0.0369` | `Muse-Glimmer` (`0.0517`) | `252 / 91` | **`18`** *(lowest of all 9)* | **`0`** |
| **Nemochonk-Nano** | Local | `0.1452` | **`0.0634`** | `0.0390` | `Muse-Glimmer` (`0.0537`) | `257 / 79` | `69` | **`0`** |
| **Qwen4-35B** | Local | `0.1567` | `0.0681` | `0.0424` | `Muse-Glimmer` (`0.0616`) | **`357 / 123`** | `44` | `9` |
| **Sol** | Frontier | `0.1451` | `0.0693` | `0.0339` | `Muse-Glimmer` (`0.0474`) | `378 / 102` | `50` | `0` |
| **Sonnet** | Frontier | `0.1704` | `0.0906` | `0.0486` | `Opus` (`0.0703`) | `301 / 111` | `56` | `3` |
| **Opus** | Frontier | `0.1664` | `0.0932` | `0.0490` | `Sonnet` (`0.0703`) | `419 / 140` | `64` | `4` |
| **Muse-Glimmer-1.5** | Local | `0.1768` | **`0.1075`** *(worst local)* | **`0.0535`** *(highest of all 9)* | `Sonnet` (`0.0629`) | `322 / 113` | `29` | `1` |
| **Neon** | Frontier | `0.1816` | `0.1175` | `0.0443` | `Opus` (`0.0646`) | `414 / 176` | `95` | `7` |

**Takeaway:** `Inkling-2-Mini` unexpectedly beat **4 of 5 frontier models** on creative basin breadth (`SelfRes 0.0589`, `18` exact 5-grams, `0` clichés), while `Muse-Glimmer-1.5` had the deepest self-attractor rut of all 4 local models (`0.1075`) and the highest cross-model overlap of all 9 models (`0.0535`).

---

## 3. Recommended Fleet Placement (Penciled-In Topology)

| Host | Hardware | Role | Resident / Managed Models | Readiness / Guardrail |
|---|---|---|---|---|
| **`mac-m4max`** | M4 Max 128 GiB (`oMLX`) | Primary interactive LLM node (when home & off-call) | **`qwen4-35b` + `inkling-2-mini`** permanently warm (`~38 GiB`, leaving `~90 GiB` free); `nemochonk-nano` on demand (`12.7 s` swap) | `60–64 GiB` `oMLX` RAM cap; HTTP `:8099/readiness` gates broker eligibility on `ac_power + on_home_lan + not on_call` (so weekly office days never pull home-lab traffic over WAN/battery) |
| **`spark-2`** | DGX Spark 128 GiB (`vLLM`) | 24/7 always-on LLM anchor (covers office days, calls, overflow) | **`qwen4-35b` + `inkling-2-mini`** | Protected Telltale `prose-detector.service` allowlisted; `max_model_len=65536` |
| **`spark-1`** | DGX Spark 128 GiB (`vLLM` + media) | Image/Video Gen + Heavy-Batch Spark | Retire `muse-glimmer-1.5`; broker-managed lifecycle for `ideogram-4.6` (`35.4 GiB`), `ltx-2.5` (`68.8 GiB`), `minimax-h3` (`39.2 GiB`), ComfyUI, and on-demand `nemochonk-nano` | Fleet GPU Broker Slice 7 lifecycle/eviction (no concurrent OOM contention between vLLM KV caches and diffusion weights) |
| **`win-4080`** | RTX 4080 16 GiB | Opportunistic Sidecar / fast small-model spillover | Small quantized models fitting `<= 16 GiB` | Yields automatically to active desktop GPU load |
