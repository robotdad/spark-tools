# Image Generation Comparison — `spark-1` (`ideogram-4.6`) vs `mac-m4max` (`qwen-image-lightning-8step`)

**Date:** 2026-12-29  
**Resolution:** `1024x1024` (bf16, 2 sequential runs: `seed=42` and `seed=43`)  
**Prompt:** Modern concrete-wall studio desk with a brushed aluminum workstation, matte-black compact DGX compute cube, warm sunlight, ceramic coffee mug, and a framed minimalist poster reading `SPARK FLEET 2026` (tests typography accuracy, hardware material fidelity, and lighting).

## Summary Comparison

| Metric | `spark-1` (GB10 128 GiB) — `ideogram-4.6` (`V4_6_TURBO_12`) | `mac-m4max` (M4 Max 128 GiB, MPS) — `qwen-image-lightning-8step` |
|---|---|---|
| **Precision / Steps** | bf16 / 12 steps | bf16 / 8 steps |
| **Cold Model Load** | `180.14 s` | **`46.24 s`** (~3.9× faster) |
| **Run 1 (`seed=42`)** | **`26.28 s`** | `46.41 s` |
| **Run 2 (`seed=43`)** | **`24.81 s`** | `44.58 s` |
| **Total Wall Time (load + 2 images)** | `231.83 s` | **`137.36 s`** |
| **Peak Accelerator Memory** | **`38.32 GiB`** CUDA reserved (`35.65 GiB` alloc) | `62.53 GiB` MPS driver (`54.01 GiB` alloc) |
| **Visual / Typography Result** | Exact `SPARK FLEET 2026` + `DGX`; photorealistic concrete, wood grain, and natural daylight | Exact `SPARK FLEET 2026` + `DGX`; bold Swiss poster layout, punchy studio lighting, minor hardware lens quirk |

## Operational Takeaways

1. **Cold single-shot vs. warm batch crossover:**
   - For a **1-off cold render**, `mac-m4max` finishes first (`~92.7 s` total vs. `~206.4 s` on `spark-1`) because M4 Max unified memory loads `qwen-image-lightning-8step` in `46.2 s` vs. `180.1 s` for `ideogram-4.6` on GB10.
   - Once **warm** (or for batches of **≥ 8 images**), `spark-1` wins decisively: **`~25 s/image`** vs. **`~45 s/image`** (~1.8× faster per image) at **`~24 GiB` lower memory footprint** (`38.3 GiB` vs. `62.5 GiB`), leaving ~87 GiB of headroom on a 128 GiB Spark.
2. **Co-existence with `oMLX` on `mac-m4max`:**
   - Because `qwen-image-lightning-8step` bf16 peaks at `62.5 GiB` MPS driver memory, running it on a 128 GiB Mac Studio alongside warm `oMLX` LLMs (`~66 GiB` free headroom) sits right near the memory ceiling—so a 4-bit/8-bit quantized variant or explicit `oMLX` pressure-gating via `/readiness` is recommended before enabling automated Mac image-gen routing.
3. **Telemetry verification:**
   - `spark-1`'s `fleet-telemetry-exporter` + `fleet-media-record` recorded live GPU/RSS attribution during the run and persisted durable completion receipts (`fleet_media_jobs_total`, `fleet_media_last_duration_seconds`, `fleet_media_last_peak_memory_bytes` = `41145786695` B / `38.32 GiB`) to Prometheus/Grafana after the process exited and freed unified memory.
