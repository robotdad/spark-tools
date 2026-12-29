# DGX Spark Canonical Model Inventory

Live-verified canonical model layout mirrored identically across both DGX Spark peers (`spark-1` and `spark-2`) over the 200Gb/s ConnectX-7 QSFP interconnect (`enp1s0f0np0`).

> **Machine-readable manifest:** Regenerate per host with `bin/spark-sync-models --inventory` (writes `~/models/inventory.json`). Verify byte/mtime parity between peers with `bin/spark-sync-models --check`.

---

## 1. Canonical Image & Video Generation Tree (`~/models/image-gen/`)

Total mirrored footprint: **~178 GiB across 124 files** (`rsync --check` verified at `0` differing items between `spark-1` and `spark-2` on 2026-12-28).

| Suite Directory | Footprint | Symlinked Consumer Path(s) | Key Weights |
| --- | ---: | --- | --- |
| `~/models/image-gen/comfyui/` | **33 GiB** | `~/media/comfyui/models` | `Wan2_2-Animate-14B_fp8_e4m3fn_scaled_KJ.safetensors` (17.1 GiB), `sd_xl_base_1.0_0.9vae.safetensors` (6.5 GiB), `umt5_xxl_fp8_e4m3fn_scaled.safetensors` (6.3 GiB), `WanAnimate_relight_lora_fp16.safetensors` (1.3 GiB), `lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors` (704 MiB), `sam2_hiera_base_plus.safetensors` (308 MiB), `wan_2.1_vae.safetensors` (242 MiB), DWPose annotators (`yolox_l.onnx`, `dw-ll_ucoco_384_bs5.torchscript.pt`) |
| `~/models/image-gen/ideogram-4.6/` | **36 GiB** | `~/experiments/shadow-cauldron/ideogram46/weights` | `text_encoder/model.safetensors` (15.2 GiB), `transformer/diffusion_pytorch_model-00001-of-00002.safetensors` (9.3 GiB), `transformer/diffusion_pytorch_model-00002-of-00002.safetensors` (8.0 GiB), `magic_prompt_lora/adapter_model.safetensors` (1.6 GiB) + `lm_head.safetensors` (1.2 GiB), `vae/diffusion_pytorch_model.safetensors` (160 MiB) |
| `~/models/image-gen/ltx-2.5/` | **69 GiB** | `~/media/ltx-layout/models` (with `~/media/ltx-layout/LTX-2` repo mirrored, 7.3 MiB) | `ltx-2.5-22b-distilled-transformer-bf16.safetensors` (39.1 GiB), `gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` (24.5 GiB), `ltx-2.5-video-vae-bf16.safetensors` (1.4 GiB), `ltx-2.5-video-vae-conv-bf16.safetensors` (1.4 GiB), `ltx-2.5-22b-ic-lora-layout-to-render-1.0.safetensors` (1.2 GiB), `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` (950 MiB), `ltx-2.5-audio-vae-bf16.safetensors` (348 MiB) |
| `~/models/image-gen/minimax-h3/` | **40 GiB** | `~/h3-shadow-dec26/models` (`spark-2` active `shadow-h3` loop uses `loop01/models -> ../models`; pre-staged on `spark-1` for symmetric failover) | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (19.5 GiB), `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (14.6 GiB), `minimax_h3_video_vae_int8_convrot.safetensors` (2.6 GiB), `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` (1.8 GiB), `minimax_h3_audio_vae_fp32.safetensors` (577 MiB), `H3_AnimateDiff_V2_768.safetensors` (90 MiB) |

### Storage & Runtime Hygiene Rules
- **Single canonical store per Spark:** New image/video generation weights belong under `~/models/image-gen/<suite>/`, with app working trees symlinking to it. Per-host app `venv/`, `src/`, `work/`, and `series/` directories remain host-local.
- **Hardlink deduplication:** Where an application pins a local copy of a HuggingFace model (e.g., `prose-detector` pinning `Inkling-2-Mini` on `spark-2`), verify matching SHA-256 and hardlink (`ln`) directly to the read-only HF CAS blob (`0444`) instead of duplicating multi-gigabyte weights.
- **Sync command:** Run `spark-sync-models --push` (or `--pull`) to mirror changes over CX7 200Gb/s while preserving hardlinks (`rsync -aH`).

---

## 2. HuggingFace LLM Cache (`~/.cache/huggingface/hub/`)

Verified complete and mirrored on **both `spark-1` and `spark-2`** (2026-12-28):

| HuggingFace Repo ID | Snapshot Size | Revision | Role / Serving Engine |
| --- | ---: | --- | --- |
| `thinkingmachines/Inkling-2-Mini` | **19 GiB** | `5703cc202c34` | Fast tool-calling small LLM; also hardlink-deduplicated with `prose-detector` on `spark-2` |
| `RedHatAI/Qwen4-35B-A3B-NVFP4` | **42 GiB** | `6d56278d78dc` | Qwen4 35B-A3B MoE (NVFP4) on `vllm/vllm-openai:nightly` |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | **17 GiB** | `10be8b0abc62` | Muse Glimmer 1.5 30B (NVFP4) on `vllm/vllm-openai:muse-glimmer-15` |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` | **1.8 GiB** | `29586efd3008` | DFlash2 speculative decoding drafter paired with Muse Glimmer 1.5 |
| `mistralai/NemoChonk-Nano-95B-A7B-Preview` | **59 GiB** | `001e8a39c5a0` | NemoChonk Nano 95B-A7B MoE on `vllm/vllm-openai:nightly` |
| `sentence-transformers/all-MiniLM-L6-v2` | **88 MiB** | `c9745ed1d9f2` | Local embedding utility |

---

## 3. Pre-Pulled vLLM Docker Images (Both Sparks)

| Image | Image ID | Size | Notes |
| --- | --- | ---: | --- |
| `vllm/vllm-openai:nightly` | `05a866ed22be` | 28.0 GB | Supports `Inkling-2-Mini`, `Qwen4-35B-A3B-NVFP4`, `NemoChonk-Nano-95B-A7B-Preview` |
| `vllm/vllm-openai:muse-glimmer-15` | `de6504e878a6` | 27.4 GB | Custom vLLM build with Muse Glimmer 1.5 + DFlash2 speculative decoding |

---

## 4. Fleet Disk Headroom (Post-Mirror Snapshot, 2026-12-28)

| Host | Root `/` Capacity | Used | Free | Utilization |
| --- | ---: | ---: | ---: | ---: |
| `spark-1` | 3.7 TiB | 1.5 TiB | 2.1 TiB | **41%** |
| `spark-2` | 3.7 TiB | 1.5 TiB | 2.0 TiB | **43%** |
