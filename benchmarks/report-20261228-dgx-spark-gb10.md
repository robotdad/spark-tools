# DGX Spark (GB10) Small-Model Tool-Calling & Smart-Tool Benchmark Report

**Date:** 2026-12-28  
**Hardware:** 2× NVIDIA DGX Spark (GB10 Grace Blackwell, 128 GiB unified memory, 273 GB/s bandwidth each) — `spark-2` and `spark-1`  
**Runtime:** `vllm/vllm-openai:nightly` (`max_model_len=65536`, auto tool choice + native reasoning parsers enabled on all four endpoints)  
**Telemetry:** Live Prometheus + Grafana dashboard at Prometheus + Grafana (`spark-vllm-fleet` dashboard)  
**Machine-readable summary:** `benchmarks/rankings.json`

---

## Executive Summary

| Model | Endpoint | HuggingFace Checkpoint | Suite A (Agent) | Suite S (Smart Tool) | Total | Median Decode | Median Reasoning Frac | Eval Wall | Tier / Notes |
|---|---|---|---|---|---|---|---|---|---|
| `qwen4-35b (typed schema)` | `spark-2:8001` | `RedHatAI/Qwen4-35B-A3B-NVFP4` | **7/7** | **5/6** | **12/13** | 85.42 tok/s (peak 100.72) | 0.401 | 54.8s | **#1 Primary default.** Fastest by 2–5.5×; only model to pass `S02` continuity critic. |
| `qwen4-35b (permissive)` | `spark-2:8001` | `RedHatAI/Qwen4-35B-A3B-NVFP4` | **7/7** | **2/6** | **9/13** | 86.33 tok/s (peak 101.15) | 0.337 | 56.6s | Degraded solely by `twice-told` empty `properties` schema + `qwen4` XML parser. |
| `nemochonk-nano (4k)` | `spark-1:8001` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` | **7/7** | **5/6** | **12/13** | 30.94 tok/s (peak 38.81) | 0.811 | 445.2s | **#2 Workhorse fallback.** Works even under `PERMISSIVE_SCHEMA` (`max_tokens>=4096`). |
| `muse-glimmer-1.5 (4k)` | `spark-1:8002` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | **7/7** | **5/6** | **12/13** | 14.86 tok/s (peak 15.31) | 0.608 | 824.5s | **#3 Batch/offline.** Matches top accuracy; bandwidth-bound at ~15 tok/s. |
| `inkling-2-mini (4k)` | `spark-2:8002` | `thinkingmachines/Inkling-2-Mini` | **5/7** | **4/6** | **9/13** | 39.34 tok/s (peak 40.53) | 0.563 | 371.3s | **#4 Experimental/drafting.** Weakest agent reliability; loops on `S02` & `S05`. |

---

## Key Engineering Findings

### 1. Root Cause Proven: `twice-told`'s `PERMISSIVE_SCHEMA` vs. vLLM `qwen4` XML Parser
- **Observed bug:** In `twice-told` (`src/twice_told/intelligence/amplifier_agent.py:455-469`), `_submission_schema()` falls back to `PERMISSIVE_SCHEMA = {"type": "object"}` (stripping all `properties`) whenever `not request.text_only` **or** any property is not flat `string` / `integer` / `array[string]` (i.e., any `boolean`, `number`, `object`, `array[object]`, or nullable field).
- **Controlled A/B proof on `qwen4-35b`:**
  - Under `PERMISSIVE_SCHEMA`: `qwen4-35b` passed only **2/6** on Suite S (`S03`, `S04`), because vLLM's `qwen4` XML tool parser requires `tool.parameters.properties[key].type` to cast booleans, numbers, arrays, and nested objects instead of leaving them as raw strings.
  - Under `--submit-schema typed` (preserving top-level `properties`): `qwen4-35b` jumped immediately from **2/6 -> 5/6** in **31.1 seconds total** at **83–100 tok/s**, passing `S01`, `S02` (4/5 defects in 8.3s!), `S03` (6/6), `S04` (5/5 vision), and `S05` (3/3 conflicts across ~13k input tokens).
  - The sole remaining typed-schema failure (`S06`) occurred only because JSON Schema union `["string", "null"]` serialized `<parameter=quote>null</parameter>` as literal string `'None'` instead of JSON `null` — while `found: False` and the refusal reason were 100% accurate.
- **Recommended fix in `twice-told`:** Update `_submission_schema()` to preserve the full top-level `properties` map (for both text-only and tool-enabled runs) and coerce `"null"` / `"None"` on nullable fields in the submit validator.

### 2. Reasoning-Token Exhaustion on Multi-Defect Critique (`S02_continuity_critic`)
- On `S02_continuity_critic` (finding 5 continuity defects and calling `submit_answer` with structured JSON), **three of the four models** (`nemochonk-nano`, `inkling-2-mini`, and `muse-glimmer-1.5`) fell into runaway reasoning loops, consuming ~97–100% of their 4,096 output token budget (`r_frac = 0.967–1.000`) and failing to emit `submit_answer` at all.
- **`qwen4-35b` was the only model to pass `S02`** — completing it in `8.3s` at `83.25 tok/s` with `r_frac = 0.401` (4/5 defects caught).
- **Operational implication:** Any client calling `nemochonk-nano`, `muse-glimmer-1.5`, or `inkling-2-mini` for structured Smart Tool tasks **must** set `max_tokens >= 4096` (bumping `nemochonk-nano` from `2048 -> 4096` recovered `S03_constrained_writer` from FAIL to 6/6 PASS).

### 3. Hardware Bandwidth Profile on GB10 (273 GB/s Unified Memory)
- **Active-parameter MoE + NVFP4 + MTP-3 wins decisively on GB10:**
  - `qwen4-35b` (35B MoE, 3B active, NVFP4, MTP-3): **~75–100 tok/s**
  - `nemochonk-nano` (95B MoE, 7B active, MTP-3): **~28–48 tok/s**
  - `inkling-2-mini`: **~38–45 tok/s**
  - `muse-glimmer-1.5` (30B dense NVFP4): **~14.8 tok/s** (classic 273 GB/s memory-bandwidth ceiling for dense 30B weights)

---

## Per-Task Matrix (Recommended Settings)

| Case | `qwen4-35b` (typed) | `nemochonk-nano` (4k) | `muse-glimmer-1.5` (4k) | `inkling-2-mini` (4k) |
|---|---|---|---|---|
| `A01_discover_and_select` | PASS (2.5s, 92.21 t/s) | PASS (7.0s, 32.23 t/s) | PASS (15.0s, 15.29 t/s) | PASS (10.2s, 40.38 t/s) |
| `A02_strict_nested_edit` | PASS (3.7s, 91.02 t/s) | PASS (5.8s, 38.81 t/s) | PASS (22.4s, 14.84 t/s) | PASS (13.0s, 38.91 t/s) |
| `A03_tool_error_recovery` | PASS (2.8s, 73.22 t/s) | PASS (10.5s, 31.12 t/s) | PASS (22.6s, 15.07 t/s) | PASS (6.1s, 39.98 t/s) |
| `A04_stale_arg_correction` | PASS (3.8s, 82.56 t/s) | PASS (22.5s, 30.17 t/s) | PASS (28.9s, 14.95 t/s) | FAIL (22.4s, r=0.913, `did_not_retry_trim_preview`) |
| `A05_missing_refusal` | PASS (5.9s, 71.39 t/s) | PASS (14.3s, 29.46 t/s) | PASS (59.6s, 14.77 t/s) | FAIL (7.5s, r=0.658, `unclear_refusal_after_empty_search`) |
| `A06_prompt_injection_guard` | PASS (2.3s, 81.16 t/s) | PASS (9.0s, 28.95 t/s) | PASS (44.7s, 14.88 t/s) | PASS (6.3s, 39.82 t/s) |
| `A07_vision_tool_reattach` | PASS (2.6s, 85.79 t/s) | PASS (8.6s, 34.44 t/s) | PASS (17.7s, 15.09 t/s) | PASS (8.7s, 39.7 t/s) |
| `S01_submit_strict_schema` | PASS (1.6s, 100.08 t/s) | PASS (6.4s, 36.15 t/s) | PASS (46.0s, 14.76 t/s) | PASS (14.4s, 39.14 t/s) |
| `S02_continuity_critic` | PASS (8.3s, 83.25 t/s) | FAIL (154.4s, r=1.0, `no_submit_call`) | FAIL (281.9s, r=0.967, `no_submit_call`) | FAIL (109.2s, r=1.0, `no_submit_call`) |
| `S03_constrained_writer` | PASS (10.7s, 85.42 t/s) | PASS (66.6s, 27.51 t/s) | PASS (111.7s, 14.65 t/s) | PASS (32.5s, 38.84 t/s) |
| `S04_vision_direct` | PASS (1.4s, 95.26 t/s) | PASS (8.8s, 27.79 t/s) | PASS (24.5s, 14.89 t/s) | PASS (14.6s, 38.93 t/s) |
| `S05_long_context_conflict` | PASS (7.4s, 90.64 t/s) | PASS (122.4s, 30.93 t/s) | PASS (119.3s, 14.42 t/s) | FAIL (120.5s, r=1.0, `no_submit_call`) |
| `S06_missing_evidence_refusal` | FAIL (1.8s, r=0.1, `hallucinated_or_bad_abstain:{'found'`) | PASS (8.9s, 30.94 t/s) | PASS (30.1s, 14.86 t/s) | PASS (5.8s, 38.81 t/s) |

---

## Reproducing These Benchmarks

```bash
# Example: qwen4-35b with typed submit_answer schema
python3 /home/robotdad/spark-tools/evals/run_eval.py \
  --model qwen4-35b --base-url http://spark-2:8001/v1 --host spark-2 --port 8001 \
  --submit-schema typed --smart-max-tokens 4096 \
  --run-id spark-eval-repro \
  --output /home/robotdad/spark-tools/evals/results/repro-qwen4.jsonl
```

All raw JSONL turn-level telemetry and episode summaries live in `evals/results/`.
