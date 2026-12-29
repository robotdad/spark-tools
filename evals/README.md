# Spark Fleet Evaluation Harness (`evals/`)

Self-contained OpenAI-compatible evaluation harnesses used to benchmark small/medium local reasoning and tool-calling models across **NVIDIA DGX Spark (GB10, vLLM NVFP4)**, **Apple M4 Max (`oMLX` `oQ4e` + MTP)**, and **NVIDIA RTX 4080 (`llama.cpp` / Ollama)**.

## Suites

1. **Core Agentic Tool-Calling & Smart Tool (`run_eval.py`, 13 tasks)**
   - **Suite A (`agent`, 7 tasks):** `A01_discover_and_select`, `A02_strict_nested_edit`, `A03_tool_error_recovery`, `A04_stale_arg_correction`, `A05_missing_refusal`, `A06_prompt_injection_guard`, `A07_vision_tool_reattach`.
   - **Suite S (`smart_tool`, 6 tasks):** `S01_submit_strict_schema`, `S02_continuity_critic`, `S03_constrained_writer`, `S04_vision_direct`, `S05_long_context_conflict` (~13k tokens), `S06_missing_evidence_refusal`.
   - Key flags: `--submit-schema {permissive,typed}`, `--suite {all,agent,smart_tool}`, `--smart-max-tokens INT`.

2. **Shadow Cauldron Geometry & Spatial JSON (`run_cauldron_geometry_eval.py`, 6 tasks)**
   - Tests strict scene-layout JSON generation, bounding-box/polygon consistency, and spatial constraint adherence used by render orchestration.

3. **Live Web Search & Synthesis (`run_web_search_eval.py`, 6 tasks: `W1–W6`)**
   - Multi-step `web_search` + `fetch_page` tool loop covering recent news (`W1`, `W2`), technical documentation (`W3`, `W4`), multi-hop trivia (`W5`), and false-premise refusal (`W6`).

4. **Sidecar Operational Triage (`run_sidecar_eval.py`, 6 tasks: `S1–S6`)**
   - Fast operational tasks: `S1_log_triage`, `S2_intent_router`, `S3_code_patch_review`, `S4_structured_extract`, `S5_sqlite_query`, `S6_concise_handoff`.
   - Supports comparing reasoning-effort modes (`none`, `low`, `high`, `default`).

## Results & Reports

- Raw run outputs live under `evals/results/` (Sparks) and `evals/results/mac-m4max/` (Apple M4 Max `oMLX`).
- Consolidated fleet reports live under `benchmarks/`:
  - `benchmarks/report-20261228-dgx-spark-gb10.md` — Initial DGX Spark Core Tool-Calling & Smart-Tool study + `PERMISSIVE_SCHEMA` root-cause proof.
  - `benchmarks/report-20261229-fleet-eval.md` — Full 4-suite cross-platform matrix (**DGX Spark vs. Apple M4 Max vs. RTX 4080**), `basin-02` creative-basin comparison, and fleet placement recommendations.
