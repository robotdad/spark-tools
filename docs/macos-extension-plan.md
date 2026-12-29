# Spark-Tools macOS Extension Plan

## Goal

Extend spark-tools to support local model hosting on macOS Apple Silicon (128GB MacBook target), covering LLMs, TTS, and image generation — using the same CLI UX (`spark-serve`, `spark-stop`, `spark-status`) with new backends.

## Architecture

### Current Two-Axis Dispatch

```
mode ∈ {swarm, ray}  ×  engine ∈ {trtllm, vllm}
```

### Extended Two-Axis Dispatch

```
mode ∈ {swarm, ray, local}  ×  engine ∈ {trtllm, vllm, ollama, mlx, comfyui}
```

`local` mode = single machine, no Docker, no SSH, no multi-node orchestration.

### Constraint Matrix

|           | trtllm | vllm | ollama | mlx | comfyui |
|-----------|--------|------|--------|-----|---------|
| **swarm** | Yes    | Yes  | No     | No  | No      |
| **ray**   | No     | Yes  | No     | No  | No      |
| **local** | No     | No   | Yes    | Yes | Yes     |

### Port Allocation

All LLM engines expose OpenAI-compatible APIs. Standard port assignments:

```
Port 11434 -> Ollama    -> LLMs (general, coding, reasoning)
Port 8080  -> MLX       -> LLMs (max Apple Silicon perf, fine-tuning)
Port 8100  -> mlx-audio -> TTS (Kokoro, CSM, Dia, voice cloning)
Port 8188  -> ComfyUI   -> Image generation (Flux, SDXL, ControlNet)
```

---

## New Directory Structure

```
spark-tools/
├── bin/                          # Existing CLIs — no new scripts needed
├── lib/
│   ├── spark-common.sh           # UPDATED: platform detection, new engines
│   └── spark-platform.sh         # NEW: platform-specific helpers
├── backends/
│   ├── swarm/                    # Unchanged
│   ├── ray/                      # Unchanged
│   └── local/                    # NEW
│       ├── serve.sh              # Dispatches to engine (ollama/mlx/comfyui)
│       ├── stop.sh
│       └── status.sh
├── config/
│   ├── cluster.env.example       # Unchanged (Linux cluster config)
│   ├── local.env.example         # NEW: macOS / local-mode config
│   └── model.env.example         # UPDATED: MLX-specific vars added
├── ollama/                       # NEW: Ollama engine scripts
│   ├── ollama-serve.sh
│   ├── ollama-stop.sh
│   └── ollama-validate.sh
├── mlx/                          # NEW: MLX engine scripts
│   ├── mlx-serve.sh
│   ├── mlx-stop.sh
│   ├── mlx-validate.sh
│   └── mlx-download.sh
├── comfyui/                      # NEW: ComfyUI engine scripts
│   ├── comfyui-serve.sh
│   ├── comfyui-stop.sh
│   └── comfyui-validate.sh
├── tts/                          # NEW: TTS serving (companion service)
│   ├── tts-serve.sh
│   ├── tts-stop.sh
│   └── tts-validate.sh
├── launchd/                      # NEW: macOS service templates
│   ├── com.spark.ollama.plist.template
│   ├── com.spark.mlx.plist.template
│   └── com.spark.comfyui.plist.template
├── trtllm/                       # Unchanged
├── vllm/                         # Unchanged
├── systemd/                      # Unchanged
└── proxy/                        # Unchanged
```

---

## Changes to Existing Code

### 1. `lib/spark-common.sh`

**Platform detection** (new, called early):

```bash
spark_detect_platform() {
    case "$(uname -s)" in
        Darwin) SPARK_PLATFORM="macos" ;;
        Linux)  SPARK_PLATFORM="linux" ;;
        *)      SPARK_PLATFORM="unknown" ;;
    esac
    export SPARK_PLATFORM
}
```

**Updated `spark_validate_mode()`** — expand allowed mode/engine combinations:

```bash
spark_validate_mode() {
    case "$SPARK_MODE" in
        swarm|ray|local) ;;
        *) spark_die "Invalid mode: $SPARK_MODE (expected: swarm, ray, local)" ;;
    esac
    case "$SPARK_ENGINE" in
        trtllm|vllm|ollama|mlx|comfyui) ;;
        *) spark_die "Invalid engine: $SPARK_ENGINE" ;;
    esac
    # Constraint enforcement
    if [[ "$SPARK_MODE" == "ray" && "$SPARK_ENGINE" == "trtllm" ]]; then
        spark_die "ray + trtllm not supported"
    fi
    if [[ "$SPARK_MODE" == "local" && "$SPARK_ENGINE" =~ ^(trtllm|vllm)$ ]]; then
        spark_die "local mode requires engine: ollama, mlx, or comfyui"
    fi
    if [[ "$SPARK_MODE" != "local" && "$SPARK_ENGINE" =~ ^(ollama|mlx|comfyui)$ ]]; then
        spark_die "$SPARK_ENGINE only works with local mode"
    fi
}
```

**Updated `spark_effective_port()`**:

```bash
spark_effective_port() {
    case "$SPARK_ENGINE" in
        trtllm)  echo "${TRTLLM_PORT:-8355}" ;;
        vllm)    echo "${SPARK_PORT:-8000}" ;;
        ollama)  echo "${OLLAMA_PORT:-11434}" ;;
        mlx)     echo "${MLX_PORT:-8080}" ;;
        comfyui) echo "${COMFYUI_PORT:-8188}" ;;
    esac
}
```

**Updated `spark_load_config()`** — source `local.env` when mode is `local`:

```bash
spark_load_config() {
    local config_dir="${SPARK_CONFIG_DIR:-$HOME/.config/spark-tools}"
    # Source cluster or local env based on mode
    if [[ -f "$config_dir/local.env" ]] && grep -q 'SPARK_MODE=local' "$config_dir/local.env" 2>/dev/null; then
        source "$config_dir/local.env"
    elif [[ -f "$config_dir/cluster.env" ]]; then
        source "$config_dir/cluster.env"
    fi
    [[ -f "$config_dir/model.env" ]] && source "$config_dir/model.env"
    # ... defaults and exports
}
```

### 2. `lib/spark-platform.sh` (NEW)

Platform-safe replacements for Linux-only commands used throughout:

```bash
spark_gpu_info() {
    case "$SPARK_PLATFORM" in
        linux)  nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader ;;
        macos)  system_profiler SPDisplaysDataType 2>/dev/null | grep -E "Chipset|VRAM|Metal" ;;
    esac
}

spark_memory_info() {
    case "$SPARK_PLATFORM" in
        linux)  free -h ;;
        macos)  echo "Unified Memory: $(( $(sysctl -n hw.memsize) / 1073741824 )) GB" ;;
    esac
}

spark_local_ip() {
    case "$SPARK_PLATFORM" in
        linux)  hostname -I | awk '{print $1}' ;;
        macos)  ipconfig getifaddr en0 2>/dev/null || echo "127.0.0.1" ;;
    esac
}

spark_install_service() {
    case "$SPARK_PLATFORM" in
        linux)  # existing systemd template substitution + systemctl enable
                ;;
        macos)  # launchd plist template substitution + launchctl load
                ;;
    esac
}
```

### 3. `bin/spark-init`

Add macOS path: skip QSFP detection, skip secondary host discovery, auto-default to `local` mode, detect installed engines (ollama, python3/mlx, ComfyUI).

### 4. `bin/spark-mode`

Add `local`, `ollama`, `mlx`, `comfyui` to the case parser. On macOS, auto-reject `swarm`/`ray` with a message.

---

## New Engine: Ollama

**Purpose**: Easiest LLM serving path. Ollama is a daemon with built-in model management and OpenAI-compatible API.

### `ollama/ollama-serve.sh`

```bash
#!/usr/bin/env bash
source "$(dirname "$0")/../lib/spark-common.sh"
spark_load_config

# Ensure Ollama is running
if ! pgrep -x ollama > /dev/null; then
    ollama serve &
    sleep 2
fi

# Pull model if not already present
ollama show "$MODEL_NAME" &>/dev/null || {
    spark_info "Pulling model: $MODEL_NAME"
    ollama pull "$MODEL_NAME"
}

# Pre-load into memory (keep_alive=-1 means don't unload)
spark_info "Loading $MODEL_NAME into memory..."
curl -s http://localhost:${OLLAMA_PORT:-11434}/api/generate \
    -d "{\"model\": \"$MODEL_NAME\", \"prompt\": \"\", \"keep_alive\": -1}" > /dev/null

spark_info "Ollama serving $MODEL_NAME on port ${OLLAMA_PORT:-11434}"
spark_info "OpenAI-compatible API: http://localhost:${OLLAMA_PORT:-11434}/v1/"
```

### `ollama/ollama-stop.sh`

```bash
#!/usr/bin/env bash
source "$(dirname "$0")/../lib/spark-common.sh"
spark_load_config

# Unload all models
for model in $(ollama ps 2>/dev/null | tail -n +2 | awk '{print $1}'); do
    curl -s http://localhost:${OLLAMA_PORT:-11434}/api/generate \
        -d "{\"model\": \"$model\", \"keep_alive\": 0}" > /dev/null
    spark_info "Unloaded $model"
done
spark_info "All models unloaded (Ollama daemon still running)"
```

### `ollama/ollama-validate.sh`

```bash
#!/usr/bin/env bash
source "$(dirname "$0")/../lib/spark-common.sh"
spark_load_config

PORT="${OLLAMA_PORT:-11434}"
PASS=0; FAIL=0

# 1. Daemon running
if pgrep -x ollama > /dev/null; then
    spark_info "PASS: Ollama daemon running"
    ((PASS++))
else
    spark_error "FAIL: Ollama daemon not running"
    ((FAIL++))
fi

# 2. API responsive
if curl -sf "http://localhost:$PORT/api/tags" > /dev/null 2>&1; then
    spark_info "PASS: API endpoint responsive"
    ((PASS++))
else
    spark_error "FAIL: API endpoint not responding on port $PORT"
    ((FAIL++))
fi

# 3. Model loaded
if ollama ps 2>/dev/null | grep -q "$MODEL_NAME"; then
    spark_info "PASS: Model $MODEL_NAME loaded"
    ((PASS++))
else
    spark_warn "WARN: Model $MODEL_NAME not currently loaded"
fi

# 4. Inference test
RESPONSE=$(curl -sf "http://localhost:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\": \"$MODEL_NAME\", \"messages\": [{\"role\": \"user\", \"content\": \"Say OK\"}], \"max_tokens\": 5}" 2>/dev/null)
if echo "$RESPONSE" | grep -q "choices"; then
    spark_info "PASS: Inference working"
    ((PASS++))
else
    spark_error "FAIL: Inference failed"
    ((FAIL++))
fi

echo "---"
echo "Results: $PASS passed, $FAIL failed"
```

### Recommended Ollama Models for 128GB

| Role | Model | Disk Size | Speed (M4 Max) | Notes |
|------|-------|-----------|-----------------|-------|
| **Daily driver** | `llama3.3:70b-instruct-q4_K_M` | 43GB | ~12-15 tok/s | Best all-around open model |
| **Coding** | `qwen2.5-coder:32b-instruct-q8_0` | 35GB | ~20+ tok/s | Matches GPT-4o on code repair |
| **Reasoning** | `qwen3:32b` | 20GB | ~25 tok/s | Hybrid think/non-think modes |
| **Fast** | `qwen3:8b` | 5GB | ~60 tok/s | Excellent quality for size |
| **Maximum** | `command-a:104b-q4_K_M` | 62GB | ~6.5 tok/s | Biggest practical dense model |
| **Embeddings** | `nomic-embed-text` | 274MB | instant | For RAG pipelines |

### Ollama Environment Tuning for 128GB

```bash
OLLAMA_MAX_LOADED_MODELS=3       # Keep 3 models hot simultaneously
OLLAMA_NUM_PARALLEL=4             # Handle 4 concurrent requests
OLLAMA_KEEP_ALIVE=-1              # Never auto-unload models
OLLAMA_FLASH_ATTENTION=1          # Enable flash attention
```

### GGUF Quantization Guide for Apple Silicon

| Quant | Bits | Size (70B) | Quality | Speed | Sweet Spot |
|-------|------|-----------|---------|-------|------------|
| Q4_K_M | 4-bit | ~43GB | Good (negligible loss for 24B+) | Fastest | Default for 70B |
| Q5_K_M | 5-bit | ~50GB | Better detail/reasoning | Slightly slower | Coding, RAG |
| Q6_K | 6-bit | ~58GB | Near-Q8 quality | Moderate | When quality matters |
| Q8_0 | 8-bit | ~75GB | Closest to FP16 | Slowest | Max quality 70B |

Key insight: Q4_K_M is the safe default for 24B+ models — quality loss vs Q8 is negligible. Memory bandwidth is the bottleneck on Apple Silicon, so smaller quants are faster.

---

## New Engine: MLX

**Purpose**: Maximum Apple Silicon performance. Native Metal GPU, fine-tuning capability, MLX model format.

### When MLX vs Ollama

| Factor | Ollama | MLX |
|--------|--------|-----|
| Setup complexity | `brew install ollama` | Python venv + pip |
| Model format | GGUF | MLX safetensors |
| Daemon management | Built-in | You manage the process |
| Multi-model | Built-in switching | One model per server instance |
| Raw speed | Good (llama.cpp Metal) | Slightly better on Apple Silicon |
| Fine-tuning | No | Built-in LoRA |
| Ecosystem breadth | Broader (cross-platform) | Apple-native |
| **Recommendation** | Default for serving | Max perf, LoRA, Apple integration |

### `mlx/mlx-serve.sh`

```bash
#!/usr/bin/env bash
source "$(dirname "$0")/../lib/spark-common.sh"
spark_load_config

MLX_VENV="${MLX_VENV:-$HOME/.spark-mlx}"
MLX_SERVER="${MLX_SERVER:-mlx_lm.server}"
MLX_PORT="${MLX_PORT:-8080}"

# Ensure venv with MLX packages
if [[ ! -d "$MLX_VENV" ]]; then
    spark_info "Creating MLX environment at $MLX_VENV"
    python3 -m venv "$MLX_VENV"
    "$MLX_VENV/bin/pip" install -q mlx-lm mlx-openai-server
fi

spark_info "Starting MLX server: $MODEL_NAME on port $MLX_PORT"
"$MLX_VENV/bin/python" -m ${MLX_SERVER} \
    --model "$MODEL_NAME" \
    --host 0.0.0.0 \
    --port "$MLX_PORT" \
    ${MLX_EXTRA_ARGS} &

echo $! > /tmp/spark-mlx-server.pid
spark_info "MLX server PID: $(cat /tmp/spark-mlx-server.pid)"
spark_info "OpenAI-compatible API: http://localhost:$MLX_PORT/v1/"
```

### Recommended MLX Models for 128GB

| Role | Model | Size | Speed |
|------|-------|------|-------|
| **Sweet spot** | `mlx-community/Qwen3-32B-4bit` | 18GB | ~25 tok/s |
| **High quality** | `mlx-community/Llama-3.3-70B-Instruct-4bit` | 40GB | ~15-20 tok/s |
| **Maximum** | `mlx-community/Qwen3-235B-A22B-3bit` | 103GB | ~8-12 tok/s |
| **Coding** | `mlx-community/Qwen2.5-Coder-32B-Instruct-4bit` | 20GB | ~25 tok/s |

### MLX Server Options

| Server | Features | Install |
|--------|----------|---------|
| `mlx_lm.server` | Simple, built-in to mlx-lm | `pip install mlx-lm` |
| `mlx-openai-server` | Multi-model, speculative decoding, image gen, TTS | `pip install mlx-openai-server` |
| `vllm-mlx` | Continuous batching, Anthropic API compat | `pip install vllm-mlx` |

---

## New Engine: TTS (via mlx-audio)

**Purpose**: Local text-to-speech with OpenAI-compatible API. Runs as a companion service alongside LLM serving.

The `mlx-audio` library provides a unified wrapper for all major TTS models on Apple Silicon with a `/v1/audio/speech` endpoint.

### `tts/tts-serve.sh`

```bash
#!/usr/bin/env bash
source "$(dirname "$0")/../lib/spark-common.sh"
spark_load_config

MLX_VENV="${MLX_VENV:-$HOME/.spark-mlx}"
TTS_PORT="${TTS_PORT:-8100}"

# Ensure mlx-audio is installed
"$MLX_VENV/bin/pip" show mlx-audio &>/dev/null || {
    spark_info "Installing mlx-audio..."
    "$MLX_VENV/bin/pip" install -q mlx-audio
}

spark_info "Starting TTS server on port $TTS_PORT"
"$MLX_VENV/bin/python" -m mlx_audio.server \
    --host 0.0.0.0 \
    --port "$TTS_PORT" &

echo $! > /tmp/spark-tts-server.pid
spark_info "TTS server on http://localhost:$TTS_PORT"
spark_info "Usage: POST http://localhost:$TTS_PORT/v1/audio/speech"
```

### TTS Model Recommendations

| Use Case | Model | Voice Cloning | Quality | Speed |
|----------|-------|:---:|---------|-------|
| **General TTS** | Kokoro-82M (via mlx-audio) | No | Excellent (#1 HF Arena) | Very fast, real-time+ |
| **Voice cloning** | CSM-1B or Chatterbox | Yes | Very high, conversational | Moderate |
| **Multi-speaker dialogue** | Dia-1.6B | Yes | Excellent, `[S1]`/`[S2]` tags | Moderate |
| **Zero-shot voice adapt** | F5-TTS-MLX | Yes | Very high, consistent | ~4s per sample |
| **Voice design from text** | Qwen3-TTS-1.7B | Yes | High, multilingual | Moderate |
| **LLM-based (via Ollama)** | Orpheus-3B | No | High, emotion tags | Ollama speed |

All models except Orpheus run through `mlx-audio`. Orpheus runs through Ollama (it's a llama-architecture model).

---

## New Engine: ComfyUI (Image Generation)

**Purpose**: Local image generation with full workflow support (Flux, SDXL, ControlNet, LoRA, inpainting, video).

### `comfyui/comfyui-serve.sh`

```bash
#!/usr/bin/env bash
source "$(dirname "$0")/../lib/spark-common.sh"
spark_load_config

COMFYUI_DIR="${COMFYUI_DIR:-$HOME/ComfyUI}"
COMFYUI_PORT="${COMFYUI_PORT:-8188}"
COMFYUI_VENV="${COMFYUI_DIR}/.venv"

if [[ ! -d "$COMFYUI_DIR" ]]; then
    spark_info "Installing ComfyUI..."
    git clone https://github.com/comfyanonymous/ComfyUI.git "$COMFYUI_DIR"
    python3 -m venv "$COMFYUI_VENV"
    "$COMFYUI_VENV/bin/pip" install torch torchvision torchaudio
    "$COMFYUI_VENV/bin/pip" install -r "$COMFYUI_DIR/requirements.txt"
fi

export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

spark_info "Starting ComfyUI on port $COMFYUI_PORT"
"$COMFYUI_VENV/bin/python" "$COMFYUI_DIR/main.py" \
    --listen 0.0.0.0 \
    --port "$COMFYUI_PORT" \
    --use-pytorch-cross-attention \
    --force-fp16 &

echo $! > /tmp/spark-comfyui.pid
spark_info "ComfyUI on http://localhost:$COMFYUI_PORT"
```

### Image Generation Tools & Models

| Tool | Backend | Speed (Flux 1024x1024) | Best For |
|------|---------|------------------------|----------|
| **Draw Things** (app) | CoreML/ANE/Metal | ~30s (3x faster) | Speed, ease, no setup |
| **ComfyUI** | PyTorch MPS | ~85s | Complex workflows, ControlNet |
| **MFLUX** | MLX native | ~60-70s est. | CLI automation, scripting |

**128GB advantage**: Run everything at full FP16 — no quantization quality loss needed. Flux.1 Dev uses ~34GB, leaving 90GB+ free for other work. Can attempt FLUX.2 (32B) and video generation models (HunyuanVideo needs 90GB+).

Also consider installing MFLUX for scriptable Flux generation:

```bash
pip install mflux
mflux-generate --prompt "..." --model schnell --output ./output.png
```

### Image Model Recommendations

| Model | Quality Tier | Best For |
|-------|-------------|----------|
| **Flux.1 Dev** (12B) | Excellent | Photorealism, text rendering, hands |
| **Flux.1 Schnell** | Good (fast) | Quick iterations (4 steps) |
| **SDXL** (6.6B) | Good | Mature ecosystem, tons of LoRAs |
| **SD3.5 Large** (8.1B) | Good | Artistic stylization |

### Video Generation (experimental)

| Model | Memory Need | Practical? |
|-------|------------|------------|
| **Wan2.1** | 16-64GB | Most practical on Mac |
| **HunyuanVideo** | 90GB+ | Works on 128GB, very slow |
| **LTX-Video** | Moderate | Fastest of the group |

Video gen is dramatically slower than NVIDIA. Use for exploration/prototyping, not production.

---

## New Config: `local.env`

```bash
# ~/.config/spark-tools/local.env
# Configuration for macOS Apple Silicon / Linux single-node local mode

# === Mode & Engine ===
SPARK_MODE=local
SPARK_ENGINE=ollama              # ollama | mlx | comfyui

# === Ollama Settings ===
OLLAMA_PORT=11434
OLLAMA_MAX_LOADED_MODELS=3
OLLAMA_NUM_PARALLEL=4
OLLAMA_KEEP_ALIVE=-1
OLLAMA_FLASH_ATTENTION=1

# === MLX Settings ===
MLX_PORT=8080
MLX_VENV=$HOME/.spark-mlx
MLX_SERVER=mlx_lm.server        # mlx_lm.server | mlx-openai-server | vllm-mlx
MLX_EXTRA_ARGS="--max-tokens 4096"

# === TTS Settings (companion service) ===
TTS_PORT=8100
TTS_MODEL=mlx-community/Kokoro-82M-bf16

# === ComfyUI Settings ===
COMFYUI_DIR=$HOME/ComfyUI
COMFYUI_PORT=8188

# === Service Management ===
SPARK_SERVICE_MANAGER=launchd    # systemd | launchd | none
```

---

## macOS Service Templates (launchd)

Replace systemd templates with launchd plist templates in `launchd/` directory.

### `launchd/com.spark.ollama.plist.template`

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.spark.ollama</string>
    <key>ProgramArguments</key>
    <array>
        <string>/opt/homebrew/bin/ollama</string>
        <string>serve</string>
    </array>
    <key>EnvironmentVariables</key>
    <dict>
        <key>HOME</key>
        <string>{{HOME}}</string>
        <key>OLLAMA_HOST</key>
        <string>0.0.0.0:{{OLLAMA_PORT}}</string>
        <key>OLLAMA_KEEP_ALIVE</key>
        <string>-1</string>
        <key>OLLAMA_MAX_LOADED_MODELS</key>
        <string>{{OLLAMA_MAX_LOADED_MODELS}}</string>
        <key>OLLAMA_NUM_PARALLEL</key>
        <string>{{OLLAMA_NUM_PARALLEL}}</string>
    </dict>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>/tmp/spark-ollama.log</string>
    <key>StandardErrorPath</key>
    <string>/tmp/spark-ollama.error.log</string>
</dict>
</plist>
```

Similar templates for MLX server and ComfyUI.

---

## Phased Implementation

| Phase | What | Effort | Unlocks |
|-------|------|--------|---------|
| **1** | Platform detection in `spark-common.sh` + `local` mode + `ollama` engine | Small | LLM serving on Mac |
| **2** | `mlx` engine (mlx-lm server) | Small | MLX-native LLM serving |
| **3** | TTS companion service (mlx-audio) | Small | Voice synthesis |
| **4** | ComfyUI/MFLUX engine | Medium | Image generation |
| **5** | launchd service templates + `spark-install-services` macOS path | Medium | Persistent services on Mac |
| **6** | `spark-init` macOS auto-detection (installed engines, chip info) | Small | Clean first-run UX |
| **7** | `spark-bench` cross-engine support | Small | Benchmarking all engines |

Phase 1 is the critical path. Once `local` mode + `ollama` works, everything else is additive.

---

## Key Design Decisions

### Why `local` as a mode (not just adding engines)?

The existing modes (`swarm`, `ray`) carry assumptions: Docker, SSH, multi-node, NVIDIA GPU runtime. A `local` mode cleanly opts out of all that. It also works on Linux for single-node testing without Docker overhead.

### Why three LLM-adjacent engines?

- **Ollama**: Easy setup, built-in daemon, model management, broader ecosystem. The default.
- **MLX**: Maximum Apple Silicon performance, fine-tuning, Apple-native. For power users.
- **ComfyUI**: Image generation is a fundamentally different modality — different UI, different models, different workflow.

### TTS as a companion, not an engine

TTS runs alongside your LLM engine. You'd typically have Ollama (port 11434) + TTS (port 8100) running simultaneously. A future `spark-serve --with-tts` flag or `spark-tts start` subcommand could manage this.

### The OpenAI API convergence

Every LLM engine (Ollama, MLX, vLLM) exposes OpenAI-compatible APIs. This means Amplifier's `provider-openai` module works with all of them unchanged. The TTS server also exposes `/v1/audio/speech`. This is intentional — one API standard, any backend.

---

## Research Sources

Research conducted February 2026. Key sources:

- MLX ecosystem: github.com/ml-explore/mlx-lm, mlx-community on HuggingFace, WWDC 2025
- Ollama benchmarks: MacRumors M4 Max thread, Reddit r/LocalLLaMA, arXiv:2511.05502
- TTS: mlx-audio (github.com/Blaizzy/mlx-audio), f5-tts-mlx, Kokoro, Orpheus
- Image gen: ComfyUI on Apple Silicon guides, MFLUX (github.com/filipstrand/mflux), Draw Things
- Quantization: llama.cpp discussions, Unsloth Dynamic 2.0 docs, Enclave AI guide
