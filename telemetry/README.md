# Heterogeneous GPU Fleet Telemetry (Prometheus + Grafana)

Stdlib-only Prometheus exporters for unified-memory Linux GPU nodes (DGX Spark GB10) and non-Linux workstation nodes (Apple Silicon M4 Max via zero-SSH HTTP readiness + discrete-GPU Windows/Ollama hosts).

## Components

- **`fleet-telemetry-exporter.py`** — Runs on each Linux/Spark GPU node (`EXPORTER_BIND_HOST=<tailscale-ip>`, `EXPORTER_BIND_PORT=9109`). Emits:
  - Host unified memory (`/proc/meminfo`: total, available, used, swap) and disk headroom
  - GPU utilization %, temperature °C, power draw W (`nvidia-smi`)
  - Per-workload active state, live RSS/cgroup memory, GPU VRAM, and peak memory labeled with exact **`workload`**, **`kind`** (`llm`, `image`, `video`, `render`), **`runtime`** (`vllm`, `diffusers`, `comfyui`, `systemd`), and **`unit`**
  - Completed media job counters, last duration, and last peak memory from `media-receipts.jsonl`
- **`fleet-media-record`** — Tiny CLI helper invoked by image/video launch wrappers (`start` writes `active-media.json`, `finish` appends `media-receipts.jsonl`) so short-lived diffusion/video jobs remain visible in Grafana even after exiting.
- **`fleet-remote-bridge.py`** — Runs on the Prometheus host (`127.0.0.1:9110`) to poll a zero-SSH macOS readiness endpoint (`MAC_READINESS_URL`) and optional desktop Ollama `/api/ps` (`WIN_OLLAMA_PS_URL`), emitting the same unified `fleet_host_*` and `fleet_workload_*` schema without false scrape alerts when a workstation sleeps or leaves the LAN.

## Dynamic vLLM Targets

Pair these exporters with Prometheus `file_sd_configs` (`vllm-targets.json`) so retiring or evicting a vLLM container for exclusive image/video generation updates targets cleanly instead of generating false `DOWN` noise.
