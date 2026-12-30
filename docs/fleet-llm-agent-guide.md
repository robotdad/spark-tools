# Fleet LLM Router — Agent & Client Onboarding Guide

Use the OpenAI-compatible Fleet LLM Router (`gpu_broker/bin/fleet-router`, default port `8460`) instead of hardcoding any GPU host or port (`spark-1`, `spark-2`, `mac-m4max`). The router discovers healthy warm backends, handles failover and preemption holds, streams SSE token-by-token without buffering, preserves upstream `max_model_len` and `root` metadata, proxies `/tokenize`, and normalizes incompatible `reasoning_effort` values per model.

> **Live self-describing guide:** Any running router serves a live copy of this guide populated with currently warm models and resolved aliases at `GET http://<control-plane>:8460/llms.txt` (also `/`, `/guide`, `/guide.md`). Configure `FLEET_ROUTER_LAN_URL` and optional `FLEET_ROUTER_TS_URL` in the router service environment to advertise your LAN and Tailscale URLs without committing host-specific domains.

## Connection Details

- **LAN Base URL:** `http://<control-plane>.home.lan:8460/v1`
- **Tailscale Base URL (optional, roaming):** `http://<control-plane>.<your-tailnet>.ts.net:8460/v1` (advertised by `/llms.txt` only when `FLEET_ROUTER_TS_URL` is set)
- **API Key:** `EMPTY` (any non-empty dummy string works, or disable client auth where supported; access is restricted by the router's private LAN / Tailscale CGNAT IP ACL)
- **Supported Endpoints:**
  - `GET /llms.txt`, `/`, `/guide`, `/guide.md` (live agent onboarding Markdown)
  - `GET /v1/models` and `GET /v1/models/<id>` (includes `max_model_len`, `root`, `resolves_to`, `fleet_hosts`)
  - `POST /v1/responses` (OpenAI Responses API, SSE streaming supported)
  - `POST /v1/chat/completions` (OpenAI Chat Completions API, SSE streaming supported)
  - `POST /v1/completions`
  - `POST /tokenize` and `POST /v1/tokenize` (proxies to upstream vLLM root `/tokenize` with `fleet/*` alias rewriting)
  - `GET /api/locate/<model>` (direct-connect locator JSON; add `?caller_host=<mac-host>` for zero-hop local oMLX)
  - `GET /fleet/status` or `GET /api/models` (full live diagnostics)
  - `GET /healthz`

## Recommended Fleet Aliases (Prefer Aliases Over Concrete Model IDs)

| Alias | Resolution Order | Best Use |
|---|---|---|
| `fleet/coding` | `qwen4-35b` -> `nemochonk-nano` | Primary local coding & multi-step tool-calling agents (intentionally excludes `inkling-2-mini`) |
| `fleet/coding-heavy` | `nemochonk-nano` -> `qwen4-35b` | Heavier local coding/reasoning when `nemochonk-nano` is warm, else `qwen4-35b` |
| `fleet/qwen` | `qwen4-35b` -> `inkling-2-mini` | Always-warm Qwen4-35B-A3B general reasoning & tool calling |
| `fleet/tool-calling` | `qwen4-35b` -> `inkling-2-mini` | Strict-schema tool calling |
| `fleet/reasoning` | `qwen4-35b` -> `inkling-2-mini` | General local reasoning |
| `fleet/fast` | `inkling-2-mini` -> `qwen4-35b` | Fast/cheap summarization, triage, & prose (avoid for deep coding tool loops) |
| `fleet/default` | `qwen4-35b` -> `inkling-2-mini` | Default fleet LLM |
| `fleet/heavy` | `nemochonk-nano` -> `qwen4-35b` | Heaviest warm local model |

### Routing & Compatibility Notes
1. **Reasoning effort normalization:** `qwen4-35b` on vLLM accepts `none`, `low`, `high`, `xhigh` and rejects `medium`, `minimal`, `off`, `max` with HTTP `400`. The router automatically maps `medium`/`minimal` -> `low`, `off` -> `none`, and `max` -> `xhigh` on both `/v1/responses` (`reasoning.effort`) and `/v1/chat/completions` (`reasoning_effort`), reporting any rewrite in the `X-Fleet-Reasoning-Mapped` header.
2. **Routing observability:** Every proxied response includes `X-Fleet-Host`, `X-Fleet-Model`, `X-Fleet-Requested-Model`, `X-Fleet-Runtime`, and `X-Fleet-Route-Ms`.
3. **Real status preservation:** Upstream `4xx`/`5xx` responses are passed through verbatim (never masked as HTTP `200`).

---

## Drop-In Client Configs

### 1. Codex CLI (`~/.codex/fleet.config.toml`)
Create a self-contained Profile V2 file at `~/.codex/fleet.config.toml` (live-verified with `codex-cli 0.154.0 --strict-config` including shell tool calling and `reasoning_effort` normalization; requires no edits to `~/.codex/config.toml` and no API key env var):
```toml
model_provider = "fleet"
model = "fleet/coding"
model_context_window = 65536
model_reasoning_effort = "low"

[model_providers.fleet]
name = "Home Lab Fleet LLM"
base_url = "http://<control-plane>.home.lan:8460/v1"
wire_api = "responses"
requires_openai_auth = false
```
Run with:
```bash
codex -p fleet
```
*(Legacy Codex CLI builds prior to Profile V2 do not read `<name>.config.toml`; on older builds, place `[model_providers.fleet]` and `[profiles.fleet]` in `~/.codex/config.toml` with `env_key = "FLEET_LLM_API_KEY"` and `export FLEET_LLM_API_KEY=EMPTY`.)*

### 2. Amplifier (`provider-vllm` in `settings.yaml`)
```yaml
providers:
  - module: provider-vllm
    config:
      base_url: http://<control-plane>.home.lan:8460/v1
      api_key: EMPTY
      default_model: fleet/coding
```
*(Router-side `GET /v1/models` `max_model_len` metadata and `POST /tokenize` exact token counting with alias rewriting are live-verified; verify in your local Amplifier environment after applying.)*

### 3. Antigravity / OpenAI-Compatible IDE & Agent Clients
Configure a custom **OpenAI-compatible** provider with:
- **Base URL:** `http://<control-plane>.home.lan:8460/v1`
- **API Key:** `EMPTY`
- **Model ID:** `fleet/coding` (or `fleet/fast` for lightweight non-tool tasks)
- **API Mode:** `Responses API` (`/v1/responses`) or `Chat Completions` (`/v1/chat/completions`)
- **Context Window:** `65536` (auto-discovered from `/v1/models` `max_model_len`)

### 4. Python OpenAI SDK
```python
from openai import OpenAI

client = OpenAI(base_url="http://<control-plane>.home.lan:8460/v1", api_key="EMPTY")
resp = client.responses.create(
    model="fleet/coding",
    input="Write a one-line Python function to flatten nested lists.",
    reasoning={"effort": "low"},
)
print(resp.output_text)
```

### 5. Quick Verification (`curl`)
```bash
curl -s http://<control-plane>.home.lan:8460/v1/models | jq '.data[] | {id, resolves_to, max_model_len, fleet_hosts}'
curl -s http://<control-plane>.home.lan:8460/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"fleet/coding","input":"Reply with OK","reasoning":{"effort":"low"}}'
```
