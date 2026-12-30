"""Fleet Model Locator & OpenAI-Compatible Fleet LLM Router ("Qwen in the Fleet").

Eliminates hardcoded `host:port` ("on monad", "on dyad") endpoints across
Amplifier / Constellation agents, Codex CLI, Antigravity, local tools, and
home apps by providing:

1. **Direct-Connect Model Locator (`FleetModelLocator`, CLI `fleet-locate`,
   HTTP `GET /api/locate/<model>`, MCP `gpu_locate_model`)**:
   Resolves concrete models (`qwen4-35b`, `inkling-2-mini`, `nemochonk-nano`)
   and fleet capability aliases (`fleet/coding`, `fleet/coding-heavy`,
   `fleet/qwen`, `fleet/fast`, `fleet/reasoning`, `fleet/tool-calling`,
   `fleet/inkling`, `fleet/heavy`) to the healthiest live LAN endpoint using
   live `/v1/models` probes, active preemption holds / operator overrides,
   `machen` readiness gating, and in-flight load.

2. **OpenAI-Compatible Fleet Router (`fleet-router`, default `0.0.0.0:8460`,
   LAN URL `http://ambrose.home.lan:8460/v1`)**:
   Exposes standard `/v1/models`, `/v1/models/<id>`, `/v1/chat/completions`,
   `/v1/completions`, `/v1/responses`, and `/tokenize` (plus `/llms.txt` /
   `/guide` for instant agent onboarding) so any OpenAI-compatible client
   configures ONE stable fleet URL (`http://ambrose.home.lan:8460/v1`) and
   alias (`fleet/coding`, `fleet/qwen`, etc.). Preserves upstream `max_model_len`
   and `root` model metadata, normalizes incompatible `reasoning_effort` values
   per concrete model, streams SSE token-by-token via `read1()`, preserves real
   upstream HTTP status codes (never masks 4xx/5xx as 200), and automatically
   fails over pre-header if a primary candidate is mid-migration.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import ipaddress
import json
import os
import sys
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Sequence

from .baseline_reconciler import HOST_LAN_NAMES, ReconcilerStore
from .coresidency import CoResidencyStore
from .models import iso_utc
from .preemption import PreemptionStore

ROUTER_SCHEMA_VERSION = "gpu-broker.model-router.v1"
DEFAULT_ROUTER_PORT = int(os.environ.get("FLEET_ROUTER_PORT", "8460"))
DEFAULT_ROUTER_BIND = os.environ.get("FLEET_ROUTER_BIND", "0.0.0.0")
DEFAULT_ROUTER_LAN_URL = os.environ.get("FLEET_ROUTER_LAN_URL", "http://ambrose.home.lan:8460")
DEFAULT_ROUTER_TS_URL = os.environ.get("FLEET_ROUTER_TS_URL", "")
DEFAULT_PROBE_CACHE_TTL_S = float(os.environ.get("FLEET_LOCATOR_CACHE_TTL_S", "5.0"))
DEFAULT_PROBE_TIMEOUT_S = float(os.environ.get("FLEET_LOCATOR_PROBE_TIMEOUT_S", "1.5"))
DEFAULT_UPSTREAM_TIMEOUT_S = float(os.environ.get("FLEET_ROUTER_UPSTREAM_TIMEOUT_S", "600.0"))
DEFAULT_MACHEN_READINESS_URLS: tuple[str, ...] = tuple(
    u
    for u in (
        os.environ.get("MACHEN_READINESS_URL", "http://machen.home.lan:8099/readiness"),
        os.environ.get("MACHEN_READINESS_FALLBACK_URL", "http://192.168.23.218:8099/readiness"),
    )
    if u
)

ALLOWED_CLIENT_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),  # Tailscale CGNAT (roaming owner)
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)

# Fleet capability aliases -> ordered preference list of concrete model IDs.
# Note: coding aliases intentionally exclude inkling-2-mini so multi-step tool-calling
# coding agents never silently fail over to a non-coding fast/chat model.
DEFAULT_MODEL_ALIASES: dict[str, tuple[str, ...]] = {
    "fleet/coding": ("qwen4-35b", "nemochonk-nano"),
    "fleet/coding-heavy": ("nemochonk-nano", "qwen4-35b"),
    "fleet/qwen": ("qwen4-35b", "inkling-2-mini"),
    "qwen": ("qwen4-35b", "inkling-2-mini"),
    "fleet/default": ("qwen4-35b", "inkling-2-mini"),
    "fleet/reasoning": ("qwen4-35b", "inkling-2-mini"),
    "fleet/tool-calling": ("qwen4-35b", "inkling-2-mini"),
    "fleet/inkling": ("inkling-2-mini", "qwen4-35b"),
    "inkling": ("inkling-2-mini", "qwen4-35b"),
    "fleet/fast": ("inkling-2-mini", "qwen4-35b"),
    "fleet/heavy": ("nemochonk-nano", "qwen4-35b"),
    "fleet/nemochonk": ("nemochonk-nano", "qwen4-35b"),
}

# Verified live vLLM reasoning_effort compatibility mappings per concrete model.
# - qwen4-35b accepts ('none', 'low', 'high', 'xhigh') through vLLM; rejects 'medium', 'minimal', 'off', 'max'.
# - Other vLLM models accept ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'); reject 'off'.
MODEL_REASONING_EFFORT_MAP: dict[str, dict[str, str]] = {
    "qwen4-35b": {
        "off": "none",
        "minimal": "low",
        "medium": "low",
        "max": "xhigh",
    },
    "*": {
        "off": "none",
    },
}

ALIAS_DESCRIPTIONS: dict[str, str] = {
    "fleet/coding": "Primary local coding & agentic tool-calling (qwen4-35b, fallback nemochonk-nano; never inkling)",
    "fleet/coding-heavy": "Heavier local coding/reasoning when nemochonk-nano is warm, else qwen4-35b",
    "fleet/qwen": "Always-warm Qwen4-35B-A3B general reasoning & tool calling (~85 tok/s on Spark)",
    "fleet/tool-calling": "Verified strict-schema tool calling (qwen4-35b)",
    "fleet/reasoning": "General local reasoning (qwen4-35b)",
    "fleet/default": "Default fleet LLM (qwen4-35b)",
    "fleet/fast": "Fast/cheap summarization, triage, & prose (inkling-2-mini; avoid for deep coding tool loops)",
    "fleet/heavy": "Heaviest warm local model (nemochonk-nano when loaded, else qwen4-35b)",
}


def normalize_request_for_model(
    req_json: dict[str, Any],
    resolved_model: str,
) -> tuple[dict[str, Any], str | None]:
    """Normalize model-specific parameter quirks (e.g. reasoning_effort) cleanly.

    Returns (possibly-copied request dict, optional mapping note like 'medium->low').
    """
    effort_map = MODEL_REASONING_EFFORT_MAP.get(resolved_model, MODEL_REASONING_EFFORT_MAP["*"])
    updated = req_json
    mapping_note: str | None = None

    # 1. Chat Completions style: top-level "reasoning_effort": "medium"
    top_eff = req_json.get("reasoning_effort")
    if isinstance(top_eff, str):
        mapped = effort_map.get(top_eff.lower())
        if mapped and mapped != top_eff:
            updated = dict(req_json)
            updated["reasoning_effort"] = mapped
            mapping_note = f"{top_eff}->{mapped}"

    # 2. Responses API style: "reasoning": {"effort": "medium", ...}
    reasoning_obj = updated.get("reasoning")
    if isinstance(reasoning_obj, dict):
        nested_eff = reasoning_obj.get("effort")
        if isinstance(nested_eff, str):
            mapped = effort_map.get(nested_eff.lower())
            if mapped and mapped != nested_eff:
                if updated is req_json:
                    updated = dict(req_json)
                new_reasoning = dict(reasoning_obj)
                new_reasoning["effort"] = mapped
                updated["reasoning"] = new_reasoning
                mapping_note = f"{nested_eff}->{mapped}"

    return updated, mapping_note


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _default_db_path() -> Path:
    return Path(__file__).resolve().parent / "state" / "broker.sqlite3"


def is_allowed_client_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        return any(addr in net for net in ALLOWED_CLIENT_NETWORKS)
    except ValueError:
        return False


def _is_loopback_url(url: str) -> bool:
    try:
        host = urllib.parse.urlsplit(url).hostname or ""
        if host.lower() == "localhost":
            return True
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class CandidateEndpoint:
    host_id: str
    base_url: str
    runtime: str  # vllm | omlx
    host_rank: int  # lower is preferred (e.g. machen=10, dyad=20, monad=30)
    expected_models: tuple[str, ...] = ()
    requires_readiness_gate: bool = False
    local_only_url: str | None = None  # e.g. http://127.0.0.1:8000/v1 for caller_host=="machen"


def default_candidate_endpoints() -> tuple[CandidateEndpoint, ...]:
    dyad_host = HOST_LAN_NAMES.get("dyad", "dyad.home.lan")
    monad_host = HOST_LAN_NAMES.get("monad", "monad.home.lan")
    machen_host = os.environ.get("GPU_BROKER_MACHEN_HOST", "machen.home.lan")
    return (
        CandidateEndpoint(
            host_id="machen",
            base_url=f"http://{machen_host}:8000/v1",
            runtime="omlx",
            host_rank=10,
            expected_models=("qwen4-35b", "inkling-2-mini", "nemochonk-nano"),
            requires_readiness_gate=True,
            local_only_url="http://127.0.0.1:8000/v1",
        ),
        CandidateEndpoint(
            host_id="dyad",
            base_url=f"http://{dyad_host}:8001/v1",
            runtime="vllm",
            host_rank=20,
            expected_models=("qwen4-35b",),
        ),
        CandidateEndpoint(
            host_id="dyad",
            base_url=f"http://{dyad_host}:8002/v1",
            runtime="vllm",
            host_rank=20,
            expected_models=("inkling-2-mini",),
        ),
        CandidateEndpoint(
            host_id="monad",
            base_url=f"http://{monad_host}:8001/v1",
            runtime="vllm",
            host_rank=30,
            expected_models=("qwen4-35b", "nemochonk-nano"),
        ),
        CandidateEndpoint(
            host_id="monad",
            base_url=f"http://{monad_host}:8002/v1",
            runtime="vllm",
            host_rank=30,
            expected_models=("inkling-2-mini",),
        ),
    )


@dataclass
class ProbedEndpoint:
    candidate: CandidateEndpoint
    healthy: bool
    served_models: tuple[str, ...] = ()
    model_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    ready_gate_ok: bool = True
    ready_gate_reason: str = "ok"
    held_or_overridden: bool = False
    hold_reason: str | None = None
    local_warm_models: tuple[str, ...] = ()  # loopback-only warm models (e.g. machen oMLX)
    latency_ms: float | None = None
    error: str | None = None
    probed_at: float = 0.0


@dataclass(frozen=True)
class LocateResult:
    ok: bool
    requested_model: str
    resolved_model: str | None
    host_id: str | None
    base_url: str | None
    runtime: str | None
    tier: str  # local_self | local_warm | local_failover | managed_hosted | unavailable
    candidates: tuple[dict[str, Any], ...] = ()
    fallback: dict[str, Any] | None = None
    reasons: tuple[str, ...] = ()
    observed_at: str = field(default_factory=lambda: iso_utc(_utc_now()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ROUTER_SCHEMA_VERSION,
            "ok": self.ok,
            "requested_model": self.requested_model,
            "resolved_model": self.resolved_model,
            "host_id": self.host_id,
            "base_url": self.base_url,
            "runtime": self.runtime,
            "tier": self.tier,
            "candidates": list(self.candidates),
            "fallback": self.fallback,
            "reasons": list(self.reasons),
            "observed_at": self.observed_at,
        }


def _default_models_fetcher(
    base_url: str,
    timeout: float,
) -> tuple[bool, tuple[str, ...], dict[str, dict[str, Any]], str | None]:
    url = f"{base_url.rstrip('/')}/models"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False, (), {}, f"http_{resp.status}"
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        items = payload.get("data") or []
        models: list[str] = []
        meta: dict[str, dict[str, Any]] = {}
        for m in items:
            if not isinstance(m, dict) or not m.get("id"):
                continue
            mid = str(m["id"])
            models.append(mid)
            card_meta: dict[str, Any] = {}
            if isinstance(m.get("max_model_len"), int) and not isinstance(m.get("max_model_len"), bool):
                card_meta["max_model_len"] = m["max_model_len"]
            if isinstance(m.get("root"), str) and m["root"]:
                card_meta["root"] = m["root"]
            if card_meta:
                meta[mid] = card_meta
        return True, tuple(models), meta, None
    except Exception as exc:
        return False, (), {}, f"{type(exc).__name__}"


def _default_machen_readiness_fetcher(timeout: float = 1.2) -> dict[str, Any] | None:
    for url in DEFAULT_MACHEN_READINESS_URLS:
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            continue
    return None


class FleetModelLocator:
    """Live fleet model discovery, health-cached ranking, and alias resolution."""

    def __init__(
        self,
        *,
        db_path: Path | None = None,
        candidates: Sequence[CandidateEndpoint] | None = None,
        aliases: dict[str, tuple[str, ...]] | None = None,
        models_fetcher: Callable[[str, float], tuple[Any, ...]] | None = None,
        machen_readiness_fetcher: Callable[[], dict[str, Any] | None] | None = None,
        cache_ttl_s: float = DEFAULT_PROBE_CACHE_TTL_S,
        probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    ) -> None:
        self.db_path = db_path or _default_db_path()
        self.candidates = tuple(candidates) if candidates is not None else default_candidate_endpoints()
        self.aliases = dict(aliases) if aliases is not None else dict(DEFAULT_MODEL_ALIASES)
        self._models_fetcher = models_fetcher or _default_models_fetcher
        self._machen_readiness_fetcher = machen_readiness_fetcher or _default_machen_readiness_fetcher
        self._cache_ttl_s = cache_ttl_s
        self._probe_timeout_s = probe_timeout_s

        self._lock = threading.Lock()
        self._probed: dict[str, ProbedEndpoint] = {}
        self._last_probe_ts: float = 0.0
        self._in_flight: dict[str, int] = {}  # base_url -> active request count

        self._coresidency = CoResidencyStore(self.db_path)
        self._preemption = PreemptionStore(self.db_path)

    def track_request_start(self, base_url: str) -> None:
        with self._lock:
            self._in_flight[base_url] = self._in_flight.get(base_url, 0) + 1

    def track_request_end(self, base_url: str) -> None:
        with self._lock:
            cur = self._in_flight.get(base_url, 0)
            self._in_flight[base_url] = max(0, cur - 1)

    def in_flight_count(self, base_url: str) -> int:
        with self._lock:
            return self._in_flight.get(base_url, 0)

    def invalidate_endpoint(self, base_url: str, reason: str = "connection_failed") -> None:
        with self._lock:
            prev = self._probed.get(base_url)
            if prev is not None:
                self._probed[base_url] = ProbedEndpoint(
                    candidate=prev.candidate,
                    healthy=False,
                    served_models=(),
                    model_metadata={},
                    ready_gate_ok=prev.ready_gate_ok,
                    ready_gate_reason=prev.ready_gate_reason,
                    held_or_overridden=prev.held_or_overridden,
                    hold_reason=prev.hold_reason,
                    local_warm_models=prev.local_warm_models,
                    error=reason,
                    probed_at=time.monotonic(),
                )

    def _host_hold_status(self) -> dict[str, str]:
        blocked: dict[str, str] = {}
        try:
            for h in self._preemption.list_holds(include_inactive=False):
                if h.owner_principal != "fleet-baseline-reconciler":
                    blocked[h.host_id] = f"hold:{h.hold_id}"
        except Exception:
            pass
        try:
            for ov in self._coresidency.list_active_overrides():
                if ov.blocks_entire_host():
                    blocked[ov.host_id] = f"override:{ov.override_id}"
        except Exception:
            pass
        return blocked

    def _fetch_models(
        self,
        base_url: str,
    ) -> tuple[bool, tuple[str, ...], dict[str, dict[str, Any]], str | None]:
        res = self._models_fetcher(base_url, self._probe_timeout_s)
        if len(res) == 4:
            ok, served, meta, err = res
            return bool(ok), tuple(served), dict(meta or {}), err
        ok, served, err = res  # backwards-compatible 3-tuple for custom test fetchers
        return bool(ok), tuple(served), {}, err

    def _probe_single(
        self,
        cand: CandidateEndpoint,
        holds: dict[str, str],
        machen_ready: dict[str, Any] | None,
    ) -> ProbedEndpoint:
        now_m = time.monotonic()
        hold_reason = holds.get(cand.host_id)
        held = hold_reason is not None

        ready_ok = True
        ready_reason = "ok"
        local_warm: tuple[str, ...] = ()

        if cand.requires_readiness_gate and cand.host_id == "machen":
            if machen_ready is None:
                ready_ok = False
                ready_reason = "readiness_unreachable"
            else:
                warm_eps = machen_ready.get("mlx_warm_endpoints") or {}
                warm_models = machen_ready.get("mlx_warm_models") or []
                local_warm = tuple(str(m) for m in warm_models)
                if not bool(machen_ready.get("ready_for_fleet", False)):
                    ready_ok = False
                    pwr = machen_ready.get("power_source", "unknown")
                    ready_reason = f"not_ready_for_fleet(power={pwr})"
                elif warm_eps and all(_is_loopback_url(str(u)) for u in warm_eps.values()):
                    # Loopback-only oMLX cannot serve remote LAN callers directly.
                    return ProbedEndpoint(
                        candidate=cand,
                        healthy=False,
                        served_models=(),
                        ready_gate_ok=ready_ok,
                        ready_gate_reason="loopback_only_omlx",
                        held_or_overridden=held,
                        hold_reason=hold_reason,
                        local_warm_models=local_warm,
                        error="loopback_only_omlx",
                        probed_at=now_m,
                    )

        if not ready_ok:
            return ProbedEndpoint(
                candidate=cand,
                healthy=False,
                served_models=(),
                ready_gate_ok=False,
                ready_gate_reason=ready_reason,
                held_or_overridden=held,
                hold_reason=hold_reason,
                local_warm_models=local_warm,
                error=ready_reason,
                probed_at=now_m,
            )

        t0 = time.monotonic()
        ok, served, meta, err = self._fetch_models(cand.base_url)
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return ProbedEndpoint(
            candidate=cand,
            healthy=ok,
            served_models=served,
            model_metadata=meta,
            ready_gate_ok=ready_ok,
            ready_gate_reason=ready_reason,
            held_or_overridden=held,
            hold_reason=hold_reason,
            local_warm_models=local_warm,
            latency_ms=latency_ms,
            error=err,
            probed_at=now_m,
        )

    def refresh(self, *, force: bool = False) -> list[ProbedEndpoint]:
        now_m = time.monotonic()
        with self._lock:
            if (
                not force
                and self._probed
                and (now_m - self._last_probe_ts) < self._cache_ttl_s
            ):
                return list(self._probed.values())

        holds = self._host_hold_status()
        need_machen = any(
            c.requires_readiness_gate and c.host_id == "machen" for c in self.candidates
        )
        machen_ready = self._machen_readiness_fetcher() if need_machen else None

        probed_list: list[ProbedEndpoint] = []
        max_workers = max(1, min(len(self.candidates), 8))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(self._probe_single, c, holds, machen_ready)
                for c in self.candidates
            ]
            for f in futs:
                probed_list.append(f.result())

        with self._lock:
            self._probed = {p.candidate.base_url: p for p in probed_list}
            self._last_probe_ts = time.monotonic()
        return probed_list

    def _hosted_fallback_info(self, model_name: str) -> dict[str, Any] | None:
        try:
            binding = self._coresidency.get_capability(model_name)
            if binding and binding.allow_hosted_fallback and binding.hosted_gateway_url:
                return {
                    "tier": "managed_hosted",
                    "gateway_url": binding.hosted_gateway_url,
                    "model_id": binding.hosted_model_id,
                    "token_scope": binding.hosted_token_scope,
                }
        except Exception:
            pass
        return None

    def resolve_candidate_models(self, requested: str) -> tuple[str, ...]:
        key = requested.strip()
        if key in self.aliases:
            return self.aliases[key]
        low = key.lower()
        if low in self.aliases:
            return self.aliases[low]
        # Also consult capability_bindings in SQLite if configured
        try:
            binding = self._coresidency.get_capability(key)
            if binding and (binding.local_model_id or binding.local_workload_id):
                return (binding.local_model_id or binding.local_workload_id,)  # type: ignore[return-value]
        except Exception:
            pass
        return (key,)

    def ranked_candidates(
        self,
        requested_model: str,
        *,
        caller_host: str | None = None,
        force_refresh: bool = False,
    ) -> list[dict[str, Any]]:
        """Return all eligible live endpoints ordered best-first for a model or alias."""
        probed = self.refresh(force=force_refresh)
        target_models = self.resolve_candidate_models(requested_model)
        caller = caller_host.strip().lower() if caller_host else None

        ranked: list[tuple[tuple[int, int, int, int, int], dict[str, Any]]] = []
        for model_idx, model_id in enumerate(target_models):
            for p in probed:
                cand = p.candidate
                # Special zero-hop local case: caller IS on machen and machen has it warm locally.
                if (
                    caller is not None
                    and caller == cand.host_id
                    and cand.local_only_url
                    and model_id in p.local_warm_models
                ):
                    sort_key = (model_idx, 0, 0, 0, 0)
                    ranked.append(
                        (
                            sort_key,
                            {
                                "host_id": cand.host_id,
                                "base_url": cand.local_only_url,
                                "model_id": model_id,
                                "runtime": cand.runtime,
                                "tier": "local_self",
                                "held": p.held_or_overridden,
                                "in_flight": 0,
                                "latency_ms": 0.0,
                            },
                        )
                    )
                    continue

                if not p.healthy:
                    continue
                if model_id not in p.served_models:
                    continue

                in_flight = self.in_flight_count(cand.base_url)
                # Prefer: exact primary alias model -> unheld -> lowest in-flight -> host_rank
                sort_key = (
                    model_idx,
                    1,  # non-self LAN hop
                    1 if p.held_or_overridden else 0,
                    in_flight,
                    cand.host_rank,
                )
                tier = "local_warm" if cand.host_rank <= 20 else "local_failover"
                ranked.append(
                    (
                        sort_key,
                        {
                            "host_id": cand.host_id,
                            "base_url": cand.base_url,
                            "model_id": model_id,
                            "runtime": cand.runtime,
                            "tier": tier,
                            "held": p.held_or_overridden,
                            "hold_reason": p.hold_reason,
                            "in_flight": in_flight,
                            "latency_ms": p.latency_ms,
                        },
                    )
                )

        ranked.sort(key=lambda item: item[0])
        return [item[1] for item in ranked]

    def locate(
        self,
        requested_model: str,
        *,
        caller_host: str | None = None,
        force_refresh: bool = False,
    ) -> LocateResult:
        now_s = iso_utc(_utc_now())
        ranked = self.ranked_candidates(
            requested_model, caller_host=caller_host, force_refresh=force_refresh
        )
        fallback = self._hosted_fallback_info(requested_model)

        if ranked:
            best = ranked[0]
            reasons = [f"selected:{best['host_id']}:{best['model_id']}"]
            if best["model_id"] != requested_model:
                reasons.append(f"alias:{requested_model}->{best['model_id']}")
            if best.get("held"):
                reasons.append(f"sole_survivor_under_hold:{best.get('hold_reason')}")
            return LocateResult(
                ok=True,
                requested_model=requested_model,
                resolved_model=best["model_id"],
                host_id=best["host_id"],
                base_url=best["base_url"],
                runtime=best["runtime"],
                tier=best["tier"],
                candidates=tuple(ranked),
                fallback=fallback,
                reasons=tuple(reasons),
                observed_at=now_s,
            )

        if fallback is not None:
            return LocateResult(
                ok=True,
                requested_model=requested_model,
                resolved_model=fallback.get("model_id"),
                host_id=None,
                base_url=fallback.get("gateway_url"),
                runtime="managed_hosted",
                tier="managed_hosted",
                candidates=(),
                fallback=fallback,
                reasons=("no_healthy_local_endpoint", "using_managed_hosted_fallback"),
                observed_at=now_s,
            )

        return LocateResult(
            ok=False,
            requested_model=requested_model,
            resolved_model=None,
            host_id=None,
            base_url=None,
            runtime=None,
            tier="unavailable",
            candidates=(),
            fallback=None,
            reasons=("no_healthy_fleet_endpoint_serving_model",),
            observed_at=now_s,
        )

    def list_fleet_models(self, *, force_refresh: bool = False) -> dict[str, Any]:
        """Return OpenAI `/v1/models` payload plus full fleet diagnostics."""
        probed = self.refresh(force=force_refresh)
        now_epoch = int(time.time())
        model_hosts: dict[str, list[dict[str, Any]]] = {}
        model_meta: dict[str, dict[str, Any]] = {}

        for p in probed:
            if not p.healthy:
                continue
            for mid in p.served_models:
                m_meta = p.model_metadata.get(mid) or {}
                if m_meta:
                    merged = model_meta.setdefault(mid, {})
                    if "root" in m_meta and "root" not in merged:
                        merged["root"] = m_meta["root"]
                    if "max_model_len" in m_meta:
                        prev_len = merged.get("max_model_len")
                        # Conservative minimum across hosts serving the same model ID
                        merged["max_model_len"] = (
                            m_meta["max_model_len"]
                            if prev_len is None
                            else min(prev_len, m_meta["max_model_len"])
                        )
                model_hosts.setdefault(mid, []).append(
                    {
                        "host_id": p.candidate.host_id,
                        "base_url": p.candidate.base_url,
                        "runtime": p.candidate.runtime,
                        "held": p.held_or_overridden,
                        "in_flight": self.in_flight_count(p.candidate.base_url),
                        "latency_ms": p.latency_ms,
                        **({k: m_meta[k] for k in ("max_model_len", "root") if k in m_meta}),
                    }
                )

        openai_items: list[dict[str, Any]] = []
        for mid in sorted(model_hosts):
            card: dict[str, Any] = {
                "id": mid,
                "object": "model",
                "created": now_epoch,
                "owned_by": "fleet-gpu-broker",
                "fleet_hosts": [h["host_id"] for h in model_hosts[mid]],
            }
            if mid in model_meta:
                if "max_model_len" in model_meta[mid]:
                    card["max_model_len"] = model_meta[mid]["max_model_len"]
                if "root" in model_meta[mid]:
                    card["root"] = model_meta[mid]["root"]
            openai_items.append(card)

        # Surface fleet aliases that currently resolve to at least one live model.
        for alias in sorted(self.aliases):
            targets = self.aliases[alias]
            live_target = next((t for t in targets if t in model_hosts), None)
            if live_target is not None:
                alias_card: dict[str, Any] = {
                    "id": alias,
                    "object": "model",
                    "created": now_epoch,
                    "owned_by": "fleet-gpu-broker-alias",
                    "resolves_to": live_target,
                    "fleet_hosts": [h["host_id"] for h in model_hosts[live_target]],
                }
                if live_target in model_meta:
                    if "max_model_len" in model_meta[live_target]:
                        alias_card["max_model_len"] = model_meta[live_target]["max_model_len"]
                    if "root" in model_meta[live_target]:
                        alias_card["root"] = model_meta[live_target]["root"]
                openai_items.append(alias_card)

        diagnostics = [
            {
                "host_id": p.candidate.host_id,
                "base_url": p.candidate.base_url,
                "runtime": p.candidate.runtime,
                "healthy": p.healthy,
                "served_models": list(p.served_models),
                "local_warm_models": list(p.local_warm_models),
                "ready_gate_ok": p.ready_gate_ok,
                "ready_gate_reason": p.ready_gate_reason,
                "held_or_overridden": p.held_or_overridden,
                "hold_reason": p.hold_reason,
                "in_flight": self.in_flight_count(p.candidate.base_url),
                "latency_ms": p.latency_ms,
                "error": p.error,
            }
            for p in probed
        ]

        return {
            "openai_models": {"object": "list", "data": openai_items},
            "live_models": model_hosts,
            "model_metadata": model_meta,
            "endpoints": diagnostics,
            "observed_at": iso_utc(_utc_now()),
        }


def render_agent_guide_markdown(
    fleet_info: dict[str, Any],
    *,
    lan_origin: str = DEFAULT_ROUTER_LAN_URL,
    ts_origin: str = DEFAULT_ROUTER_TS_URL,
) -> str:
    """Render a self-contained, agent-consumable Markdown guide with live fleet state."""
    cards = fleet_info.get("openai_models", {}).get("data", [])
    concrete = [c for c in cards if c.get("owned_by") == "fleet-gpu-broker"]
    aliases = [c for c in cards if c.get("owned_by") == "fleet-gpu-broker-alias"]

    live_rows: list[str] = []
    for c in concrete:
        ctx = c.get("max_model_len", "unknown")
        root = c.get("root", "—")
        hosts = ", ".join(c.get("fleet_hosts") or [])
        live_rows.append(f"| `{c['id']}` | `{root}` | `{ctx}` | `{hosts}` |")
    if not live_rows:
        live_rows.append("| *(none currently warm)* | — | — | — |")

    alias_rows: list[str] = []
    priority_aliases = (
        "fleet/coding",
        "fleet/coding-heavy",
        "fleet/qwen",
        "fleet/tool-calling",
        "fleet/reasoning",
        "fleet/fast",
        "fleet/default",
    )
    alias_by_id = {a["id"]: a for a in aliases}
    shown: set[str] = set()
    for aid in priority_aliases:
        a = alias_by_id.get(aid)
        if a is None:
            continue
        shown.add(aid)
        ctx = a.get("max_model_len", "—")
        hosts = ", ".join(a.get("fleet_hosts") or [])
        desc = ALIAS_DESCRIPTIONS.get(aid, "Fleet alias")
        alias_rows.append(f"| `{aid}` | `{a.get('resolves_to', '—')}` | `{ctx}` | `{hosts}` | {desc} |")
    for a in aliases:
        if a["id"] in shown:
            continue
        ctx = a.get("max_model_len", "—")
        hosts = ", ".join(a.get("fleet_hosts") or [])
        desc = ALIAS_DESCRIPTIONS.get(a["id"], "Fleet alias")
        alias_rows.append(f"| `{a['id']}` | `{a.get('resolves_to', '—')}` | `{ctx}` | `{hosts}` | {desc} |")
    if not alias_rows:
        alias_rows.append("| *(no live aliases)* | — | — | — | — |")

    observed = fleet_info.get("observed_at", "")
    lan_v1 = f"{lan_origin.rstrip('/')}/v1"
    ts_line = ""
    if ts_origin.strip():
        ts_v1 = f"{ts_origin.strip().rstrip('/')}/v1"
        ts_line = f"\n- **Tailscale Base URL (roaming):** `{ts_v1}`"

    return f"""# Home Lab Fleet LLM Router — Agent & Client Guide

Use this single stable OpenAI-compatible router instead of hardcoding any GPU host or port (`dyad`, `monad`, etc.). The router automatically picks the healthiest warm GPU backend, handles failover/holds, streams SSE without buffering, passes through `max_model_len`, proxies `/tokenize`, and normalizes `reasoning_effort` per model.

## Connection Details

- **LAN Base URL (preferred):** `{lan_v1}`{ts_line}
- **API Key:** `EMPTY` (any non-empty dummy string works; access is restricted by private LAN + Tailscale ACL)
- **Live Guide URL:** `{lan_origin.rstrip('/')}/llms.txt`
- **Supported Endpoints:**
  - `GET /v1/models` and `GET /v1/models/<id>` (includes `max_model_len`, `root`, `resolves_to`, `fleet_hosts`)
  - `POST /v1/responses` (OpenAI Responses API, SSE streaming supported)
  - `POST /v1/chat/completions` (OpenAI Chat Completions API, SSE streaming supported)
  - `POST /v1/completions`
  - `POST /tokenize` (vLLM exact token counting; rewrites `fleet/*` aliases automatically)
  - `GET /api/locate/<model>` (direct-connect locator JSON; add `?caller_host=machen` for zero-hop local oMLX)
  - `GET /fleet/status` or `GET /api/models` (full live diagnostics)
  - `GET /healthz`

## Currently Live Models (observed `{observed}`)

| Concrete Model | Checkpoint (`root`) | Context (`max_model_len`) | Warm Hosts |
|---|---|---|---|
{chr(10).join(live_rows)}

## Recommended Fleet Aliases (always prefer aliases over concrete names)

| Alias | Resolves To Now | Context | Hosts | Best Use |
|---|---|---|---|---|
{chr(10).join(alias_rows)}

### Model Selection Rules
1. **For coding, repo exploration, tests, & tool-calling agents:** use **`fleet/coding`** (`qwen4-35b`, `64K` context, ~85 tok/s on Spark). It intentionally never falls back to `inkling-2-mini`.
2. **For heavier local reasoning when available:** use **`fleet/coding-heavy`** (routes to `nemochonk-nano` when warm, else `qwen4-35b`).
3. **For cheap/fast summarization, classification, or prose:** use **`fleet/fast`** (`inkling-2-mini`). **Do not** use `fleet/fast` or `inkling-2-mini` for complex multi-step coding tool loops.
4. **Reasoning effort:** The router automatically normalizes unsupported values (`medium` / `minimal` -> `low`, `off` -> `none`, `max` -> `xhigh` on `qwen4-35b`) and reports any rewrite in the `X-Fleet-Reasoning-Mapped` response header. Valid native `qwen4-35b` values are `none`, `low`, `high`, `xhigh`.
5. **Routing observability:** Every proxied response includes `X-Fleet-Host`, `X-Fleet-Model`, `X-Fleet-Runtime`, and `X-Fleet-Route-Ms`.

---

## Drop-In Client Configs

### 1. Codex CLI (`~/.codex/fleet.config.toml`)
Create a self-contained Profile V2 file at `~/.codex/fleet.config.toml` (verified with `codex-cli 0.154.0 --strict-config` — no edits to `~/.codex/config.toml` and no API key env var needed):
```toml
model_provider = "fleet"
model = "fleet/coding"
model_context_window = 65536
model_reasoning_effort = "low"

[model_providers.fleet]
name = "Home Lab Fleet LLM"
base_url = "{lan_v1}"
wire_api = "responses"
requires_openai_auth = false
```
Run with:
```bash
codex -p fleet
```
*(Note: Older Codex CLI builds prior to Profile V2 do not read `<name>.config.toml`; on legacy builds, put `[model_providers.fleet]` and `[profiles.fleet]` in `~/.codex/config.toml` with `env_key = "FLEET_LLM_API_KEY"` and `export FLEET_LLM_API_KEY=EMPTY`.)*

### 2. Amplifier (`provider-vllm` in `settings.yaml`)
```yaml
providers:
  - module: provider-vllm
    config:
      base_url: {lan_v1}
      api_key: EMPTY
      default_model: fleet/coding
```
*(Both `GET /v1/models` `max_model_len` discovery and `POST /tokenize` exact token counting work natively through this router.)*

### 3. Antigravity / OpenAI-Compatible IDE & Agent Clients
Configure a custom **OpenAI-compatible** provider with:
- **Base URL:** `{lan_v1}`
- **API Key:** `EMPTY`
- **Model ID:** `fleet/coding` (or `fleet/fast` for lightweight non-tool tasks)
- **API Mode:** `Responses API` (`/v1/responses`) or `Chat Completions` (`/v1/chat/completions`) — both work with streaming and tool calling.
- **Context Window:** `65536` (auto-discovered from `/v1/models` `max_model_len`).

### 4. Python OpenAI SDK
```python
from openai import OpenAI

client = OpenAI(base_url="{lan_v1}", api_key="EMPTY")
resp = client.responses.create(
    model="fleet/coding",
    input="Write a one-line Python function to flatten nested lists.",
    reasoning={{"effort": "low"}},
)
print(resp.output_text)
```

### 5. Quick Verification (`curl`)
```bash
curl -s {lan_v1}/models | jq '.data[] | {{id, resolves_to, max_model_len, fleet_hosts}}'
curl -s {lan_v1}/responses \\
  -H 'Content-Type: application/json' \\
  -d '{{"model":"fleet/coding","input":"Reply with OK","reasoning":{{"effort":"low"}}}}'
```
"""


# ---------------------------------------------------------------------------
# OpenAI-Compatible Streaming HTTP Router Server
# ---------------------------------------------------------------------------


def make_router_handler(
    locator: FleetModelLocator,
    *,
    db_path: Path,
    upstream_timeout_s: float = DEFAULT_UPSTREAM_TIMEOUT_S,
    allow_client_check: Callable[[str], bool] = is_allowed_client_ip,
    lan_origin: str = DEFAULT_ROUTER_LAN_URL,
    ts_origin: str = DEFAULT_ROUTER_TS_URL,
) -> type[BaseHTTPRequestHandler]:
    reconciler_store = ReconcilerStore(db_path)

    class FleetRouterHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _check_acl(self) -> bool:
            client_ip = self.client_address[0] if self.client_address else ""
            if not allow_client_check(client_ip):
                self._send_json(
                    403,
                    {"error": {"message": f"client IP {client_ip} not in fleet LAN/private ACL", "type": "forbidden"}},
                )
                return False
            return True

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, Accept")

        def _send_json(
            self,
            code: int,
            payload: dict[str, Any],
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            body = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self._send_cors_headers()
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_text(
            self,
            code: int,
            text: str,
            *,
            content_type: str = "text/markdown; charset=utf-8",
        ) -> None:
            body = text.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            if not self._check_acl():
                return
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_acl():
                return
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path in ("/", "/llms.txt", "/guide", "/guide.md"):
                info = locator.list_fleet_models(force_refresh="refresh" in qs)
                md = render_agent_guide_markdown(
                    info,
                    lan_origin=lan_origin,
                    ts_origin=ts_origin,
                )
                self._send_text(200, md, content_type="text/markdown; charset=utf-8")
                return

            if path in ("/health", "/healthz"):
                info = locator.list_fleet_models()
                healthy_eps = sum(1 for e in info["endpoints"] if e["healthy"])
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "service": "fleet-llm-router",
                        "schema_version": ROUTER_SCHEMA_VERSION,
                        "healthy_endpoints": healthy_eps,
                        "live_models": sorted(info["live_models"].keys()),
                        "observed_at": info["observed_at"],
                    },
                )
                return

            if path in ("/v1/models", "/models"):
                info = locator.list_fleet_models()
                self._send_json(200, info["openai_models"])
                return

            if path.startswith("/v1/models/") or path.startswith("/models/"):
                prefix = "/v1/models/" if path.startswith("/v1/models/") else "/models/"
                model_id = urllib.parse.unquote(path[len(prefix):]).strip("/")
                if not model_id:
                    self._send_json(400, {"error": {"message": "missing model id", "type": "invalid_request_error"}})
                    return
                info = locator.list_fleet_models()
                for card in info["openai_models"]["data"]:
                    if card.get("id") == model_id:
                        self._send_json(200, card)
                        return
                self._send_json(
                    404,
                    {"error": {"message": f"model '{model_id}' not currently live on fleet", "type": "invalid_request_error"}},
                )
                return

            if path in ("/api/models", "/fleet/status"):
                info = locator.list_fleet_models(force_refresh="refresh" in qs)
                self._send_json(200, info)
                return

            if path == "/api/reconciler":
                self._send_json(200, reconciler_store.read_status())
                return

            if path.startswith("/api/locate/"):
                raw_model = urllib.parse.unquote(path[len("/api/locate/"):]).strip("/")
                if not raw_model:
                    self._send_json(400, {"error": "missing model name"})
                    return
                caller_host = (qs.get("caller_host") or [None])[0]
                res = locator.locate(
                    raw_model,
                    caller_host=caller_host,
                    force_refresh="refresh" in qs,
                )
                self._send_json(200 if res.ok else 503, res.to_dict())
                return

            self._send_json(404, {"error": {"message": f"unknown route {path}", "type": "not_found"}})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_acl():
                return
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            is_tokenize = path in ("/tokenize", "/v1/tokenize")
            if not is_tokenize and path not in ("/v1/chat/completions", "/v1/completions", "/v1/responses"):
                self._send_json(
                    404,
                    {"error": {"message": f"unsupported POST route {path}", "type": "not_found"}},
                )
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": {"message": "invalid Content-Length", "type": "invalid_request_error"}})
                return
            if content_len <= 0 or content_len > 32 * 1024 * 1024:
                self._send_json(400, {"error": {"message": "invalid request body size", "type": "invalid_request_error"}})
                return

            raw_body = self.rfile.read(content_len)
            try:
                req_json = json.loads(raw_body.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": {"message": "request body must be valid JSON", "type": "invalid_request_error"}})
                return
            if not isinstance(req_json, dict):
                self._send_json(400, {"error": {"message": "request body must be a JSON object", "type": "invalid_request_error"}})
                return

            raw_model_field = req_json.get("model")
            if not raw_model_field:
                if is_tokenize:
                    requested_model = "fleet/default"
                else:
                    self._send_json(400, {"error": {"message": "missing required 'model' field", "type": "invalid_request_error"}})
                    return
            else:
                requested_model = str(raw_model_field)

            candidates = locator.ranked_candidates(requested_model)
            if not candidates:
                # One forced refresh in case a model just came up within the last 5s cache window.
                candidates = locator.ranked_candidates(requested_model, force_refresh=True)
            if not candidates:
                self._send_json(
                    503,
                    {
                        "error": {
                            "message": f"no healthy fleet backend currently serves model '{requested_model}'",
                            "type": "fleet_model_unavailable",
                            "requested_model": requested_model,
                        }
                    },
                )
                return

            upstream_subpath = "" if is_tokenize else path[len("/v1"):]  # e.g. /chat/completions
            last_error = "no_candidates"
            t_route_start = time.monotonic()

            for cand in candidates:
                base_url = str(cand["base_url"])
                resolved_model = str(cand["model_id"])
                host_id = str(cand["host_id"])
                runtime = str(cand["runtime"])

                # Normalize model-specific parameters & rewrite alias -> concrete upstream model ID.
                normalized_obj, reasoning_mapped = (
                    (req_json, None)
                    if is_tokenize
                    else normalize_request_for_model(req_json, resolved_model)
                )
                need_reencode = (
                    resolved_model != requested_model
                    or not raw_model_field
                    or reasoning_mapped is not None
                )
                if need_reencode:
                    forwarded_obj = dict(normalized_obj)
                    forwarded_obj["model"] = resolved_model
                    upstream_body = json.dumps(forwarded_obj).encode("utf-8")
                else:
                    upstream_body = raw_body

                u = urllib.parse.urlsplit(base_url)
                target_host = u.hostname or "127.0.0.1"
                target_port = u.port or (443 if u.scheme == "https" else 80)
                base_prefix = u.path.rstrip("/")
                if is_tokenize:
                    # vLLM exposes POST /tokenize at the server root, not under /v1.
                    origin_prefix = base_prefix[:-3] if base_prefix.endswith("/v1") else base_prefix
                    target_path = f"{origin_prefix}/tokenize"
                else:
                    target_path = f"{base_prefix}{upstream_subpath}"
                if parsed.query:
                    target_path = f"{target_path}?{parsed.query}"

                conn: http.client.HTTPConnection | None = None
                locator.track_request_start(base_url)
                headers_sent = False
                try:
                    conn = (
                        http.client.HTTPSConnection(target_host, target_port, timeout=upstream_timeout_s)
                        if u.scheme == "https"
                        else http.client.HTTPConnection(target_host, target_port, timeout=upstream_timeout_s)
                    )
                    conn.request(
                        "POST",
                        target_path,
                        body=upstream_body,
                        headers={
                            "Content-Type": "application/json",
                            "Content-Length": str(len(upstream_body)),
                            "Accept": self.headers.get("Accept", "*/*"),
                            "Connection": "close",
                        },
                    )
                    upstream_resp = conn.getresponse()

                    route_ms = round((time.monotonic() - t_route_start) * 1000.0, 1)
                    resp_ct = upstream_resp.getheader("Content-Type") or "application/json"
                    resp_cl = upstream_resp.getheader("Content-Length")

                    # Preserve exact upstream HTTP status verbatim (never mask 4xx/5xx as 200!).
                    self.send_response(upstream_resp.status)
                    self.send_header("Content-Type", resp_ct)
                    if resp_cl is not None:
                        self.send_header("Content-Length", resp_cl)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self._send_cors_headers()
                    self.send_header("X-Fleet-Host", host_id)
                    self.send_header("X-Fleet-Model", resolved_model)
                    self.send_header("X-Fleet-Requested-Model", requested_model)
                    self.send_header("X-Fleet-Runtime", runtime)
                    self.send_header("X-Fleet-Route-Ms", str(route_ms))
                    if reasoning_mapped is not None:
                        self.send_header("X-Fleet-Reasoning-Mapped", reasoning_mapped)
                    self.end_headers()
                    headers_sent = True

                    # Stream chunks immediately via read1() so SSE tokens experience zero buffering delay.
                    while True:
                        chunk = upstream_resp.read1(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    return
                except (OSError, http.client.HTTPException, TimeoutError) as exc:
                    last_error = f"{host_id}:{type(exc).__name__}:{exc}"
                    if not headers_sent:
                        locator.invalidate_endpoint(base_url, reason=type(exc).__name__)
                        continue
                    return
                finally:
                    locator.track_request_end(base_url)
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass

            self._send_json(
                502,
                {
                    "error": {
                        "message": f"all fleet backends failed for '{requested_model}': {last_error}",
                        "type": "fleet_upstream_error",
                    }
                },
            )

    return FleetRouterHandler


class FleetRouterServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def serve_router(
    *,
    bind: str = DEFAULT_ROUTER_BIND,
    port: int = DEFAULT_ROUTER_PORT,
    db_path: Path | None = None,
) -> int:
    resolved_db = db_path or _default_db_path()
    locator = FleetModelLocator(db_path=resolved_db)
    handler = make_router_handler(locator, db_path=resolved_db)
    server = FleetRouterServer((bind, port), handler)
    print(f"fleet-llm-router listening on http://{bind}:{port} (OpenAI base: /v1, guide: /llms.txt)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def locate_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fleet-locate",
        description="Locate the healthiest live fleet endpoint for a model or capability alias",
    )
    parser.add_argument("model", nargs="?", help="Model or alias (e.g. qwen4-35b, fleet/coding, fleet/fast)")
    parser.add_argument("--db", default=str(_default_db_path()))
    parser.add_argument("--caller-host", default=None, help="Optional caller host id (e.g. machen)")
    parser.add_argument("--url-only", action="store_true", help="Print only the resolved base URL")
    parser.add_argument("--list", action="store_true", help="List all live fleet models and endpoints")
    args = parser.parse_args(argv)

    locator = FleetModelLocator(db_path=Path(args.db))
    if args.list or not args.model:
        print(json.dumps(locator.list_fleet_models(force_refresh=True), indent=2, sort_keys=True))
        return 0

    res = locator.locate(args.model, caller_host=args.caller_host, force_refresh=True)
    if args.url_only:
        if res.ok and res.base_url:
            print(res.base_url)
            return 0
        print(f"unavailable: {','.join(res.reasons)}", file=sys.stderr)
        return 1

    print(json.dumps(res.to_dict(), indent=2, sort_keys=True))
    return 0 if res.ok else 1


def router_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fleet-router",
        description="OpenAI-compatible Fleet LLM Router & Model Locator HTTP Server",
    )
    parser.add_argument("--bind", default=DEFAULT_ROUTER_BIND)
    parser.add_argument("--port", type=int, default=DEFAULT_ROUTER_PORT)
    parser.add_argument("--db", default=str(_default_db_path()))
    args = parser.parse_args(argv)
    return serve_router(bind=args.bind, port=args.port, db_path=Path(args.db))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "locate":
        raise SystemExit(locate_cli(sys.argv[2:]))
    raise SystemExit(router_cli(sys.argv[1:]))
