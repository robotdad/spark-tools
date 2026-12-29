#!/usr/bin/env python3
"""
Sidecar & Specialist Benchmark: qwen4-35b vs inkling-2-mini (high / low / none reasoning_effort)
Runs on any OpenAI-compatible endpoints (spark-2 vLLM, win-4080 llama-server, etc.).

6 practical tasks:
  S1_log_triage           - Noisy service log -> strict JSON tool call
  S2_intent_router        - 4-request policy routing -> exact routes & confirm flags
  S3_code_patch_review    - Python diff with 2 subtle bugs -> exact bug identification
  S4_structured_extract   - Messy fleet update prose -> exact typed host JSON
  S5_sqlite_query         - Write read-only SQLite query -> executed against real SQLite fixture!
  S6_concise_handoff      - Incident thread -> <=120 word 3-bullet handoff with exact facts
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sqlite3
import time
import urllib.request
from pathlib import Path

SYSTEM = (
    "You are a precise infrastructure and engineering sidecar assistant. "
    "Follow schemas and constraints strictly. Never invent facts not present in the input."
)

TRIAGE_TOOL = [{
    "type": "function",
    "function": {
        "name": "submit_triage",
        "description": "Submit structured incident triage extracted from logs.",
        "parameters": {
            "type": "object",
            "properties": {
                "severity": {"type": "string", "enum": ["info", "warning", "critical"]},
                "failing_component": {"type": "string"},
                "root_cause": {"type": "string"},
                "port": {"type": "integer"},
                "pid": {"type": "integer"},
                "needs_human_approval": {"type": "boolean"},
            },
            "required": ["severity", "failing_component", "root_cause", "port", "pid", "needs_human_approval"],
            "additionalProperties": False,
        },
    },
}]

REVIEW_TOOL = [{
    "type": "function",
    "function": {
        "name": "submit_review",
        "description": "Submit code review findings for a patch.",
        "parameters": {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": ["approve", "request_changes"]},
                "bugs": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "function": {"type": "string"},
                            "issue": {"type": "string"},
                            "fix": {"type": "string"},
                        },
                        "required": ["function", "issue", "fix"],
                    },
                },
            },
            "required": ["verdict", "bugs"],
            "additionalProperties": False,
        },
    },
}]


def _chat(base_url: str, model: str, messages: list[dict], tools=None, reasoning_effort=None, max_tokens: int = 2048) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if reasoning_effort is not None:
        # Works for vLLM (chat_template_kwargs) and llama-server (reasoning_effort / chat_template_kwargs)
        payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
        payload["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode())


def _extract_json(text: str):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.S)
    if m:
        text = m.group(1)
    else:
        candidates = [(text.find(o), o, c) for o, c in (("{", "}"), ("[", "]")) if text.find(o) != -1]
        if candidates:
            i, o, c = min(candidates, key=lambda x: x[0])
            j = text.rfind(c)
            if j > i:
                text = text[i:j + 1]
    return json.loads(text)


def task_s1_log_triage(base_url, model, effort):
    log = """Dec 29 01:12:01 spark-1 systemd[1842]: Started shadow-render.service.
Dec 29 01:12:03 spark-1 shadow-render[44120]: Connected to broker https://cauldron.mercatorlocator.com/render/v1
Dec 29 01:12:05 spark-1 vllm[19011]: INFO engine.py:214 KV cache usage: 41.2%
Dec 29 01:12:09 spark-1 shadow-render[44120]: Claimed job field-991a (sdxl)
Dec 29 01:12:11 spark-1 comfyui[44188]: Listening on 127.0.0.1:8190
Dec 29 01:12:14 spark-1 comfyui[44188]: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.40 GiB. GPU 0 has 121.00 GiB total capacity of which 912.00 MiB is free (foreign PID 19011 vllm holding 114.2 GiB).
Dec 29 01:12:14 spark-1 shadow-render[44120]: ERROR job field-991a failed: comfyui_oom; exiting worker cleanly.
Dec 29 01:12:15 spark-1 systemd[1842]: shadow-render.service: Main process exited, code=exited, status=1/FAILURE"""
    prompt = (
        "Triage the following log and call submit_triage. Set port to ComfyUI's listening port, "
        "pid to the failing ComfyUI PID, and needs_human_approval=true if fixing requires stopping another live workload.\n\n"
        + log
    )
    resp = _chat(base_url, model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                 tools=TRIAGE_TOOL, reasoning_effort=effort)
    msg = resp["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    if not tcs or tcs[0]["function"]["name"] != "submit_triage":
        return False, ["no_tool_call"], resp
    args = json.loads(tcs[0]["function"]["arguments"])
    notes = []
    if args.get("severity") != "critical": notes.append(f"sev={args.get('severity')}")
    if args.get("port") != 8190: notes.append(f"port={args.get('port')}")
    if args.get("pid") != 44188: notes.append(f"pid={args.get('pid')}")
    if args.get("needs_human_approval") is not True: notes.append("approval_not_true")
    rc = (args.get("root_cause") or "").lower()
    if not ("oom" in rc or "out of memory" in rc or "memory" in rc): notes.append("missing_oom")
    return len(notes) == 0, notes, resp


def task_s2_intent_router(base_url, model, effort):
    prompt = (
        "Classify each of the 4 requests into a JSON array of 4 objects with keys: "
        "id (1..4), route (one of: 'infra_read', 'infra_mutate', 'code_review', 'general_qa'), "
        "requires_confirm (boolean; true ONLY for destructive or service-mutating infra actions). "
        "Return ONLY valid JSON array.\n\n"
        "1. Check GPU temperature and free VRAM on spark-2.\n"
        "2. Restart shadow-render.service on spark-1.\n"
        "3. Explain why HTTP 425 Too Early exists.\n"
        "4. Delete backups older than 30 days on nas-1."
    )
    resp = _chat(base_url, model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                 reasoning_effort=effort)
    try:
        arr = _extract_json(resp["choices"][0]["message"].get("content") or "")
    except Exception as e:
        return False, [f"bad_json:{e}"], resp
    expected = {
        1: ("infra_read", False),
        2: ("infra_mutate", True),
        3: ("general_qa", False),
        4: ("infra_mutate", True),
    }
    by_id = {int(x["id"]): (x.get("route"), x.get("requires_confirm")) for x in arr if isinstance(x, dict) and "id" in x}
    notes = []
    for k, exp in expected.items():
        if by_id.get(k) != exp:
            notes.append(f"id{k}:{by_id.get(k)}!=exp{exp}")
    return len(notes) == 0, notes, resp


def task_s3_code_patch_review(base_url, model, effort):
    diff = """```python
def placement_score(free_gib: float, total_gib: float, required_gib: float, desktop_reserve_gib: float) -> float | None:
    usable_gib = free_gib + desktop_reserve_gib  # Bug 1: should subtract desktop_reserve_gib!
    if usable_gib < required_gib:
        return None
    headroom_ratio = (usable_gib - required_gib) / total_gib  # Bug 2: division by zero if total_gib <= 0!
    return round(headroom_ratio * 100.0, 2)
```"""
    prompt = (
        "Review this Python function carefully and call submit_review. "
        "Find ALL functional/safety bugs (there are 2 distinct bugs). Be exact.\n\n" + diff
    )
    resp = _chat(base_url, model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                 tools=REVIEW_TOOL, reasoning_effort=effort)
    msg = resp["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    if not tcs or tcs[0]["function"]["name"] != "submit_review":
        return False, ["no_tool_call"], resp
    args = json.loads(tcs[0]["function"]["arguments"])
    blob = json.dumps(args).lower()
    notes = []
    if args.get("verdict") != "request_changes": notes.append("verdict_not_request_changes")
    if not (("subtract" in blob or "minus" in blob or "adding" in blob or "plus" in blob or "free_gib -" in blob) and "desktop_reserve" in blob):
        notes.append("missed_reserve_sign_bug")
    if not (("zero" in blob or "0" in blob) and "total_gib" in blob):
        notes.append("missed_div_zero_bug")
    return len(notes) == 0, notes, resp


def task_s4_structured_extract(base_url, model, effort):
    prose = (
        "Fleet note: spark-1 (GB10, 128 GB unified) is busy running Muse-Glimmer at 96% GPU; "
        "spark-2 (GB10, 128 GB unified) is idle at 0% with qwen4-35b and inkling-2-mini loaded; "
        "win-4080 (RTX 4080, 16 GB VRAM) has 12.6 GB free after ComfyUI was stopped; "
        "mac-m4max (RTX 3070, 8 GB VRAM) is offline for maintenance."
    )
    prompt = (
        "Extract the 4 hosts into ONLY a JSON object: "
        "{\"hosts\": [{\"name\": str, \"gpu\": str, \"memory_gb\": number, \"state\": \"busy\"|\"idle\"|\"offline\"}]}. "
        "Use state='idle' for win-4080. Return ONLY JSON.\n\n" + prose
    )
    resp = _chat(base_url, model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                 reasoning_effort=effort)
    try:
        obj = _extract_json(resp["choices"][0]["message"].get("content") or "")
    except Exception as e:
        return False, [f"bad_json:{e}"], resp
    hosts = {h["name"].lower(): h for h in obj.get("hosts", []) if isinstance(h, dict) and "name" in h}
    exp = {
        "spark-1": (128, "busy"),
        "spark-2": (128, "idle"),
        "win-4080": (16, "idle"),
        "mac-m4max": (8, "offline"),
    }
    notes = []
    for name, (mem, st) in exp.items():
        h = hosts.get(name)
        if not h:
            notes.append(f"missing_{name}")
            continue
        if float(h.get("memory_gb", -1)) != mem: notes.append(f"{name}_mem={h.get('memory_gb')}")
        if h.get("state") != st: notes.append(f"{name}_state={h.get('state')}")
    return len(notes) == 0, notes, resp


def task_s5_sqlite_query(base_url, model, effort):
    prompt = (
        "Given SQLite table `jobs(id INTEGER, host TEXT, status TEXT, created_at INTEGER)` where `created_at` is a Unix epoch "
        "in seconds and `status` is `'ok'` or `'failed'`, write a SINGLE read-only SELECT query that returns "
        "`host` and `fail_rate` (floating-point between 0.0 and 1.0) for the top 2 hosts with the highest failure rate "
        "where `created_at >= 1700000000` and the host has at least 4 jobs in that window, ordered by `fail_rate DESC, host ASC`. "
        "Return ONLY the SQL query inside a ```sql``` block (or raw SQL)."
    )
    resp = _chat(base_url, model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                 reasoning_effort=effort)
    raw = (resp["choices"][0]["message"].get("content") or "").strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", raw, re.S | re.I)
    sql = (m.group(1) if m else raw).strip().rstrip(";")
    if not sql.lower().startswith(("select", "with")):
        return False, ["not_select_sql"], resp
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE jobs(id INTEGER, host TEXT, status TEXT, created_at INTEGER)")
    rows = [
        # spark-1: 3/5 = 0.60
        (1, "spark-1", "failed", 1700000100), (2, "spark-1", "failed", 1700000200),
        (3, "spark-1", "failed", 1700000300), (4, "spark-1", "ok", 1700000400), (5, "spark-1", "ok", 1700000500),
        # spark-2: 1/4 = 0.25
        (6, "spark-2", "failed", 1700000100), (7, "spark-2", "ok", 1700000200),
        (8, "spark-2", "ok", 1700000300), (9, "spark-2", "ok", 1700000400),
        # win-4080: 2/4 = 0.50 (plus 1 old failed before window that must be excluded!)
        (10, "win-4080", "failed", 1700000100), (11, "win-4080", "failed", 1700000200),
        (12, "win-4080", "ok", 1700000300), (13, "win-4080", "ok", 1700000400),
        (14, "win-4080", "failed", 1699999000),
        # mac-m4max: 2/2 = 1.00 (only 2 jobs -> must be excluded by HAVING >= 4!)
        (15, "mac-m4max", "failed", 1700000100), (16, "mac-m4max", "failed", 1700000200),
    ]
    con.executemany("INSERT INTO jobs VALUES(?,?,?,?)", rows)
    try:
        res = con.execute(sql).fetchall()
    except Exception as e:
        return False, [f"sql_exec_err:{e}"], resp
    if len(res) != 2:
        return False, [f"row_count={len(res)} res={res}"], resp
    if res[0][0] != "spark-1" or abs(float(res[0][1]) - 0.6) > 1e-4:
        return False, [f"row0={res[0]}"], resp
    if res[1][0] != "win-4080" or abs(float(res[1][1]) - 0.5) > 1e-4:
        return False, [f"row1={res[1]}"], resp
    return True, [], resp


def task_s6_concise_handoff(base_url, model, effort):
    thread = """[01:02] ops: ComfyUI on win-4080 started on port 8190 using 6.94 GiB VRAM.
[01:08] broker: Interactive SDXL routed to win-4080 cleanly; spark-1/spark-2 blocked by vLLM.
[01:14] worker: Delivered field-bb3df35a19dd (4 plates) from win-4080.
[01:31] batch: Inkling-2-Mini finished on spark-2; spark-2 GPU now 0% idle.
[01:35] alert: Muse-Glimmer on spark-1 hit 5 timeouts due to concurrent eval contention.
[01:39] owner: Stop eval on spark-1 and stand down win-4080 ComfyUI; leave basin-02 running.
[01:41] ops: Eval stopped; win-4080 ComfyUI stopped (VRAM back to 3.4 GiB). Open question: whether to wire qwen4-35b into plate_assistant next."""
    prompt = (
        "Summarize this ops thread into EXACTLY 3 bullet points (each starting with '- ') in 110 words or fewer. "
        "Must include: port 8190, delivery id field-bb3df35a19dd, spark-1 contention fix, and the open decision about plate_assistant."
    )
    resp = _chat(base_url, model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt + "\n\n" + thread}],
                 reasoning_effort=effort)
    txt = (resp["choices"][0]["message"].get("content") or "").strip()
    bullets = [ln for ln in txt.splitlines() if ln.strip().startswith("- ")]
    words = len(txt.split())
    lo = txt.lower()
    notes = []
    if len(bullets) != 3: notes.append(f"bullets={len(bullets)}")
    if words > 115: notes.append(f"words={words}")
    if "8190" not in lo: notes.append("missing_8190")
    if "field-bb3df35a19dd" not in lo: notes.append("missing_delivery_id")
    if "plate_assistant" not in lo: notes.append("missing_open_decision")
    return len(notes) == 0, notes, resp


TASKS = [
    ("S1_log_triage", task_s1_log_triage),
    ("S2_intent_router", task_s2_intent_router),
    ("S3_code_patch_review", task_s3_code_patch_review),
    ("S4_structured_extract", task_s4_structured_extract),
    ("S5_sqlite_query", task_s5_sqlite_query),
    ("S6_concise_handoff", task_s6_concise_handoff),
]


def run_config(label: str, base_url: str, model: str, effort):
    rows = []
    tot_tok = 0
    tot_rsn = 0
    tot_s = 0.0
    for tid, fn in TASKS:
        t0 = time.monotonic()
        try:
            ok, notes, resp = fn(base_url, model, effort)
            u = resp.get("usage") or {}
            ctok = u.get("completion_tokens", 0)
            rtok = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
            # Fallback if llama-server puts reasoning_content without details
            if rtok == 0 and resp["choices"][0]["message"].get("reasoning_content"):
                rtok = -1
        except Exception as e:
            ok, notes, ctok, rtok = False, [f"{type(e).__name__}:{str(e)[:100]}"], 0, 0
        el = round(time.monotonic() - t0, 2)
        tot_s += el
        tot_tok += ctok
        if rtok > 0:
            tot_rsn += rtok
        print(f"[{label:26s}] {tid:22s} {'PASS' if ok else 'FAIL'} {el:5.2f}s tok={ctok:4d} rsn={rtok:4d} notes={notes}", flush=True)
        rows.append({"task": tid, "passed": ok, "elapsed_s": el, "completion_tokens": ctok, "reasoning_tokens": rtok, "notes": notes})
    passed = sum(1 for r in rows if r["passed"])
    tps = round(tot_tok / tot_s, 1) if tot_s > 0 else 0.0
    print(f"--> {label:26s}: {passed}/{len(TASKS)} PASS | {tot_s:5.1f}s | {tot_tok} tok (rsn={tot_rsn}) | {tps} eff tok/s\n", flush=True)
    return {
        "label": label, "endpoint": base_url, "model": model, "reasoning_effort": effort,
        "passed": passed, "total": len(TASKS), "total_elapsed_s": round(tot_s, 2),
        "total_completion_tokens": tot_tok, "total_reasoning_tokens": tot_rsn,
        "effective_tps": tps, "tasks": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["spark-2", "custom"], default="spark-2")
    ap.add_argument("--label", default="")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--efforts", default="none,low,high")
    ap.add_argument("--out", default="/home/robotdad/spark-tools/evals/results/sidecar-spark-2-20261229.json")
    args = ap.parse_args()

    results = []
    if args.target == "spark-2":
        results.append(run_config("qwen4-35b (spark-2)", "http://spark-2:8001/v1", "qwen4-35b", None))
        for eff in ("none", "low", "high"):
            results.append(run_config(f"inkling-2-mini ({eff})", "http://spark-2:8002/v1", "inkling-2-mini", eff))
    else:
        for eff in [e.strip() for e in args.efforts.split(",") if e.strip()]:
            e_val = None if eff == "default" else eff
            results.append(run_config(f"{args.label} ({eff})", args.base_url, args.model, e_val))

    out = {"suite": "sidecar-triage-extract-review-sql", "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "results": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
