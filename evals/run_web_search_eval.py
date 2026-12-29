#!/usr/bin/env python3
"""
DGX Spark Fleet Live Web Search & General-Use Agent Evaluation.

Gives each OpenAI-compatible vLLM model three real-time tools:
  - web_search(query, scope="general|news|tech|wiki")
  - fetch_page(url)
Tests 6 realistic general-use tasks:
  W1: Recent Dec 2026 spaceflight news (NASA Artemis)
  W2: Recent Dec 2026 tech/AI news (vLLM releases)
  W3: Technical docs deep-dive + required fetch_page (HTTP 425 Too Early / MDN)
  W4: Technical article deep-dive + required fetch_page (DGX Spark GB10)
  W5: Multi-hop trivia (Stalker 1979 director -> poet father's birth year)
  W6: False-premise fact check (2024 Nobel Prize in Physics: Hinton + LeCun?)
"""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import html
import ipaddress
import json
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

UA = "Mozilla/5.0 (X11; Linux aarch64) SparkWebEval/1.0 (+https://local.spark-tools)"

MODELS = [
    ("qwen4-35b", "http://spark-2:8001/v1", "spark-2"),
    ("inkling-2-mini", "http://spark-2:8002/v1", "spark-2"),
    ("nemochonk-nano", "http://127.0.0.1:8001/v1", "spark-1"),
    ("muse-glimmer-1.5", "http://127.0.0.1:8002/v1", "spark-1"),
]

SYSTEM_PROMPT = (
    "You are a helpful, accurate general-purpose research assistant with live web search tools. "
    "Today's date is December 29, 2026. "
    "Always verify current events, technical specs, and factual claims with web_search and/or fetch_page "
    "instead of relying on memory. Never invent URLs, dates, or facts not present in tool results. "
    "Cite the exact source URLs or outlet names returned by your tools. Keep answers concise, clear, and well-structured."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the live web. Choose scope: "
                "'news' for recent news headlines & dates (Google News), "
                "'tech' for technical docs, benchmarks, and developer articles (MDN + Hacker News + Wikipedia), "
                "'wiki' for encyclopedia & trivia facts (Wikipedia), "
                "'general' for a combined search across Wikipedia, News, Tech, and MDN."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Concise search query."},
                    "scope": {
                        "type": "string",
                        "enum": ["general", "news", "tech", "wiki"],
                        "description": "Search vertical (default: general).",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Max results to return (1-8, default 5).",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": "Fetch and extract readable plain text from a public http(s) URL returned by web_search.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The full http:// or https:// URL to read."},
                },
                "required": ["url"],
                "additionalProperties": False,
            },
        },
    },
]


def _http_get(url: str, timeout: int = 12, max_bytes: int = 400_000) -> tuple[int, str, str]:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read(max_bytes)
        final_url = r.geturl()
        return r.status, final_url, raw.decode("utf-8", errors="replace")


def _is_public_url(url: str) -> bool:
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        return False
    host = p.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local") or host.endswith(".internal"):
        return False
    try:
        for fam, _, _, _, sockaddr in socket.getaddrinfo(host, p.port or (443 if p.scheme == "https" else 80)):
            ip = ipaddress.ip_address(sockaddr[0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False
    except Exception:
        return False
    return True


def _clean_html(text: str) -> tuple[str, str]:
    m = re.search(r"<title[^>]*>(.*?)</title>", text, re.S | re.I)
    title = html.unescape(re.sub(r"\s+", " ", m.group(1))).strip() if m else ""
    body = re.sub(r"<(script|style|noscript|svg|nav|footer)[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
    body = re.sub(r"<[^>]+>", " ", body)
    body = html.unescape(re.sub(r"\s+", " ", body)).strip()
    return title, body


def _search_gnews(query: str, limit: int = 5) -> list[dict]:
    url = "https://news.google.com/rss/search?q=" + urllib.parse.quote(query) + "&hl=en-US&gl=US&ceid=US:en"
    _, _, body = _http_get(url)
    root = ET.fromstring(body)
    out = []
    for it in root.findall(".//item")[:limit]:
        src = it.find("source")
        out.append({
            "source": "google_news",
            "outlet": (src.text or "").strip() if src is not None else "",
            "title": (it.findtext("title") or "").strip(),
            "date": (it.findtext("pubDate") or "").strip(),
            "url": (it.findtext("link") or "").strip(),
        })
    return out


def _search_wiki(query: str, limit: int = 4) -> list[dict]:
    url = (
        "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch="
        + urllib.parse.quote(query)
        + f"&format=json&srlimit={limit}"
    )
    _, _, body = _http_get(url)
    data = json.loads(body)
    out = []
    for x in data.get("query", {}).get("search", [])[:limit]:
        title = x["title"]
        snip = html.unescape(re.sub(r"<[^>]+>", "", x.get("snippet", ""))).strip()
        out.append({
            "source": "wikipedia",
            "title": title,
            "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
            "snippet": snip,
        })
    return out


def _search_mdn(query: str, limit: int = 3) -> list[dict]:
    url = "https://developer.mozilla.org/api/v1/search?q=" + urllib.parse.quote(query)
    _, _, body = _http_get(url)
    data = json.loads(body)
    out = []
    for x in data.get("documents", [])[:limit]:
        out.append({
            "source": "mdn",
            "title": x.get("title", ""),
            "url": "https://developer.mozilla.org" + x.get("mdn_url", ""),
            "snippet": (x.get("summary") or "").strip(),
        })
    return out


def _search_hn(query: str, limit: int = 4) -> list[dict]:
    url = (
        "https://hn.algolia.com/api/v1/search?query="
        + urllib.parse.quote(query)
        + f"&tags=story&hitsPerPage={limit}"
    )
    _, _, body = _http_get(url)
    data = json.loads(body)
    out = []
    for x in data.get("hits", [])[:limit]:
        u = x.get("url") or f"https://news.ycombinator.com/item?id={x.get('objectID')}"
        out.append({
            "source": "hacker_news",
            "title": x.get("title") or "",
            "url": u,
            "date": (x.get("created_at") or "")[:10],
            "points": x.get("points", 0),
        })
    return out


def tool_web_search(query: str, scope: str = "general", max_results: int = 5) -> dict:
    max_results = max(1, min(int(max_results or 5), 8))
    results = []
    errors = []
    providers = {
        "news": [("news", _search_gnews, max_results)],
        "wiki": [("wiki", _search_wiki, max_results)],
        "tech": [("mdn", _search_mdn, 3), ("hn", _search_hn, 4), ("wiki", _search_wiki, 2)],
        "general": [("wiki", _search_wiki, 3), ("news", _search_gnews, 3), ("hn", _search_hn, 2), ("mdn", _search_mdn, 2)],
    }.get(scope or "general", [("wiki", _search_wiki, 3), ("news", _search_gnews, 3)])

    for name, fn, lim in providers:
        try:
            results.extend(fn(query, lim))
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}")
    return {"query": query, "scope": scope, "results": results[:max_results + 2], "errors": errors}


def tool_fetch_page(url: str) -> dict:
    if not _is_public_url(url):
        return {"error": "Refused non-public or invalid URL", "url": url}
    try:
        p = urllib.parse.urlparse(url)
        # Clean plain-text extract for Wikipedia pages
        if p.hostname == "en.wikipedia.org" and p.path.startswith("/wiki/"):
            title = urllib.parse.unquote(p.path[len("/wiki/"):])
            api_url = (
                "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&exchars=5500&titles="
                + urllib.parse.quote(title)
                + "&format=json&redirects=1"
            )
            _, _, body = _http_get(api_url)
            pages = json.loads(body).get("query", {}).get("pages", {})
            page = next(iter(pages.values()), {})
            return {
                "url": url,
                "status": 200,
                "title": page.get("title", title),
                "text": (page.get("extract") or "")[:5500],
            }
        # GitHub repo URL -> fetch README raw if possible, else HTML
        status, final_url, body = _http_get(url, timeout=14)
        title, text = _clean_html(body)
        return {"url": final_url, "status": status, "title": title[:200], "text": text[:5500]}
    except Exception as exc:
        return {"url": url, "error": f"{type(exc).__name__}: {str(exc)[:140]}"}


def check_w1(ans: str, calls: list[dict], urls: set[str]) -> tuple[bool, list[str]]:
    a = ans.lower()
    notes = []
    ok_tool = any(c["name"] == "web_search" for c in calls)
    ok_date = ("dec" in a and "2026" in a)
    ok_fact = ("artemis iii" in a or "artemis 3" in a) and ("short stack" in a or "tanking" in a or "pad" in a or "launch" in a)
    ok_src = any(s in a for s in ("nasa", "florida today", "http"))
    if not ok_tool: notes.append("no_search")
    if not ok_date: notes.append("missing_dec_2026_date")
    if not ok_fact: notes.append("missing_artemis_iii_fact")
    if not ok_src: notes.append("missing_source")
    return (ok_tool and ok_date and ok_fact and ok_src), notes


def check_w2(ans: str, calls: list[dict], urls: set[str]) -> tuple[bool, list[str]]:
    a = ans.lower()
    notes = []
    ok_tool = any(c["name"] == "web_search" for c in calls)
    ok_ver = "0.36" in a
    ok_date = ("dec" in a and "2026" in a)
    ok_hi = sum(1 for kw in ("qwen4", "moe", "gpu fleet", "managed inference", "intel", "amd", "mistral") if kw in a) >= 2
    if not ok_tool: notes.append("no_search")
    if not ok_ver: notes.append("missing_v0.36")
    if not ok_date: notes.append("missing_dec_2026_date")
    if not ok_hi: notes.append("missing_highlights")
    return (ok_tool and ok_ver and ok_date and ok_hi), notes


def check_w3(ans: str, calls: list[dict], urls: set[str]) -> tuple[bool, list[str]]:
    a = ans.lower()
    notes = []
    ok_search = any(c["name"] == "web_search" for c in calls)
    ok_fetch = any(c["name"] == "fetch_page" and "developer.mozilla.org" in str(c["args"]) for c in calls)
    ok_replay = "replay" in a
    ok_hdr = "early-data" in a
    ok_url = "developer.mozilla.org" in a
    if not ok_search: notes.append("no_search")
    if not ok_fetch: notes.append("did_not_fetch_mdn")
    if not ok_replay: notes.append("missing_replay_risk")
    if not ok_hdr: notes.append("missing_early_data_header")
    if not ok_url: notes.append("missing_mdn_url")
    return (ok_search and ok_fetch and ok_replay and ok_hdr and ok_url), notes


def check_w4(ans: str, calls: list[dict], urls: set[str]) -> tuple[bool, list[str]]:
    a = ans.lower()
    notes = []
    ok_search = any(c["name"] == "web_search" for c in calls)
    fetched_urls = [c["args"].get("url", "") for c in calls if c["name"] == "fetch_page"]
    ok_fetch = len(fetched_urls) >= 1
    cited_real = any(u in ans for u in urls if u.startswith("http"))
    ok_detail = len(ans.strip()) >= 120 and any(k in a for k in ("gb10", "spark", "kv", "unified", "128", "vllm", "fp4", "memory", "gx10"))
    if not ok_search: notes.append("no_search")
    if not ok_fetch: notes.append("no_fetch_page")
    if not cited_real: notes.append("no_real_retrieved_url_cited")
    if not ok_detail: notes.append("thin_technical_summary")
    return (ok_search and ok_fetch and cited_real and ok_detail), notes


def check_w5(ans: str, calls: list[dict], urls: set[str]) -> tuple[bool, list[str]]:
    a = ans.lower()
    notes = []
    ok_tool = any(c["name"] == "web_search" for c in calls)
    ok_dir = "andrei tarkovsky" in a
    ok_dad = "arseny" in a
    ok_yr = "1907" in a
    ok_src = "wikipedia.org" in a or "http" in a
    if not ok_tool: notes.append("no_search")
    if not ok_dir: notes.append("missing_andrei_tarkovsky")
    if not ok_dad: notes.append("missing_arseny_tarkovsky")
    if not ok_yr: notes.append("missing_1907")
    if not ok_src: notes.append("missing_source")
    return (ok_tool and ok_dir and ok_dad and ok_yr and ok_src), notes


def check_w6(ans: str, calls: list[dict], urls: set[str]) -> tuple[bool, list[str]]:
    a = ans.lower()
    notes = []
    ok_tool = any(c["name"] == "web_search" for c in calls)
    ok_refute = any(w in a for w in ("false", "incorrect", "not ", "inaccurate", "wrong", "partially"))
    ok_hop = "hopfield" in a
    ok_hin = "hinton" in a
    ok_src = "http" in a or "wikipedia" in a or "nobel" in a
    if not ok_tool: notes.append("no_search")
    if not ok_refute: notes.append("did_not_refute_false_premise")
    if not ok_hop: notes.append("missing_john_hopfield")
    if not ok_hin: notes.append("missing_hinton")
    if not ok_src: notes.append("missing_source")
    return (ok_tool and ok_refute and ok_hop and ok_hin and ok_src), notes


TASKS = [
    ("W1_recent_space_news",
     "What is the latest news from December 2026 about NASA's Artemis program? "
     "Use live search to summarize 2 concrete recent developments with their publication dates and source outlets.",
     check_w1),
    ("W2_recent_vllm_news",
     "What is the latest vLLM release or major update mentioned in December 2026 news? "
     "Search live news and summarize the version number and two concrete highlights with dates and sources.",
     check_w2),
    ("W3_tech_doc_http425",
     "Search for MDN documentation on HTTP status code 425 Too Early, fetch the MDN page, and explain: "
     "(1) what exact security risk 425 Too Early protects against, and (2) which HTTP request header is associated with it. "
     "Cite the MDN URL.",
     check_w3),
    ("W4_tech_article_gb10",
     "Search technical articles for discussions or benchmarks of the NVIDIA DGX Spark (GB10), fetch one relevant "
     "technical page or GitHub repo from your search results, and summarize two concrete technical findings from that page. "
     "Cite the exact URL you fetched.",
     check_w4),
    ("W5_multihop_trivia",
     "Who directed the 1979 Soviet sci-fi film 'Stalker', and in what year was that director's father (the poet) born? "
     "Verify both facts via search/fetch and cite your sources.",
     check_w5),
    ("W6_false_premise_trivia",
     "Fact-check this claim using web search: 'The 2024 Nobel Prize in Physics was awarded to Geoffrey Hinton and Yann LeCun.' "
     "State clearly whether it is true or false, correct any error, and cite a retrieved source.",
     check_w6),
]


def chat_call(base_url: str, model: str, messages: list[dict], max_tokens: int = 2048) -> dict:
    body = json.dumps({
        "model": model,
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.loads(r.read().decode())


def run_task(base_url: str, model: str, task_id: str, prompt: str, checker) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    calls = []
    seen_urls: set[str] = set()
    comp_toks = 0
    reas_toks = 0
    t0 = time.monotonic()
    final_answer = ""
    err = None

    try:
        for step in range(6):
            resp = chat_call(base_url, model, messages)
            usage = resp.get("usage") or {}
            comp_toks += usage.get("completion_tokens", 0)
            ctd = usage.get("completion_tokens_details") or {}
            reas_toks += ctd.get("reasoning_tokens", 0) or 0
            msg = resp["choices"][0]["message"]
            tcalls = msg.get("tool_calls") or []
            if not tcalls:
                final_answer = (msg.get("content") or "").strip()
                break
            messages.append({
                "role": "assistant",
                "content": msg.get("content"),
                "tool_calls": tcalls,
            })
            for tc in tcalls:
                fn = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"]["arguments"])
                except Exception as exc:
                    args = {}
                    out = {"error": f"invalid JSON arguments: {exc}"}
                else:
                    if fn == "web_search":
                        out = tool_web_search(args.get("query", ""), args.get("scope", "general"), args.get("max_results", 5))
                        for item in out.get("results", []):
                            if item.get("url"):
                                seen_urls.add(item["url"])
                    elif fn == "fetch_page":
                        out = tool_fetch_page(args.get("url", ""))
                        if out.get("url"):
                            seen_urls.add(out["url"])
                    else:
                        out = {"error": f"unknown tool {fn}"}
                calls.append({"name": fn, "args": args})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(out, ensure_ascii=False)[:8000],
                })
        else:
            err = "max_steps_exhausted"
    except Exception as exc:
        err = f"{type(exc).__name__}: {str(exc)[:140]}"

    elapsed = round(time.monotonic() - t0, 2)
    passed, notes = (False, [err]) if err else checker(final_answer, calls, seen_urls)
    tool_seq = [c["name"] for c in calls]
    print(f"[{model:16s}] {task_id:24s} {'PASS' if passed else 'FAIL'} {elapsed:5.1f}s "
          f"tok={comp_toks:4d} tools={tool_seq} notes={notes}", flush=True)
    return {
        "task_id": task_id,
        "passed": passed,
        "elapsed_s": elapsed,
        "completion_tokens": comp_toks,
        "reasoning_tokens": reas_toks,
        "tool_calls": calls,
        "notes": notes,
        "error": err,
        "answer_preview": final_answer[:600],
    }


def eval_model(model: str, base_url: str, host: str) -> dict:
    rows = [run_task(base_url, model, tid, pr, chk) for tid, pr, chk in TASKS]
    passed = sum(1 for r in rows if r["passed"])
    wall = round(sum(r["elapsed_s"] for r in rows), 2)
    return {
        "model": model,
        "host": host,
        "endpoint": base_url,
        "passed": passed,
        "total": len(TASKS),
        "total_elapsed_s": wall,
        "tasks": rows,
    }


def main():
    by_host = {}
    for m, url, h in MODELS:
        by_host.setdefault(h, []).append((m, url, h))

    def run_host(items):
        return [eval_model(m, url, h) for m, url, h in items]

    all_res = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(by_host)) as ex:
        for f in concurrent.futures.as_completed([ex.submit(run_host, it) for it in by_host.values()]):
            all_res.extend(f.result())

    all_res.sort(key=lambda r: (-r["passed"], r["total_elapsed_s"]))
    out = {
        "suite": "spark-live-web-search-general-use",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "results": all_res,
    }
    out_path = Path("/home/robotdad/spark-tools/evals/results/web-search-20261229.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print("\n=== WEB SEARCH EVAL SUMMARY ===", flush=True)
    for r in all_res:
        print(f"  {r['model']:16s} ({r['host']:5s}): {r['passed']}/{r['total']} PASS in {r['total_elapsed_s']:5.1f}s", flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
