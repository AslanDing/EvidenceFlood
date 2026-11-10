"""LLM client of the page: an OpenAI-compatible endpoint, by default ollama on 127.0.0.1:11535 (serve_llm.sh).

Settings: model gemma4:26b-a4b-it-mtp-q4_K_M, temperature 0, seed 42, reasoning_effort "none" (without it the
reasoning eats max_tokens and the content can come back empty), max_tokens 700.  ASSISTANT_LLM_URL and
ASSISTANT_LLM_MODEL select another endpoint or model.

Cache: one JSON file per request, keyed by sha256 of the canonical request (model, messages, tools, every parameter)
plus the hashes of the prompt files in use (`tag`), so an edited prompt never reuses an old answer.
A cached request is never resent: ollama returns a different answer when an identical request follows immediately.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

from openai import OpenAI

HERE = Path(__file__).resolve().parent
BASE_URL = os.environ.get("ASSISTANT_LLM_URL", "http://127.0.0.1:11535/v1")
MODEL = os.environ.get("ASSISTANT_LLM_MODEL", "gemma4:26b-a4b-it-mtp-q4_K_M")
PARAMS = {"temperature": 0.0, "seed": 42, "max_tokens": 700}
EXTRA = {"reasoning_effort": "none"}


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class LLM:
    def __init__(self, cache_dir: Path = HERE / "web" / "logs" / "llm_cache", timeout: float = 300.0, log: Optional[Path] = None):
        self.client = OpenAI(base_url=BASE_URL, api_key="ollama", timeout=timeout, max_retries=0)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log = Path(log) if log else self.cache_dir.parent / "llm_calls.jsonl"
        self.n_calls = self.n_cached = self.n_failed = 0

    def chat(self, messages: List[Dict], tools: Optional[List[Dict]] = None, tag: str = "", **over) -> Dict:
        """Return {"content", "tool_calls", "finish_reason", "cached", "seconds", "key"}; never raises on an LLM
        failure (returns {"error": ...} instead, counted)."""
        params = dict(PARAMS, **over)
        req = {"model": MODEL, "messages": messages, "tools": tools or None, "params": params, "extra": EXTRA,
               "tag": tag}
        key = sha(req)
        f = self.cache_dir / key[:2] / f"{key}.json"
        if f.exists():
            self.n_cached += 1
            out = json.loads(f.read_text(encoding="utf-8"))
            out["cached"] = True
            return out
        t0 = time.time()
        kw = dict(model=MODEL, messages=messages, extra_body=EXTRA, **params)
        if tools:
            kw["tools"] = tools
        try:
            r = self.client.chat.completions.create(**kw)
            ch = r.choices[0]
            calls = [{"id": c.id, "name": c.function.name, "arguments": c.function.arguments}
                     for c in (ch.message.tool_calls or [])]
            out = {"content": ch.message.content or "", "tool_calls": calls, "finish_reason": ch.finish_reason,
                   "usage": r.usage.model_dump() if r.usage else None}
        except Exception as e:      # recorded and counted, never hidden
            self.n_failed += 1
            out = {"error": f"{type(e).__name__}: {e}"[:500], "content": "", "tool_calls": []}
        out.update({"seconds": round(time.time() - t0, 2), "key": key, "cached": False})
        self.n_calls += 1
        if "error" not in out:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            tmp.replace(f)
        with open(self.log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "key": key, "tag": tag,
                                 "seconds": out["seconds"], "error": out.get("error"),
                                 "n_tool_calls": len(out["tool_calls"])}) + "\n")
        return out
