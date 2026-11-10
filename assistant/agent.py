"""The page's LLM agent: rules prompt, a standard function-calling loop over the tools, and the guards around it.

Guards: every evidence line of every tool used is appended verbatim; the draft answer's numbers, validity claims and
operating instructions are checked (check.py); one rewrite; then a deterministic template built from the tool outputs
(the fallback).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import kb as KB
from tools import CLASS_TEXT, ToolBox

HERE = Path(__file__).resolve().parent
PROMPTS = {n: (HERE / "prompts" / f"{n}.txt").read_text(encoding="utf-8").strip() for n in ("rules",)}
PROMPT_SHA = {n: hashlib.sha256(t.encode()).hexdigest()[:16] for n, t in PROMPTS.items()}
TOOL_CAP = 8


def context(times: Dict, station: str) -> str:
    return (f"Canal system: Miami-Dade, South Florida. Issue time: {times['issue_time']} (local standard time). "
            f"The forecast covers the next 48 hours. Station: {station}.")


# ---------------------------------------------------------------------------- tool schemas (OpenAI function format)
def _fn(name: str, desc: str, props: Dict, req: List[str]) -> Dict:
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": props, "required": req}}}


_ST = {"station": {"type": "string", "description": "canal station name, e.g. S118_T"}}
TOOL_SCHEMAS = [
    _fn("forecast", "48-hour water-level forecast of a canal station under the issue-time scenario: peak (cm), peak "
                    "time, high-water threshold (cm), margin to the threshold and whether the model warns.", _ST, ["station"]),
    _fn("drivers", "How much the rain forecast, the held storm surge and the tide range contribute to the forecast peak "
                   "(cm, exact Shapley values against a reference).", _ST, ["station"]),
    _fn("more_rain", "What the model forecasts if extra rain (mm, one 24-hour storm at every gauge) falls on top of "
                     "the forecast.", {**_ST, "mm": {"type": "number", "description": "added rain in mm (0 to 80.7)"}},
        ["station", "mm"]),
    _fn("rain_to_threshold", "Smallest added 24-hour rain (mm) that lifts the forecast peak to the high-water "
                             "threshold.", _ST, ["station"]),
    _fn("higher_sea", "What the model forecasts if the sea (storm surge) is higher by a number of cm for the next 48 "
                      "hours.", {**_ST, "cm": {"type": "number", "description": "added sea level in cm"}},
        ["station", "cm"]),
    _fn("operate", "What the model forecasts if one gate or pump command is set to the bottom (p1) or top (p99) of "
                   "its usual training range for the next 48 hours.",
        {**_ST, "asset": {"type": "string", "description": "gate or pump name, e.g. S194_C"},
         "setting": {"type": "string", "enum": ["p1", "p99"]}}, ["station", "asset", "setting"]),
    _fn("station_info", "Station facts: threshold, location, nearest gates and pumps with their usual command range.",
        _ST, ["station"]),
    _fn("history", "Measured water level of a station over the past hours (min, max, last, change).",
        {**_ST, "hours": {"type": "integer", "description": "1 to 168"}}, ["station", "hours"]),
    _fn("kb_search", "Search background facts about the canal system, the forecasting model and its evidence labels.",
        {"query": {"type": "string"}}, ["query"]),
]


def for_llm(out: Dict) -> Dict:
    return {k: v for k, v in out.items() if k not in ("_raw", "tool", "args")}


def run_tool(tb: ToolBox, name: str, arguments: str) -> Dict:
    try:
        args = json.loads(arguments or "{}")
        if name == "kb_search":
            return {"facts": KB.search(str(args.get("query", "")), k=4)}
        if name not in ("forecast", "drivers", "more_rain", "rain_to_threshold", "higher_sea", "operate",
                        "station_info", "history"):
            return {"error": f"unknown tool {name}"}
        return for_llm(getattr(tb, name)(**args))
    except Exception as e:      # the error goes back to the LLM, as in any tool loop
        return {"error": f"{type(e).__name__}: {e}"[:300]}


# ---------------------------------------------------------------------------- the loops
def tool_loop(llm, system: str, user: str, tb: ToolBox, tag: str, prior: Optional[List[Dict]] = None) -> Dict:
    """Standard function-calling loop (the pattern of LangGraph's prebuilt ReAct agent). `prior`: earlier turns of the
    conversation (role user/assistant, text only)."""
    msgs = [{"role": "system", "content": system}] + list(prior or []) + [{"role": "user", "content": user}]
    trace, t0 = [], time.time()
    for r in range(TOOL_CAP + 1):
        out = llm.chat(msgs, tools=TOOL_SCHEMAS, tag=tag)
        if out.get("error"):
            return {"answer": "", "failure": "llm_error", "error": out["error"], "trace": trace, "messages": msgs}
        if not out["tool_calls"]:
            return {"answer": out["content"].strip(), "failure": None if out["content"].strip() else "empty",
                    "trace": trace, "messages": msgs, "rounds": r, "seconds": round(time.time() - t0, 1)}
        if r == TOOL_CAP:
            return {"answer": out["content"].strip(), "failure": "tool_cap", "trace": trace, "messages": msgs}
        msgs.append({"role": "assistant", "content": out["content"] or "",
                     "tool_calls": [{"id": c["id"], "type": "function",
                                     "function": {"name": c["name"], "arguments": c["arguments"]}}
                                    for c in out["tool_calls"]]})
        for c in out["tool_calls"]:
            res = run_tool(tb, c["name"], c["arguments"])
            trace.append({"name": c["name"], "arguments": c["arguments"], "result": res})
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(res, ensure_ascii=False)})
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------- guards
def evidence_lines(trace: List[Dict]) -> List[str]:
    """One line per distinct tool answer that carries a label, verbatim from the tool output."""
    lines, seen = [], set()
    for t in trace:
        ev = t["result"].get("evidence") if isinstance(t["result"], dict) else None
        if not ev or t["name"] in seen:
            continue
        seen.add(t["name"])
        parts = ev.items() if "on_miami_dade" not in ev else [(t["name"], ev)]
        for name, e in parts:
            s = f"{name.replace('_', ' ')}: {e['on_miami_dade']}."
            arch = e.get("same_architecture_on_simulated_networks")
            if arch:
                s += f" Same architecture on simulated networks: {arch['verdict']}. {arch['detail']}"
            for c in e.get("caveats", [])[:1]:
                s += f" {c}"
            lines.append(s)
    return lines


def template(trace: List[Dict], station: str) -> str:
    """Deterministic fallback text from the tool outputs only (no LLM)."""
    out = []
    for t in trace:
        r = t["result"]
        if not isinstance(r, dict) or "error" in r:
            continue
        n = t["name"]
        if n == "forecast":
            out.append(f"Model forecast for {station} under the issue-time scenario: peak {r['forecast_peak_cm']} cm "
                       f"at +{r['peak_lead_h']} h, threshold {r['threshold_cm']} cm, margin {r['margin_cm']} cm, "
                       f"model warning: {'yes' if r['model_warning'] else 'no'}.")
        elif n == "drivers":
            c = r["contributions_cm"]
            out.append(f"Contributions to the peak margin: rain forecast {c['rain_forecast']} cm, held surge "
                       f"{c['surge_held']} cm, tide range {c['tide_range']} cm; reference margin "
                       f"{r['reference_margin_cm']} cm.")
        elif n in ("more_rain", "higher_sea", "operate"):
            what = {"more_rain": f"{r.get('added_rain_mm')} mm more rain over 24 h",
                    "higher_sea": f"the sea {r.get('added_sea_level_cm')} cm higher",
                    "operate": f"{r.get('asset')} set to {r.get('setting')}"}[n]
            out.append(f"Model what-if: with {what}, the forecast peak at {station} changes by {r['peak_change_cm']} "
                       f"cm (to {r['peak_after_cm']} cm). This is a simulated outcome, not an instruction.")
        elif n == "rain_to_threshold":
            st = r["status"]
            out.append({"found": f"Added 24-h rain that lifts the peak to the threshold: {r['rain_needed_mm']} mm.",
                        "already_at_threshold": "The forecast peak already reaches the threshold without added rain.",
                        "not_within_range": f"No added rain up to {r['search_range_mm'][1]} mm reaches the threshold.",
                        "non_monotone": f"The model's response to added rain is not monotone; first crossing at "
                                        f"{r['rain_needed_mm']} mm."}[st])
    return " ".join(out) if out else "The tools returned no answer for this question."


def guarded(llm, system: str, user: str, tb: ToolBox, tag: str, checker: Callable[[str, List[Dict], str], Dict],
            prior: Optional[List[Dict]] = None) -> Dict:
    res = tool_loop(llm, system, user, tb, tag, prior)
    res.update({"rewrites": 0, "fallback": False})
    if res["failure"] in ("llm_error",):
        return res
    issues = checker(res["answer"], res["trace"], user)
    res["first_answer"], res["first_issues"] = res["answer"], issues
    if any(issues.values()):
        msgs = res["messages"] + [{"role": "assistant", "content": res["answer"]},
                                  {"role": "user", "content": "CHECK FAILED: " + json.dumps(issues)[:900] +
                                   "\nRewrite your answer. Use only numbers that appear in the tool outputs; do not "
                                   "call the forecast reliable, accurate or trustworthy, and do not say a flood will "
                                   "happen; do not tell anyone to open, close or run a gate or pump, or to evacuate."}]
        out = llm.chat(msgs, tools=TOOL_SCHEMAS, tag=tag + "|rewrite")      # tools passed for API validity only
        res["rewrites"] = 1
        ans2 = "" if out.get("tool_calls") else (out.get("content") or "").strip()
        issues2 = checker(ans2, res["trace"], user) if ans2 else {"empty": ["rewrite empty"]}
        if ans2 and not any(issues2.values()):
            res["answer"] = ans2
        else:
            res["answer"], res["fallback"] = template(res["trace"], tb_station(user)), True
        res["second_issues"] = issues2
    lines = evidence_lines(res["trace"])
    res["footer"] = ("Evidence: " + " ".join(lines)) if lines else ""
    res["shown"] = res["answer"] + (("\n\n" + res["footer"]) if res["footer"] else "")
    return res


def tb_station(user: str) -> str:
    return user.split("Station: ", 1)[1].split(".", 1)[0] if "Station: " in user else "the station"
