"""The page's chat: agent.guarded (rules prompt, tool loop, evidence lines appended verbatim, checks of numbers,
validity claims and operating instructions, one rewrite, template fallback) plus the earlier turns of the conversation.
The validity-claim and instruction checks read English; a Chinese answer is checked for its numbers only (said on the
page).
"""
from __future__ import annotations

import json
import re
from typing import Dict, List

import agent as A
import check as CK
from tools import ToolBox

CJK = re.compile(r"[一-鿿]")
# the number check reads English units, followed by a word boundary: "20.42 厘米" and "48 小时内" were ungrounded until
# written "20.42 cm " and "48 h 内" (page test, 2026-11-01)
ZH_UNITS = (("厘米", " cm "), ("公分", " cm "), ("毫米", " mm "), ("小时", " h "), ("％", "% "))
ZH_SETTING = {"p99": "常用范围上限（训练期第 99 百分位）", "p1": "常用范围下限（训练期第 1 百分位）"}


def zh_units(text: str) -> str:
    for a, b in ZH_UNITS:
        text = text.replace(a, b)
    return text


def checker(answer: str, trace: List[Dict], user: str) -> Dict:
    return CK.guard_issues(zh_units(answer), trace, user)


def template_zh(trace: List[Dict], station: str) -> str:
    """agent.template in Chinese, for a Chinese question whose answer failed the checks twice."""
    out = []
    for t in trace:
        r = t["result"]
        if not isinstance(r, dict) or "error" in r:
            continue
        n = t["name"]
        if n == "forecast":
            out.append(f"{station} 在发布时刻情景下的模型预报：峰值 {r['forecast_peak_cm']} cm，出现在 +{r['peak_lead_h']} h；"
                       f"高水位阈值 {r['threshold_cm']} cm，距阈值 {r['margin_cm']} cm；模型预警：{'是' if r['model_warning'] else '否'}。")
        elif n == "drivers":
            c = r["contributions_cm"]
            out.append(f"对峰值距阈值的贡献：降雨预报 {c['rain_forecast']} cm，保持的风暴潮 {c['surge_held']} cm，"
                       f"天文潮幅度 {c['tide_range']} cm；不含这三项时的距阈值 {r['reference_margin_cm']} cm。")
        elif n in ("more_rain", "higher_sea", "operate"):
            setting = json.loads(t["arguments"] or "{}").get("setting", "")
            what = {"more_rain": f"24 小时内再多下 {r.get('added_rain_mm')} mm 雨",
                    "higher_sea": f"海面再高 {r.get('added_sea_level_cm')} cm",
                    "operate": f"{r.get('asset')} 调到{ZH_SETTING.get(setting, setting)}"}[n]
            out.append(f"模型假设情景：{what}，{station} 的预报峰值变化 {r['peak_change_cm']} cm（变为 {r['peak_after_cm']} cm）。"
                       f"这是模拟结果，只作为信息，不是操作指令。")
        elif n == "rain_to_threshold":
            st = r["status"]
            out.append({"found": f"让峰值达到阈值所需的 24 小时额外降雨：{r['rain_needed_mm']} mm。",
                        "already_at_threshold": "不加雨时预报峰值已经达到阈值。",
                        "not_within_range": f"额外降雨加到 {r['search_range_mm'][1]} mm 也达不到阈值。",
                        "non_monotone": f"模型对额外降雨的响应不是单调的；第一次越过阈值在 {r['rain_needed_mm']} mm。"}[st])
    return " ".join(out) if out else "工具没有给出这个问题的答案。"


def answer(llm, tb: ToolBox, station: str, message: str, history: List[Dict]) -> Dict:
    prior = [{"role": h["role"], "content": str(h.get("content", ""))[:2000]}
             for h in history if h.get("role") in ("user", "assistant") and h.get("content")]
    ctx = A.context(tb.eng.times(tb.k), station)
    res = A.guarded(llm, A.PROMPTS["rules"], f"{ctx}\n\nQuestion: {message}", tb, "page|" + A.PROMPT_SHA["rules"],
                    checker, prior=prior)
    if res.get("fallback") and CJK.search(message):
        res["answer"] = template_zh(res.get("trace", []), station)
        res["shown"] = res["answer"] + (("\n\n" + res["footer"]) if res.get("footer") else "")
    res.setdefault("shown", res.get("answer", ""))
    tools_used = [{"name": t["name"], "arguments": t["arguments"],
                   "result": {k: v for k, v in t["result"].items() if k != "evidence"} if isinstance(t["result"], dict)
                   else t["result"]} for t in res.get("trace", [])]
    evidence, seen = [], set()
    for t in res.get("trace", []):
        ev = t["result"].get("evidence") if isinstance(t["result"], dict) else None
        if not ev or t["name"] in seen:
            continue
        seen.add(t["name"])
        for name, e in (ev.items() if "on_miami_dade" not in ev else [(t["name"], ev)]):
            arch = e.get("same_architecture_on_simulated_networks") or {}
            evidence.append({"answer": name, "class": e.get("class"), "text": e.get("on_miami_dade"),
                             "arch_class": arch.get("class"), "arch_text": arch.get("verdict"),
                             "detail": arch.get("detail") or e.get("detail"), "caveats": e.get("caveats", [])})
    return {"answer": res.get("answer", ""), "footer": res.get("footer", ""), "shown": res["shown"],
            "evidence_lines": A.evidence_lines(res.get("trace", [])), "evidence": evidence, "tools": tools_used,
            "rewrites": res.get("rewrites", 0), "fallback": res.get("fallback", False),
            "first_issues": res.get("first_issues"), "failure": res.get("failure"), "station": station,
            "issue_time": tb.eng.times(tb.k)["issue_time"]}
