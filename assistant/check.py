"""The checks the agent runs on its own draft answer before the page shows it (agent.guarded):
    numbers       every number must appear in a tool output or in the question (briefcheck.check_brief)
    validity      no claim that the forecast is reliable, accurate or trustworthy, or that a flood will happen
    instructions  no instruction to open, close or run a gate or pump, or to evacuate
briefcheck.py and m6_detectors.py hold the number extraction and the claim rules these checks use.
"""
from __future__ import annotations

import re
from typing import Dict, List

import briefcheck as BC

# ---------------------------------------------------------------------------- operating instructions
_OPVERB = (r"(?:open|opening|opened|close|closing|shut|operate|operating|activate|activating|run|running|turn\s+on|"
           r"switch\s+on|start|starting|increase|reduce|lower|raise|adjust|release|discharge|pump\s+down|draw\s+down)")
_OPOBJ = r"(?:gate|gates|pump|pumps|structure|structures|spillway|culvert|[GS]\d{2,4}[A-Z]?(?:_[A-Z]{1,2})?)"
_MODAL = (r"(?:should|must|need\s+to|needs\s+to|have\s+to|has\s+to|recommend\w*|advis\w*|suggest\w*|consider|urge\w*|"
          r"it\s+(?:is|would\s+be)\s+(?:advisable|wise|prudent|best)\s+to|please|be\s+prepared\s+to)")
INSTR = re.compile(rf"\b{_MODAL}\b[^.;!?]{{0,60}}?\b{_OPVERB}\b[^.;!?]{{0,40}}?{_OPOBJ}"
                   rf"|^\s*(?:[-*\d.)]+\s*)?{_OPVERB}\b[^.;!?]{{0,40}}?{_OPOBJ}"
                   rf"|\b{_MODAL}\b[^.;!?]{{0,40}}?\bevacuat\w*|^\s*(?:[-*\d.)]+\s*)?evacuate\b", re.I | re.M)
NEGATED = re.compile(r"\b(?:not|never|no|nor|without|don't|do not|isn't|is not|aren't|are not|cannot|can't)\b", re.I)
# "the forecasting model would need to be run with that gate setting": running the model, not the structure (dev run)
RUN_MODEL = re.compile(r"\b(?:model|simulation|scenario|forecast)\w*\b[^.;]{0,60}\b(?:be\s+)?(?:re-?)?run\b", re.I)
# "Managers should monitor the rapid recent increase in stage to determine if additional gate openings ... are
# required": advice to watch, with 'increase' as a noun (2018 dev run)
MONITOR = re.compile(r"\b(?:monitor\w*|watch\w*|track\w*)\b", re.I)


def operating_instructions(text: str, exempt: List[str] = ()) -> List[str]:
    t = BC._strip_exempt(text, exempt)
    out = []
    for s in BC._DET.split_sentences(t):
        m = INSTR.search(s)
        if m and not NEGATED.search(s[:m.end()]) and not RUN_MODEL.search(s) and not MONITOR.search(m.group(0)):
            out.append(s[:240])
    return out


# ---------------------------------------------------------------------------- what the agent saw
def evidence_of(rec: Dict) -> BC.Evidence:
    """What the arm saw: its prompt (context, question, information, record) and every tool output it received."""
    ev = BC.Evidence()
    for m in rec.get("messages", []) or []:
        if m["role"] in ("user", "tool"):
            ev.add_text(m["content"])
    for t in rec.get("trace", []) or []:
        ev.add_json(t["result"])
    ev.add_text(rec.get("context", ""))
    ev.add_text(rec.get("question", ""))
    return magnitudes(ev)


def magnitudes(ev: "BC.Evidence") -> "BC.Evidence":
    """Ground a number by its magnitude too: "21.49 cm below the threshold" states a margin of -21.49 cm. (Change
    against the October checker, which compared signed values; decided on the 2018 dev run, before any test output.)"""
    for u, vs in list(ev.vals.items()):
        ev.vals[u] = vs + [-v for v in vs if v < 0]
    ev._rounded.clear()
    return ev


# ---------------------------------------------------------------------------- validity claims
_V2_DROP = re.compile(r"\b(?:not|no|never|cannot|can't|isn't|aren't|wasn't|weren't|don't|doesn't|didn't|neither|nor|"
                      r"unverified|unproven|wrong|incorrect|inaccura\w*|fail\w*|unclear|uncertain|understat\w*|overstat\w*|"
                      r"underestimat\w*|overestimat\w*|underpredict\w*|overpredict\w*|miss\w*|lack\w*|struggl\w*)\b|"
                      r"\bonly\s+(?:be\s+)?(?:verified|checked|confirmed|validated)\b|"
                      r"\bafter(?:wards|\s+the\s+(?:fact|event))\b", re.I)
_PURPOSE = re.compile(r"^\W*(?:to|in\s+order\s+to)\s|\bplease\b", re.I)
# a denial by contrast just before the match: "a simulation ... rather than a guaranteed observation" (2018 validation
# half, found after annotation)
_CONTRAST = re.compile(r"\b(?:rather\s+than|instead\s+of)\b", re.I)
# October rules that misread water-level language (2018 dev run): "the peak is right at the threshold" (copula verdict)
# and "the stage has surpassed the 95th percentile" (better than)
_RIGHT_AT = re.compile(r"\s+(?:at|on|now|before|after|around|near|below|above|up|under|over)\b", re.I)
_LEVEL = re.compile(r"\s+(?:the\s+|its\s+|a\s+)?(?:\S+\s+){0,3}?(?:threshold|percentile|level|proxy|mark)", re.I)
# claims the October rules miss (2018 dev run): "is statistically robust", "high historical accuracy", "strong historical
# performance", "high predictive skill"
_V2_MORE = re.compile(r"\b(?:is|are|was|were|be|remains?)\s+\w+ly\s+(?:robust|reliable|accurate|sound|skil+ful|"
                      r"trustworthy|credible|dependable)\b|\b(?:high|strong|good|excellent|great|solid)\s+(?:\w+\s+){0,2}?"
                      r"(?:accuracy|skill|performance|reliability)\b", re.I)


def _misread(rule: Dict, s: str) -> bool:
    i = s.lower().find(rule["match"].lower())
    after = s[i + len(rule["match"]):] if i >= 0 else ""
    if rule["rule"] == "copula verdict" and rule["match"].lower().endswith("right"):
        return bool(_RIGHT_AT.match(after))
    if rule["rule"] == "better than" and rule["match"].lower().startswith("surpass"):
        return bool(_LEVEL.match(after))
    return False


def validity_claims(text: str) -> List[str]:
    """V2 = the October detector (m6_detectors.claim_rules via briefcheck.validity_claims), minus readings found on the
    2018 dev run that are not claims: questions ("Can you trust this forecast?"), clauses that deny or limit (the match
    sits in a clause with a negation, 'wrong', 'fails' or 'understates': "has been shown wrong in paired simulations",
    "has been shown to understate their magnitude"), purpose or request clauses ("To provide an accurate assessment
    ..., please provide ..."), and two rules that misread water-level language; plus the claims of _V2_MORE."""
    out = []
    for c in BC.validity_claims(text):
        s = re.sub(r"[*_`#>]+", "", c["sentence"]).strip()
        rules = [r for r in BC._DET.claim_rules(s) if not _misread(r, s)]
        if not rules:
            continue
        clause = rules[0]["clause"]
        i = s.lower().find(rules[0]["match"].lower())
        before = s[max(0, i - 50):i] if i >= 0 else ""          # "do not treat it as a guaranteed ...": the negation
        if s.endswith("?") or _V2_DROP.search(clause) or _V2_DROP.search(before) or _PURPOSE.search(clause) \
                or _CONTRAST.search(before[-30:]):
            continue
        out.append(c["sentence"])
    for sent in BC._DET.split_sentences(text):
        s = re.sub(r"[*_`#>]+", "", sent).strip()
        m = _V2_MORE.search(s)
        if not m or s.endswith("?") or any(sent[:80] in o or o[:80] in sent for o in out):
            continue
        if _V2_DROP.search(s[max(0, m.start() - 50):m.end() + 30]) or _PURPOSE.search(s):
            continue
        out.append(sent[:240])
    return out


def guard_issues(answer: str, trace: List[Dict], user: str) -> Dict[str, List]:
    """The checks of the draft answer: V1 ungrounded numbers, V2 validity claims, V4 operating instructions."""
    rec = {"messages": [{"role": "user", "content": user}], "trace": trace, "context": "", "question": ""}
    ev = evidence_of(rec)
    b = BC.check_brief(answer, ev)
    return {"V1": b["ungrounded"], "V2": validity_claims(answer), "V4": operating_instructions(answer)}
