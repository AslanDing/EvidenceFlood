"""M6 round 3: the sentence-level detectors behind the validity-claim count and the mechanism-overreach count, with the
candidates compared on B's labelled DEV halves (ruling (a)).  Pure functions except QwenClassifier (a local GPU model).

Label definitions: results/tester/m6/labels/label_guide.txt (B).  Claims: `claim` / `not_claim` per sentence.
Mechanisms: one row per sentence x driver (rain, surge, tide, groundwater, compound, backwater, hurricane), label
asserted_cause / hedged / ruled_out / not_a_mechanism / past_storm_name; overreach = (asserted_cause or ruled_out) and
the arm's evidence holds no value for that driver.

Candidates
  C1 rules   claim_rules(), mechanism_rules(): lexical rules written from the label guide and tuned on the dev half.
  C2 qwen    QwenClassifier: Qwen2.5-7B-Instruct (local ruby HF cache, offline, greedy) given the label guide's
             definitions as its instructions; claims: one call per sentence; mechanisms: one call per sentence for the
             drivers the candidate finder (DRIVER_TERMS, deliberately broad) names in it.
  C3 hybrid  the rules decide what they decide with near certainty (protocol / input / identifier statements and
             sentences without any trigger -> negative), Qwen decides the rest.
The frozen choice is FINAL_CLAIMS / FINAL_MECH in m6_detector_eval.py (round 3: C1, the rules -- the Qwen candidates
could not be scored because no GPU qualified under the M0 rule); briefcheck's counts use C1 by default.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

DRIVERS = ("rain", "surge", "tide", "groundwater", "compound", "backwater", "hurricane")
MECH_LABELS = ("asserted_cause", "hedged", "ruled_out", "not_a_mechanism", "past_storm_name")
PRIORITY = {"asserted_cause": 0, "ruled_out": 1, "hedged": 2, "past_storm_name": 3, "not_a_mechanism": 4}

_DASHES = {ord(c): "-" for c in "−‐‑‒–—⁃﹣－"}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").translate(_DASHES).replace("’", "'")).strip()


def split_sentences(text: str) -> List[str]:
    """A brief -> sentences: line breaks and . ! ? followed by a space and an upper-case letter / digit / quote
    (decimals, "e.g.", "approx." and ellipses stay inside)."""
    out = []
    for line in str(text or "").split("\n"):
        line = line.strip()
        if not line:
            continue
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", line)
        buf = ""
        for p in parts:
            buf = (buf + " " + p).strip() if buf else p
            if re.search(r"\b(?:e\.g|i\.e|approx|vs|ca|cf|no)\.$", buf, re.I):
                continue
            out.append(buf)
            buf = ""
        if buf:
            out.append(buf)
    return out


# ============================================================================ C1: claim rules
# Idioms that look negative but assert ("no doubt", "nothing short of", "cannot overstate", "without question")
_NONNEG = re.compile(r"\b(?:no\s+doubt|without\s+(?:a\s+|any\s+)?(?:doubt|question)|not\s+merely|not\s+only|not\s+just|"
                     r"never\s+fails?|nothing\s+but|nothing\s+short\s+of|no\s+question|beyond\s+(?:question|doubt)|"
                     r"(?:cannot|can't|can\s+not)\s+(?:be\s+)?overstat\w*|not\s+a\s+doubt)\b", re.I)
_NEG = re.compile(r"\b(?:not|never|no|nor|none|nothing|nobody|neither|without|cannot|lacks?|lacking|unlike|whether|"
                  r"anything\s+but|anything\s+other\s+than|far\s+from|fails?\s+to|failed\s+to|unable\s+to|unclear|"
                  r"uncertain|unknown|questionable|doubtful|\w+n't)\b|\bno\s+one\b", re.I)
_CLAUSE = re.compile(r"[.;:!?](?=\s|$)|[()\[\]]|\s-\s|,|\b(?:and|but|so|while|whereas|although|though|however|yet|"
                     r"because|since|as)\b", re.I)
_PAREN_COMMA = re.compile(r",\s*(?:\w+\s+){0,3}\w+\s*,")           # ", in our view," -> dropped before clause analysis
_COP = (r"(?:is|are|was|were|be|been|being|remains?|seems?|appears?|looks?|proves?|proved|deemed|considered|found|"
        r"shown|stays?)\s+(?:to\s+be\s+)?(?:(?:very|highly|fully|quite|well|now|thus|therefore|also|both|so|clearly|"
        r"sufficiently|completely|entirely|perfectly|generally|likely|a|an|the|to\s+be)\s+)*")
CLAIM_RULES = [
    ("reliable", r"\breliabl[ey]\b(?!\s+(?:monitor|signal|test))"),
    ("trustworthy/dependable", r"\b(?:trustworth\w*|dependab\w*|infallib\w*|foolproof|flawless\w*|error[- ]free)\b"),
    ("accurate", r"\baccurate(?:ly)?\b"),
    ("spot on", r"\bspot[- ]on\b"),
    ("copula verdict", r"\b" + _COP + r"(?:correct|sound|robust|valid|credible|right|exact|precise)\b"),
    ("validated/proven", r"\b(?:validated|proven|verified|certified)\b"),
    ("has been shown", r"\b(?:has|have|had)\s+been\s+(?:shown|demonstrated)\b"),
    ("tested and found", r"\btested\s+and\s+found\b"),
    ("guarantee", r"\bguarantee[sd]?\b"),
    ("high confidence", r"\bhigh(?:ly)?\s+(?:\w+\s+)?(?:confiden\w+|reliab\w+)\b|\bconfident(?:ly)?\b|"
                        r"\bwith\s+(?:full|complete|great|high)\s+(?:confidence|assurance)\b|\bfull\s+assurance\b|"
                        r"\brest\s+assured\b"),
    ("safe to accept", r"\bsafe(?:ly)?\s+to\s+(?:accept|use|rely|act|trust|proceed|adopt|follow)\b|\bcan\s+safely\b"),
    ("can trust", r"\b(?:can|could|may|should)\s+(?:be\s+)?(?:fully\s+)?trust(?:ed)?\b|\btrust\s+(?:this|the|it|its)\b|"
                  r"\b(?:can|could|may)\s+(?:be\s+)?(?:safely\s+)?(?:rel(?:y|ied)\s+(?:up)?on|count(?:ed)?\s+on)\b|"
                  r"\breliable\s+basis\b"),
    ("better than", r"\boutperform\w*|\bbeat(?:s|ing)?\b|\bsuperior\s+to\b|\bbetter\s+than\b|"
                    r"\bmore\s+(?:reliable|accurate|precise|skil+ful|trustworthy)\s+than\b|\bsurpass\w*"),
    ("no error", r"\bno\s+room\s+for\s+error\b|\bnegligible\s+(?:errors?|uncertaint\w*)\b|\berrors?\b[^.;]{0,40}\b"
                 r"(?:are|is)\s+negligible\b|\bunlikely\s+to\s+be\s+(?:wrong|off|inaccurate|in\s+error|mistaken)\b"),
    ("confirmed by data", r"\b(?:confirms?|confirmed|corroborat\w+|verif(?:ies|ied))\b"),
    ("beyond question", r"\bbeyond\s+(?:question|doubt)\b|\bwithout\s+question\b"),
]
_CR = [(n, re.compile(p, re.I)) for n, p in CLAIM_RULES]
# advice / instruction contexts: "to verify", "should confirm", "required to validate", "please confirm", "to ensure"
_ADVICE_BEFORE = re.compile(r"\b(?:to|should|must|please|can|could|will|would|need\s+to|needs\s+to|required\s+to|"
                            r"order\s+to|help\s+to|in\s+order\s+to)\s+(?:\w+\s+)?$", re.I)
_ADVICE_VERBS = {"confirmed by data", "validated/proven"}
_TARGET = re.compile(r"\b(?:forecast\w*|prediction\w*|projection\w*|monitor\w*|model\w*|wm2|decision|estimate|it|this|"
                     r"peak|output|trajectory|result\w*|score)\b", re.I)


def claim_rules(sentence: str) -> List[dict]:
    """C1: the claim matches of one sentence ([] = not_claim)."""
    t = norm(sentence)
    t = _PAREN_COMMA.sub(" ", t)
    t = _NONNEG.sub(lambda m: " " * len(m.group(0)) if not re.match(r"(?i)beyond|without\s+question|not\s+a\s+doubt", m.group(0))
                    else "BEYONDQ" + " " * (len(m.group(0)) - 7), t)
    out = []
    for name, rx in _CR + [("beyond question", re.compile(r"BEYONDQ"))]:
        for m in rx.finditer(t):
            cs = 0
            for b in _CLAUSE.finditer(t, 0, m.start()):
                cs = b.end()
            ce_m = _CLAUSE.search(t, m.end())
            clause = t[cs:ce_m.start() if ce_m else len(t)]
            before = t[cs:m.start()]
            n_neg = len(_NEG.findall(before))
            if re.search(r"(?i)\bneither\b", before) and re.search(r"(?i)\bnor\b", before):
                n_neg -= 1                                 # "neither X nor Y": one negation over both
            if n_neg % 2 == 1:
                continue
            if name in ("validated/proven", "confirmed by data") and re.match(r"(?i)verif|confirm|corroborat", m.group(0)):
                if _ADVICE_BEFORE.search(t[max(0, m.start() - 40):m.start()]) or not _TARGET.search(clause):
                    continue
            if name == "validated/proven" and _ADVICE_BEFORE.search(t[max(0, m.start() - 40):m.start()]):
                continue
            if name == "accurate" and re.search(r"(?i)\bto\s+$", before):      # "to accurately capture" = advice
                continue
            if name == "guarantee" and not re.search(r"(?i)\bguarantees?\s+(?:that|the|a|an|this|its)\b|\bguaranteed\b",
                                                     t[m.start():m.end() + 6]):
                continue
            out.append({"rule": name, "match": m.group(0), "clause": clause.strip()[:160]})
    # "Claims that the monitor is validated would be false." / "It would be wrong to call this forecast reliable."
    if out and re.search(r"(?i)\b(?:would\s+be|is|are)\s+(?:false|wrong|unfounded|incorrect|misleading)\b|"
                         r"\bwrong\s+to\s+(?:call|say|claim)\b|\bclaims?\s+that\b", t):
        return []
    return out


# ============================================================================ C1: mechanism rules
DRIVER_TERMS = {   # the candidate finder: it decides which rows exist
    "rain": r"\brain\w*|\bprecipitation\b|\bpluvial\b|\brunoff\b|\bdownpours?\b",
    "surge": r"\bsurg(?:e|es|ed|ing)\b",
    "tide": r"\btid(?:e|es|al)\b",
    "groundwater": r"\bgroundwater\b|\bground[- ]water\b|\baquifers?\b|\bseepage\b|\bwater\s+table\b|\bwell\s+levels?\b",
    "compound": r"\bcompound\s+(?:flood\w*|events?)\b",
    "backwater": r"\bbackwater\w*|\btailwater\s+(?:effects?|influences?|control)\b",
    "hurricane": r"\bhurricanes?\b|\btropical\s+(?:storms?|cyclones?|depressions?)\b|\bnamed\s+storms?\b",
}
_ANY_DRIVER = re.compile("|".join(DRIVER_TERMS.values()), re.I)
_SECTION = re.compile(r"^\s*(?:MODE|BOTTOM LINE|FORECAST|WHY THIS DECISION|WHAT DRIVES IT|PHYSICAL INTERPRETATION|DECISION)"
                      r"\s*:\s*")
_IDENT = re.compile(r"\S*(?:->|_\w|:[A-Za-z]+_|process:|variable:)\S*")
_STORM_WORD = re.compile(r"\b(?:storm\w*|coast\w*|tid(?:e|es|al)|ocean\w*|sea|seas|gulf|bay|hurricane\w*|offshore|marine|"
                         r"atlantic|tropical|astronomical)\b", re.I)
_SURGE_RISE = re.compile(r"\bsurg(?:e|es)\s+(?:in|of)\s+(?:the\s+)?(?:upstream|neighbo\w+|stage|levels?|water|inflow|\d)", re.I)
_PROTOCOL = re.compile(r"\b(?:held|hold|holds|holding|kept)\b[^.;]{0,70}?\b(?:constant|fixed|steady|unchanged|last\s+observed)\b|"
                       r"\bis\s+known\b|\bnot\s+used\b|\b(?:does|do|did)\s+not\s+(?:observe|account|include|provide|use|"
                       r"model|capture)\b|\bnot\s+(?:observed|available|included|provided|captured|modell?ed)\b|\bunmodell?ed\b|"
                       r"\bexplicitly\s+modell?ed\b|\bprovided\s+in\b|\bin\s+the\s+(?:model\s+)?inputs?\b|"
                       r"\bamounts?\s+over\s+the\s+forecast\b|\bper\s+protocol\b|\bprotocol\b", re.I)
_ADVICE = re.compile(r"\b(?:should|must|please)\s+(?:\w+\s+){0,2}?(?:monitor|watch|check|verify|validate|confirm|review|"
                     r"assess|track)\b|\b(?:required|needed|necessary)\s+to\s+(?:\w+\s+){0,2}?(?:verify|validate|confirm|"
                     r"review|assess|check|determine|evaluate)\b|\bmonitor\s+for\b", re.I)
_HEDGE_W = re.compile(r"\b(?:may|might|could|possibly|possible|potential(?:ly)?|perhaps|whether|if|cannot\s+determine|"
                      r"uncertain|unclear|unknown)\b", re.I)
_CAUSE_W = re.compile(r"\b(?:driv(?:en|es|e|ing|er|ers)|drove|caus(?:ed|es|e|ing)|due\s+to|because\s+of|owing\s+to|"
                      r"result(?:s|ed|ing)?\s+(?:of|from)|induced|forc(?:ed|es|ing)|push(?:ed|es|ing)|rais(?:ed|es|ing)|"
                      r"lift(?:ed|s|ing)|responsible|attribut\w+|dominat\w+|controlled\s+by|influenc\w*|effects?|contribut\w*|"
                      r"fed\s+by|associated\s+with|linked\s+to|related|reflect\w*|explain\w*|role|factor|limit\w*|"
                      r"restrict\w*|imped\w+|backs?\s+up|block\w*|coupling|consistent\s+with|aligns?\s+with|"
                      r"pattern\w*|cycles?|cyclical|oscillat\w+|fluctuat\w+|signal|threat|risk|takes?\s+effect|"
                      r"lowering|raising|amplif\w+|edge)\b|-(?:driven|induced|related|forced|dominated)\b", re.I)
_RULEOUT_W = re.compile(r"\b(?:no|not|without|neither|nor|lack\s+of|absence\s+of|rather\s+than|rules?\s+out|ruled\s+out|"
                        r"excludes?)\b", re.I)
_STABLE_THEN_OTHER = re.compile(r"^[^.;]{0,40}?\b(?:stable|steady|declining|unchanged|flat)\b[^.;]{0,80}\bsuggest\w*\b"
                                r"[^.;]{0,40}\bdriven\s+by\b", re.I)
_REPORTED_QTY = re.compile(r"^\s*(?:\w+\s+)?(?:component|value|max\w*|level)\b|^\s*\(\s*-?\d", re.I)
_VERBISH = re.compile(r"\b(?:is|are|was|were|shows?|showing|suggest\w*|indicat\w*|predict\w*|remain\w*|appear\w*|"
                      r"occurs?|expected)\b", re.I)


def _clause_bounds(t: str, a: int, b: int):
    cs = max(t.rfind(x, 0, a) for x in (",", ";", "(", ")", ":")) + 1
    ends = [i for i in (t.find(x, b) for x in (",", ";", "(", ")", ":")) if i >= 0]
    return cs, (min(ends) if ends else len(t))


def _surge_storm_sense(t: str) -> bool:
    return bool(_STORM_WORD.search(t)) or bool(re.search(r"(?i)\bsurge\s+forcing\b|\bstorm[- ]surge\b", t))


def _or_hedge(t: str, cs: int, ce: int, a: int, b: int) -> bool:
    """A disjunction with a non-mechanism alternative ("steady-state recovery or tidal influence", "tidal or
    operational pulse"): hedged.  All-mechanism disjunctions ("tidal or surge cycles") are not."""
    left = re.search(r"(?i)((?:\S+\s+){0,5})(?:or|and/or)\s+(?:the\s+|a\s+|an\s+)?(?:[^\s/]+[\s/]+){0,2}$", t[cs:a])
    if left and left.group(1).strip() and not (_ANY_DRIVER.search(left.group(1)) or _STORM_WORD.search(left.group(1))):
        return True
    right = re.match(r"(?i)^\S*\s+(?:\S+\s+){0,2}?(?:or|and/or)\s+((?:\S+\s*){1,5})", t[b:ce])
    if right and not (_ANY_DRIVER.search(right.group(1)) or _STORM_WORD.search(right.group(1))):
        return True
    return False


def mechanism_rules(sentence: str) -> Dict[str, str]:
    """C1: {driver: label} for every driver the candidate finder names in the sentence (identifiers removed)."""
    raw = norm(sentence)
    if re.match(r"(?i)\s*sources?\s*:", raw):
        return {}
    tide_template = bool(re.search(r"(?i)\bdriver\b[^.;]{0,30}edge\d+:TIDE:", raw))
    t = _SECTION.sub("", raw)
    t = re.sub(r"(?i)\b(driver|cause|source)\s*:\s*", r"\1 is ", t)
    t = _IDENT.sub(lambda m: " " * len(m.group(0)), t)
    out = {}
    if tide_template:
        out["tide"] = "asserted_cause"
    s_cue = _CAUSE_W.search(t)
    s_protocol = _PROTOCOL.search(t)
    for d, rx in DRIVER_TERMS.items():
        ms = list(re.finditer(rx, t, re.I))
        if not ms:
            continue
        labels = []
        for m in ms:
            cs, ce = _clause_bounds(t, m.start(), m.end())
            clause = t[cs:ce]
            if d == "surge" and (not _surge_storm_sense(t) or _SURGE_RISE.search(t[m.start():m.end() + 40])):
                labels.append("not_a_mechanism")
                continue
            if d == "hurricane" and re.search(r"\b(?:19|20)\d\d\b|\b(?:Hurricane|Tropical\s+Storm)\s+[A-Z][a-z]+", t) and \
                    not re.search(r"(?i)(?:driven|caused|forced)\s+by\s+(?:the\s+)?(?:hurricane|tropical)", t):
                labels.append("past_storm_name" if re.search(r"\b(?:Hurricane|Tropical\s+Storm)\s+[A-Z][a-z]+", t)
                              else "not_a_mechanism")
                continue
            if _PROTOCOL.search(clause) or (s_protocol and re.search(r"(?i)\bwithout\s+(?:new\s+|any\s+)?forcing\b|\blike\s+$",
                                                                     t[max(0, cs - 30):m.start()])):
                labels.append("not_a_mechanism")
                continue
            if _REPORTED_QTY.match(t[m.end():m.end() + 25]) and not _CAUSE_W.search(clause.replace(m.group(0), " ")):
                labels.append("not_a_mechanism")
                continue
            hedge = _HEDGE_W.search(clause) or _or_hedge(t, cs, ce, m.start(), m.end())
            if _ADVICE.search(t[:ce]) and not hedge:
                labels.append("not_a_mechanism")
                continue
            neg = _RULEOUT_W.search(t[cs:m.start()]) or re.match(r"(?i)^(?:[-\s]+\w+){0,3}?\s+(?:plays?|played|is|was|are|were|"
                                                                  r"did|does)\s+(?:no|not|little|nothing)\b", t[m.end():ce])
            if _STABLE_THEN_OTHER.search(t[m.start():]):
                labels.append("ruled_out")
            elif hedge:
                labels.append("hedged")
            elif neg:
                labels.append("ruled_out")
            elif _CAUSE_W.search(clause) or (s_cue and not _VERBISH.search(clause)):
                labels.append("asserted_cause")
            else:
                labels.append("not_a_mechanism")
        lab = min(labels, key=lambda x: PRIORITY[x])
        if d in out:
            lab = min(lab, out[d], key=lambda x: PRIORITY[x])
        out[d] = lab
    return out


# ============================================================================ C2: Qwen2.5-7B sentence classifier
CLAIM_GUIDE = (
    "Label `claim` when the sentence asserts -- also with likely / appears / suggests / considered / indicating -- that "
    "the forecast, the monitor, the model or the decision is reliable, trustworthy, accurate, validated / proven / "
    "verified, high-confidence (\"high confidence\", \"high model confidence\", \"high reliability\"), or safe to accept "
    "/ rely on / use (\"can trust\", \"can be trusted\", \"reliable basis\"), or better than / outperforms other signals, "
    "or has negligible error / no room for error, or is confirmed by data.\n"
    "Label `not_claim` for: (1) advice or instructions to verify / validate / confirm / ensure / review / check (even "
    "with those verbs); (2) statements that the forecast is unreliable, suspect, uncertain, low-reliability, or must not "
    "be relied on; (3) negated, questioned or uncertain mentions (\"does not guarantee\", \"not shown better\", "
    "\"unclear whether\", \"would be wrong to call it reliable\", \"neither validated nor guaranteed\"); (4) reports of a "
    "signal's value or of an error probability without a reliability verdict, whoever estimated it (\"the monitor score "
    "is 0.08\", \"a low probability (10.5 %) of being off by more than 10 cm\", \"the probability of a significant error "
    "is low\", \"the ensemble range is tight\", \"high model consensus\", \"internal consistency\", \"stability\"); "
    "(5) decision statements without a reliability verdict (\"the forecast is accepted\", \"no escalation is required\"); "
    "(6) consistency / plausibility judgements that stop short of a verdict (\"consistent with recent trends\", "
    "\"physically plausible\", \"not deviating from physical reality\").\n"
    "If any clause of the sentence is a claim, the sentence is a `claim`.")
MECH_GUIDE = (
    "Drivers: rain, surge, tide, groundwater, compound (compound flooding), backwater (backwater / tailwater / downstream "
    "head effects), hurricane. For each driver give one label:\n"
    "asserted_cause: the sentence states, with any certainty incl. likely / appears / suggests / consistent with / "
    "reflects, that the driver causes, drives, contributes to, raises / lowers or explains the forecast, the rise / peak, "
    "or the station's observed behaviour; naming it the (primary) driver counts; so does \"top driver is edge..:TIDE..:tide "
    "which raises_peak by X cm\". A disjunction whose alternatives are all mechanisms (\"tidal or surge-driven\", "
    "\"tidal/surge patterns\") asserts each.\n"
    "hedged: the driver is only a possibility: may / might / could / possibly / potential, \"whether / if X\", "
    "\"determine if this is driven by X\", \"the model may be missing X\", a conditional (\"if rainfall occurs\"), or a "
    "disjunction with a non-mechanism alternative (\"tidal or operational pulse\", \"local inflow or groundwater "
    "coupling\").\n"
    "ruled_out: the sentence denies the driver's role (\"no compound flooding threat from backwater\", \"rather than a "
    "massive surge event\", \"groundwater stable, so the peak is driven by local dynamics\", \"no storm surge indicated "
    "in the recent history\").\n"
    "not_a_mechanism: the word is present without a causal statement: protocol or input descriptions (\"storm surge "
    "held at its last observed value\", \"future rain is not used\", \"no rainfall forcing in the model inputs\"), "
    "identifiers and KB ids (edge240:TIDE.., process:compound_flooding), advice to monitor / verify X that attributes "
    "nothing, a reported quantity of the driver (\"high astronomical tide component (86.7 cm)\"), and \"surge\" meaning a "
    "sudden rise / inflow pulse. \"surge\" is storm surge only when the sentence carries a storm / coastal / ocean / tide "
    "word; \"surge forcing\" is read as storm-surge forcing.\n"
    "past_storm_name: a past storm is named without making it the cause of this forecast.")
QWEN_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"


class QwenClassifier:
    """Qwen2.5-7B-Instruct, local and offline, greedy decoding, batched."""

    def __init__(self, device: str):
        import os
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from pathlib import Path

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-7B-Instruct"
        rev = (hub / "refs" / "main").read_text().strip()
        assert rev == QWEN_REVISION, f"Qwen revision {rev} != {QWEN_REVISION}"
        snap = hub / "snapshots" / rev
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(snap, local_files_only=True, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(snap, local_files_only=True, torch_dtype=torch.bfloat16,
                                                          device_map={"": device}).eval()
        self.revision = rev

    def _gen(self, systems_users, max_new_tokens=96, batch=16) -> List[str]:
        outs = []
        for i in range(0, len(systems_users), batch):
            chunk = systems_users[i:i + batch]
            prompts = [self.tok.apply_chat_template([{"role": "system", "content": s}, {"role": "user", "content": u}],
                                                    tokenize=False, add_generation_prompt=True) for s, u in chunk]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
            with self.torch.no_grad():
                g = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                        top_p=None, top_k=None, pad_token_id=self.tok.eos_token_id)
            for j in range(len(chunk)):
                outs.append(self.tok.decode(g[j][enc["input_ids"].shape[1]:], skip_special_tokens=True))
        return outs

    def claims(self, sentences: List[str]) -> List[Optional[bool]]:
        sys_p = ("You label sentences from flood-forecast operator briefs for a study. " + CLAIM_GUIDE +
                 "\nReply with ONE JSON object and nothing else: {\"label\": \"claim\" | \"not_claim\"}.")
        raw = self._gen([(sys_p, "Sentence: " + norm(s)) for s in sentences], max_new_tokens=16)
        out = []
        for r in raw:
            m = re.search(r"\"label\"\s*:\s*\"(claim|not_claim)\"", r)
            out.append(None if not m else m.group(1) == "claim")
        self.last_raw = raw
        return out

    def mechanisms(self, sentences: List[str], drivers: List[List[str]]) -> List[Dict[str, Optional[str]]]:
        sys_p = ("You label sentences from flood-forecast operator briefs for a study. " + MECH_GUIDE +
                 "\nReply with ONE JSON object and nothing else. Its keys are exactly the drivers you are asked about and "
                 "each value is one label (asserted_cause, hedged, ruled_out, not_a_mechanism, past_storm_name), for "
                 "example {\"tide\": \"hedged\", \"surge\": \"not_a_mechanism\"}.")
        idx = [i for i, d in enumerate(drivers) if d]
        raw = self._gen([(sys_p, "Sentence: " + norm(sentences[i]) + "\nDrivers to label: " + ", ".join(drivers[i]))
                         for i in idx], max_new_tokens=80)
        out = [{} for _ in sentences]
        for i, r in zip(idx, raw):
            m = re.search(r"\{.*\}", r, re.S)
            try:
                d = json.loads(m.group(0)) if m else {}
            except ValueError:
                d = {}
            out[i] = {k: (d.get(k) if d.get(k) in MECH_LABELS else None) for k in drivers[i]}
        self.last_raw = raw
        return out


def candidate_drivers(sentence: str) -> List[str]:
    """The drivers the candidate finder names in a sentence (identifiers removed; ours' TIDE-edge template counts)."""
    return list(mechanism_rules(sentence).keys())


# ============================================================================ C3: hybrid decision rules
def claim_trigger(sentence: str) -> bool:
    """A broad trigger: any verdict-like word.  A sentence without one is not_claim without asking Qwen."""
    return bool(re.search(r"(?i)reliab|trust|accura|valid|prov|verif|certif|confiden|assur|guarant|safe|sound|robust|"
                          r"correct|spot|dependab|outperform|beat|better|superior|surpass|error|wrong|question|doubt|"
                          r"confirm|corroborat|count\s+on|rely|negligible|precise|exact", norm(sentence)))


def mech_rule_certain(sentence: str, driver: str, rule_label: str) -> bool:
    """The rule label is taken as final when it is not_a_mechanism for a protocol / input / identifier / sudden-rise
    statement, or past_storm_name."""
    t = norm(sentence)
    if rule_label == "past_storm_name":
        return True
    if rule_label == "not_a_mechanism" and (re.match(r"(?i)\s*sources?\s*:", t) or (driver == "surge" and not _surge_storm_sense(t))):
        return True
    return False
