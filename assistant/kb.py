"""Background facts the agent can search (tool kb_search): canal-system variables, processes, the issue-time
scenario, the threshold, what-if answers and the evidence classes (kb.json, built from the project's knowledge base).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
OUT = HERE / "kb.json"


_TOK = re.compile(r"[a-z0-9]+")
_STOP = set("the a an of to in on at is are be and or for with by from it this that as what if how will would can "
            "i my me do does next hours more than".split())


def load() -> Dict:
    return json.loads(OUT.read_text(encoding="utf-8"))


def search(query: str, k: int = 4, kb: Dict = None) -> List[Dict]:
    """Token-overlap ranking (ties keep KB order); facts carry their ids so a reader can cite them."""
    kb = kb or load()
    q = {t for t in _TOK.findall(query.lower()) if t not in _STOP}
    scored = []
    for n, f in enumerate(kb["facts"]):
        toks = set(_TOK.findall((f["id"] + " " + f["text"]).lower()))
        scored.append((-len(q & toks), n, f))
    scored.sort(key=lambda x: (x[0], x[1]))
    return [{"id": f["id"], "text": f["text"]} for s, _, f in scored[:k] if s < 0]
