"""The adopted simulator settings of beta, applied to every storm and every paired run as a recorded .inp edit.

V5_dampFULL: fixed 1-s routing step (VARIABLE_STEP 0, ROUTING_STEP 00:00:01), inertial damping FULL, and the pump P0
switched ON for the whole run (start-up / shut-off depths 0).  The setting was adopted after comparing the numerical
noise floors of several solver settings; the remaining floor is measured per paired run (cf_truth.py "pert").
V0 is the stock network file unchanged.
"""
from __future__ import annotations

import difflib
from pathlib import Path

V1_1 = [("opt", "VARIABLE_STEP", "0"), ("opt", "ROUTING_STEP", "00:00:01")]
PUMP_ON = [("pump_on",)]
VARIANTS = {
    "V0": [],
    "V5_dampFULL": V1_1 + PUMP_ON + [("opt", "INERTIAL_DAMPING", "FULL")],
}
ADOPTED = "V5_dampFULL"


def apply_variant(path: Path, edits) -> list[str]:
    """Edit the .inp at path in place; returns the changed lines.  Asserts the diff is exactly the edits."""
    lines = path.read_text().splitlines(keepends=True)
    out, sec, done = [], None, set()
    opts = {e[1]: e[2] for e in edits if e[0] == "opt"}
    pump = any(e[0] == "pump_on" for e in edits)
    for line in lines:
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            if sec == "[OPTIONS]":                       # leaving OPTIONS: add the keys that were not present
                for k, v in opts.items():
                    if k not in done:
                        out.insert(len(out) - (1 if out and not out[-1].strip() else 0), f"{k:<20} {v}\n")
                        done.add(k)
            sec = s.upper()
            out.append(line)
            continue
        tok = s.split(";")[0].split()
        if sec == "[OPTIONS]" and tok and tok[0] in opts:
            line = f"{tok[0]:<20} {opts[tok[0]]}\n"
            done.add(tok[0])
        if sec == "[PUMPS]" and tok and pump:
            assert tok[0] == "P0" and tok[4] == "OFF" and float(tok[5]) == 1.0 and float(tok[6]) == 0.5, tok
            line = f"{'P0':<16} {tok[1]:<16} {tok[2]:<16} {tok[3]:<16} ON       0        0\n"
            done.add("pump_on")
        out.append(line)
    want = set(opts) | ({"pump_on"} if pump else set())
    assert done == want, (done, want)
    path.write_text("".join(out))
    diff = [l for l in difflib.ndiff(lines, out) if l[:2] in ("- ", "+ ")]
    assert sum(1 for l in diff if l.startswith("+ ")) == len(want), diff
    return [l.rstrip("\n") for l in diff]
