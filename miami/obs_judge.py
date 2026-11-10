#!/usr/bin/env python3
"""Verdicts of the observational check over the three seeds of each model, under the two rules of the paper.

    python miami/obs_judge.py --rule pooled --period test
    python miami/obs_judge.py --rule strict --period test

Reads <runs>/<model>_s<seed>/scenario_eval/obs_check_<period>_<group>[_fe].json (obs_check.py) and the untrained
copy's file under <model>_s42/scenario_eval_untrained_s0/.  Both rules require all three seeds to pass.

pooled  (one slope over all cells, files without fixed effects; fixed before the Miami-Dade 2019 test year)
    1. slope in [0.5, 2.0] and slope CI lower bound > 0
    2. sign-agreement CI lower bound > 0.5
    3. |shuffled-driver slope| < 0.5 * slope
    and the untrained copy must NOT meet both 1 and 2 (else "CANNOT SEPARATE").
strict  (slope within stations: the _fe files)
    0. informative: n_big >= 100 cells with |dpred| > eps and mean |dpred| >= 0.1 cm (else "NO INFORMATION")
    1. slope in [0.75, 1.33] and slope CI lower bound > 0
    2. sign-agreement CI lower bound > 0.5 and sign agreement >= the untrained copy's + 0.10
    3. |shuffled-driver slope| < 0.25 * slope
    and the untrained copy must not meet both 1 and the first half of 2 (else "CANNOT SEPARATE").
Output: <runs>/obs_judge_<rule>_<period>.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodxai.config import RUNS_DIR  # noqa: E402
from floodxai.evidence import pooled_criteria  # noqa: E402
from floodxai.names import MODEL_NAMES  # noqa: E402

SEEDS = (42, 43, 44)


def strict_crit(m, unt_sign=None):
    s, ci, sg, sgci = m["slope"], m["slope_ci95"], m["sign_agree"], m["sign_ci95"]
    c0 = m["n_big"] >= 100 and m["mean_abs_dpred"] >= 0.1
    c1 = (0.75 <= s <= 1.33) and ci[0] > 0
    c2a = sgci[0] == sgci[0] and sgci[0] > 0.5
    c2b = True if (unt_sign is None or unt_sign != unt_sign) else (sg >= unt_sign + 0.10)
    return c0, c1, c2a, c2b


def judge_pooled(files, unt_file, drv):
    seeds = []
    for s, f in files:
        r = json.load(open(f))[drv]
        mm, sh = r["main"], r["shuffle"]
        ok1, ok2 = pooled_criteria(mm)
        ok3 = abs(sh["slope"]) < 0.5 * mm["slope"] if mm["slope"] > 0 else False
        seeds.append({"seed": s, "slope": mm["slope"], "slope_ci95": mm["slope_ci95"], "sign": mm["sign_agree"],
                      "sign_ci95": mm["sign_ci95"], "shuffle_slope": sh["slope"], "mean_abs_dpred": mm["mean_abs_dpred"],
                      "c1": ok1, "c2": ok2, "c3": ok3})
    u = json.load(open(unt_file))[drv]["main"]
    u1, u2 = pooled_criteria(u)
    if len(seeds) < len(SEEDS):
        verdict = f"INCOMPLETE ({len(seeds)} seeds)"
    else:
        trained_ok = all(x["c1"] and x["c2"] and x["c3"] for x in seeds)
        verdict = ("PASS" if trained_ok and not (u1 and u2) else
                   "CANNOT SEPARATE (untrained also meets 1 and 2)" if trained_ok else "FAIL")
    return {"verdict": verdict, "seeds": seeds,
            "untrained": {"slope": u["slope"], "slope_ci95": u["slope_ci95"], "sign": u["sign_agree"],
                          "sign_ci95": u["sign_ci95"], "c1": u1, "c2": u2}}


def judge_strict(files, unt_file, drv):
    u = json.load(open(unt_file))[drv]["main"]
    u0, u1, u2a, _ = strict_crit(u)
    seeds = []
    for s, f in files:
        r = json.load(open(f))[drv]
        mm, sh = r["main"], r.get("shuffle", {"slope": float("nan")})
        c0, c1, c2a, c2b = strict_crit(mm, u["sign_agree"])
        c3 = mm["slope"] > 0 and abs(sh["slope"]) < 0.25 * mm["slope"]
        seeds.append({"seed": s, "slope": mm["slope"], "ci": mm["slope_ci95"], "sign": mm["sign_agree"],
                      "shuffle": sh["slope"], "n_big": mm["n_big"], "mean_abs_dpred": mm["mean_abs_dpred"],
                      "c0": c0, "c1": c1, "c2": c2a and c2b, "c3": c3})
    if len(seeds) < len(SEEDS):
        verdict = f"INCOMPLETE ({len(seeds)} seeds)"
    elif not all(x["c0"] for x in seeds):
        verdict = "NO INFORMATION"
    elif all(x["c1"] and x["c2"] and x["c3"] for x in seeds):
        verdict = "CANNOT SEPARATE" if (u1 and u2a) else "PASS"
    else:
        verdict = "FAIL"
    return {"verdict": verdict, "seeds": seeds,
            "untrained": {"slope": u["slope"], "sign": u["sign_agree"], "c1": u1, "c2a": u2a}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", required=True, choices=["pooled", "strict"])
    ap.add_argument("--period", default="test")
    ap.add_argument("--runs", default=str(RUNS_DIR / "miami"))
    ap.add_argument("--models", default=",".join(MODEL_NAMES))
    ap.add_argument("--groups", default="rain:rain,surge:surge", help="group:driver pairs (group = obs_check.py --group)")
    A = ap.parse_args()
    sfx = "_fe" if A.rule == "strict" else ""
    out = {}
    for gd in A.groups.split(","):
        grp, drv = gd.split(":")
        for m in A.models.split(","):
            name = f"obs_check_{A.period}_{grp}{sfx}.json"
            unt = os.path.join(A.runs, f"{m}_s{SEEDS[0]}", "scenario_eval_untrained_s0", name)
            files = [(s, os.path.join(A.runs, f"{m}_s{s}", "scenario_eval", name)) for s in SEEDS]
            files = [(s, f) for s, f in files if os.path.exists(f)]
            if not files or not os.path.exists(unt):
                print(f"{grp:6s} {m:17s} missing files ({name})")
                continue
            r = (judge_strict if A.rule == "strict" else judge_pooled)(files, unt, drv)
            out[f"{grp}|{drv}|{m}"] = r
            sl = " ".join("%+.3f" % x["slope"] for x in r["seeds"])
            sg = " ".join("%.3f" % x["sign"] for x in r["seeds"])
            print(f"{grp:6s} {m:17s} {r['verdict']:16s} slopes {sl} | sign {sg} | "
                  f"untrained slope {r['untrained']['slope']:+.3f} sign {r['untrained']['sign']:.3f}")
    path = os.path.join(A.runs, f"obs_judge_{A.rule}_{A.period}.json")
    json.dump(out, open(path, "w"), indent=1, default=float)
    print("wrote", path)


if __name__ == "__main__":
    main()
