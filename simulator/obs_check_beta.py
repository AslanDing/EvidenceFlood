#!/usr/bin/env python3
"""The observational check applied to the simulator runs, where the true response is known: do its rules accept the
trained models and reject the altered-input variants (half / reversed responses)?  Uses floodxai.evidence unchanged.

    python simulator/obs_check_beta.py groups --exclude J56,J57
    python simulator/obs_check_beta.py run   --period test --variants none,half,reversed [--fe]
    python simulator/obs_check_beta.py judge --period test --rule pooled [--fe] [--variant half]
    python simulator/obs_check_beta.py judge --period test --rule strict [--variant half]

Same definitions as miami/obs_check.py: b = forecast peak with driver D held at its issue-time value; dpred = peak(real) - b;
dobs = observed peak - b; slope = OLS of dobs on dpred; sign agreement on |dpred| > eps = 1 cm; shuffle control =
scenario alt_<D>; untrained control = scenario_eval_untrained_s0 of the seed-42 run folder.  --fe: station (node) fixed
effects -- dpred, dobs and the shuffle response are demeaned within each node before pooling.
Beta changes:
  * every step is observed, so min_obs = Lout = 24 (all steps);
  * confidence intervals: block bootstrap over STORMS (block_h = T_ep = 192 = one block per storm), 500 resamples;
  * node groups (from the graph, not from data or models): rain = nodes that receive subcatchment runoff (rain_w > 0);
    surge = state nodes within 10 hops of OUT0; minus --exclude (J56 / J57, whose own series oscillate).
Judge rules: pooled = the pooled rule of miami/obs_judge.py (on the pooled files, or on the _fe files with --fe);
strict = slope, sign and shuffle criteria of the strict rule on the _fe files, informativeness on the pooled files.
Output files: <run>/<eval dir>/obs_check_<period>_<group>[_fe].json; judge: <runs>/obs_judge_<rule>_<period>[_<variant>][_fe].json.
"""
from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np

from sim_paths import MODELS_DIR, SEEDS, storms_dir  # noqa: E402  (also puts this folder and the repository on sys.path)
from floodxai.evidence import analyse, pooled_criteria  # noqa: E402
from floodxai.names import MODEL_NAMES  # noqa: E402

GROUPS = {"rain": "rain", "surge": "surge"}


def node_groups(exclude=()):
    from beta_graph import build_beta_graph
    g = build_beta_graph()
    rain = [n for i, n in enumerate(g.state_names) if g.rain_w[i].sum() > 0 and n not in exclude]
    adj = {}
    for e in g.edges:
        adj.setdefault(e.a, set()).add(e.b)
        adj.setdefault(e.b, set()).add(e.a)
    root = g.n_state                                      # OUT0
    d, q = {root: 0}, deque([root])
    while q:
        u = q.popleft()
        for v in adj.get(u, ()):
            if v not in d:
                d[v] = d[u] + 1
                q.append(v)
    surge = [g.state_names[i] for i in range(g.n_state) if d.get(i, 99) <= 10 and g.state_names[i] not in exclude]
    return g, rain, surge, {g.state_names[i]: d.get(i) for i in range(g.n_state)}


def cmd_groups(a):
    excl = [x for x in a.exclude.split(",") if x]
    g, rain, surge, hops = node_groups(excl)
    from beta_data import BetaData
    z = np.load(a.npz)
    data = BetaData(a.npz, g)
    p95 = data.stats["WATER"]["p95"]
    rim = z["maxdepth_ft"] * 30.48
    cannot = [n for n, p, r in zip(g.state_names, p95, rim) if p >= r - 5.0]
    out = {"npz": a.npz, "excluded": excl, "rain_nodes": rain, "surge_nodes_within_10_hops": surge, "n_rain": len(rain),
           "n_surge": len(surge), "surge_hops": {n: hops[n] for n in surge},
           "threshold": "per node training-period p95 of depth (cm), = Stats.p95",
           "p95_cm": dict(zip(g.state_names, map(float, p95))), "rim_cm": dict(zip(g.state_names, map(float, rim))),
           "n_nodes_p95_ge_rim_minus_5cm": len(cannot), "nodes_p95_ge_rim_minus_5cm": cannot,
           "threshold_nodes": [n for n in g.state_names if n not in cannot and n not in excl],
           "states6_p95_cm": {s: float(p95[g.state_names.index(s)]) for s in ("J33", "J64", "J98", "J102", "ST0", "ST2")},
           "states6_rim_cm": {s: float(rim[g.state_names.index(s)]) for s in ("J33", "J64", "J98", "J102", "ST0", "ST2")}}
    runs = Path(a.runs)
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "groups.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_rain", "n_surge", "excluded", "n_nodes_p95_ge_rim_minus_5cm", "nodes_p95_ge_rim_minus_5cm",
                                         "states6_p95_cm", "states6_rim_cm")}, indent=1))
    print("threshold nodes:", len(out["threshold_nodes"]))


def sub_of(variant, untrained=False):
    return "scenario_eval" + ("" if variant == "none" else f"_{variant}") + ("_untrained_s0" if untrained else "")


def cmd_run(a):
    runs = Path(a.runs)
    G = json.loads((runs / "groups.json").read_text())
    sts = {"rain": G["rain_nodes"], "surge": G["surge_nodes_within_10_hops"]}
    models = [m for m in a.models.split(",") if m] if a.models else MODEL_NAMES
    todo = [(runs / f"{m}_s{s}" / sub_of(v)) for v in a.variants.split(",") for m in models for s in SEEDS]
    if "none" in a.variants.split(","):
        todo += [(runs / f"{m}_s42" / sub_of("none", True)) for m in models]
    sfx = "_fe" if a.fe else ""
    for d in todo:
        z = np.load(d / f"peaks_{a.period}.npz", allow_pickle=True)
        T_ep = int(z["T_ep"])
        for grp, st in sts.items():
            res = analyse(z, st, a.eps, a.min_obs, T_ep, a.n_boot, a.seed, fe=a.fe)
            res["config"] = {"period": a.period, "group": grp, "eps": a.eps, "min_obs": a.min_obs, "block": "storm",
                             "block_h": T_ep, "n_boot": a.n_boot, "seed": a.seed, "fe": a.fe,
                             "n_storms": int(len(np.unique(z["storm_id"]))), "n_nodes": len(st)}
            f = d / f"obs_check_{a.period}_{grp}{sfx}.json"
            f.write_text(json.dumps(res, indent=1, default=float))
            drv = GROUPS[grp]
            m = res[drv]["main"]
            print(f"{d.parent.name:11s} {d.name:30s} {grp:10s}{sfx:3s} slope {m['slope']:+.3f} CI {m['slope_ci95'][0]:+.3f}..{m['slope_ci95'][1]:+.3f} "
                  f"sign {m['sign_agree']:.3f} (CI {m['sign_ci95'][0]:.3f}..{m['sign_ci95'][1]:.3f}, n_big {m['n_big']}) "
                  f"mean|dpred| {m['mean_abs_dpred']:.3f} r2 {m['r2']:.3f} | shuffle {res[drv]['shuffle']['slope']:+.3f}", flush=True)


def judge_strict(runs, m, variant, period, grp, drv):
    """Strict rule.  FE files for slope / sign / shuffle, pooled files for 'informative'."""
    def load(s, untrained, fe):
        sub = sub_of("none" if untrained else variant, untrained)
        return json.loads((runs / f"{m}_s{s}" / sub / f"obs_check_{period}_{grp}{'_fe' if fe else ''}.json").read_text())[drv]
    u = load(42, True, True)["main"]
    u_sign = u["sign_agree"] if u["sign_agree"] == u["sign_agree"] else 0.5        # no |dpred| > 1 cm cell -> 0.5
    u1 = (0.75 <= u["slope"] <= 1.33) and u["slope_ci95"][0] > 0
    u2 = u["sign_ci95"][0] > 0.5 if u["sign_ci95"][0] == u["sign_ci95"][0] else False
    seeds = []
    for s in SEEDS:
        fe, po = load(s, False, True), load(s, False, False)
        mm, sh = fe["main"], fe["shuffle"]
        info = po["main"]["n_big"] >= 100 and po["main"]["mean_abs_dpred"] >= 0.1
        c1 = (0.75 <= mm["slope"] <= 1.33) and mm["slope_ci95"][0] > 0
        c2 = (mm["sign_ci95"][0] > 0.5 if mm["sign_ci95"][0] == mm["sign_ci95"][0] else False) and \
             (mm["sign_agree"] >= u_sign + 0.10 if mm["sign_agree"] == mm["sign_agree"] else False)
        c3 = abs(sh["slope"]) < 0.25 * mm["slope"] if mm["slope"] > 0 else False
        seeds.append({"seed": s, "informative": bool(info), "fe_slope": mm["slope"], "fe_slope_ci95": mm["slope_ci95"],
                      "fe_sign": mm["sign_agree"], "fe_sign_ci95": mm["sign_ci95"], "fe_shuffle": sh["slope"],
                      "n_big": po["main"]["n_big"], "mean_abs_dpred": po["main"]["mean_abs_dpred"], "c1": c1, "c2": c2, "c3": c3})
    if not all(x["informative"] for x in seeds):
        verdict = "UNINFORMATIVE"
    elif all(x["c1"] and x["c2"] and x["c3"] for x in seeds):
        verdict = "CANNOT SEPARATE (untrained meets 1 and 2a)" if (u1 and u2) else "PASS"
    else:
        verdict = "FAIL"
    return {"verdict": verdict, "seeds": seeds, "untrained": {"fe_slope": u["slope"], "fe_sign": u["sign_agree"], "c1": u1, "c2a": u2}}


def cmd_judge(a):
    runs = Path(a.runs)
    sfx = "_fe" if a.fe else ""
    out = {}
    models = [m for m in a.models.split(",") if m] if a.models else MODEL_NAMES
    vs = "" if a.variant == "none" else f"_{a.variant}"
    if a.rule == "strict":
        for grp, drv in GROUPS.items():
            for m in models:
                r = judge_strict(runs, m, a.variant, a.period, grp, drv)
                out[f"{drv}|{m}"] = r
                print(f"strict {drv:5s} {m:17s} {r['verdict']:12s} FE slopes {' '.join('%+.3f' % x['fe_slope'] for x in r['seeds'])} | "
                      f"FE sign {' '.join('%.3f' % x['fe_sign'] for x in r['seeds'])} | FE shuffle {' '.join('%+.3f' % x['fe_shuffle'] for x in r['seeds'])} | "
                      f"informative {[x['informative'] for x in r['seeds']]} | crit {[(x['c1'], x['c2'], x['c3']) for x in r['seeds']]} | "
                      f"untrained FE slope {r['untrained']['fe_slope']:+.3f} sign {r['untrained']['fe_sign']:.3f}")
        (runs / f"obs_judge_strict_{a.period}{vs}.json").write_text(json.dumps(out, indent=1))
        return
    for grp, drv in GROUPS.items():
        for m in models:
            seeds = []
            for s in SEEDS:
                r = json.loads((runs / f"{m}_s{s}" / sub_of(a.variant) / f"obs_check_{a.period}_{grp}{sfx}.json").read_text())[drv]
                mm, sh = r["main"], r["shuffle"]
                ok1, ok2 = pooled_criteria(mm)
                ok3 = abs(sh["slope"]) < 0.5 * mm["slope"] if mm["slope"] > 0 else False
                seeds.append({"seed": s, "slope": mm["slope"], "slope_ci95": mm["slope_ci95"], "sign": mm["sign_agree"],
                              "sign_ci95": mm["sign_ci95"], "shuffle_slope": sh["slope"], "mean_abs_dpred": mm["mean_abs_dpred"],
                              "r2": mm["r2"], "n_big": mm["n_big"], "c1": ok1, "c2": ok2, "c3": ok3})
            u = json.loads((runs / f"{m}_s42" / sub_of("none", True) / f"obs_check_{a.period}_{grp}{sfx}.json").read_text())[drv]
            um = u["main"]
            u1, u2 = pooled_criteria(um)
            trained_ok = all(x["c1"] and x["c2"] and x["c3"] for x in seeds)
            verdict = ("PASS" if trained_ok and not (u1 and u2) else
                       "CANNOT SEPARATE (untrained also meets 1 and 2)" if trained_ok else "FAIL")
            out[f"{drv}|{m}"] = {"verdict": verdict, "seeds": seeds,
                                 "untrained": {"slope": um["slope"], "slope_ci95": um["slope_ci95"], "sign": um["sign_agree"],
                                               "sign_ci95": um["sign_ci95"], "mean_abs_dpred": um["mean_abs_dpred"],
                                               "shuffle_slope": u["shuffle"]["slope"], "c1": u1, "c2": u2}}
            sl = " ".join("%+.3f" % x["slope"] for x in seeds)
            sg = " ".join("%.3f" % x["sign"] for x in seeds)
            sh = " ".join("%+.3f" % x["shuffle_slope"] for x in seeds)
            crit = [(x["c1"], x["c2"], x["c3"]) for x in seeds]
            print(f"pooled {drv:5s} {m:17s} {verdict:10s} slopes {sl} | sign {sg} | shuffle {sh} | untrained slope "
                  f"{um['slope']:+.3f} sign {um['sign_agree']:.3f} (c1 {u1}, c2 {u2}) | crit per seed {crit}")
    (runs / f"obs_judge_pooled_{a.period}{vs}{sfx}.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["groups", "run", "judge"])
    ap.add_argument("--runs", default=str(MODELS_DIR))
    ap.add_argument("--npz", default=str(storms_dir() / "dataset.npz"))
    ap.add_argument("--exclude", default="J56,J57")
    ap.add_argument("--period", default="test")
    ap.add_argument("--variants", default="none")
    ap.add_argument("--variant", default="none")
    ap.add_argument("--fe", action="store_true")
    ap.add_argument("--models", default="", help="comma list to run a subset (for parallel processes)")
    ap.add_argument("--rule", default="pooled", choices=["pooled", "strict"], help="judge: which rule (strict needs pooled and FE files)")
    ap.add_argument("--eps", type=float, default=1.0)
    ap.add_argument("--min-obs", type=int, default=24)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"groups": cmd_groups, "run": cmd_run, "judge": cmd_judge}[a.cmd](a)


if __name__ == "__main__":
    main()
