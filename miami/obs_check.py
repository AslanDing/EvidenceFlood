#!/usr/bin/env python3
"""Observational check of a run's driver responses (rain, surge) against observed peaks.

For one run and period, from scenario_eval/peaks_<period>.npz (eval_scenario.py):

    B          = forecast peak with every driver realized except driver D (D at its issue-time value: b_<D>)
    dpred      = peak(all realized) - B          what the model says the realized D changed
    dobs       = observed peak - B               what actually differed from that baseline forecast
    slope      = OLS slope of dobs on dpred      1 = the response has the right size, 0 / negative = unrelated
    sign agree = share of cells with |dpred| > eps where dpred and dobs have the same sign (0.5 = coin flip)

Controls in the same file: the shuffled-driver control replaces the realized D by another window's (alt_<D>); its
slope should be near 0.  The untrained control is the same computation on <run>/scenario_eval_untrained_s0.
--fe: station fixed effects, every quantity demeaned within its station before pooling (the slope "within stations"
of the strict rule).

Cells: (window, station) with at least --min-obs observed hours in the 48-h horizon.  Confidence intervals: block
bootstrap over issue time, blocks of --block-h hours (overlapping windows are not independent).

    python miami/obs_check.py --run runs/miami/hybrid_s42 --period test --stations miami/data/groups_S6p1_val_rain.json --group rain [--fe] [--untrained]

Output: <run>/scenario_eval[_untrained_s0]/obs_check_<period>_<group>[_fe].json (read by obs_judge.py).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodxai.evidence import analyse  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--period", default="val")
    ap.add_argument("--stations", default=None, help="json list of station names (default: all canal stations)")
    ap.add_argument("--group", default="all", help="name of the station group, used in the output file name")
    ap.add_argument("--untrained", action="store_true", help="read scenario_eval_untrained_s0 instead")
    ap.add_argument("--eps", type=float, default=1.0, help="cm; |dpred| above this counts for the sign agreement")
    ap.add_argument("--min-obs", type=int, default=40, help="observed hours (of 48) needed for an observed peak")
    ap.add_argument("--block-h", type=int, default=168)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--fe", action="store_true",
                    help="station fixed effects: demean dpred, dobs and the shuffle response within each station before pooling")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    A = ap.parse_args()
    sub = "scenario_eval_untrained_s0" if A.untrained else "scenario_eval"
    z = np.load(os.path.join(A.run, sub, f"peaks_{A.period}.npz"), allow_pickle=True)
    stations = json.load(open(A.stations)) if A.stations else None
    res = analyse(z, stations, A.eps, A.min_obs, A.block_h, A.n_boot, A.seed, fe=A.fe)
    res["config"] = vars(A)
    for d in ("surge", "rain"):
        if d in res:
            m, sh = res[d]["main"], res[d].get("shuffle", {})
            print(f"{d:5s} slope {m['slope']:+.3f} CI {m['slope_ci95'][0]:+.3f}..{m['slope_ci95'][1]:+.3f}  "
                  f"sign {m['sign_agree']:.3f} (n_big {m['n_big']}, CI {m['sign_ci95'][0]:.3f}..{m['sign_ci95'][1]:.3f})  "
                  f"mean|dpred| {m['mean_abs_dpred']:.3f} cm  n {m['n']} | shuffle slope {sh.get('slope', float('nan')):+.3f}")
    if "joint" in res:
        j = res["joint"]
        print(f"joint: R2 joint {j['joint']['r2']:.4f} vs sum of singles {j['sum_of_singles']['r2']:.4f}; "
              f"mean |interaction| {j['mean_abs_interaction_cm']:.3f} cm")
    out = A.out or os.path.join(A.run, sub, f"obs_check_{A.period}_{A.group}{'_fe' if A.fe else ''}.json")
    json.dump(res, open(out, "w"), indent=1, default=float)
    print("wrote", out)


if __name__ == "__main__":
    main()
