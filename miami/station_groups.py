#!/usr/bin/env python3
"""Driver-affected station groups of the observational check, chosen on the VALIDATION year from the data alone.

The groups are fixed before the test year is opened.  The selection uses no model, so the same list serves every
model and cannot favour the model whose response happens to correlate with its own errors:

    rise_i(w)   = observed 48-h peak - last observation              (cm, windows with >= --min-obs observed hours)
    surge(w)    = mean realized surge over the horizon - last observed surge (per tide gauge)
    rain_i(w)   = 48-h realized rain of the station's rain mix (graph.rain_w), SF2Bench units

    surge-affected : max over tide gauges of Pearson r(rise_i, surge) >= --r-min-surge
    rain-affected  : r(rise_i, rain_i) >= --r-min

The window list and observed peaks are read from a scenario-evaluation peaks file (any run of the region).

    python miami/station_groups.py --peaks runs/miami/scenario_gnn_s42/scenario_eval/peaks_val.npz \
        --r-min 0.3 --r-min-surge 0.15 --out runs/miami/groups_S6p1_val.json

Writes <out>.json (rule, per-station correlations) and the two lists <out>_rain.json and <out>_surge.json.

The lists used in the paper are in miami/data/.  The rain group is this script's output on the 2018 validation year
(r >= 0.3, 57 gauges).  For surge no gauge reaches 0.3; the paper's surge group (BBCW10, BBCW8, S123_T) was chosen by
hand after viewing these 2018 correlations, and it is NOT the set that --r-min-surge 0.15 returns: that set has five
gauges (also G93_T, r = 0.216, the largest, and G54_T, r = 0.169).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodxai.data import load_flood_data  # noqa: E402
from floodxai.graph import FluxGraph  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peaks", required=True)
    ap.add_argument("--graph", default=None, help="default: graph.json of the run that wrote --peaks")
    ap.add_argument("--r-min", type=float, default=0.3, help="threshold of the rain group")
    ap.add_argument("--r-min-surge", type=float, default=None, help="threshold of the surge group (default: --r-min)")
    ap.add_argument("--min-obs", type=int, default=40)
    ap.add_argument("--Lin", type=int, default=168)
    ap.add_argument("--Lout", type=int, default=48)
    ap.add_argument("--split", default="S_6")
    ap.add_argument("--part", type=int, default=1)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    pk = Path(A.peaks)
    graph = FluxGraph.load(A.graph or pk.parent.parent / "graph.json")
    z = np.load(pk, allow_pickle=True)
    data = load_flood_data(A.split, A.part)
    names = [str(s) for s in z["names"]]
    Nw = int(z["n_water"])
    b = z["t0"].astype(np.int64) + A.Lin                                # first forecast hour of each window
    S = data.tide_surge                                                  # [G, T]
    sur = np.stack([S[:, bb:bb + A.Lout].mean(1) - S[:, bb - 1] for bb in b], 0)    # [W, G]
    ri = [data.index_of("RAIN", n) for n in graph.rain_names]
    R = data.series["RAIN"][ri]                                          # [Nr, T]
    rsum = np.stack([R[:, bb:bb + A.Lout].sum(1) for bb in b], 0)       # [W, Nr]
    rmix = rsum @ np.asarray(graph.rain_w, np.float64).T                 # [W, Ns]
    rise = z["true_peak"] - z["h_last"]
    ok = z["n_obs"] >= A.min_obs

    def r(x, y):
        if len(x) < 30 or x.std() < 1e-9 or y.std() < 1e-9:
            return float("nan")
        return float(np.corrcoef(x, y)[0, 1])

    per = {}
    for i in range(Nw):
        m = ok[:, i]
        rs = [r(sur[m, g], rise[m, i]) for g in range(sur.shape[1])]
        per[names[i]] = {"n": int(m.sum()), "r_surge": max(rs, key=lambda v: -1e9 if np.isnan(v) else v),
                         "r_surge_per_gauge": rs, "r_rain": r(rmix[m, i], rise[m, i])}
    r_s = A.r_min if A.r_min_surge is None else A.r_min_surge
    surge_st = [n for n, v in per.items() if v["r_surge"] >= r_s]
    rain_st = [n for n, v in per.items() if v["r_rain"] >= A.r_min]
    rs_all = np.array([v["r_surge"] for v in per.values()], float)
    rr_all = np.array([v["r_rain"] for v in per.values()], float)
    out = {"rule": vars(A), "surge_affected": surge_st, "rain_affected": rain_st,
           "r_surge_quantiles": np.nanpercentile(rs_all, [0, 25, 50, 75, 90, 100]).tolist(),
           "r_rain_quantiles": np.nanpercentile(rr_all, [0, 25, 50, 75, 90, 100]).tolist(), "per_station": per}
    json.dump(out, open(A.out, "w"), indent=1)
    json.dump(surge_st, open(A.out.replace(".json", "_surge.json"), "w"))
    json.dump(rain_st, open(A.out.replace(".json", "_rain.json"), "w"))
    print(f"surge-affected ({len(surge_st)}): {surge_st}")
    print(f"rain-affected ({len(rain_st)}): {rain_st}")
    print("r_surge quantiles 0/25/50/75/90/100:", np.round(out["r_surge_quantiles"], 3).tolist())
    print("r_rain  quantiles 0/25/50/75/90/100:", np.round(out["r_rain_quantiles"], 3).tolist())


if __name__ == "__main__":
    main()
