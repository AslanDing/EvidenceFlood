#!/usr/bin/env python3
"""Two gradient-based explanation baselines on the same forecast peaks: integrated gradients and an unconstrained
counterfactual (ForecastCF-style).  Run after scenario_grid.py on the same run and period.

    python miami/xai_baselines.py --run-dir runs/miami/hybrid_s42 --period test --stations miami/data/groups_S6p1_val_surge015.json

1. Integrated gradients (IG) of a station's forecast peak under q0 with respect to every input tensor (baseline =
   all-zero tensors in raw units, 32 steps), summed |IG| per group: history, past rain, future rain, past surge /
   astronomical tide, future surge / astronomical tide, past / future gate-pump commands.  Question asked: is the
   top-ranked DRIVER (future rain vs future surge) the one that crosses the warning threshold with the smaller
   normalised amount (A*/A_max vs s*/s_max from scenario_grid.py)?
2. Unconstrained counterfactual: for a station not warned under q0, gradient descent on an additive change d to EVERY
   input tensor (history included) minimising |d|_1 (each tensor scaled by its training std) until the margin
   r >= eps.  Reported: success rate, the share of |d| mass on the OBSERVED history (which a forecaster cannot
   change) and the share of cases with negative rain anywhere (physically impossible).

Output: <run-dir>/xai_baselines/<period>_<station-file stem>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from floodxai.config import RUNS_DIR, dump_json, now, pick_device, set_seed  # noqa: E402
from floodxai.data import WindowDataset, to_device  # noqa: E402
from floodxai.runs import load_run  # noqa: E402
from floodxai.scenario import apply_scenario  # noqa: E402

GROUPS = {"history": "h_past", "rain_past": "rain_past", "rain_future": "rain_future",
          "surge_past": "surge_past", "astro_past": "astro_past", "surge_future": "surge_future",
          "astro_future": "astro_future", "ctrl_past": "ctrl_past", "ctrl_future": "ctrl_future"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--period", default="test")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--stations", default=str(HERE / "data" / "groups_S6p1_val_rain.json"))
    ap.add_argument("--rain-forecast", default=str(RUNS_DIR / "miami" / "rain_forecast_S_6_p1_h48.npz"))
    ap.add_argument("--n-windows", type=int, default=240, help="issue times sampled evenly from the scenario-grid set")
    ap.add_argument("--ig-steps", type=int, default=32)
    ap.add_argument("--cf-steps", type=int, default=200)
    ap.add_argument("--cf-lr", type=float, default=0.05)
    ap.add_argument("--cf-lambda", type=float, default=0.05)
    ap.add_argument("--eps", type=float, default=1.0)
    ap.add_argument("--max-stations", type=int, default=0, help="random subset of the group (seed 0); 0 = all")
    A = ap.parse_args()
    set_seed(0)
    dev = pick_device(A.device)
    run = Path(A.run_dir)
    model, cfg, data, graph, st = load_run(run, dev, False, 0)
    model.ctrl_mode = model.surge_mode = "full"
    model.eval()
    cf = np.load(run / "scenario_grid" / f"cf_{A.period}.npz", allow_pickle=True)
    names = [str(x) for x in cf["names"]]
    S = [names.index(s) for s in json.load(open(A.stations))]
    if A.max_stations and len(S) > A.max_stations:
        S = sorted(np.random.default_rng(0).choice(S, A.max_stations, replace=False).tolist())
    t0_all = cf["t0"].astype(np.int64)
    pick = np.unique(np.linspace(0, len(t0_all) - 1, A.n_windows).round().astype(int))
    rain_fc = np.load(A.rain_forecast, allow_pickle=True)["pred"]
    ds = WindowDataset(data, graph, A.period, cfg.Lin, cfg.Lout, stride=1, rain_forecast=rain_fc)
    pos = {int(s): i for i, s in enumerate(ds.starts)}           # window of each scenario-grid issue time
    assert all(int(t) in pos for t in t0_all), "scenario-grid issue times are not windows of this period"
    thr = st.p95[:graph.n_water]
    A_max, s_max = float(cf["A_grid"][-1]), float(cf["s_grid"][-1])
    # training-period scales for the |d|_1 penalty (per tensor, per channel)
    i0, i1 = data.periods["train"]
    def chan_std(x):
        return torch.tensor(np.maximum(np.asarray(x, np.float64)[:, i0:i1].std(1), 1e-6), dtype=torch.float32, device=dev)
    wi = [data.index_of("WATER", n) for n in graph.water_names]; ei = [data.index_of("WELL", n) for n in graph.well_names]
    sd = {"h_past": torch.cat([chan_std(data.series["WATER"][wi]), chan_std(data.series["WELL"][ei])]),
          "rain_past": chan_std(data.series["RAIN"][[data.index_of("RAIN", n) for n in graph.rain_names]]),
          "surge_past": chan_std(data.tide_surge), "astro_past": chan_std(data.tide_astro)}
    sd["rain_future"], sd["surge_future"], sd["astro_future"] = sd["rain_past"], sd["surge_past"], sd["astro_past"]
    if len(graph.ctrl_names):
        sd["ctrl_past"] = st.ctrl_std.clamp(min=1e-3); sd["ctrl_future"] = sd["ctrl_past"]
    ig_rows, cf_rows = [], []
    for k in pick:
        item = {kk: v[None] for kk, v in ds[pos[int(t0_all[k])]].items()}
        b = to_device(item, dev)
        b["rain_future_fc"] = b["rain_future"]
        b = apply_scenario(b, ctrl="hold", surge="hold", rain="fc")                # the issue-time scenario q0
        keys = [g for g in GROUPS.values() if g in b and b[g].numel()]
        base = {g: torch.zeros_like(b[g]) for g in keys}
        for i in S:
            r0 = float(cf["r_q0"][k, i])
            # ---- integrated gradients of the peak of station i
            tot = {g: torch.zeros_like(b[g]) for g in keys}
            for a in torch.linspace(1.0 / A.ig_steps, 1.0, A.ig_steps):
                x = {g: (base[g] + a * (b[g] - base[g])).requires_grad_(True) for g in keys}
                bb = dict(b); bb.update(x)
                y = model(bb)["pred"][0, i].max()
                gr = torch.autograd.grad(y, [x[g] for g in keys], allow_unused=True)
                for g, gg in zip(keys, gr):
                    if gg is not None:
                        tot[g] += gg / A.ig_steps
            ig = {name: float(((b[g] - base[g]) * tot[g]).abs().sum()) if g in keys else 0.0 for name, g in GROUPS.items()}
            top_driver_ig = "rain" if ig["rain_future"] >= ig["surge_future"] else "surge"
            a_n = cf["A_star"][k, i] / A_max if cf["A_status"][k, i] == 0 else np.inf
            s_n = cf["s_star"][k, i] / s_max if cf["s_status"][k, i] == 0 else np.inf
            easiest = "none" if not (np.isfinite(a_n) or np.isfinite(s_n)) else ("rain" if a_n <= s_n else "surge")
            ig_rows.append({"t0": int(t0_all[k]), "station": names[i], "r_q0": r0, "ig": ig,
                            "top_group": max(ig, key=ig.get), "top_driver_ig": top_driver_ig, "easiest_flip": easiest})
            # ---- unconstrained counterfactual, only for stations not warned
            if r0 >= 0:
                continue
            d = {g: torch.zeros_like(b[g], requires_grad=True) for g in keys}
            opt = torch.optim.Adam([d[g] for g in keys], lr=A.cf_lr)
            ok = False
            for _ in range(A.cf_steps):
                bb = dict(b)
                for g in keys:
                    sc = sd.get(g)
                    bb[g] = b[g] + d[g] * (sc.view(1, -1, 1) if sc is not None and sc.numel() == b[g].shape[1] else 1.0)
                r = model(bb)["pred"][0, i].max() - thr[i]
                if float(r) >= A.eps:
                    ok = True
                    break
                l1 = sum(d[g].abs().sum() for g in keys)
                loss = torch.relu(A.eps - r) + A.cf_lambda * l1
                opt.zero_grad(); loss.backward(); opt.step()
            mass = {g: float(d[g].detach().abs().sum()) for g in keys}
            tot_m = sum(mass.values()) or 1e-12
            neg_rain = bool(((b["rain_future"] + d["rain_future"].detach() * sd["rain_future"].view(1, -1, 1)) < -1e-6).any()) \
                if "rain_future" in keys else False
            neg_rain = neg_rain or bool(((b["rain_past"] + d["rain_past"].detach() * sd["rain_past"].view(1, -1, 1)) < -1e-6).any())
            cf_rows.append({"t0": int(t0_all[k]), "station": names[i], "success": ok,
                            "share_on_observed_history": (mass.get("h_past", 0) + mass.get("rain_past", 0) + mass.get("surge_past", 0)
                                                          + mass.get("astro_past", 0) + mass.get("ctrl_past", 0)) / tot_m,
                            "share_on_future_rain_surge": (mass.get("rain_future", 0) + mass.get("surge_future", 0)) / tot_m,
                            "negative_rain": neg_rain})
    known = [r for r in ig_rows if r["easiest_flip"] != "none"]
    summ = {"run": str(run), "period": A.period, "stations": A.stations, "n_station_windows": len(ig_rows),
            "ig_top_group_counts": {g: sum(r["top_group"] == g for r in ig_rows) for g in GROUPS},
            "ig_driver_matches_easiest_flip": (float(np.mean([r["top_driver_ig"] == r["easiest_flip"] for r in known]))
                                               if known else float("nan")),
            "n_with_a_flip": len(known),
            "cf_n": len(cf_rows), "cf_success": float(np.mean([r["success"] for r in cf_rows])) if cf_rows else float("nan"),
            "cf_mean_share_on_observed_history": float(np.mean([r["share_on_observed_history"] for r in cf_rows])) if cf_rows else float("nan"),
            "cf_mean_share_on_future_rain_surge": float(np.mean([r["share_on_future_rain_surge"] for r in cf_rows])) if cf_rows else float("nan"),
            "cf_share_negative_rain": float(np.mean([r["negative_rain"] for r in cf_rows])) if cf_rows else float("nan"),
            "finished": now()}
    od = run / "xai_baselines"
    od.mkdir(parents=True, exist_ok=True)
    tag = Path(A.stations).stem
    dump_json({"summary": summ, "ig": ig_rows, "cf": cf_rows}, od / f"{A.period}_{tag}.json")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
