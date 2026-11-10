#!/usr/bin/env python3
"""Q2 scenario changes and Q3 minimum crossing rainfall: forecast margins on a grid of added rain and raised surge.

    python miami/scenario_grid.py --run-dir runs/miami/hybrid_s42 --period test --rain-forecast runs/miami/rain_forecast_S_6_p1_h48.npz

For every issue time (every --issue-step hours of a period) and every canal station i with threshold u_i (training
p95 by default), starting from the issue-time scenario q0 (gate/pump and surge held, rain = statistical forecast):

    r_i(q)  = max_k forecast_i(t+k | q) - u_i                       exceedance margin, cm
    A*      = minimum crossing rainfall: the smallest added 24-h rain (mm at every gauge, a fixed storm shape g
              starting at hour --tau) with r_i >= eps, for stations NOT warned under q0
    s*      = the smallest added surge (cm, ramped over 6 h) with r_i >= eps
    s-      = for stations warned under q0, the surge decrease that brings r_i below -eps
    rain_off_margin = r_i with the forecast rain removed
    joint   = r_i on the full (added rain, added surge) grid: the scenario changes behind Q2

Amounts are read off the grid with linear interpolation between the two grid points that bracket the crossing; each
gets a status: 0 found, 1 none in range, 2 non-monotone (the margin is not monotone in the amount over the grid).
Rain amounts are physical millimetres, converted per gauge with the rain unit factors (rain_unit_factors.py: the
training-period ratio of SF2Bench rain units to the raw DBHYDRO gauge depth).  The storm shape g is the mean
normalised 24-h profile of the 20 largest training-period area-mean storms.  Ranges come from the training period
only: A_max = 99.9th percentile of the area-mean 24-h rain, s range = 0.1th..99.9th percentile of the 48-h surge change.
Output: <run-dir>/scenario_grid[<tag>][_untrained_s<seed>]/cf_<period>.npz and summary_<period>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from floodxai.config import RUNS_DIR, dump_json, now, pick_device  # noqa: E402
from floodxai.data import WindowDataset, to_device  # noqa: E402
from floodxai.runs import load_run  # noqa: E402
from floodxai.scenario import apply_scenario  # noqa: E402


def storm_shape(rain_area: np.ndarray, i0: int, i1: int, n_events: int = 20, L: int = 24) -> np.ndarray:
    """Mean normalised L-hour profile of the n largest non-overlapping L-hour area-mean totals in [i0, i1)."""
    x = rain_area[i0:i1].astype(np.float64)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    tot = cs[L:] - cs[:-L]                                   # tot[k] = sum x[k:k+L]
    order = np.argsort(-tot)
    taken, prof = [], []
    for k in order:
        if any(abs(k - j) < L for j in taken):
            continue
        taken.append(k)
        seg = x[k:k + L]
        if seg.sum() > 0:
            prof.append(seg / seg.sum())
        if len(taken) >= n_events:
            break
    g = np.mean(prof, 0)
    return (g / g.sum()).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--period", default="val")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--rain-forecast", default=str(RUNS_DIR / "miami" / "rain_forecast_S_6_p1_h48.npz"))
    ap.add_argument("--rain-factors", default=str(HERE / "data" / "rain_unit_factors_S6p1.json"))
    ap.add_argument("--issue-step", type=int, default=6, help="hours between issue times")
    ap.add_argument("--threshold", default="p95", choices=["p95", "p99"])
    ap.add_argument("--eps", type=float, default=1.0, help="cm margin")
    ap.add_argument("--nA", type=int, default=41, help="rain grid points for A* (0..A_max)")
    ap.add_argument("--ns", type=int, default=41, help="surge grid points for s* and s-")
    ap.add_argument("--nJ", type=int, default=11, help="points per axis of the joint (rain, surge) grid")
    ap.add_argument("--tau", type=int, default=0, help="start hour of the added storm within the horizon")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--untrained", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    A = ap.parse_args()
    t_start = time.time()
    dev = pick_device(A.device)
    run = Path(A.run_dir)
    model, cfg, data, graph, st = load_run(run, dev, A.untrained, A.seed)
    assert bool(cfg.future_rain) and cfg.ctrl_mode == "full" and cfg.surge_mode == "full", \
        "the scenario grid needs a scenario-input run (trained with the realized future drivers)"
    model.ctrl_mode = model.surge_mode = "full"
    Nw, L = graph.n_water, cfg.Lout
    # ---- units, shape and ranges, all from the training period
    fac = json.load(open(A.rain_factors))
    f = np.array([fac.get(n, {}).get("factor_sfb_per_inch", np.nan) for n in graph.rain_names], np.float64)
    f_med = float(np.nanmedian(f))
    missing = [n for n, v in zip(graph.rain_names, f) if not np.isfinite(v)]
    f = np.where(np.isfinite(f), f, f_med)
    ri = [data.index_of("RAIN", n) for n in graph.rain_names]
    R = data.series["RAIN"][ri].astype(np.float64)                     # [Nr, T] SF2Bench units
    depth_mm = R / f[:, None] * 25.4                                    # per gauge, mm per hour
    i0, i1 = data.periods["train"]
    g24 = storm_shape(R.mean(0), i0, i1)
    a24 = np.convolve(depth_mm.mean(0)[i0:i1], np.ones(24), "valid")
    A_max = float(np.percentile(a24, 99.9))
    S = data.tide_surge.astype(np.float64)                             # [G, T] cm
    ds = (S[:, i0 + 48:i1] - S[:, i0:i1 - 48]).ravel()
    s_lo, s_hi = float(np.percentile(ds, 0.1)), float(np.percentile(ds, 99.9))
    A_grid = np.linspace(0.0, A_max, A.nA)
    s_grid = np.linspace(0.0, s_hi, A.ns)
    s_neg = np.linspace(0.0, s_lo, A.ns)
    A_joint = np.linspace(0.0, A_max, A.nJ)
    s_joint = np.linspace(0.0, s_hi, A.nJ)
    thr = (st.p95 if A.threshold == "p95" else st.p99)[:Nw]            # [Nw] cm
    fac_t = torch.tensor(f / 25.4, dtype=torch.float32, device=dev)   # SF2Bench units per mm
    g_t = torch.tensor(g24, device=dev)
    rain_fc = np.load(A.rain_forecast, allow_pickle=True)["pred"]
    ds_ = WindowDataset(data, graph, A.period, cfg.Lin, cfg.Lout, stride=A.issue_step, max_windows=A.max_windows,
                        rain_forecast=rain_fc)
    dl = torch.utils.data.DataLoader(ds_, batch_size=A.batch_size, shuffle=False, num_workers=0)

    def margin(b, add_mm=None, add_s=None, rain_scale=None):
        """[B, Nw] r_i for the q0 scenario with optional additions; add_* are [B] tensors."""
        rf = b["rain_future_fc"] if rain_scale is None else b["rain_future_fc"] * rain_scale.view(-1, 1, 1)
        bb = dict(b); bb["rain_future_fc"] = rf
        o = apply_scenario(bb, ctrl="hold", surge="hold", rain="fc", add_surge_cm=add_s)
        if add_mm is not None:
            g = torch.zeros(L, device=dev)
            k = min(len(g_t), max(0, L - A.tau))
            g[A.tau:A.tau + k] = g_t[:k]
            o["rain_future"] = o["rain_future"] + (add_mm.view(-1, 1, 1) * fac_t.view(1, -1, 1)) * g.view(1, 1, -1)
        p = model(o)["pred"][:, :Nw]
        return p.max(2).values - thr[None]

    def flip(b, r0, kind, grid, sign):
        """Smallest amount on `grid` that makes sign * r >= eps, linearly interpolated between the two grid points
        that bracket the crossing (one scalar amount per window, shared by all stations).  r0 [B, Nw] = margin at 0."""
        B = r0.shape[0]
        vals = [r0]
        for a in grid[1:]:
            amt = torch.full((B,), float(a), device=dev)
            vals.append(margin(b, add_mm=amt) if kind == "rain" else margin(b, add_s=amt))
        V = torch.stack(vals, 0) * sign                                  # [K, B, Nw]
        hit = V >= A.eps
        first = torch.where(hit.any(0), hit.float().argmax(0), torch.full_like(hit[0], -1, dtype=torch.long))
        mono = (V[1:] - V[:-1] >= -1e-3).all(0)
        G = torch.tensor(grid, device=dev, dtype=torch.float32)
        k = first.clamp(min=1)
        v_hi = V.gather(0, k[None]).squeeze(0)
        v_lo = V.gather(0, (k - 1)[None]).squeeze(0)
        frac = ((A.eps - v_lo) / (v_hi - v_lo).clamp(min=1e-6)).clamp(0, 1)
        interp = G[k - 1] + frac * (G[k] - G[k - 1])
        amount = torch.where(first > 0, interp, torch.where(first == 0, torch.zeros_like(interp),
                                                            torch.full_like(interp, float("nan"))))
        status = torch.where(first >= 0, torch.where(mono, 0, 2), torch.where(mono, 1, 2))   # 0 found, 1 none, 2 non-monotone
        return amount, status, V * sign

    out = {k: [] for k in ("t0", "r_q0", "A_star", "A_status", "s_star", "s_status", "s_minus", "s_minus_status",
                           "rain_off_margin", "joint")}
    with torch.no_grad():
        for bi, batch in enumerate(dl):
            b = to_device(batch, dev)
            b["rain_future_fc"] = b["rain_future"]
            r0 = margin(b)                                                 # [B, Nw]
            A_star, A_st, _ = flip(b, r0, "rain", A_grid, +1.0)
            s_star, s_st, _ = flip(b, r0, "surge", s_grid, +1.0)
            s_m, s_mst, _ = flip(b, r0, "surge", s_neg, -1.0)            # amount here is negative cm
            r_off = margin(b, rain_scale=torch.zeros(r0.shape[0], device=dev))   # forecast rain removed entirely
            J = torch.empty(len(A_joint), len(s_joint), *r0.shape, device=dev)
            for ia, a in enumerate(A_joint):
                for js, s in enumerate(s_joint):
                    am = torch.full((r0.shape[0],), float(a), device=dev)
                    sm = torch.full((r0.shape[0],), float(s), device=dev)
                    J[ia, js] = margin(b, add_mm=am, add_s=sm)
            for k, v in (("t0", b["t0"]), ("r_q0", r0), ("A_star", A_star), ("A_status", A_st), ("s_star", s_star),
                         ("s_status", s_st), ("s_minus", s_m), ("s_minus_status", s_mst), ("rain_off_margin", r_off)):
                out[k].append(v.cpu())
            out["joint"].append(J.permute(2, 0, 1, 3).to(torch.float16).cpu())     # [B, nA, ns, Nw]
            if bi % 10 == 0:
                print(f"[{now()}] batch {bi + 1}/{len(dl)}  {time.time() - t_start:.0f}s", flush=True)
    res = {k: torch.cat(v).numpy() for k, v in out.items()}
    od = run / f"scenario_grid{A.tag}{'_untrained_s%d' % A.seed if A.untrained else ''}"
    od.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(od / f"cf_{A.period}.npz", **res, A_grid=A_grid, s_grid=s_grid, s_neg=s_neg, g24=g24,
                        A_joint=A_joint, s_joint=s_joint, thr=thr.cpu().numpy(), names=np.array(graph.water_names))
    warned = res["r_q0"] >= 0
    summ = {"run": str(run), "period": A.period, "n_issue_times": int(len(res["t0"])), "threshold": A.threshold,
            "eps_cm": A.eps, "A_max_mm_24h": A_max, "s_range_cm": [s_lo, s_hi], "storm_shape_24h": g24.tolist(),
            "tau_h": A.tau, "rain_factor_median": f_med, "gauges_without_factor": missing,
            "share_warned_q0": float(warned.mean()),
            "A_star": {"found": float(((res["A_status"] == 0) & ~warned).sum()),
                       "none_in_range": float(((res["A_status"] == 1) & ~warned).sum()),
                       "non_monotone": float(((res["A_status"] == 2) & ~warned).sum()),
                       "median_mm_found": float(np.nanmedian(np.where((res["A_status"] == 0) & ~warned, res["A_star"], np.nan)))},
            "s_star": {"found": float(((res["s_status"] == 0) & ~warned).sum()),
                       "none_in_range": float(((res["s_status"] == 1) & ~warned).sum()),
                       "non_monotone": float(((res["s_status"] == 2) & ~warned).sum()),
                       "median_cm_found": float(np.nanmedian(np.where((res["s_status"] == 0) & ~warned, res["s_star"], np.nan)))},
            "seconds": time.time() - t_start, "finished": now()}
    dump_json(summ, od / f"summary_{A.period}.json")
    print(json.dumps({k: summ[k] for k in ("n_issue_times", "share_warned_q0", "A_max_mm_24h", "s_range_cm", "A_star", "s_star")}, indent=1))


if __name__ == "__main__":
    main()
