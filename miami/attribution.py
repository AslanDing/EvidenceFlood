#!/usr/bin/env python3
"""Q1 driver attribution: exact three-player Shapley values of each forecast peak (rain, surge, astronomical tide).

    python miami/attribution.py --run-dir runs/miami/hybrid_s42 --period test --rain-forecast runs/miami/rain_forecast_S_6_p1_h48.npz

Reference ("calm") scenario: no rain, no surge, the astronomical tide replaced by the same-phase tide with the
TRAINING-period median 48-h range; gates/pumps held at their issue-time state in every coalition.  Players:
R = the issue-time rain (the statistical forecast), S = the issue-time surge (held), T = the issue-time astronomical
tide.  v(C) = the forecast peak when only the drivers in C take their issue-time value.  With three players there
are 8 coalitions and the Shapley values are exact:

    peak(q0) = v({}) + phi_R + phi_S + phi_T          (checked: efficiency_max_abs_cm in the summary)
    I_RS     = v({R,S,T}) - v({S,T}) - v({R,T}) + v({T})      rain x surge interaction at the issue-time tide

Output per (issue time, canal station), in cm: v({}), the three Shapley values, I_RS, the q0 peak and its margin
to the training p95.  Files: <run-dir>/attribution[_untrained_s<seed>]/attrib_<period>.npz and summary_<period>.json.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from math import factorial
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodxai.config import RUNS_DIR, dump_json, now, pick_device  # noqa: E402
from floodxai.data import WindowDataset, to_device  # noqa: E402
from floodxai.runs import load_run  # noqa: E402
from floodxai.scenario import apply_scenario  # noqa: E402

PLAYERS = ("R", "S", "T")


def median_astro_range(data, L: int) -> np.ndarray:
    """[G] training-period median of the L-hour astronomical-tide range (issue times every 6 h)."""
    i0, i1 = data.periods["train"]
    ast = data.tide_astro[:, i0:i1]
    rng = np.stack([np.array([ast[g, k:k + L].max() - ast[g, k:k + L].min() for k in range(0, ast.shape[1] - L, 6)])
                    for g in range(ast.shape[0])])
    return np.median(rng, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--period", default="test")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--rain-forecast", default=str(RUNS_DIR / "miami" / "rain_forecast_S_6_p1_h48.npz"))
    ap.add_argument("--issue-step", type=int, default=6, help="hours between issue times")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--untrained", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    A = ap.parse_args()
    dev = pick_device(A.device)
    run = Path(A.run_dir)
    model, cfg, data, graph, st = load_run(run, dev, A.untrained, A.seed)
    model.ctrl_mode = model.surge_mode = "full"
    Nw, L = graph.n_water, cfg.Lout
    med_range = torch.tensor(median_astro_range(data, L), dtype=torch.float32, device=dev)          # [G]
    thr = st.p95[:Nw]
    rain_fc = np.load(A.rain_forecast, allow_pickle=True)["pred"]
    ds = WindowDataset(data, graph, A.period, cfg.Lin, cfg.Lout, stride=A.issue_step, max_windows=A.max_windows,
                       rain_forecast=rain_fc)
    dl = torch.utils.data.DataLoader(ds, batch_size=A.batch_size, shuffle=False, num_workers=0)
    coal = [frozenset(c) for k in range(4) for c in itertools.combinations(PLAYERS, k)]
    out = {k: [] for k in ("t0", "v_empty", "phi_R", "phi_S", "phi_T", "I_RS", "peak_q0", "r_q0", "check")}
    with torch.no_grad():
        for batch in dl:
            b = to_device(batch, dev)
            b["rain_future_fc"] = b["rain_future"]
            a = b["astro_future"]
            mu = a.mean(2, keepdim=True)
            cur = (a.max(2, keepdim=True).values - a.min(2, keepdim=True).values).clamp(min=1e-3)
            a_ref = mu + (a - mu) * (med_range.view(1, -1, 1) / cur)
            v = {}
            for c in coal:
                bb = dict(b)
                bb["astro_future"] = a if "T" in c else a_ref
                o = apply_scenario(bb, ctrl="hold", surge="hold" if "S" in c else "zero", rain="fc" if "R" in c else "zero")
                v[c] = model(o)["pred"][:, :Nw].max(2).values                               # [B, Nw]
            n = len(PLAYERS)
            phi = {}
            for p in PLAYERS:
                acc = torch.zeros_like(v[frozenset()])
                for c in coal:
                    if p in c:
                        continue
                    w = factorial(len(c)) * factorial(n - len(c) - 1) / factorial(n)
                    acc = acc + w * (v[c | {p}] - v[c])
                phi[p] = acc
            full = v[frozenset(PLAYERS)]
            irs = v[frozenset("RST")] - v[frozenset("ST")] - v[frozenset("RT")] + v[frozenset("T")]
            out["t0"].append(b["t0"].cpu()); out["v_empty"].append(v[frozenset()].cpu())
            for p in PLAYERS:
                out[f"phi_{p}"].append(phi[p].cpu())
            out["I_RS"].append(irs.cpu()); out["peak_q0"].append(full.cpu()); out["r_q0"].append((full - thr[None]).cpu())
            out["check"].append((v[frozenset()] + phi["R"] + phi["S"] + phi["T"] - full).abs().cpu())
    res = {k: torch.cat(x).numpy() for k, x in out.items()}
    od = run / ("attribution" + ("_untrained_s%d" % A.seed if A.untrained else ""))
    od.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(od / f"attrib_{A.period}.npz", **res, names=np.array(graph.water_names),
                        med_range=med_range.cpu().numpy())
    summ = {"run": str(run), "period": A.period, "n": int(res["t0"].shape[0]),
            "efficiency_max_abs_cm": float(res["check"].max()),
            "mean_abs_phi_cm": {p: float(np.abs(res[f"phi_{p}"]).mean()) for p in PLAYERS},
            "mean_abs_I_RS_cm": float(np.abs(res["I_RS"]).mean()),
            "p99_abs_I_RS_cm": float(np.percentile(np.abs(res["I_RS"]), 99)),
            "median_range_cm": med_range.cpu().numpy().tolist(), "finished": now()}
    dump_json(summ, od / f"summary_{A.period}.json")
    print(summ)


if __name__ == "__main__":
    main()
