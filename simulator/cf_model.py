#!/usr/bin/env python3
"""Paired runs, model side: the same driver changes as cf_truth.py, fed to every trained model, step for step.

    python simulator/cf_model.py --device cuda:0        # -> cf/model/<run>_<variant>.npz, cf/model_index.json

For each issue time of cf/plan.json the model window is the one whose past ends at t_i (start = 4 t_i - 24 steps inside
the storm) and whose 24-step future is the simulated window.  Every scenario keeps the controls held (as in training) and
starts from the realized drivers q, then:
    A<a>      rain_future += a in x 25.4 / 24 mm per step x the run's recorded rain constant (uniform over 24 steps)
    s<s>      surge_future += s ft x 30.48 x ramp_k, ramp_k = min(0.25 k / 1 h, 1), k = 1..24 (the simulated ramp)
    sh_<rst>  lower case = reference: r -> rain_future = 0; s -> surge_future = 0; t -> astro_future = a_i + c (astro - a_i),
              a_i = astro at t_i, c = (training median 6-h astro range, cf/plan.json) / (range of astro over t_i .. t_i + 6 h)
Variants: none; half / reversed = the altered-input variants, the model fed q0 + a (q_X - q0), a = 0.5 / -1,
q0 = (rain 0, surge held), for every scenario X ('reversed' feeds negative rain).  Untrained = same architecture, init
seed 0 (seed-42 folder).
Output per config: peak_cm [n_issue, n_runs, 209] (max over the 24 steps), runs, storm_ids.  "pert" is not run on the
model side (a model has no numerical noise floor of that kind).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sim_paths import CF_DIR as OUT, MODELS_DIR, SEEDS  # noqa: E402  (also puts this folder and the repository on sys.path)
from floodxai.config import pick_device  # noqa: E402
from floodxai.data import to_device  # noqa: E402
from floodxai.names import MODEL_NAMES  # noqa: E402
from floodxai.scenario import apply_scenario  # noqa: E402

from beta_data import BetaWindows  # noqa: E402
from eval_beta import load_run  # noqa: E402


def scenario(b, q, name, c_rain, R_med_cm):
    o = dict(q)
    L = q["surge_future"].shape[2]
    if name.startswith("sh_"):
        R, S, T = (ch.isupper() for ch in name[3:])
        if not R:
            o["rain_future"] = torch.zeros_like(q["rain_future"])
        if not S:
            o["surge_future"] = torch.zeros_like(q["surge_future"])
        if not T:
            a_i = b["astro_past"][:, :, -1:]
            full = torch.cat([a_i, b["astro_future"]], 2)
            R6 = full.max(2, keepdim=True).values - full.min(2, keepdim=True).values
            o["astro_future"] = a_i + (R_med_cm / R6) * (b["astro_future"] - a_i)
        return o
    if name == "base":
        return o
    for part in name.split("_"):
        if part.startswith("A"):
            o["rain_future"] = o["rain_future"] + float(part[1:]) * 25.4 / 24.0 * c_rain
        elif part.startswith("s"):
            ramp = torch.clamp(torch.arange(1, L + 1, device=b["surge_future"].device, dtype=torch.float32) * 0.25, max=1.0)
            o["surge_future"] = o["surge_future"] + float(part[1:]) * 30.48 * ramp.view(1, 1, -1)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(MODELS_DIR))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--only", default="", help="comma list of config names to run (debug)")
    ap.add_argument("--models", default=",".join(MODEL_NAMES))
    ap.add_argument("--variants", default="none,half,reversed")
    ap.add_argument("--no-untrained", action="store_true")
    ap.add_argument("--out-sub", default="model", help="output folder under cf/")
    A = ap.parse_args()
    plan = json.loads((OUT / "plan.json").read_text())
    names = [r for r in plan["runs"] if r not in ("pert", "pertpost")]
    R_med_cm = plan["astro_range_median_ft"] * 30.48
    dev = pick_device(A.device)
    models = A.models.split(",")
    configs = [(f"{m}_s{s}", v, False) for m in models for s in SEEDS for v in A.variants.split(",")]
    if not A.no_untrained:
        configs += [(f"{m}_s42", "none", True) for m in models]
    OUT_M = OUT / A.out_sub
    OUT_M.mkdir(parents=True, exist_ok=True)
    index = []
    for run, variant, untrained in configs:
        tag = f"{run}_{'untrained' if untrained else variant}"
        if A.only and tag not in A.only.split(","):
            continue
        model, cfg, data, graph, st, bt = load_run(Path(A.runs) / run, dev, untrained, 0)
        model.ctrl_mode = model.surge_mode = "full"            # the batch alone decides the information set
        c_rain = float(bt["rain_mult"])
        ds = BetaWindows(data, "test", cfg.Lin, cfg.Lout, stride=2)
        sids = list(data.storm_ids)
        starts = []
        for s in plan["storms"]:
            e = sids.index(s["storm"])
            assert data.split[e] == 2, "issue storms must be test storms"
            starts.append(e * data.T_ep + int(round(s["t_issue_h"] * 4)) - cfg.Lin)
        ds.starts = np.array(starts, np.int64)
        b = to_device(torch.utils.data.default_collate([ds[k] for k in range(len(ds))]), dev)
        q = apply_scenario(b, ctrl="hold", surge="real", rain="real")
        a_var = {"none": None, "half": 0.5, "reversed": -1.0}[variant]
        q0 = apply_scenario(b, ctrl="hold", surge="hold", rain="zero")
        peaks = []
        with torch.no_grad():
            for nm in names:
                o = scenario(b, q, nm, c_rain, R_med_cm)
                if a_var is not None:
                    o = dict(o)
                    o["rain_future"] = q0["rain_future"] + a_var * (o["rain_future"] - q0["rain_future"])
                    o["surge_future"] = q0["surge_future"] + a_var * (o["surge_future"] - q0["surge_future"])
                    o["ctrl_future"] = q0["ctrl_future"]
                peaks.append(model(o)["pred"].max(2).values.float().cpu().numpy())
        P = np.stack(peaks, 1)                                    # [n_issue, n_runs, N]
        np.savez_compressed(OUT_M / f"{tag}.npz", peak_cm=P.astype(np.float32), runs=np.array(names),
                            storm_ids=np.array([s["storm"] for s in plan["storms"]]), rain_mult=c_rain,
                            true_window_peak_cm=b["h_future"].max(2).values.float().cpu().numpy(),
                            h_last_cm=b["h_past"][:, :, -1].float().cpu().numpy())
        index.append({"tag": tag, "run": run, "variant": "untrained" if untrained else variant, "rain_mult": c_rain})
        print(f"{tag}: peaks {P.shape}, base-scenario mean peak {P[:, 0].mean():.2f} cm", flush=True)
        del model
        torch.cuda.empty_cache()
    if not A.only:
        (OUT / f"{A.out_sub}_index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
