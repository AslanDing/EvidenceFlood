#!/usr/bin/env python3
"""Train one forecaster on the beta storms with the same recipe as Miami-Dade (floodxai/training.py).

    python simulator/train_beta.py --model hybrid --seed 42 --device cuda:0 --out-dir runs/simulator/models/hybrid_s42

Differences to miami/train.py, all in the data: BetaData / BetaWindows replace the SF2Bench loaders; windows are 24
steps of history -> 24 steps (15 min each) of forecast inside one storm; strides count steps.  Information set: the
realized future rain and surge (a scenario forecaster), with the gate / weir / pump settings HELD at their last value
(P0 switches on the J56 depth, so its realized future would leak the future state).

Rain is multiplied by ONE constant c = RAIN_TARGET_P99 / (beta training rain p99), so that the beta rain p99 equals the
median training rain p99 of the Miami-Dade gauges (models.Stats.rain_scale of the Miami-Dade graph, SF2Bench units);
c is recorded in run_summary.json and model.pt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sim_paths import storms_dir  # noqa: E402  (also puts this folder and the repository on sys.path)
from floodxai.config import Timer, dump_json, now, pick_device, set_seed  # noqa: E402
from floodxai.models import Stats, build_model  # noqa: E402
from floodxai.runs import add_train_args, resolve_train_args  # noqa: E402
from floodxai.training import evaluate, fit, persistence_loss  # noqa: E402

from beta_data import BetaData, BetaWindows, beta_rain_p99  # noqa: E402
from beta_graph import build_beta_graph  # noqa: E402

RAIN_TARGET_P99 = 0.016879454255104065     # median training-period p99 of the Miami-Dade rain gauges (SF2Bench units)


def rain_constant(npz) -> dict:
    p99 = beta_rain_p99(npz)
    return {"rain_target_p99": RAIN_TARGET_P99, "rain_beta_p99_mm": p99, "rain_mult": RAIN_TARGET_P99 / p99}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=str(storms_dir() / "dataset.npz"), help="dataset of gen_storms.py collect")
    add_train_args(ap, Lin=24, Lout=24, eval_stride=2)
    ap.set_defaults(ctrl_mode="hold")
    A = ap.parse_args()
    npz = A.npz
    del A.npz
    cfg = resolve_train_args(A)
    cfg["split"] = "SWMM_beta"
    set_seed(cfg["seed"])
    device = pick_device(cfg["device"])
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / "train.log", "a")

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    say(f"[{now()}] start {cfg['model']} beta seed={cfg['seed']} device={device} out={out_dir}")
    say("config: " + json.dumps(cfg))
    tm = Timer()
    graph = build_beta_graph()
    rc = rain_constant(npz)
    data = BetaData(npz, graph, rain_mult=rc["rain_mult"])
    graph.save(out_dir / "graph.json")
    say(f"data+graph ready in {tm.lap():.1f}s; rain constant {rc}")
    Lin, Lout = cfg["Lin"], cfg["Lout"]
    train_ds = BetaWindows(data, "train", Lin, Lout, stride=cfg["train_stride"], max_windows=cfg["max_train_windows"])
    val_ds = BetaWindows(data, "val", Lin, Lout, stride=cfg["eval_stride"], max_windows=cfg["max_eval_windows"])
    sel_ds = BetaWindows(data, "val", Lin, Lout, stride=cfg["val_stride"], max_windows=cfg["max_eval_windows"])
    test_ds = BetaWindows(data, "test", Lin, Lout, stride=cfg["eval_stride"], max_windows=cfg["max_eval_windows"])
    mk = lambda ds, sh: torch.utils.data.DataLoader(ds, batch_size=cfg["batch_size"], shuffle=sh, num_workers=0,
                                                    pin_memory=(device.type == "cuda"))
    trL, vaL, teL, selL = mk(train_ds, True), mk(val_ds, False), mk(test_ds, False), mk(sel_ds, False)
    say(f"windows: train={len(train_ds)} val={len(val_ds)} (selection subset {len(sel_ds)}) test={len(test_ds)}; "
        f"state={graph.n_state} ctrl={len(graph.ctrl_names)} rain={len(graph.rain_names)} tide={graph.n_tide} edges={len(graph.edges)}")

    st = Stats(data, graph).to(device)
    assert abs(float(st.rain_scale[0]) - RAIN_TARGET_P99) < 1e-6 * max(1.0, RAIN_TARGET_P99) + 1e-9, float(st.rain_scale[0])
    model = build_model(cfg["model"], graph, st, Lin, Lout, future_rain=cfg["future_rain"],
                        ctrl_mode=cfg["ctrl_mode"], surge_mode=cfg["surge_mode"]).to(device)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    say(f"model {cfg['model']}: {n_par} trainable parameters; ctrl_mode={model.ctrl_mode} surge_mode={model.surge_mode} "
        f"future_rain={cfg['future_rain']}")
    beta = {**rc, "npz": str(npz), "windows": {"train": len(train_ds), "val": len(val_ds), "val_selection": len(sel_ds),
                                               "test": len(test_ds)}}
    summary = {"config": cfg, "beta": beta, "n_params": n_par, "graph_summary": graph.summary(), "started": now(),
               "device": str(device)}
    summary["persistence_selection_loss"] = persistence_loss(selL, device, st, graph.n_water, Lout)
    say(f"persistence loss on the selection subset: {summary['persistence_selection_loss']:.5f}")

    summary["history"], summary["best_epoch"], summary["best_val_loss"] = fit(
        model, cfg["model"], trL, selL, device, st, graph.n_water, cfg, out_dir, say, ckpt_extra={"beta": beta})
    torch.save({"model_state_dict": model.state_dict(), "config": cfg, "beta": beta, "n_params": n_par,
                "best_epoch": summary["best_epoch"]}, out_dir / "model.pt")

    tm.lap()
    summary["val"], val_nse = evaluate(model, vaL, device, st, graph.n_water, Lout)
    summary["test"], test_nse = evaluate(model, teL, device, st, graph.n_water, Lout)
    np.save(out_dir / "val_nse_per_station.npy", val_nse)
    np.save(out_dir / "test_nse_per_station.npy", test_nse)
    summary["eval_seconds"] = tm.lap()
    if hasattr(model, "physical_summary"):
        summary["physical_final"] = model.physical_summary()
    summary["finished"] = now()
    dump_json(summary, out_dir / "run_summary.json")
    m, fl = summary["test"]["model"], summary["test"]["persistence"]
    say(f"[{now()}] TEST NSE_med {m.get('all/NSE_median', float('nan')):.4f} (persistence {fl.get('all/NSE_median', float('nan')):.4f}) "
        f"MAE {m.get('all/MAE_cm', float('nan')):.2f} cm (persistence {fl.get('all/MAE_cm', float('nan')):.2f})")
    say(f"wrote {out_dir / 'run_summary.json'}")


if __name__ == "__main__":
    main()
