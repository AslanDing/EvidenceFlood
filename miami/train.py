#!/usr/bin/env python3
"""Train one forecaster on one SF2Bench region (Miami-Dade = split S_6, part 1) and score it on val and test.

    python miami/train.py --model hybrid --info scenario --seed 42 --device cuda:0 --out-dir runs/miami/hybrid_s42
    python miami/train.py --model hybrid --info reference --seed 42 --out-dir runs/miami/hybrid_ref_s42

--model   scenario_gnn | hybrid | physics_residual | physics_only
--info    scenario  (trained with the realized future rain, gate/pump commands and surge; queried with scenarios)
          reference (the issue-time reference: no future rain, commands and surge held at their last value)

Windows: 168 h of history -> 48 h forecast, inside each period (train 2015-2017, val 2018, test 2019 for S_6).
Writes <out-dir>/model.pt (best validation epoch), graph.json, run_summary.json (config, per-epoch history, val/test
metrics with the persistence and climatology floors) and per-station NSE arrays.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodxai.config import Timer, dump_json, now, pick_device, set_seed  # noqa: E402
from floodxai.data import WindowDataset, load_flood_data  # noqa: E402
from floodxai.graph import build_or_load_graph  # noqa: E402
from floodxai.models import Stats, build_model  # noqa: E402
from floodxai.runs import add_train_args, resolve_train_args  # noqa: E402
from floodxai.training import evaluate, fit, persistence_loss  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="S_6")
    ap.add_argument("--part", type=int, default=1)
    ap.add_argument("--rebuild-graph", action="store_true")
    ap.add_argument("--rebuild-data", action="store_true")
    add_train_args(ap)
    A = ap.parse_args()
    rebuild_graph, rebuild_data = A.rebuild_graph, A.rebuild_data
    del A.rebuild_graph, A.rebuild_data
    cfg = resolve_train_args(A)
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

    say(f"[{now()}] start {cfg['model']} split={cfg['split']} part={cfg['part']} seed={cfg['seed']} device={device}")
    say("config: " + json.dumps(cfg))
    tm = Timer()
    data = load_flood_data(cfg["split"], cfg["part"], use_cache=not rebuild_data)
    graph = build_or_load_graph(data, rebuild=rebuild_graph)
    graph.save(out_dir / "graph.json")
    say(f"data+graph ready in {tm.lap():.1f}s")
    Lin, Lout = cfg["Lin"], cfg["Lout"]
    mk_ds = lambda period, stride, mx: WindowDataset(data, graph, period, Lin, Lout, stride=stride, max_windows=mx)
    train_ds = mk_ds("train", cfg["train_stride"], cfg["max_train_windows"])
    val_ds = mk_ds("val", cfg["eval_stride"], cfg["max_eval_windows"])
    sel_ds = mk_ds("val", cfg["val_stride"], cfg["max_eval_windows"])
    test_ds = mk_ds("test", cfg["eval_stride"], cfg["max_eval_windows"])
    mk = lambda ds, sh: torch.utils.data.DataLoader(ds, batch_size=cfg["batch_size"], shuffle=sh, num_workers=0,
                                                    pin_memory=(device.type == "cuda"))
    trL, vaL, teL, selL = mk(train_ds, True), mk(val_ds, False), mk(test_ds, False), mk(sel_ds, False)
    say(f"windows: train={len(train_ds)} val={len(val_ds)} (selection subset {len(sel_ds)}) test={len(test_ds)}; "
        f"state={graph.n_state} (canal {graph.n_water}) ctrl={len(graph.ctrl_names)} rain={len(graph.rain_names)} "
        f"tide={graph.n_tide} ext={graph.n_ext} edges={len(graph.edges)}")

    st = Stats(data, graph).to(device)
    model = build_model(cfg["model"], graph, st, Lin, Lout, future_rain=cfg["future_rain"],
                        ctrl_mode=cfg["ctrl_mode"], surge_mode=cfg["surge_mode"]).to(device)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    say(f"model {cfg['model']}: {n_par} trainable parameters; information set: future rain {cfg['future_rain']}, "
        f"gate/pump {cfg['ctrl_mode']}, surge {cfg['surge_mode']}")
    summary = {"config": cfg, "n_params": n_par, "graph_summary": graph.summary(), "started": now(), "device": str(device)}
    summary["persistence_selection_loss"] = persistence_loss(selL, device, st, graph.n_water, Lout)
    say(f"persistence loss on the selection subset: {summary['persistence_selection_loss']:.5f}")

    summary["history"], summary["best_epoch"], summary["best_val_loss"] = fit(
        model, cfg["model"], trL, selL, device, st, graph.n_water, cfg, out_dir, say)
    torch.save({"model_state_dict": model.state_dict(), "config": cfg, "n_params": n_par,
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
    say(f"[{now()}] TEST canal NSE_med {m.get('water/NSE_median', float('nan')):.4f} "
        f"(persistence {fl.get('water/NSE_median', float('nan')):.4f})  MAE {m.get('water/MAE_cm', float('nan')):.2f} cm "
        f"(persistence {fl.get('water/MAE_cm', float('nan')):.2f})  well NSE_med {m.get('well/NSE_median', float('nan')):.4f}")
    say(f"wrote {out_dir / 'run_summary.json'}")


if __name__ == "__main__":
    main()
