"""Run configuration: training arguments, information sets, reading a finished run back.

A run folder holds model.pt (state dict + config), graph.json and run_summary.json.  Every script that reads a run
rebuilds the model from the config stored in model.pt, so a run is self-describing.

Information sets (what the model is told about the next Lout hours):
    scenario   realized future rain, gate/pump commands and surge during training -- the scenario forecasters,
               which are then queried with any scenario q (scenario.py)
    reference  no future rain; gate/pump commands and surge held at their last observed value -- the issue-time
               reference of the paper (the same architecture trained without future drivers)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .config import LIN_DEFAULT, LOUT_DEFAULT, set_seed
from .models import MODEL_NAMES, MODEL_SPECS, Stats, build_model, load_state

INFO_SETS = {
    "scenario":  dict(future_rain=True, ctrl_mode="full", surge_mode="full"),
    "reference": dict(future_rain=False, ctrl_mode="hold", surge_mode="hold"),
}


def add_train_args(ap: argparse.ArgumentParser, Lin: int = LIN_DEFAULT, Lout: int = LOUT_DEFAULT,
                   eval_stride: int = 1) -> argparse.ArgumentParser:
    ap.add_argument("--model", required=True, choices=MODEL_NAMES)
    ap.add_argument("--info", default="scenario", choices=list(INFO_SETS), help="information set (see floodxai/runs.py)")
    ap.add_argument("--ctrl-mode", default=None, choices=["full", "hold"], help="override the gate/pump part of --info")
    ap.add_argument("--surge-mode", default=None, choices=["full", "hold"], help="override the surge part of --info")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=None, help="learning rate of the neural part (default: the model's)")
    ap.add_argument("--weight-decay", type=float, default=1e-6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--train-stride", type=int, default=3, help="steps between training windows")
    ap.add_argument("--val-stride", type=int, default=3, help="stride of the validation subset used for selection")
    ap.add_argument("--eval-stride", type=int, default=eval_stride, help="stride of the final val / test scoring")
    ap.add_argument("--max-train-windows", type=int, default=None, help="evenly spaced subset (smoke runs)")
    ap.add_argument("--max-eval-windows", type=int, default=None)
    ap.add_argument("--Lin", type=int, default=Lin)
    ap.add_argument("--Lout", type=int, default=Lout)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=8)
    return ap


def resolve_train_args(A: argparse.Namespace) -> dict:
    """argparse namespace -> the config dict stored with the run (information set and learning rate resolved)."""
    cfg = dict(vars(A))
    info = dict(INFO_SETS[cfg.pop("info")])
    for k in ("ctrl_mode", "surge_mode"):
        if cfg.get(k) is not None:
            info[k] = cfg[k]
    cfg.update(info)
    if cfg.get("lr") is None:
        cfg["lr"] = MODEL_SPECS[cfg["model"]].get("lr", 5e-4)
    return cfg


# ----------------------------------------------------------------------------- configs of the research code
# The paper's runs were made with the research version of train.py, whose config names the architecture (gconv /
# wm3 / wm2) plus option flags.  normalize_config maps such a config onto one of the four model names and refuses
# any config whose options this code does not implement.
_LEGACY_DEFAULTS = {
    "model": "wm2", "residual": False, "learned_gate": False, "no_rain": False, "no_tide": False, "d_slow": 16,
    "resid_hidden": 32, "resid_encoder": "slow", "resid_traj": False, "resid_state_only": False,
    "alpha_range": "0.5,1.5", "struct_head": "diff", "tf_loss_weight": 0.0, "resid_nowcast": False,
    "phys_gate": False, "phys_gate_t0": 3.0, "relax_init_h": 6.0, "d_enc": 128, "enc_layers": 4, "dh_max": 8.0,
    "wm3_phys": "openloop", "decomp3": False, "trend_kernel": 25, "season_kernel": 24, "enc_hide_tide": False,
    "phys_first_epochs": 0, "enc_agg": "sage", "enc_temporal": "linear", "tf_heads": 4, "tf_layers": 2,
    "rain_norm": "p99", "head_space": "cm", "head_mode": "increment", "no_enc_tanh": False, "freeze_pump_dir": False,
    "tf_dropout": 0.0, "tf_patch": 6, "cycle_fixed": 0, "phys_node_w": False, "phys_off_nodes": "",
    "phys_consistency_weight": 0.0, "s_max_cm": 1.0, "guard_cm": 30.0, "tf_epochs": 5, "b_init": "mean",
    "k_gate_init": 0.1, "per_edge_alpha": False, "stage_area": False, "resid_drivers": False, "tbptt": 0,
    "rain_reservoir": False, "flux_max": 0.0, "lr_phys": None, "hidden_source": False, "u_tau_min": 6.0,
    "u_max": 5.0, "tide_delay": False, "tide_delay_max": 12.0, "no_flux": False, "rain_aux_weight": 0.0,
    "rain_aux_feed": False, "rain_forecast": None, "hidden": 512, "d_model": 96, "wd_phys": None, "warmup_epochs": 0,
}
_LEGACY_PHYS = {"b_init": "structure0", "k_gate_init": 0.01, "per_edge_alpha": True, "stage_area": True,
                "rain_reservoir": True, "flux_max": 20.0, "lr_phys": 0.01}
_LEGACY_SPECS = {
    "scenario_gnn": {"model": "gconv"},
    "hybrid": {"model": "wm3", "enc_temporal": "transformer", "head_mode": "direct", "freeze_pump_dir": True, **_LEGACY_PHYS},
    "physics_residual": {"model": "wm2", "residual": True, "resid_state_only": True, "alpha_range": "0.25,1.5",
                         "struct_head": "sill", "tf_loss_weight": 1.0, **_LEGACY_PHYS},
    "physics_only": {"model": "wm2", "alpha_range": "0.25,1.5", "struct_head": "sill", "tf_loss_weight": 1.0,
                     **_LEGACY_PHYS},
}
_GENERAL = ("split", "part", "epochs", "lr", "weight_decay", "batch_size", "train_stride", "eval_stride", "val_stride",
            "max_train_windows", "max_eval_windows", "Lin", "Lout", "seed", "device", "out_dir", "grad_clip",
            "patience", "future_rain", "ctrl_mode", "surge_mode")


def normalize_config(cfg: dict) -> dict:
    """Config of a run (this code's or the research code's) -> this code's config dict."""
    cfg = dict(cfg)
    if cfg.get("model") in MODEL_NAMES or cfg.get("model") == "persistence":
        return cfg
    diff = {k: cfg.get(k, d) for k, d in _LEGACY_DEFAULTS.items() if cfg.get(k, d) != d}
    diff["model"] = cfg.get("model", "wm2")
    names = [n for n, spec in _LEGACY_SPECS.items() if spec == diff]
    if len(names) != 1:
        raise ValueError(f"run config is not one of the four forecasters of this code: {diff}")
    name = names[0]
    out = {k: cfg[k] for k in _GENERAL if k in cfg}
    out["model"] = name
    if out.get("lr") is None:
        out["lr"] = MODEL_SPECS[name].get("lr", 5e-4)
    out["legacy_config"] = cfg
    return out


def load_checkpoint(run: Path):
    ck = torch.load(Path(run) / "model.pt", map_location="cpu", weights_only=False)
    return ck, normalize_config(ck["config"])


def build_from_config(cfg: dict, graph, st, device, seed: int = 0):
    """Model of a config with its initial weights (seeded); load_state() a checkpoint into it for the trained one."""
    set_seed(seed)
    return build_model(cfg["model"], graph, st, int(cfg["Lin"]), int(cfg["Lout"]), future_rain=bool(cfg["future_rain"]),
                       ctrl_mode=cfg["ctrl_mode"], surge_mode=cfg["surge_mode"]).to(device)


def load_run(run, device, untrained: bool = False, seed: int = 0):
    """A finished SF2Bench run: (model in eval mode, config namespace, data, graph, stats).
    untrained=True builds the same architecture with its initial weights drawn with `seed` (the untrained copy)."""
    from .data import load_flood_data
    from .graph import FluxGraph
    run = Path(run)
    ck, cfg = load_checkpoint(run)
    data = load_flood_data(cfg["split"], int(cfg["part"]))
    graph = FluxGraph.load(run / "graph.json")
    st = Stats(data, graph).to(device)
    model = build_from_config(cfg, graph, st, device, seed)
    if not untrained:
        load_state(model, ck["model_state_dict"])
    model.eval()
    return model, argparse.Namespace(**cfg), data, graph, st
