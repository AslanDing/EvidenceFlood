"""Training and evaluation shared by every forecaster and both study systems (Miami-Dade and the simulator).

Recipe (identical for every model):
    * loss       : SmoothL1 on (pred - true) / training std, masked to observed cells; canal group + well group
    * optimiser  : AdamW; the physics-based models train their physical parameters at lr_phys, the neural part at lr
    * schedule   : cosine decay to 5 % of lr over --epochs
    * rollout    : the rolled-out water-balance models (WM2) are teacher-forced with a probability that decays from
                   1 to 0 over the first TF_EPOCHS epochs, and add a one-step teacher-forced loss (MODEL_SPECS)
    * selection  : best loss on the validation selection subset; early stop after --patience epochs without
                   improvement (never before TF_EPOCHS); the test period is scored once, at the end
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn

from .config import now
from .data import to_device
from .metrics import MetricAccumulator
from .models import MODEL_SPECS, NET_PREFIXES

TF_EPOCHS = 5


def masked_loss(pred, true, mask, st, n_water):
    z = (pred - true) / st.state_std[None, :, None]
    l = nn.functional.smooth_l1_loss(z, torch.zeros_like(z), reduction="none") * mask
    lw = l[:, :n_water].sum() / mask[:, :n_water].sum().clamp(min=1)
    le = l[:, n_water:].sum() / mask[:, n_water:].sum().clamp(min=1) if pred.shape[1] > n_water else 0.0
    return lw + le


@torch.no_grad()
def persistence_loss(loader, device, st, n_water, Lout) -> float:
    """Loss of persistence on a loader, in the units of the training loss (a trained model must go below it)."""
    tot, n = 0.0, 0
    for batch in loader:
        b = to_device(batch, device)
        pers = b["h_past"][:, :, -1:].expand(-1, -1, Lout)
        tot += float(masked_loss(pers, b["h_future"], b["mask_future"], st, n_water))
        n += 1
    return tot / max(1, n)


@torch.no_grad()
def evaluate(model, loader, device, st, n_water, Lout):
    """Streaming evaluation of the model and of the persistence and climatology floors on the same windows.
    Returns (metrics dict, per-station NSE of the model)."""
    model.eval()
    stats = st.numpy_stats()
    N = len(stats["mean"])
    accs = {k: MetricAccumulator(stats, N, Lout, device, n_water) for k in ("model", "persistence", "climatology")}
    clim = st.state_mean[None, :, None]
    for batch in loader:
        b = to_device(batch, device)
        accs["model"].update(model(b)["pred"], b["h_future"], b["mask_future"])
        accs["persistence"].update(b["h_past"][:, :, -1:].expand(-1, -1, Lout), b["h_future"], b["mask_future"])
        accs["climatology"].update(clim.expand(b["h_future"].shape[0], -1, Lout), b["h_future"], b["mask_future"])
    res = {k: a.result() for k, a in accs.items()}
    res["n_windows"] = accs["model"].n_windows
    return res, accs["model"].per_station()[0]


def make_optimizer(model, name: str, lr: float, weight_decay: float):
    spec = MODEL_SPECS[name]
    prefixes = NET_PREFIXES.get(spec["arch"])
    if prefixes is None:
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    phys = [p for n, p in model.named_parameters() if not n.startswith(prefixes)]
    nets = [p for n, p in model.named_parameters() if n.startswith(prefixes)]
    return torch.optim.AdamW([{"params": phys, "lr": spec["lr_phys"], "weight_decay": weight_decay},
                              {"params": nets, "lr": lr, "weight_decay": weight_decay}], weight_decay=weight_decay)


def fit(model, name: str, train_loader, sel_loader, device, st, n_water, cfg: dict, out_dir, say, ckpt_extra=None):
    """Train in place; the best state is loaded back into `model` and written to <out_dir>/model.pt on every
    improvement.  Returns (history, best_epoch, best_val_loss)."""
    spec = MODEL_SPECS[name]
    rolled = spec["arch"] == "wm2"
    tf_w = float(spec.get("tf_loss_weight", 0.0))
    lr = float(cfg["lr"])
    opt = make_optimizer(model, name, lr, float(cfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(cfg["epochs"])), eta_min=lr * 0.05)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    history, best, best_state, best_ep, bad = [], float("inf"), None, -1, 0
    t_start = time.time()
    for ep in range(int(cfg["epochs"])):
        model.train()
        t_ep = time.time()
        p_tf = max(0.0, 1.0 - ep / max(1, TF_EPOCHS)) if rolled else 0.0
        tot, nb, n_nan, gsum = 0.0, 0, 0, 0.0
        for batch in train_loader:
            b = to_device(batch, device)
            tf = rolled and (np.random.rand() < p_tf)
            out = model(b, teacher_force=tf)
            loss = masked_loss(out["pred"], b["h_future"], b["mask_future"], st, n_water)
            if rolled and tf_w > 0:
                loss = loss + tf_w * masked_loss(model(b, teacher_force=True)["pred"], b["h_future"],
                                                 b["mask_future"], st, n_water)
            if not torch.isfinite(loss):
                n_nan += 1
                opt.zero_grad()
                continue
            opt.zero_grad()
            loss.backward()
            gc = float(cfg["grad_clip"])
            gn = nn.utils.clip_grad_norm_(model.parameters(), gc if gc > 0 else float("inf"))
            gsum += float(gn)
            opt.step()
            tot += float(loss)
            nb += 1
        sched.step()
        model.eval()
        vt, vn = 0.0, 0
        with torch.no_grad():
            for batch in sel_loader:
                b = to_device(batch, device)
                l = masked_loss(model(b)["pred"], b["h_future"], b["mask_future"], st, n_water)
                if torch.isfinite(l):
                    vt += float(l)
                    vn += 1
        v = vt / max(1, vn)
        rec = {"epoch": ep, "train_loss": tot / max(1, nb), "val_loss": v, "seconds": time.time() - t_ep,
               "lr": opt.param_groups[0]["lr"], "p_teacher_force": p_tf, "nan_batches": n_nan,
               "grad_norm_preclip_mean": gsum / max(1, nb), "wall_s_since_start": time.time() - t_start}
        if hasattr(model, "physical_summary"):
            rec["physical"] = model.physical_summary()
        history.append(rec)
        say(f"  ep{ep:03d} train {rec['train_loss']:.5f} val {v:.5f} tf={p_tf:.2f} nan={n_nan} "
            f"gnorm={rec['grad_norm_preclip_mean']:.2f} {rec['seconds']:.0f}s")
        if v < best:
            best, best_ep, bad = v, ep, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"model_state_dict": best_state, "config": cfg, "n_params": n_par, "best_epoch": best_ep,
                        "best_val_loss": best, **(ckpt_extra or {})}, out_dir / "model.pt")
        else:
            bad += 1
            if bad >= int(cfg["patience"]) and ep >= TF_EPOCHS:
                say(f"  early stop at ep{ep} (best ep{best_ep})")
                break
    if best_state is None:
        raise RuntimeError("no finite validation loss in any epoch")
    model.load_state_dict(best_state)
    say(f"[{now()}] training done: best epoch {best_ep}, val loss {best:.5f}")
    return history, best_ep, best
