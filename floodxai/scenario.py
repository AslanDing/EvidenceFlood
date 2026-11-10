"""Driver scenarios for one forecast window.

A scenario fixes what the model is told about the next Lout hours of each driver:

    ctrl  : "real"  realized gate/pump commands            | "hold"  last observed command repeated
    surge : "real"  realized storm surge                    | "hold"  last observed surge repeated
            "zero"  no surge                                | "alt"   last observed + the surge ANOMALY of another window
    rain  : "real"  realized rain                           | "zero"  no rain
            "fc"    the train-fitted statistical forecast   | "alt"   the realized rain of another window
    astro : always the computed astronomical tide (known ahead of time)

plus two optional additive edits used by the scenario grid (miami/scenario_grid.py):
    add_surge_cm   s  : added to the surge, ramped linearly from 0 to s over the first ramp_h hours
    add_rain       A  : A * g(t - tau) added to every gauge (native rain units per hour), g a fixed shape

The issue-time scenario q0 is ctrl hold, surge hold, rain fc.  Scenarios are applied to the BATCH; the model's own
ctrl_mode / surge_mode must be "full" while a scenario batch is fed (the scripts set that), so the batch is the
only place where the information set is decided.  Surge is edited before astro + surge are summed, because every
model sums them itself (models.build_inputs, WM2.forward, WM3.forward).

The named scenarios below serve the scenario evaluation and the observational check: b_<driver> holds that one
driver at its issue-time value and keeps the others realized; alt_<driver> replaces it by another window's (the
shuffled-driver control).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

CTRL = ("real", "hold")
SURGE = ("real", "hold", "zero", "alt")
RAIN = ("real", "zero", "fc", "alt")

NAMED = {
    "real":       dict(ctrl="real", surge="real", rain="real"),     # upper bound: the future drivers are known
    "q0":         dict(ctrl="hold", surge="hold", rain="fc"),       # what is known at issue time (main row)
    "q0_rain0":   dict(ctrl="hold", surge="hold", rain="zero"),     # issue time, no rain forecast at all
    "b_surge":    dict(ctrl="real", surge="hold", rain="real"),     # everything realized except the surge
    "b_rain":     dict(ctrl="real", surge="real", rain="fc"),       # everything realized except the rain
    "b_both":     dict(ctrl="real", surge="hold", rain="fc"),       # rain and surge at issue time (joint check)
    "alt_surge":  dict(ctrl="real", surge="alt", rain="real"),      # shuffled-driver control for the surge
    "alt_rain":   dict(ctrl="real", surge="real", rain="alt"),      # shuffled-driver control for the rain
}


def _hold(past: torch.Tensor, L: int) -> torch.Tensor:
    return past[:, :, -1:].expand(-1, -1, L).contiguous()


def apply_scenario(b: Dict[str, torch.Tensor], ctrl: str = "real", surge: str = "real", rain: str = "real",
                   add_surge_cm: Optional[torch.Tensor] = None, ramp_h: int = 6,
                   add_rain: Optional[torch.Tensor] = None, rain_shape: Optional[torch.Tensor] = None,
                   rain_start_h: int = 0) -> Dict[str, torch.Tensor]:
    """Return a NEW batch dict whose ctrl_future / surge_future / rain_future encode the scenario.

    Requires in b: the WindowDataset keys, plus "rain_future_true" (realized rain), "rain_future_fc" (the
    statistical forecast, only for rain="fc"), "surge_anom_alt" / "rain_future_alt" (only for "alt").
    add_surge_cm / add_rain: [B] tensors (one value per window) or None."""
    assert ctrl in CTRL and surge in SURGE and rain in RAIN, (ctrl, surge, rain)
    o = dict(b)
    L = b["surge_future"].shape[2]
    if ctrl == "hold" and b["ctrl_past"].shape[1]:
        o["ctrl_future"] = _hold(b["ctrl_past"], L)
    if surge == "hold":
        o["surge_future"] = _hold(b["surge_past"], L)
    elif surge == "zero":
        o["surge_future"] = torch.zeros_like(b["surge_future"])
    elif surge == "alt":
        o["surge_future"] = _hold(b["surge_past"], L) + b["surge_anom_alt"]
    if add_surge_cm is not None:
        ramp = torch.clamp(torch.arange(1, L + 1, device=b["surge_future"].device, dtype=torch.float32) / max(1, ramp_h), max=1.0)
        o["surge_future"] = o["surge_future"] + add_surge_cm.view(-1, 1, 1) * ramp.view(1, 1, -1)
    if rain == "real":
        o["rain_future"] = b["rain_future_true"]
    elif rain == "zero":
        o["rain_future"] = torch.zeros_like(b["rain_future_true"])
    elif rain == "fc":
        o["rain_future"] = b["rain_future_fc"]
    elif rain == "alt":
        o["rain_future"] = b["rain_future_alt"]
    if add_rain is not None:
        assert rain_shape is not None
        g = torch.zeros(L, device=b["rain_future_true"].device)
        k = min(len(rain_shape), max(0, L - rain_start_h))
        g[rain_start_h:rain_start_h + k] = rain_shape[:k].to(g.device)
        o["rain_future"] = o["rain_future"] + add_rain.view(-1, 1, 1) * g.view(1, 1, -1)
    return o


def describe(o: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """What the scenario actually sends, relative to the realized drivers (an inert scenario shows up here)."""
    d = lambda x, y: float((x - y).abs().mean()) if x.numel() else 0.0
    return {"ctrl_vs_real": d(o["ctrl_future"], b["ctrl_future"]),
            "surge_vs_real": d(o["surge_future"], b["surge_future"]),
            "surge_vs_hold": d(o["surge_future"], _hold(b["surge_past"], b["surge_future"].shape[2])),
            "rain_vs_real": d(o["rain_future"], b["rain_future_true"]),
            "rain_sum": float(o["rain_future"].sum(2).mean()) if o["rain_future"].numel() else 0.0,
            "astro_vs_real": d(o["astro_future"], b["astro_future"])}
