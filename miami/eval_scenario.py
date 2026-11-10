#!/usr/bin/env python3
"""Score a trained run under named driver scenarios and save every forecast peak.

    python miami/eval_scenario.py --run-dir runs/miami/hybrid_s42 --rain-forecast runs/miami/rain_forecast_S_6_p1_h48.npz
    python miami/eval_scenario.py --run-dir runs/miami/hybrid_s42 --rain-forecast ... --untrained --seed 0

Scenarios (floodxai/scenario.py): real, q0 (issue time: gate/pump and surge held, rain = the statistical forecast),
q0_rain0, b_surge / b_rain / b_both (one driver at its issue-time value, the rest realized), alt_surge / alt_rain
(the driver taken from another window of the same period: the shuffled-driver control).

For every period and scenario it writes the forecast metrics (cm) and, per window and canal / well station, the
forecast PEAK over the horizon and its hour, next to the observed peak (over the observed hours only) and the number
of observed hours.  Output: <run-dir>/scenario_eval[<tag>][_untrained_s<seed>]/summary.json and peaks_<period>.npz.

Checks written to the summary: the first batch is run both with the model's own information set and through the
equivalent scenario, and the max |difference| is recorded; what each scenario actually sends and how far each
moved the forecast relative to "real" are recorded too, so an inert scenario is visible.
--untrained builds the same architecture with its initial weights (the untrained copy, seed --seed).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodxai.config import dump_json, now, pick_device  # noqa: E402
from floodxai.data import WindowDataset, to_device  # noqa: E402
from floodxai.metrics import MetricAccumulator  # noqa: E402
from floodxai.runs import load_run  # noqa: E402
from floodxai.scenario import NAMED, apply_scenario, describe  # noqa: E402


class ScenarioDataset(WindowDataset):
    """WindowDataset plus, per window, the drivers of ANOTHER window of the same period 9 to 45 days away (the
    shuffled-driver control): its surge anomaly relative to its own issue hour, and its realized rain."""

    def __init__(self, *a, alt_seed: int = 0, alt_min_days: int = 9, alt_max_days: int = 45, **kw):
        super().__init__(*a, **kw)
        lo = int(self.starts.min()) if len(self.starts) else 0
        hi = int(self.starts.max()) if len(self.starts) else 0
        rng = np.random.default_rng(alt_seed)
        cand = np.arange(lo, hi + 1)
        alt = np.empty(len(self.starts), np.int64)
        for k, s in enumerate(self.starts):
            dd = np.abs(cand - s)
            ok = cand[(dd >= alt_min_days * 24) & (dd <= alt_max_days * 24)]
            if len(ok) == 0:
                ok = cand[dd >= alt_min_days * 24] if (dd >= alt_min_days * 24).any() else cand
            alt[k] = int(rng.choice(ok))
        self.alt = alt

    def __getitem__(self, k):
        item = super().__getitem__(k)
        s2 = int(self.alt[k])
        b2, c2 = s2 + self.Lin, s2 + self.Lin + self.Lout
        item["surge_anom_alt"] = self.tide_surge[:, b2:c2] - self.tide_surge[:, b2 - 1:b2]
        item["rain_future_alt"] = self.rain[:, b2:c2]
        item["alt_t0"] = torch.tensor(s2)
        return item


def load_rain_forecast(path, graph, Lout):
    z = np.load(path, allow_pickle=True)
    if [str(x) for x in z["rain_names"]] != list(graph.rain_names):
        sys.exit("rain forecast gauge order does not match the graph")
    if int(z["horizon"]) != int(Lout):
        sys.exit(f"rain forecast horizon {int(z['horizon'])} != Lout {Lout}")
    return z["pred"]


def masked_peak(x, m):
    """x, m: [B, N, L] -> (max over observed hours, argmax hour, n observed)."""
    xm = torch.where(m > 0, x, torch.full_like(x, -1e9))
    v, i = xm.max(2)
    return v, i, m.sum(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--periods", default="val,test")
    ap.add_argument("--scenarios", default="real,q0,q0_rain0,b_surge,b_rain,b_both,alt_surge,alt_rain")
    ap.add_argument("--rain-forecast", default=None, help="npz from make_rain_forecast.py (needed by rain=fc)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-stride", type=int, default=1)
    ap.add_argument("--max-eval-windows", type=int, default=None)
    ap.add_argument("--untrained", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="init seed of --untrained and seed of the alt-window draw")
    ap.add_argument("--tag", default="")
    A = ap.parse_args()
    run = Path(A.run_dir)
    dev = pick_device(A.device)
    t0 = time.time()
    model, cfg, data, graph, st = load_run(run, dev, A.untrained, A.seed)
    trained_modes = (model.ctrl_mode, model.surge_mode, bool(cfg.future_rain))
    scen = [s for s in A.scenarios.split(",") if s]
    for s in scen:
        if s not in NAMED:
            sys.exit(f"unknown scenario {s}; known: {sorted(NAMED)}")
    rain_fc = None
    if A.rain_forecast:
        rain_fc = load_rain_forecast(A.rain_forecast, graph, cfg.Lout)
    elif any(NAMED[s]["rain"] == "fc" for s in scen):
        sys.exit("a scenario uses rain=fc but --rain-forecast was not given")
    out_dir = run / f"scenario_eval{A.tag}{'_untrained_s%d' % A.seed if A.untrained else ''}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"run": str(run), "started": now(), "untrained": A.untrained, "seed": A.seed,
               "trained_information_set": {"ctrl_mode": trained_modes[0], "surge_mode": trained_modes[1],
                                           "future_rain": trained_modes[2]},
               "scenarios": {s: NAMED[s] for s in scen}, "rain_forecast": A.rain_forecast,
               "eval_stride": A.eval_stride, "periods": {}}
    stats = st.numpy_stats()
    N = len(stats["mean"])
    for period in [p for p in A.periods.split(",") if p]:
        ds = ScenarioDataset(data, graph, period, cfg.Lin, cfg.Lout, stride=A.eval_stride,
                             max_windows=A.max_eval_windows, rain_forecast=rain_fc, alt_seed=A.seed)
        dl = torch.utils.data.DataLoader(ds, batch_size=A.batch_size, shuffle=False, num_workers=0)
        accs = {s: MetricAccumulator(stats, N, cfg.Lout, dev, graph.n_water) for s in scen}
        acc_p = MetricAccumulator(stats, N, cfg.Lout, dev, graph.n_water)
        pk, pkh = {s: [] for s in scen}, {s: [] for s in scen}
        tp, th, tn, t0s, alt0s, last = [], [], [], [], [], []
        moved = {s: 0.0 for s in scen}
        sent, n_cells, equiv = {}, 0, None
        with torch.no_grad():
            for bi, batch in enumerate(dl):
                b = to_device(batch, dev)
                b["rain_future_fc"] = b["rain_future"] if rain_fc is not None else torch.zeros_like(b["rain_future"])
                if bi == 0:                       # equivalence check for the run's own training information set
                    raw = dict(b)
                    raw["rain_future"] = b["rain_future_true"]
                    model.ctrl_mode, model.surge_mode = trained_modes[0], trained_modes[1]
                    p_raw = model(raw)["pred"]
                    model.ctrl_mode = model.surge_mode = "full"
                    mp = {"full": "real", "hold": "hold"}
                    p_sc = model(apply_scenario(b, ctrl=mp[trained_modes[0]], surge=mp[trained_modes[1]], rain="real"))["pred"]
                    equiv = float((p_raw - p_sc).abs().max())
                model.ctrl_mode = model.surge_mode = "full"     # from here on the batch alone decides the information set
                preds = {}
                for s in scen:
                    o = apply_scenario(b, **NAMED[s])
                    if bi == 0:
                        sent[s] = describe(o, b)
                    p = model(o)["pred"]
                    preds[s] = p
                    accs[s].update(p, b["h_future"], b["mask_future"])
                    v, i = p.max(2)
                    pk[s].append(v.cpu())
                    pkh[s].append(i.to(torch.int16).cpu())
                acc_p.update(b["h_past"][:, :, -1:].expand(-1, -1, cfg.Lout), b["h_future"], b["mask_future"])
                ref = preds.get("real")
                if ref is not None:
                    for s in scen:
                        moved[s] += float((preds[s] - ref).abs().sum())
                n_cells += int(np.prod(b["h_future"].shape))
                v, i, n = masked_peak(b["h_future"], b["mask_future"])
                tp.append(v.cpu()); th.append(i.to(torch.int16).cpu()); tn.append(n.to(torch.int16).cpu())
                last.append(b["h_past"][:, :, -1].cpu())
                t0s.append(b["t0"].cpu()); alt0s.append(b["alt_t0"].cpu())
        res = {s: accs[s].result() for s in scen}
        res["persistence"] = acc_p.result()
        summary["periods"][period] = {
            "n_windows": len(ds), "metrics": res, "equivalence_max_abs_cm": equiv, "sent_first_batch": sent,
            "mean_abs_move_vs_real_cm": {s: moved[s] / max(1, n_cells) for s in scen} if "real" in scen else None}
        np.savez_compressed(out_dir / f"peaks_{period}.npz",
                            **{f"pred_{s}": torch.cat(pk[s]).numpy() for s in scen},
                            **{f"hour_{s}": torch.cat(pkh[s]).numpy() for s in scen},
                            true_peak=torch.cat(tp).numpy(), true_hour=torch.cat(th).numpy(),
                            n_obs=torch.cat(tn).numpy(), h_last=torch.cat(last).numpy(),
                            t0=torch.cat(t0s).numpy(), alt_t0=torch.cat(alt0s).numpy(),
                            p95=stats["p95"], p99=stats["p99"], std=stats["std"],
                            names=np.array(list(graph.water_names) + list(graph.well_names)), n_water=graph.n_water)
        print(f"[{now()}] {period}: {len(ds)} windows, equivalence {equiv}; "
              + " ".join(f"{s} NSE {res[s].get('water/NSE_median', float('nan')):.4f}" for s in scen)
              + f" | persistence {res['persistence'].get('water/NSE_median', float('nan')):.4f}", flush=True)
    summary["finished"] = now()
    summary["seconds"] = time.time() - t0
    dump_json(summary, out_dir / "summary.json")
    print(f"wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
