#!/usr/bin/env python3
"""Score one trained beta run under named driver scenarios (the simulator counterpart of miami/eval_scenario.py).

    python simulator/eval_beta.py --run-dir runs/simulator/models/hybrid_s42 --device cuda:0 [--untrained --init-seed 0]
    python simulator/eval_beta.py --run-dir runs/simulator/models/hybrid_s42 --variant half       # altered-input variant

Scenarios: floodxai/scenario.py names and meanings, with two beta changes.
  * Controls are HELD in every scenario (ctrl="hold"), in training and in evaluation: P0 switches on the J56 depth, so
    its realized future would leak the future state; R2 / W0 are constant 1.0 anyway.
  * Beta has no rain forecast, so the issue-time rain is "zero": the issue-time scenario is q0_rain0, and b_rain /
    b_both use rain = zero.  With ctrl held everywhere, b_both and q0_rain0 are the same scenario (both kept: the
    joint check in obs_check reads b_both).
      real       surge real, rain real          (known future drivers; NOT an issue-time forecast)
      q0_rain0   surge hold, rain zero          (what is known at issue time)
      b_surge    surge hold, rain real          (baseline of the surge check)
      b_rain     surge real, rain zero          (baseline of the rain check)
      b_both     surge hold, rain zero          (joint check)
      alt_surge  surge = last observed + the surge anomaly of ANOTHER storm's window, rain real   (shuffle control)
      alt_rain   surge real, rain = ANOTHER storm's realized rain                                   (shuffle control)
    "Another storm": for each window, a different storm of the same period drawn with --alt-seed, at a random valid
    issue offset inside that storm.
--variant half / reversed: the altered-input variants (deliberately wrong responses), fed q0 + a (q - q0) with
    a = 0.5 / -1 for every scenario (outputs in scenario_eval_half / scenario_eval_reversed); they test whether the
    checking rules reject wrong responses.  J56 / J57 (whose own series oscillate) are masked out of every metric.
The model's own ctrl_mode / surge_mode are set to "full" while scenario batches are fed, so the batch alone decides
the information set; before that, the first batch is run both ways for the training information set (ctrl hold,
surge full, realized rain) and the max |difference| is written (equivalence check).

Writes <run>/scenario_eval[_untrained_s<seed>]/summary.json (metrics.MetricAccumulator per scenario, persistence
floor, what each scenario sent, how far each moved the forecast vs "real") and peaks_<period>.npz (per window and
node: forecast peak = max over Lout, its step, observed peak, observed step, n_obs, t0, storm id, alt_t0, p95, rim).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from sim_paths import WORK  # noqa: E402  (also puts this folder and the repository on sys.path)
from floodxai.config import dump_json, now, pick_device  # noqa: E402
from floodxai.data import to_device  # noqa: E402
from floodxai.graph import FluxGraph  # noqa: E402
from floodxai.metrics import MetricAccumulator  # noqa: E402
from floodxai.models import Stats, load_state  # noqa: E402
from floodxai.runs import build_from_config, load_checkpoint  # noqa: E402
from floodxai.scenario import apply_scenario, describe  # noqa: E402

from beta_data import BetaData, BetaWindows  # noqa: E402

FT_TO_CM = 30.48
SCEN = {
    "real":      dict(ctrl="hold", surge="real", rain="real"),
    "q0_rain0":  dict(ctrl="hold", surge="hold", rain="zero"),
    "b_surge":   dict(ctrl="hold", surge="hold", rain="real"),
    "b_rain":    dict(ctrl="hold", surge="real", rain="zero"),
    "b_both":    dict(ctrl="hold", surge="hold", rain="zero"),
    "alt_surge": dict(ctrl="hold", surge="alt", rain="real"),
    "alt_rain":  dict(ctrl="hold", surge="real", rain="alt"),
}


class BetaScenarioWindows(BetaWindows):
    """BetaWindows plus, per window, the drivers of a window of ANOTHER storm of the same period, at a random valid
    issue offset inside that storm (seeded)."""

    def __init__(self, data, period, Lin, Lout, stride, alt_seed=0):
        super().__init__(data, period, Lin, Lout, stride=stride)
        T_ep = data.T_ep
        storm = self.starts // T_ep
        uniq = np.unique(storm)
        rng = np.random.default_rng(alt_seed)
        last = T_ep - Lin - Lout
        self.alt = np.array([int(rng.choice(uniq[uniq != e])) * T_ep + int(rng.integers(0, last + 1)) for e in storm], np.int64)
        assert np.all(self.alt // T_ep != storm), "an alt window must come from another storm"
        assert np.all(self.alt % T_ep <= last)

    def __getitem__(self, k):
        item = super().__getitem__(k)
        s2 = int(self.alt[k])
        b2, c2 = s2 + self.Lin, s2 + self.Lin + self.Lout
        item["surge_anom_alt"] = self.surge[:, b2:c2] - self.surge[:, b2 - 1:b2]
        item["rain_future_alt"] = self.rain[:, b2:c2]
        item["alt_t0"] = torch.tensor(s2)
        return item


def resolve_npz(path) -> str:
    """The dataset path recorded in a run; a relative path is read relative to $BETA_WORK."""
    p = Path(path)
    return str(p if p.is_absolute() else WORK / p)


def load_run(run: Path, dev, untrained: bool, init_seed: int, npz=None):
    """(model in eval mode, config namespace, data, graph, stats, the run's beta record)."""
    run = Path(run)
    ck, cfg = load_checkpoint(run)
    graph = FluxGraph.load(run / "graph.json")
    bt = dict(ck["beta"])
    bt["npz"] = npz or resolve_npz(bt["npz"])
    data = BetaData(bt["npz"], graph, rain_mult=bt["rain_mult"])
    st = Stats(data, graph).to(dev)
    model = build_from_config(cfg, graph, st, dev, init_seed)
    if not untrained:
        load_state(model, ck["model_state_dict"])
    model.eval()
    return model, argparse.Namespace(**cfg), data, graph, st, bt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--periods", default="val,test")
    ap.add_argument("--eval-stride", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--untrained", action="store_true")
    ap.add_argument("--init-seed", type=int, default=0, help="init seed of --untrained")
    ap.add_argument("--alt-seed", type=int, default=0, help="seed of the other-storm draw (same for every run)")
    ap.add_argument("--variant", default="none", choices=["none", "half", "reversed"],
                    help="altered-input variant: the model is fed q0 + a (q - q0) instead of q, a = 0.5 / -1, "
                         "q0 = issue-time drivers (surge held, no rain, controls held).  'reversed' feeds NEGATIVE rain")
    ap.add_argument("--exclude", default="J56,J57", help="nodes excluded from every metric (masked out)")
    A = ap.parse_args()
    run = Path(A.run_dir)
    dev = pick_device(A.device)
    t0 = time.time()
    model, cfg, data, graph, st, bt = load_run(run, dev, A.untrained, A.init_seed)
    trained_modes = (model.ctrl_mode, model.surge_mode, bool(cfg.future_rain))
    assert trained_modes == ("hold", "full", True), trained_modes
    a_var = {"none": None, "half": 0.5, "reversed": -1.0}[A.variant]
    excl = [graph.water_names.index(n) for n in A.exclude.split(",") if n]
    out_dir = run / ("scenario_eval" + (f"_{A.variant}" if a_var is not None else "")
                     + (f"_untrained_s{A.init_seed}" if A.untrained else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*"):                       # a failed rerun must not leave the old artifacts looking new
        f.unlink()
    stats = st.numpy_stats()
    N, Lout = len(stats["mean"]), cfg.Lout
    z0 = np.load(bt["npz"])
    assert [str(x) for x in z0["node_names"]] == list(graph.water_names)
    rim_cm = (z0["maxdepth_ft"] * FT_TO_CM).astype(np.float32)
    summary = {"run": str(run), "started": now(), "untrained": A.untrained, "init_seed": A.init_seed, "alt_seed": A.alt_seed,
               "trained_information_set": {"ctrl_mode": trained_modes[0], "surge_mode": trained_modes[1], "future_rain": trained_modes[2]},
               "scenarios": SCEN, "eval_stride": A.eval_stride, "rain_mult": bt["rain_mult"], "alt_mode": "random_offset",
               "variant": A.variant, "variant_factor": a_var, "excluded_from_metrics": A.exclude, "periods": {}}

    def transform(o, b):
        """Altered-input variant: drivers q0 + a (q - q0); q0 = surge held, rain zero, controls held."""
        if a_var is None:
            return o
        q0 = apply_scenario(b, ctrl="hold", surge="hold", rain="zero")
        o2 = dict(o)
        o2["rain_future"] = q0["rain_future"] + a_var * (o["rain_future"] - q0["rain_future"])     # negative for 'reversed'
        o2["surge_future"] = q0["surge_future"] + a_var * (o["surge_future"] - q0["surge_future"])
        o2["ctrl_future"] = q0["ctrl_future"]
        return o2

    for period in [p for p in A.periods.split(",") if p]:
        ds = BetaScenarioWindows(data, period, cfg.Lin, Lout, stride=A.eval_stride, alt_seed=A.alt_seed)
        dl = torch.utils.data.DataLoader(ds, batch_size=A.batch_size, shuffle=False, num_workers=0)
        accs = {s: MetricAccumulator(stats, N, Lout, dev, graph.n_water) for s in SCEN}
        acc_p = MetricAccumulator(stats, N, Lout, dev, graph.n_water)
        pk = {s: [] for s in SCEN}
        pkh = {s: [] for s in SCEN}
        tp, th, tn, t0s, alt0s, last = [], [], [], [], [], []
        moved = {s: 0.0 for s in SCEN}
        sent, n_cells, equiv = {}, 0, None
        with torch.no_grad():
            for bi, batch in enumerate(dl):
                b = to_device(batch, dev)
                mask_sc = b["mask_future"].clone()
                if excl:
                    mask_sc[:, excl] = 0.0                   # J56 / J57 out of every metric
                if bi == 0:                          # equivalence: training information set, two ways
                    model.ctrl_mode, model.surge_mode = trained_modes[0], trained_modes[1]
                    p_raw = model(dict(b))["pred"]
                    model.ctrl_mode = model.surge_mode = "full"
                    p_sc = model(apply_scenario(b, ctrl="hold", surge="real", rain="real"))["pred"]
                    equiv = float((p_raw - p_sc).abs().max())
                model.ctrl_mode = model.surge_mode = "full"
                preds = {}
                for s, kw in SCEN.items():
                    o = transform(apply_scenario(b, **kw), b)
                    if bi == 0:
                        sent[s] = describe(o, b)
                    p = model(o)["pred"]
                    preds[s] = p
                    accs[s].update(p, b["h_future"], mask_sc)
                    v, i = p.max(2)
                    pk[s].append(v.cpu())
                    pkh[s].append(i.to(torch.int16).cpu())
                acc_p.update(b["h_past"][:, :, -1:].expand(-1, -1, Lout), b["h_future"], mask_sc)
                for s in SCEN:
                    moved[s] += float((preds[s] - preds["real"]).abs().sum())
                n_cells += int(np.prod(b["h_future"].shape))
                v, i = b["h_future"].max(2)                                  # every step is observed in the simulator
                tp.append(v.cpu()); th.append(i.to(torch.int16).cpu())
                tn.append(b["mask_future"].sum(2).to(torch.int16).cpu())
                last.append(b["h_past"][:, :, -1].cpu())
                t0s.append(b["t0"].cpu()); alt0s.append(b["alt_t0"].cpu())
        res = {s: accs[s].result() for s in SCEN}
        res["persistence"] = acc_p.result()
        t0a = torch.cat(t0s).numpy()
        summary["periods"][period] = {"n_windows": len(ds), "metrics": res, "equivalence_max_abs_cm": equiv,
                                      "sent_first_batch": sent,
                                      "mean_abs_move_vs_real_cm": {s: moved[s] / max(1, n_cells) for s in SCEN}}
        np.savez_compressed(out_dir / f"peaks_{period}.npz",
                            **{f"pred_{s}": torch.cat(pk[s]).numpy() for s in SCEN},
                            **{f"hour_{s}": torch.cat(pkh[s]).numpy() for s in SCEN},
                            true_peak=torch.cat(tp).numpy(), true_hour=torch.cat(th).numpy(), n_obs=torch.cat(tn).numpy(),
                            h_last=torch.cat(last).numpy(), t0=t0a, alt_t0=torch.cat(alt0s).numpy(),
                            storm_id=data.storm_ids[t0a // data.T_ep], T_ep=data.T_ep,
                            p95=stats["p95"], p99=stats["p99"], std=stats["std"], rim_cm=rim_cm,
                            names=np.array(list(graph.water_names) + list(graph.well_names)), n_water=graph.n_water)
        m = res["q0_rain0"]
        print(f"[{now()}] {period}: {len(ds)} windows, equivalence {equiv}; "
              + " ".join(f"{s} NSE {res[s]['all/NSE_median']:.4f}" for s in SCEN)
              + f" | persistence {res['persistence']['all/NSE_median']:.4f}", flush=True)
    summary["finished"] = now()
    summary["seconds"] = time.time() - t0
    dump_json(summary, out_dir / "summary.json")
    print(f"wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
