#!/usr/bin/env python3
"""The issue-time rain of q0: a per-gauge statistical rain forecast made only from data available at issue time.

What it predicts: for every hour t and every rain gauge, the TOTAL rain over (t, t+H] (H = --horizon, 48 h), spread
uniformly over the horizon (mean rate = total / H; the hourly timing is not predictable two days ahead).  Saved as an
[Nr, T] mean rate in SF2Bench rain units, column t = the forecast MADE at t.

Fit: ridge regression per gauge, fit on the training period (2015-2017) only, the penalty chosen on the last 20 % of
the training period, scored on val (2018) and test (2019).  Features are past-only: 168 h of every gauge's rain
(hourly to 24 h, 6-h bins to 48 h, daily to 168 h), season (hour / day-of-year sin + cos), and 48 h of every state
node's level changes, its level, and the tide.  Predictions are clipped at 0.  The per-gauge R2 on val and test is
written next to the forecast (<out> with _scores.json).

    python miami/make_rain_forecast.py --horizon 48 --out runs/miami/rain_forecast_S_6_p1_h48.npz
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"
import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodxai.config import RUNS_DIR  # noqa: E402
from floodxai.data import load_flood_data  # noqa: E402
from floodxai.graph import FluxGraph, build_or_load_graph  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--split', default='S_6')
ap.add_argument('--part', type=int, default=1)
ap.add_argument('--horizon', type=int, default=48)
ap.add_argument('--graph', default=None, help='graph.json of a run (default: the cached graph of the region)')
ap.add_argument('--out', default=None)
ap.add_argument('--stride', type=int, default=2, help='row subsampling for the ridge fits')
A = ap.parse_args()
OUT = A.out or str(RUNS_DIR / 'miami' / f'rain_forecast_{A.split}_p{A.part}_h{A.horizon}.npz')
Path(OUT).parent.mkdir(parents=True, exist_ok=True)

t0 = time.time()
d = load_flood_data(A.split, A.part)
g = FluxGraph.load(A.graph) if A.graph else build_or_load_graph(d)
tl = pd.DatetimeIndex(d.timeline); T = len(tl)
i0, i1 = d.periods['train']; v0, v1 = d.periods['val']; te0, te1 = d.periods['test']
ri = [d.index_of('RAIN', n) for n in g.rain_names]
R = np.nan_to_num(d.series['RAIN'][ri].astype(np.float64))                      # [Nr, T] native units per hour
Nr = R.shape[0]
W = d.series['WATER'].astype(np.float64); E = d.series['WELL'].astype(np.float64)
wi = [d.index_of('WATER', n) for n in g.water_names]; ei = [d.index_of('WELL', n) for n in g.well_names]
S = np.concatenate([W[wi], E[ei]], 0); S = pd.DataFrame(S.T).interpolate(limit_direction='both').to_numpy().T
tide = np.asarray(d.tide_astro, np.float64) + np.asarray(d.tide_surge, np.float64)

def lag(x, k): return x if k == 0 else np.concatenate([np.full(k, np.nan), x[:T - k]])
def lead_sum(x, h):
    cs = np.concatenate([[0.0], np.cumsum(x)]); o = np.full(T, np.nan); o[:T - h] = cs[h + 1:T + 1] - cs[1:T - h + 1]; return o
def past_sum(x, a, b):
    cs = np.concatenate([[0.0], np.cumsum(x)]); return lag(cs[1:], a) - lag(cs[1:], b)

RB = [(k, k + 1) for k in range(24)] + [(a, a + 6) for a in range(24, 48, 6)] + [(a, a + 24) for a in range(48, 168, 24)]
F_rain = np.concatenate([np.stack([past_sum(R[r], a, b) for a, b in RB], 1) for r in range(Nr)], 1)
hod = tl.hour.to_numpy(); doy = tl.dayofyear.to_numpy()
F_season = np.stack([np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24),
                     np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], 1)
LB = [(a, a + 6) for a in range(0, 48, 6)]
F_lvl = np.concatenate([np.stack([lag(S[n], a) - lag(S[n], b) for a, b in LB], 1) for n in range(S.shape[0])] + [S.T] +
                       [np.stack([lag(tide[k], a) - lag(tide[k], b) for a, b in LB], 1) for k in range(tide.shape[0])], 1)
X = np.concatenate([F_rain, F_season, F_lvl], 1)
FIN = np.isfinite(X).all(1)
X = np.nan_to_num(X)
print(f"features {X.shape[1]}, finite rows {FIN.sum()}/{T}  ({time.time()-t0:.0f}s)", flush=True)

def r2(y, p): return float(1 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))

def job(r):
    y = lead_sum(R[r], A.horizon); good = FIN & np.isfinite(y)
    tr = good.copy(); tr[:i0] = False; tr[i1:] = False
    va = good.copy(); va[:v0] = False; va[v1:] = False
    te = good.copy(); te[:te0] = False; te[te1:] = False
    idx = np.where(tr)[0]; cut = idx[int(0.8 * len(idx))]
    fi = idx[idx < cut][::A.stride]; tu = idx[idx >= cut][::A.stride]; ti = idx[::A.stride]
    Xm, Xs = X[ti].mean(0), X[ti].std(0) + 1e-9; ym = y[ti].mean()
    Zf, yf = (X[fi] - Xm) / Xs, y[fi] - ym; Zt, yt = (X[tu] - Xm) / Xs, y[tu] - ym
    G_, b_ = Zf.T @ Zf, Zf.T @ yf; best = None
    for lam in (10.0, 100.0, 1000.0, 10000.0, 100000.0):
        w = np.linalg.solve(G_ + lam * np.eye(G_.shape[0]), b_)
        sc = 1 - ((yt - Zt @ w) ** 2).sum() / max((yt ** 2).sum(), 1e-12)
        if best is None or sc > best[0]: best = (sc, lam)
    Ztr = (X[ti] - Xm) / Xs
    w = np.linalg.solve(Ztr.T @ Ztr + best[1] * np.eye(Ztr.shape[1]), Ztr.T @ (y[ti] - ym))
    pred_all = np.clip(((X - Xm) / Xs) @ w + ym, 0.0, None)                      # rain totals are non-negative
    # climatology reference: monthly mean of the target on train
    mon = tl.month.to_numpy(); mm = {k: y[tr & (mon == k)].mean() if (tr & (mon == k)).any() else ym for k in range(1, 13)}
    clim = np.array([mm[k] for k in mon])
    sc = {'gauge': g.rain_names[r], 'lam': best[1],
          'val_R2': r2(y[va], pred_all[va]), 'test_R2': r2(y[te], pred_all[te]),
          'val_R2_clim': r2(y[va], clim[va]), 'test_R2_clim': r2(y[te], clim[te]),
          'val_corr': float(np.corrcoef(y[va], pred_all[va])[0, 1]), 'test_corr': float(np.corrcoef(y[te], pred_all[te])[0, 1]),
          'test_mean_true_mm': float(np.mean(y[te]) * 304.8), 'test_mean_pred_mm': float(np.mean(pred_all[te]) * 304.8)}
    return r, pred_all.astype(np.float32), sc

with get_context('fork').Pool(10) as pool:
    got = list(pool.imap_unordered(job, range(Nr)))
pred = np.zeros((Nr, T), np.float32); scores = [None] * Nr
for r, p, sc in got:
    pred[r] = p / float(A.horizon)                                              # mean rate over the horizon
    scores[r] = sc
med = lambda k: float(np.median([s[k] for s in scores]))
summary = {'horizon_h': A.horizon, 'split': A.split, 'n_gauges': Nr, 'rain_names': list(g.rain_names),
           'median_val_R2': med('val_R2'), 'median_test_R2': med('test_R2'),
           'median_val_R2_clim': med('val_R2_clim'), 'median_test_R2_clim': med('test_R2_clim'),
           'median_test_corr': med('test_corr'), 'frac_gauges_test_R2_positive': float(np.mean([s['test_R2'] > 0 for s in scores])),
           'per_gauge': scores}
print(f"per-gauge next-{A.horizon}h total: median R2 val {summary['median_val_R2']:+.3f} test {summary['median_test_R2']:+.3f} "
      f"(climatology {summary['median_val_R2_clim']:+.3f}/{summary['median_test_R2_clim']:+.3f}); median test corr {summary['median_test_corr']:+.3f}; "
      f"{summary['frac_gauges_test_R2_positive']*100:.0f}% of gauges beat their own mean on test")
# area-mean check, the number that is comparable to the aux head
area_true = lead_sum(R.mean(0), A.horizon); area_pred = pred.mean(0) * A.horizon
te = FIN & np.isfinite(area_true); te[:te0] = False; te[te1:] = False
va = FIN & np.isfinite(area_true); va[:v0] = False; va[v1:] = False
summary['area_val_R2'] = r2(area_true[va], area_pred[va]); summary['area_test_R2'] = r2(area_true[te], area_pred[te])
print(f"area-mean next-{A.horizon}h total: R2 val {summary['area_val_R2']:+.3f} test {summary['area_test_R2']:+.3f}")
np.savez_compressed(OUT, pred=pred, rain_names=np.array(g.rain_names), horizon=A.horizon, timeline=tl.astype('int64').to_numpy())
json.dump(summary, open(OUT.replace('.npz', '_scores.json'), 'w'), indent=1, default=float)
print(f"wrote {OUT} (pred {pred.shape}, mean rate over the horizon) and its scores ({time.time()-t0:.0f}s)")
