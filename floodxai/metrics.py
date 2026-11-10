"""Forecast metrics in physical units (cm), identical for every model and every baseline.

Per-station scores are computed over all (window, horizon) cells of that station, then summarised by the median
and the mean over stations (the mean is clipped at -10 per station, and the key name says so).

    NSE  = 1 - SSE / (n * var(observed))      1 is perfect, 0 is no better than the observed mean
    KGE  = Kling-Gupta efficiency              1 is perfect

Extreme-event scores use each station's training-period upper percentiles (p90 / p95 / p99) as the threshold;
an event is "truth above threshold", a warning is "forecast above threshold".
    POD  = hits / (hits + misses)
    FAR  = false alarms / (false alarms + correct negatives)   (false-alarm RATE, F)
    CSI  = hits / (hits + misses + false alarms)
    SEDI = [ln F - ln H - ln(1-F) + ln(1-H)] / [ln F + ln H + ln(1-F) + ln(1-H)]   (H = POD, F = FAR)
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

HORIZON_BANDS = {"h1_6": (0, 6), "h7_24": (6, 24), "h25_72": (24, 72), "h73_168": (72, 168)}


def _safe_div(a, b):
    return float(a) / float(b) if b > 0 else float("nan")


class MetricAccumulator:
    """Streaming metrics: feed batches on the GPU, never materialise [W, N, L].  NSE/KGE come from per-station
    sufficient statistics, the contingency tables from per-station counts."""

    def __init__(self, stats: Dict[str, np.ndarray], N: int, Lout: int, device, n_water: Optional[int] = None):
        self.N, self.Lout, self.n_water = N, Lout, n_water
        self.device = device
        f64 = dict(dtype=torch.float64, device=device)
        self.std = torch.tensor(stats["std"], dtype=torch.float32, device=device)
        self.thr = {q: torch.tensor(stats[q], dtype=torch.float32, device=device) for q in ("p90", "p95", "p99") if q in stats}
        z = lambda: torch.zeros(N, **f64)
        self.n, self.so, self.sp, self.soo, self.spp, self.sop, self.sse, self.sae, self.snae = (z() for _ in range(9))
        self.bands = {b: (a, min(c, Lout)) for b, (a, c) in HORIZON_BANDS.items() if a < Lout}
        self.band_ae = {b: z() for b in self.bands}
        self.band_n = {b: z() for b in self.bands}
        self.hits = {q: z() for q in self.thr}
        self.nev = {q: z() for q in self.thr}
        self.nwa = {q: z() for q in self.thr}
        self.n_windows = 0

    def update(self, pred, true, mask):
        pred = pred.to(self.device, torch.float32)
        true = true.to(self.device, torch.float32)
        m = mask.to(self.device, torch.float32)
        self.n_windows += int(pred.shape[0])
        d = pred - true
        ae = d.abs() * m
        s = lambda x: x.sum(dim=(0, 2)).to(torch.float64)
        self.n += s(m)
        self.so += s(true * m)
        self.sp += s(pred * m)
        self.soo += s(true * true * m)
        self.spp += s(pred * pred * m)
        self.sop += s(true * pred * m)
        self.sse += s(d * d * m)
        self.sae += s(ae)
        self.snae += s(ae / self.std[None, :, None])
        for b, (a, c) in self.bands.items():
            self.band_ae[b] += s(ae[:, :, a:c])
            self.band_n[b] += s(m[:, :, a:c])
        mb = m > 0
        for q, t in self.thr.items():
            tt = t[None, :, None]
            ev = (true > tt) & mb
            wa = (pred > tt) & mb
            self.hits[q] += s((ev & wa).to(torch.float32))
            self.nev[q] += s(ev.to(torch.float32))
            self.nwa[q] += s(wa.to(torch.float32))

    def per_station(self):
        """([N] NSE, [N] KGE); nan where a station has fewer than 10 cells or no variance."""
        n = self.n.cpu().numpy()
        so, sp, soo, spp, sop, sse = (x.cpu().numpy() for x in (self.so, self.sp, self.soo, self.spp, self.sop, self.sse))
        with np.errstate(invalid="ignore", divide="ignore"):
            mo, mp = so / n, sp / n
            var_o = soo / n - mo ** 2
            var_p = spp / n - mp ** 2
            nse = 1.0 - sse / (var_o * n)
            cov = sop / n - mo * mp
            r = cov / np.sqrt(np.clip(var_o, 0, None) * np.clip(var_p, 0, None))
            alpha = np.sqrt(np.clip(var_p, 0, None) / np.clip(var_o, 1e-12, None))
            beta = (mp - mo) / np.sqrt(np.clip(var_o, 1e-12, None))
            kge = 1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + beta ** 2)
        bad = (n < 10) | ~(var_o > 1e-3)
        return np.where(bad, np.nan, nse), np.where(bad | ~(var_p > 1e-12), np.nan, kge)

    def result(self, prefix: str = "") -> Dict[str, float]:
        out: Dict[str, float] = {}
        nse_all, kge_all = self.per_station()
        groups = {"all": slice(0, self.N)}
        if self.n_water is not None and 0 < self.n_water < self.N:
            groups = {"water": slice(0, self.n_water), "well": slice(self.n_water, self.N)}
        n = self.n.cpu().numpy()
        sae, snae, sse = self.sae.cpu().numpy(), self.snae.cpu().numpy(), self.sse.cpu().numpy()
        for g, sl in groups.items():
            nn_ = max(float(n[sl].sum()), 1.0)
            out[f"{prefix}{g}/MAE_cm"] = float(sae[sl].sum() / nn_)
            out[f"{prefix}{g}/RMSE_cm"] = float(np.sqrt(sse[sl].sum() / nn_))
            out[f"{prefix}{g}/MAE_norm"] = float(snae[sl].sum() / nn_)
            nse = nse_all[sl]
            ok = ~np.isnan(nse)
            out[f"{prefix}{g}/NSE_median"] = float(np.median(nse[ok])) if ok.any() else float("nan")
            out[f"{prefix}{g}/NSE_mean_clip-10"] = float(np.clip(nse[ok], -10, 1).mean()) if ok.any() else float("nan")
            out[f"{prefix}{g}/NSE_frac_positive"] = float((nse[ok] > 0).mean()) if ok.any() else float("nan")
            out[f"{prefix}{g}/n_stations_scored"] = int(ok.sum())
            kge = kge_all[sl]
            okk = ~np.isnan(kge)
            out[f"{prefix}{g}/KGE_median"] = float(np.median(kge[okk])) if okk.any() else float("nan")
            for b in self.bands:
                ba, bn = self.band_ae[b].cpu().numpy()[sl].sum(), max(float(self.band_n[b].cpu().numpy()[sl].sum()), 1.0)
                out[f"{prefix}{g}/MAE_cm@{b}"] = float(ba / bn)
            for q in self.thr:
                hits = float(self.hits[q].cpu().numpy()[sl].sum())
                n_ev = float(self.nev[q].cpu().numpy()[sl].sum())
                n_wa = float(self.nwa[q].cpu().numpy()[sl].sum())
                miss, fa = n_ev - hits, n_wa - hits
                cn = nn_ - n_ev - fa
                H, F = _safe_div(hits, hits + miss), _safe_div(fa, fa + cn)
                if np.isnan(H) or np.isnan(F):
                    sedi = float("nan")
                else:
                    eps = 1e-9
                    Hc, Fc = min(max(H, eps), 1 - eps), min(max(F, eps), 1 - eps)
                    num = np.log(Fc) - np.log(Hc) - np.log(1 - Fc) + np.log(1 - Hc)
                    den = np.log(Fc) + np.log(Hc) + np.log(1 - Fc) + np.log(1 - Hc)
                    sedi = float(num / den) if abs(den) > 0 else float("nan")
                for k, v in {"POD_recall": H, "FAR_rate": F, "CSI": _safe_div(hits, hits + miss + fa),
                             "precision": _safe_div(hits, hits + fa), "SEDI": sedi, "n_events": n_ev,
                             "n_warnings": n_wa, "base_rate": _safe_div(n_ev, nn_)}.items():
                    out[f"{prefix}{g}/{q}/{k}"] = float(v)
        return out
