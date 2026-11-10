#!/usr/bin/env python3
"""Storm generator for pystorms beta: one seeded 48 h scenario per storm, written as a .inp copy.

Every storm is drawn from its own generator `np.random.default_rng([MASTER_SEED, storm_id])`, so storm k is the
same whether 10 or 900 storms are generated.  Every drawn number is returned (and saved by gen_storms.py).

    antecedent rain   prob 0.5: total U[0, 0.5] in, uniform rate over file hours (0, 6]
    main storm        depth log-uniform [0.5, 7] in, shape = the file's 2yr12hr curve rescaled (fixed shape),
                      start U[12, 30] h rounded to the 0.1 h gauge grid
    tide (astro)      ONE generator: the M2+K1+M4 harmonics fitted to base_00 (beta_inp.fit_tide), phase U[0, 2*T_M2) h,
                      range scale U[0.8, 1.3], mean sea-level offset U[0, 3.5] ft
    surge             prob 0.6: Gaussian pulse, amplitude U[0, 2] ft, centre U[6, 42] h, sigma U[3, 10] h; else 0
    outlet stage      astro + surge, written every 15 min (SWMM interpolates linearly between points)
    controls          nothing is set during a run: R2 and W0 stay at their .inp setting 1.0; P0 follows its .inp
                      start/stop depths, which the adopted simulator settings (sim_settings.py) set to always on

Rain timing convention (measured by reading back what SWMM applied): SWMM applies the increment between two cumulative rows
over the gauge interval that STARTS at the later row, i.e. 0.1 h after the file interval.  `applied_rain_per_step`
reproduces that rule, and run_storm.py checks it against the rate SWMM actually used.

What a storm .inp changes against the stock beta.inp (asserted by write_scenario48, which diffs the two):
    [OPTIONS]     END_DATE 10/09/2016  -> 10/10/2016            (24 h -> 48 h)
    [RAINGAGES]   RG1 ... TIMESERIES 2yr12hr -> RAIN_SCN
    [OUTFALLS]    OUT0 ... TIMESERIES base_30 -> TIDE_SCN
    [TIMESERIES]  RAIN_SCN / TIDE_SCN rows inserted at the top of the section
"""
from __future__ import annotations

import difflib
from pathlib import Path

import numpy as np

import beta_inp as B  # noqa: E402

MASTER_SEED = 20261021
SIM_H = 48.0
STEP_S = 900
N_STEP = int(SIM_H * 3600 // STEP_S)          # 192 samples, at the END of each 15-min step (t = 0.25, ..., 48 h)
RAIN_DT_H = 0.1                               # gauge interval of RG1 (CUMULATIVE 0.1 1.0)
TIDE_DT_H = 0.25
END_DATE_STOCK, END_DATE_NEW = "10/09/2016", "10/10/2016"
IN_TO_MM, FT_TO_CM = 25.4, 30.48
T_M2 = B.TIDE_CONST_H["M2"]


def sample_params(storm_id: int, master_seed: int = MASTER_SEED) -> dict:
    rng = np.random.default_rng([master_seed, int(storm_id)])
    ante = bool(rng.random() < 0.5)
    ante_in = float(rng.uniform(0.0, 0.5)) if ante else 0.0
    depth_in = float(np.exp(rng.uniform(np.log(0.5), np.log(7.0))))
    start_h = round(float(rng.uniform(12.0, 30.0)) * 10) / 10            # on the 0.1 h gauge grid
    phase_h = float(rng.uniform(0.0, 2 * T_M2))
    range_scale = float(rng.uniform(0.8, 1.3))
    offset_ft = float(rng.uniform(0.0, 3.5))
    surge = bool(rng.random() < 0.6)
    s_amp = float(rng.uniform(0.0, 2.0)) if surge else 0.0
    s_c = float(rng.uniform(6.0, 42.0)) if surge else 0.0
    s_sig = float(rng.uniform(3.0, 10.0)) if surge else 0.0
    return {"storm_id": int(storm_id), "master_seed": int(master_seed),
            "antecedent": ante, "antecedent_in": ante_in, "antecedent_file_window_h": [0.0, 6.0],
            "rain_depth_in": depth_in, "rain_start_h": start_h, "rain_shape": "2yr12hr",
            "rain_total_in": ante_in + depth_in,
            "tide_phase_h": phase_h, "tide_range_scale": range_scale, "tide_offset_ft": offset_ft,
            "surge": surge, "surge_amp_ft": s_amp, "surge_centre_h": s_c, "surge_sigma_h": s_sig}


# ------------------------------------------------------------------ drivers
def rain_increments(p: dict, src) -> np.ndarray:
    """d[k], k = 0..480: depth (in) between cumulative rows k-1 and k of the 0.1 h grid (d[0] = 0)."""
    n = int(round(SIM_H / RAIN_DT_H))
    d = np.zeros(n + 1)
    if p["antecedent_in"] > 0:
        k1 = int(round(6.0 / RAIN_DT_H))
        d[1:k1 + 1] += p["antecedent_in"] / k1
    h, cum = B.series(B.sections(Path(src).read_text()), p["rain_shape"])
    assert abs(cum[0]) < 1e-12 and np.all(np.diff(cum) >= 0), "stock shape must start at 0 and be non-decreasing"
    assert np.allclose(np.diff(h), RAIN_DT_H), "stock shape must sit on the 0.1 h grid"
    inc = np.diff(cum) / cum[-1] * p["rain_depth_in"]                    # 120 increments of the 12 h storm
    s0 = int(round(p["rain_start_h"] / RAIN_DT_H))
    assert s0 + len(inc) <= n, "storm must end inside the simulation"
    d[s0 + 1:s0 + 1 + len(inc)] += inc
    return d


def rain_rows(p: dict, src) -> list[tuple[float, float]]:
    d = rain_increments(p, src)
    c = np.cumsum(d)
    return [(round(k * RAIN_DT_H, 6), float(v)) for k, v in enumerate(c)]


def applied_rain_per_step(p: dict, src, lag_h: float = RAIN_DT_H) -> np.ndarray:
    """[N_STEP] mm per 15-min step (t_{k-1}, t_k] that SWMM should apply, using the measured rule: the increment of
    row k (between rows k-1 and k) is spread uniformly over [0.1 k, 0.1 (k + 1)) h, i.e. lag_h = 0.1 h after the file
    interval.  lag_h = 0 gives the 'nominal' file reading (increment over [0.1 (k-1), 0.1 k)) for comparison."""
    d = rain_increments(p, src)
    k = np.arange(len(d))
    t = np.arange(N_STEP + 1) * STEP_S / 3600.0
    t0 = k * RAIN_DT_H - RAIN_DT_H + lag_h
    capp = (d[None, :] * np.clip((t[:, None] - t0[None, :]) / RAIN_DT_H, 0.0, 1.0)).sum(1)
    return np.diff(capp) * IN_TO_MM


def tide_fit(src) -> dict:
    return B.fit_tide(*B.series(B.sections(Path(src).read_text()), "base_00"))


def astro_ft(p: dict, t_h, fit: dict) -> np.ndarray:
    t_h = np.asarray(t_h, float)
    return p["tide_offset_ft"] + fit["mean"] + p["tide_range_scale"] * (B.tide_eval(fit, t_h - p["tide_phase_h"]) - fit["mean"])


def surge_ft(p: dict, t_h) -> np.ndarray:
    t_h = np.asarray(t_h, float)
    s = np.zeros_like(t_h)
    if p["surge"]:
        s = s + p["surge_amp_ft"] * np.exp(-0.5 * ((t_h - p["surge_centre_h"]) / p["surge_sigma_h"]) ** 2)
    return s


def tide_rows(p: dict, fit: dict, t_end_h: float = SIM_H + 0.5) -> list[tuple[float, float]]:
    t = np.arange(0.0, t_end_h + 1e-9, TIDE_DT_H)
    v = astro_ft(p, t, fit) + surge_ft(p, t)
    return [(round(float(a), 6), round(float(b), 6)) for a, b in zip(t, v)]


# ------------------------------------------------------------------ the .inp copy
def write_scenario48(dst, rain, tide, src, rain_name="RAIN_SCN", tide_name="TIDE_SCN") -> dict:
    """Copy of `src` with END_DATE + 1 day, RG1 -> `rain`, OUT0 -> `tide`.  Asserts nothing else changed."""
    src = Path(src)
    lines = src.read_text().splitlines(keepends=True)
    new_ts = [B._ts_line(rain_name, h, v) for h, v in rain] + [";\n"] + [B._ts_line(tide_name, h, v) for h, v in tide] + [";\n"]
    out, sec, pending, n_rg, n_of, n_end = [], None, False, 0, 0, 0
    for line in lines:
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            sec = s.upper()
            pending = sec == "[TIMESERIES]"
            out.append(line)
            continue
        tok = s.split(";")[0].split()
        if sec == "[TIMESERIES]" and pending and tok:
            out.extend(new_ts)
            pending = False
        if sec == "[OPTIONS]" and tok and tok[0] == "END_DATE":
            assert tok[1] == END_DATE_STOCK, tok
            line = line.replace(END_DATE_STOCK, END_DATE_NEW)
            n_end += 1
        if sec == "[RAINGAGES]" and tok:
            assert tok[0] == B.RAIN_GAUGE and tok[1] == "CUMULATIVE" and tok[2] == "0.1" and tok[4] == "TIMESERIES", tok
            i = line.rindex(tok[5])
            line = line[:i] + rain_name + line[i + len(tok[5]):]
            n_rg += 1
        if sec == "[OUTFALLS]" and tok:
            assert tok[0] == B.OUTFALL and tok[2] == "TIMESERIES", tok
            i = line.index(tok[3], line.index("TIMESERIES") + len("TIMESERIES"))
            line = line[:i] + tide_name + line[i + len(tok[3]):]
            n_of += 1
        out.append(line)
    assert (n_rg, n_of, n_end) == (1, 1, 1), (n_rg, n_of, n_end)
    dst = Path(dst)
    dst.write_text("".join(out))
    diff = list(difflib.ndiff(lines, out))
    removed = [l for l in diff if l.startswith("- ")]
    added = [l for l in diff if l.startswith("+ ")]
    assert len(removed) == 3 and len(added) == 3 + len(new_ts), (len(removed), len(added))
    # intended -> file: re-parse the copy
    sec2 = B.sections(dst.read_text())
    opt = {r[0]: r[1:] for r in sec2["[OPTIONS]"]}
    assert opt["END_DATE"] == [END_DATE_NEW] and opt["END_TIME"] == ["00:00:00"], (opt["END_DATE"], opt["END_TIME"])
    assert opt["START_DATE"] == ["10/08/2016"] and opt["START_TIME"] == ["00:00:00"]
    d = B.loaded_drivers(dst)
    assert d["rain_series"] == rain_name and d["tide_series"] == tide_name
    return {"dst": str(dst), "sha256": B.sha256(dst), "src_sha256": B.sha256(src),
            "replaced_lines": [l[2:].rstrip("\n") for l in removed],
            "inserted_rows": len(new_ts),
            "rain_file_max_abs_diff_in": float(np.abs(d["rain_v"] - np.array([v for _, v in rain])).max()),
            "rain_file_time_max_abs_diff_h": float(np.abs(d["rain_h"] - np.array([h for h, _ in rain])).max()),
            "tide_file_max_abs_diff_ft": float(np.abs(d["tide_v"] - np.array([v for _, v in tide])).max()),
            "tide_file_time_max_abs_diff_h": float(np.abs(d["tide_h"] - np.array([h for h, _ in tide])).max())}
