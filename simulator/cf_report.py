#!/usr/bin/env python3
"""Paired-run evidence: the simulated (true) responses vs. the models' answers, per model, seed and variant.

    python simulator/cf_report.py > runs/simulator/cf/report.md      (also writes cf/report.json)

Inputs: cf/truth.npz (cf_truth.py collect), cf/model/<tag>.npz (cf_model.py), <runs>/groups.json (node groups and
p95 thresholds; J56/J57 excluded everywhere; obs_check_beta.py groups), the observational-check files of
obs_check_beta.py run (their slopes are reported next to k).
Definitions (all on window peaks = max over the 24 steps after the issue time, cm):
  noise floor nf[i, n]   max over the window of |depth(pert) - depth(base)|, pert = rain x (1 + 1e-6)
  flip amount A* / s*    threshold u = node's training p95; only cells whose TRUE base peak < u; nodes with p95 >= rim -
                         5 cm and J56/J57 excluded.  A* = first grid amount whose peak >= u, linear interpolation between
                         the bracketing grid points (grid includes 0 = base).  "flips in range" = such a point exists.
                         Model side: same rule on the model's peaks; a model whose own base peak is already >= u counts as
                         "flips in range" (at 0) and is reported separately.  Boundary-sensitive (truth): a bracketing
                         grid peak lies within nf of u, or (no flip) the highest grid peak lies within nf below u.
  Shapley                players R (future rain), S (future surge), T (future astronomical tide); v(C) = window peak;
                         exact 3-player Shapley; truth vs model per issue: Spearman over nodes (median over issues), sign
                         agreement where |true phi| > 2 nf, MAE.
  I_RS                   v(RST) - v(rST) - v(RsT) + v(rsT) (T at its realized value); sign agreement where |true| > 2 nf.
  response ratio k       (model peak(+1 in) - model base peak) / (true peak(+1 in) - true base peak), per cell with
                         |true change| > max(2 nf, 1 cm); rain on runoff nodes, stage (+1 ft) on near-outfall nodes;
                         median over cells.  Compared with the observational-check slope: a model whose response is k
                         times the true one should give slope ~ 1/k.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from sim_paths import CF_DIR as CF, MODELS_DIR, SEEDS  # noqa: E402  (also puts this folder and the repository on sys.path)
from floodxai.names import MODEL_NAMES as MODELS  # noqa: E402

VARIANTS = ["none", "half", "reversed"]
STATES6 = ["J33", "J64", "J98", "J102", "ST0", "ST2"]
SUBSETS = {"R": "Rr", "S": "Ss", "T": "Tt"}


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "median": float(np.median(x)), "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90)),
            "max": float(x.max()), "mean": float(x.mean())}


def coal(name):
    """'sh_RsT' -> frozenset of players with realized values; 'base' -> all three."""
    return frozenset("RST") if name == "base" else frozenset(c for c in name[3:] if c.isupper())


def shapley(V):
    """V: {frozenset: array} -> {player: phi array}, exact for 3 players."""
    from itertools import combinations
    from math import factorial
    P = "RST"
    out = {}
    for p in P:
        others = [x for x in P if x != p]
        acc = 0.0
        for k in range(3):
            for C in combinations(others, k):
                w = factorial(k) * factorial(3 - k - 1) / factorial(3)
                acc = acc + w * (V[frozenset(C) | {p}] - V[frozenset(C)])
        out[p] = acc
    return out


def flips(P, grid, u):
    """P [S, G, N] peaks over the grid (index 0 = base); u [N].  Returns A* (nan if none), index j of the crossing."""
    S, G, N = P.shape
    ge = P >= u[None, None, :]
    any_ = ge[:, 1:].any(1)
    j = np.where(any_, ge[:, 1:].argmax(1) + 1, -1)                  # first crossing among the added amounts
    Astar = np.full((S, N), np.nan)
    ii, nn = np.where(j > 0)
    jj = j[ii, nn]
    p0, p1 = P[ii, jj - 1, nn], P[ii, jj, nn]
    frac = np.clip((u[nn] - p0) / np.where(p1 - p0 == 0, 1e-9, p1 - p0), 0, 1)
    Astar[ii, nn] = grid[jj - 1] + frac * (grid[jj] - grid[jj - 1])
    return Astar, j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(MODELS_DIR))
    a = ap.parse_args()
    T = np.load(CF / "truth.npz")
    runs = [str(x) for x in T["runs"]]
    names = [str(x) for x in T["names"]]
    ri = {r: k for k, r in enumerate(runs)}
    PT = T["peak_cm"].astype(np.float64)
    ST = T["series_cm"].astype(np.float64)
    G = json.loads((Path(a.runs) / "groups.json").read_text())
    excl = set(G["excluded"])
    keep = np.array([n not in excl for n in names])
    rain_n = np.array([names.index(n) for n in G["rain_nodes"]])
    near_n = np.array([names.index(n) for n in G["surge_nodes_within_10_hops"]])
    thr_n = np.array([names.index(n) for n in G["threshold_nodes"]])
    s6 = np.array([names.index(n) for n in STATES6])
    p95 = np.array([G["p95_cm"][n] for n in names])
    rep = {"n_issue": int(PT.shape[0]), "nodes": {"rain": len(rain_n), "near": len(near_n), "threshold": len(thr_n), "excluded": sorted(excl)}}

    # ---------------- noise floor
    nf = np.abs(ST[:, ri["pert"]] - ST[:, ri["base"]]).max(1)          # [S, N] primary floor (whole-storm 1e-6)
    nfp = np.abs(ST[:, ri["pertpost"]] - ST[:, ri["base"]]).max(1)     # rain after t_i only x (1 + 1e-6)
    rep["noise_floor_post_issue_cm"] = {"all_scored_nodes": q(nfp[:, keep]), "states6": q(nfp[:, s6]), "near_outfall": q(nfp[:, near_n]),
                                        "rain_nodes": q(nfp[:, rain_n]), "share_cells_le_1cm_scored": float(np.mean(nfp[:, keep] <= 1.0)),
                                        "share_cells_le_1cm_states6": float(np.mean(nfp[:, s6] <= 1.0))}
    rep["noise_floor_cm"] = {"all_scored_nodes": q(nf[:, keep]), "states6": q(nf[:, s6]), "near_outfall": q(nf[:, near_n]),
                             "rain_nodes": q(nf[:, rain_n]), "threshold_nodes": q(nf[:, thr_n]),
                             "per_issue_max_states6": q(nf[:, s6].max(1)), "per_issue_max_all_scored": q(nf[:, keep].max(1)),
                             "share_cells_le_1cm_scored": float(np.mean(nf[:, keep] <= 1.0)),
                             "share_cells_le_1cm_states6": float(np.mean(nf[:, s6] <= 1.0)),
                             "per_node_median_states6": {n: float(np.median(nf[:, names.index(n)])) for n in STATES6}}
    peak_noise = np.abs(PT[:, ri["pert"]] - PT[:, ri["base"]])
    rep["noise_floor_peak_cm"] = {"all_scored_nodes": q(peak_noise[:, keep]), "states6": q(peak_noise[:, s6])}

    # ---------------- true responses (for context)
    dA1 = PT[:, ri["A1"]] - PT[:, ri["base"]]
    ds1 = PT[:, ri["s1"]] - PT[:, ri["base"]]
    rep["true_response_cm"] = {"+1in_rain_peak_change_rain_nodes": q(dA1[:, rain_n]), "+1ft_stage_peak_change_near": q(ds1[:, near_n]),
                               "+1ft_stage_peak_change_states6": q(ds1[:, s6]),
                               "share_rain_cells_above_2nf": float(np.mean(np.abs(dA1[:, rain_n]) > 2 * nf[:, rain_n])),
                               "share_near_cells_above_2nf": float(np.mean(np.abs(ds1[:, near_n]) > 2 * nf[:, near_n]))}

    # ---------------- truth flips
    Agrid = np.concatenate([[0.0], T["A_grid"]])
    sgrid = np.concatenate([[0.0], T["s_grid"]])
    PA_t = PT[:, [ri["base"]] + [ri[f"A{x:g}"] for x in T["A_grid"]]][:, :, thr_n]
    Ps_t = PT[:, [ri["base"]] + [ri[f"s{x:g}"] for x in T["s_grid"]]][:, :, thr_n]
    u = p95[thr_n]
    nf_thr = nf[:, thr_n]
    cells = PT[:, ri["base"]][:, thr_n] < u[None]                       # truth not warned at base
    truth = {}
    for lab, P, grid in (("A", PA_t, Agrid), ("s", Ps_t, sgrid)):
        As, j = flips(P, grid, u)
        flip = np.isfinite(As) & cells
        Si, Ni = np.indices(j.shape)
        jj = np.clip(j, 1, None)
        lo = np.abs(P[Si, jj - 1, Ni] - u[None]) <= nf_thr
        hi = np.abs(P[Si, jj, Ni] - u[None]) <= nf_thr
        top = (P.max(1) >= u[None] - nf_thr) & (P.max(1) < u[None])
        bsens = np.where(flip, lo | hi, top) & cells
        truth[lab] = {"Astar": As, "flip": flip, "bsens": bsens}
    rep["truth_flips"] = {lab: {"cells_not_warned": int(cells.sum()), "flip_in_range": int(truth[lab]["flip"].sum()),
                                "boundary_sensitive": int(truth[lab]["bsens"].sum()),
                                "Astar": q(truth[lab]["Astar"][truth[lab]["flip"]])} for lab in ("A", "s")}

    # ---------------- truth Shapley and I_RS
    def vset(P):
        return {coal(r): P[:, k] for k, r in enumerate(runs_used) if r == "base" or r.startswith("sh_")}
    runs_used = runs
    Vt = vset(PT)
    phit = shapley(Vt)
    Irs_t = Vt[frozenset("RST")] - Vt[frozenset("ST")] - Vt[frozenset("RT")] + Vt[frozenset("T")]
    rep["truth_shapley_cm"] = {p: q(phit[p][:, keep]) for p in "RST"}
    rep["truth_Irs_cm"] = {"all": q(Irs_t[:, keep]), "share_abs_gt_2nf": float(np.mean(np.abs(Irs_t[:, keep]) > 2 * nf[:, keep])),
                           "states6": q(Irs_t[:, s6])}

    # ---------------- observational-check slopes (obs_check_beta.py run)
    def obs_slope(m, s, v, untrained, grp, fe):
        sub = "scenario_eval" + ("" if v == "none" else f"_{v}") + ("_untrained_s0" if untrained else "")
        f = Path(a.runs) / f"{m}_s{s}" / sub / f"obs_check_test_{grp}{'_fe' if fe else ''}.json"
        if not f.exists():
            return np.nan
        return json.loads(f.read_text())["rain" if grp == "rain" else "surge"]["main"]["slope"]

    # ---------------- per model config
    res = {}
    for m in MODELS:
        for v in VARIANTS + ["untrained"]:
            seeds = (42,) if v == "untrained" else SEEDS
            per = []
            for s in seeds:
                tag = f"{m}_s{s}_{v}"
                f = CF / "model" / f"{tag}.npz"
                if not f.exists():
                    continue
                Z = np.load(f)
                mruns = [str(x) for x in Z["runs"]]
                PM = np.full(PT.shape, np.nan)
                for k, r in enumerate(mruns):
                    PM[:, ri[r]] = Z["peak_cm"][:, k]
                r = {"seed": s}
                # flips
                for lab, grid, keys in (("A", Agrid, [f"A{x:g}" for x in T["A_grid"]]), ("s", sgrid, [f"s{x:g}" for x in T["s_grid"]])):
                    P = PM[:, [ri["base"]] + [ri[k] for k in keys]][:, :, thr_n]
                    As_m, _ = flips(P, grid, u)
                    m_base_warn = P[:, 0] >= u[None]
                    m_flip = (np.isfinite(As_m) | m_base_warn)
                    C = cells
                    tf = truth[lab]["flip"]
                    both = tf & np.isfinite(As_m) & ~m_base_warn
                    nb = ~truth[lab]["bsens"]
                    r[f"flip_{lab}"] = {"agree_share": float(np.mean((m_flip == tf)[C])),
                                        "agree_share_excl_boundary": float(np.mean((m_flip == tf)[C & nb])),
                                        "model_base_already_warns_share": float(np.mean(m_base_warn[C])),
                                        "n_both": int(both.sum()),
                                        "abs_err_median": float(np.median(np.abs(As_m - truth[lab]["Astar"])[both])) if both.any() else np.nan,
                                        "abs_err_median_excl_boundary": float(np.median(np.abs(As_m - truth[lab]["Astar"])[both & nb])) if (both & nb).any() else np.nan,
                                        "signed_err_median": float(np.median((As_m - truth[lab]["Astar"])[both])) if both.any() else np.nan}
                # Shapley
                Vm = vset(PM)
                phim = shapley(Vm)
                for p in "RST":
                    rho = [spearmanr(phit[p][i, keep], phim[p][i, keep])[0] for i in range(PT.shape[0])]
                    big = np.abs(phit[p][:, keep]) > 2 * nf[:, keep]
                    r[f"shapley_{p}"] = {"spearman_median": float(np.nanmedian(rho)),
                                         "sign_agree": float(np.mean(np.sign(phim[p][:, keep][big]) == np.sign(phit[p][:, keep][big]))) if big.any() else np.nan,
                                         "n_big": int(big.sum()), "mae_cm": float(np.mean(np.abs(phim[p][:, keep] - phit[p][:, keep])))}
                Irs_m = Vm[frozenset("RST")] - Vm[frozenset("ST")] - Vm[frozenset("RT")] + Vm[frozenset("T")]
                big = np.abs(Irs_t[:, keep]) > 2 * nf[:, keep]
                r["Irs"] = {"n_big": int(big.sum()),
                            "sign_agree": float(np.mean(np.sign(Irs_m[:, keep][big]) == np.sign(Irs_t[:, keep][big]))) if big.any() else np.nan,
                            "model_abs_median": float(np.median(np.abs(Irs_m[:, keep]))), "mae_cm": float(np.mean(np.abs(Irs_m[:, keep] - Irs_t[:, keep])))}
                # response ratios
                for lab, run, nodes in (("rain_1in", "A1", rain_n), ("stage_1ft", "s1", near_n)):
                    dm = PM[:, ri[run]] - PM[:, ri["base"]]
                    dt_ = PT[:, ri[run]] - PT[:, ri["base"]]
                    ok = (np.abs(dt_) > np.maximum(2 * nf, 1.0))[:, nodes]
                    ratio = (dm[:, nodes] / np.where(dt_[:, nodes] == 0, np.nan, dt_[:, nodes]))[ok]
                    r[f"k_{lab}"] = {"median": float(np.median(ratio)) if ok.any() else np.nan, "n_cells": int(ok.sum()),
                                     "p10": float(np.percentile(ratio, 10)) if ok.any() else np.nan,
                                     "p90": float(np.percentile(ratio, 90)) if ok.any() else np.nan}
                for grp, lab in (("rain", "rain_1in"), ("surge", "stage_1ft")):
                    for fe in (False, True):
                        r[f"obs_slope_{grp}{'_fe' if fe else ''}"] = obs_slope(m, s, "none" if v == "untrained" else v, v == "untrained", grp, fe)
                per.append(r)
            res[f"{m}|{v}"] = per
    rep["models"] = res
    (CF / "report.json").write_text(json.dumps(rep, indent=1, default=float))

    # ---------------- markdown
    def mean_sd(vals, d=2):
        x = np.array([v for v in vals if v is not None and np.isfinite(v)], float)
        if not len(x):
            return "n/a"
        return f"{x.mean():.{d}f}" + (f" ± {x.std(ddof=1):.{d}f}" if len(x) > 1 else "")
    print("## Noise floor (rain x (1+1e-6)), max |depth diff| over the 24-step window, cm\n")
    for k, v in rep["noise_floor_cm"].items():
        print(f"- {k}: {v}")
    print("\n## True responses\n")
    for k, v in rep["true_response_cm"].items():
        print(f"- {k}: {v}")
    print("\n## Truth flips\n")
    print(json.dumps(rep["truth_flips"], indent=1))
    print("\n## Truth Shapley / I_RS\n")
    print(json.dumps({"shapley": rep["truth_shapley_cm"], "Irs": rep["truth_Irs_cm"]}, indent=1))
    print("\n## Model vs truth (mean ± sd over seeds)\n")
    print("| Model | variant | flip-A agree | A* MAE in | flip-s agree | s* MAE ft | Shapley rho R/S/T | Shapley sign R/S/T | I_RS sign |")
    print("|---|---|---|---|---|---|---|---|---|")
    for key, per in res.items():
        if not per:
            continue
        m, v = key.split("|")
        g = lambda f: [f(x) for x in per]
        print(f"| {m} | {v} | {mean_sd(g(lambda x: x['flip_A']['agree_share']), 3)} | {mean_sd(g(lambda x: x['flip_A']['abs_err_median']), 3)} "
              f"| {mean_sd(g(lambda x: x['flip_s']['agree_share']), 3)} | {mean_sd(g(lambda x: x['flip_s']['abs_err_median']), 3)} "
              f"| {'/'.join(mean_sd(g(lambda x, p=p: x['shapley_' + p]['spearman_median']), 2) for p in 'RST')} "
              f"| {'/'.join(mean_sd(g(lambda x, p=p: x['shapley_' + p]['sign_agree']), 2) for p in 'RST')} "
              f"| {mean_sd(g(lambda x: x['Irs']['sign_agree']), 2)} |")
    print("\n## Response ratio k vs observational-check slope (mean over seeds)\n")
    print("| Model | variant | k rain (+1 in) | 1/k | slope rain pooled / FE | k stage (+1 ft) | 1/k | slope surge pooled / FE |")
    print("|---|---|---|---|---|---|---|---|")
    for key, per in res.items():
        if not per:
            continue
        m, v = key.split("|")
        kr = np.mean([x["k_rain_1in"]["median"] for x in per]); ks = np.mean([x["k_stage_1ft"]["median"] for x in per])
        print(f"| {m} | {v} | {kr:+.3f} | {1 / kr:+.2f} | {np.mean([x['obs_slope_rain'] for x in per]):+.2f} / {np.mean([x['obs_slope_rain_fe'] for x in per]):+.2f} "
              f"| {ks:+.3f} | {1 / ks:+.2f} | {np.mean([x['obs_slope_surge'] for x in per]):+.2f} / {np.mean([x['obs_slope_surge_fe'] for x in per]):+.2f} |")


if __name__ == "__main__":
    main()
