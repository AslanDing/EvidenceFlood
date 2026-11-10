"""The observational check (substitution slope) and the verdict criteria, shared by Miami-Dade and the simulator.

For a driver D (rain or surge) and the peaks file of a run (miami/eval_scenario.py, simulator/eval_beta.py):

    B          = forecast peak with every driver realized except D (D at its issue-time value: scenario b_<D>)
    dpred      = peak(all realized) - B          what the model says the realized D changed
    dobs       = observed peak - B               what actually differed from that baseline forecast
    slope      = OLS slope of dobs on dpred      1 = the response has the right size, 0 / negative = unrelated
    sign agree = share of cells with |dpred| > eps where dpred and dobs have the same sign (0.5 = coin flip)

The shuffled-driver control (alt_<D>: D from another window) should give a slope near 0.  fe=True demeans every
quantity within its station before pooling (the slope within stations).  Confidence intervals: block bootstrap over
issue time (blocks of block_h steps), because overlapping windows are not independent.
"""
import numpy as np

DRIVERS = {"surge": ("b_surge", "alt_surge"), "rain": ("b_rain", "alt_rain")}


def ols(x, y):
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    if len(x) < 3 or x.var() < 1e-12:
        return float("nan"), float("nan"), float("nan")
    xm, ym = x.mean(), y.mean()
    b = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
    a = ym - b * xm
    r2 = 1 - ((y - a - b * x) ** 2).sum() / max(((y - ym) ** 2).sum(), 1e-12)
    return float(b), float(a), float(r2)


def stats(dpred, dobs, eps):
    slope, icpt, r2 = ols(dpred, dobs)
    big = np.abs(dpred) > eps
    agree = float(np.mean(np.sign(dpred[big]) == np.sign(dobs[big]))) if big.any() else float("nan")
    return {"slope": slope, "intercept": icpt, "r2": r2, "sign_agree": agree, "n_big": int(big.sum()),
            "n": int(len(dpred)), "mean_abs_dpred": float(np.mean(np.abs(dpred))) if len(dpred) else float("nan")}


def boot(t0, cells_w, fn, block_h, n_boot, seed):
    """Block bootstrap over issue time: resample blocks of windows, recompute fn on the selected cells."""
    blk = (t0 // block_h).astype(np.int64)
    ub = np.unique(blk)
    rng = np.random.default_rng(seed)
    idx_by_blk = {b: np.where(blk[cells_w] == b)[0] for b in ub}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(ub, size=len(ub), replace=True)
        sel = np.concatenate([idx_by_blk[b] for b in pick]) if len(pick) else np.zeros(0, int)
        out.append(fn(sel))
    out = np.array(out, np.float64)
    out = out[np.isfinite(out)]
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))] if len(out) > 10 else [float("nan")] * 2


def analyse(z, stations, eps, min_obs, block_h, n_boot, seed, fe=False):
    """z: the peaks npz (keys pred_<scenario>, true_peak, n_obs, t0, names, n_water)."""
    P = {k[5:]: z[k] for k in z.files if k.startswith("pred_")}
    names = [str(s) for s in z["names"]]
    st_idx = [names.index(s) for s in stations] if stations else list(range(int(z["n_water"])))
    true, nobs, t0 = z["true_peak"], z["n_obs"], z["t0"]
    full = P["real"]
    res = {"n_stations": len(st_idx)}
    for d, (bk, ak) in DRIVERS.items():
        if bk not in P:
            continue
        b = P[bk]
        ok = (nobs[:, st_idx] >= min_obs)
        w, s = np.where(ok)
        s = np.asarray(st_idx)[s]
        dpred = (full - b)[w, s]
        dobs = (true - b)[w, s]
        dalt = (P[ak] - b)[w, s] if ak in P else None
        if fe:      # station fixed effects: demean every quantity within its station
            for i in np.unique(s):
                m = s == i
                dpred[m] -= dpred[m].mean(); dobs[m] -= dobs[m].mean()
                if dalt is not None:
                    dalt[m] -= dalt[m].mean()
        r = {"main": stats(dpred, dobs, eps), "fixed_effects": bool(fe)}
        if dalt is not None:
            r["shuffle"] = stats(dalt, dobs, eps)
        r["main"]["slope_ci95"] = boot(t0, w, lambda sel: ols(dpred[sel], dobs[sel])[0], block_h, n_boot, seed)
        r["main"]["sign_ci95"] = boot(
            t0, w, lambda sel: (np.mean(np.sign(dpred[sel][np.abs(dpred[sel]) > eps]) == np.sign(dobs[sel][np.abs(dpred[sel]) > eps]))
                                if (np.abs(dpred[sel]) > eps).any() else np.nan), block_h, n_boot, seed)
        if "shuffle" in r:
            r["shuffle"]["slope_ci95"] = boot(t0, w, lambda sel: ols(dalt[sel], dobs[sel])[0], block_h, n_boot, seed)
        # per station
        per = {}
        for i in st_idx:
            m = ok[:, st_idx.index(i)]
            if m.sum() >= 20:
                per[names[i]] = stats((full - b)[m, i], (true - b)[m, i], eps)
        r["per_station"] = per
        res[d] = r
    # joint: dobs relative to b_both; single responses relative to b_both are b_rain - b_both (surge alone) and
    # b_surge - b_both (rain alone)
    if all(k in P for k in ("b_both", "b_rain", "b_surge")):
        bb, br, bs = P["b_both"], P["b_rain"], P["b_surge"]
        ok = (nobs[:, st_idx] >= min_obs)
        w, s = np.where(ok)
        s = np.asarray(st_idx)[s]
        dobs = (true - bb)[w, s]
        dj = (full - bb)[w, s]
        dsum = ((br - bb) + (bs - bb))[w, s]
        res["joint"] = {"joint": stats(dj, dobs, eps), "sum_of_singles": stats(dsum, dobs, eps),
                        "mean_abs_interaction_cm": float(np.mean(np.abs(dj - dsum)))}
    return res


# ----------------------------------------------------------------------------- verdict criteria
def pooled_criteria(m):
    """Pooled rule, criteria 1 and 2: slope in [0.5, 2.0] with CI lower bound > 0; sign-agreement CI lower bound > 0.5."""
    s, ci, sg = m["slope"], m["slope_ci95"], m["sign_ci95"]
    ok1 = (0.5 <= s <= 2.0) and (ci[0] > 0)
    ok2 = sg[0] > 0.5 if sg[0] == sg[0] else False
    return ok1, ok2
