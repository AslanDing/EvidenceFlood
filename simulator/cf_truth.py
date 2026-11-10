#!/usr/bin/env python3
"""Paired simulator runs: the true response to each driver change, one issue time per test storm.

    python simulator/cf_truth.py plan    [--n 150]            # -> cf/plan.json
    python simulator/cf_truth.py run     [--n 150 --workers 8] # one subprocess per SWMM run (pyswmm: one per process)
    python simulator/cf_truth.py collect                       # -> cf/truth.npz + cf/truth_checks.json

Every run is a CONTINUOUS run from t = 0 (never a hot start) with drivers changed only after the issue time t_i, on
the same writer and simulator settings as the storm set (beta_storms.write_scenario48 + sim_settings.py), ended at
t_i + 6 h (END_DATE/END_TIME moved; with the fixed 1-s step the run up to that time is checked to be bit-identical to
the 48-h dataset run).
Issue time: 2 h before the applied rain peak (storm start + 5.9 h - 2 h), rounded down to 0.5 h -- a point of the 15-min
grid that also lies on the 0.1-h rain-gauge grid, so the added rain is exactly uniform over the 24 model steps.
Window = the 24 samples t_i + 0.25 h .. t_i + 6 h.

Runs per issue time (51):
    base             realized drivers
    pert             every rain increment x (1 + 1e-6)                       -> the per-issue numerical noise floor
    pertpost         only the rain increments after t_i x (1 + 1e-6): the run is identical to base up to t_i, like every
                     counterfactual run, so this is the noise that can contaminate a counterfactual effect
    A<a>             + a in of rain, a in {0.25, 0.5, 1, 1.5, 2, 3}, uniform over [t_i, t_i + 6 h) (0.1-h rule: the
                     increments of rows t_i .. t_i + 5.9 h, a/60 in each)
    s<s>             + s ft on the outlet stage, s in {0.25, 0.5, 1, 1.5, 2}: ramp 0 -> s over [t_i, t_i + 1 h], held to
                     t_i + 6 h, ramp down over the next hour (outside the window)
    A<a>_s<s>        both, all 30 pairs
    sh_<rst>         Shapley coalitions (7; RST = base).  Upper case = the player's realized value, lower case = reference:
                     R: future rain (reference: no rain after t_i); S: future surge (reference: none, outlet = astro only
                     after t_i); T: future astronomical tide (reference: same phase, rescaled about its issue-time value so
                     that its range over [t_i, t_i + 6 h] equals the training median of that range).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from sim_paths import CF_DIR as OUT, HERE, storms_dir  # noqa: E402  (also puts this folder on sys.path)
import beta_inp as B  # noqa: E402
import beta_storms as BS  # noqa: E402
import sim_settings as SS  # noqa: E402

ROOT = storms_dir()
VARIANT = SS.ADOPTED
A_GRID = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
S_GRID = [0.25, 0.5, 1.0, 1.5, 2.0]
PY = sys.executable


def sid(i):
    return f"s{i:04d}"


def run_names():
    names = ["base", "pert", "pertpost"] + [f"A{a:g}" for a in A_GRID] + [f"s{s:g}" for s in S_GRID]
    names += [f"A{a:g}_s{s:g}" for a, s in product(A_GRID, S_GRID)]
    names += ["sh_" + "".join(c) for c in product("Rr", "Ss", "Tt") if "".join(c) != "RST"]
    return names


def issue_time(p):
    return float(np.floor((p["rain_start_h"] + 5.9 - 2.0) * 2) / 2)


def astro_range_median():
    """Training median of the astronomical-tide range over 6-h windows [t, t + 6 h] (25 samples), every 2 steps."""
    z = np.load(ROOT / "dataset.npz")
    a = z["astro_cm"][z["split"] == 0]                       # [S, 192] at t = 0.25 .. 48 h
    rng = [a[:, s:s + 25].max(1) - a[:, s:s + 25].min(1) for s in range(0, a.shape[1] - 25 + 1, 2)]
    return float(np.median(np.concatenate(rng))) / BS.FT_TO_CM          # ft


def drivers(p, t_i, name, R_med_ft, src):
    """(rain rows, tide rows) of one run, and a description of the model-side scenario."""
    d = BS.rain_increments(p, src)                           # increment of row k is applied over [0.1 k, 0.1 k + 0.1)
    k_i = int(round(t_i / BS.RAIN_DT_H))
    fit = BS.tide_fit(src)
    tt = np.arange(0.0, BS.SIM_H + 0.5 + 1e-9, BS.TIDE_DT_H)
    astro, surge = BS.astro_ft(p, tt, fit), BS.surge_ft(p, tt)
    after = tt > t_i + 1e-9
    add_A, add_s = 0.0, 0.0
    if name == "pert":
        d = d * (1.0 + 1e-6)
    elif name == "pertpost":
        d[k_i:] = d[k_i:] * (1.0 + 1e-6)
    elif name.startswith("sh_"):
        R, S, T = (c.isupper() for c in name[3:])
        if not R:
            d[k_i:] = 0.0
        if not S:
            surge = np.where(after, 0.0, surge)
        if not T:
            a_i = float(BS.astro_ft(p, [t_i], fit)[0])
            win = (tt >= t_i - 1e-9) & (tt <= t_i + 6.0 + 1e-9)
            R6 = float(astro[win].max() - astro[win].min())
            c = R_med_ft / R6
            astro = np.where(after, a_i + c * (astro - a_i), astro)
    elif name != "base":
        for part in name.split("_"):
            if part.startswith("A"):
                add_A = float(part[1:])
            elif part.startswith("s"):
                add_s = float(part[1:])
        if add_A:
            d[k_i:k_i + 60] += add_A / 60.0
        if add_s:
            ramp = np.clip((tt - t_i) / 1.0, 0, 1) * np.clip((t_i + 7.0 - tt) / 1.0, 0, 1)
            surge = surge + add_s * ramp
    rain = [(round(k * BS.RAIN_DT_H, 6), float(v)) for k, v in enumerate(np.cumsum(d))]
    tide = [(round(float(a), 6), round(float(x + y), 6)) for a, x, y in zip(tt, astro, surge)]
    return rain, tide, {"add_A_in": add_A, "add_s_ft": add_s}


def set_end(path: Path, t_end_h: float):
    t = B.T0 + dt.timedelta(hours=t_end_h)
    lines = path.read_text().splitlines(keepends=True)
    out, sec, n = [], None, 0
    for line in lines:
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            sec = s.upper()
        tok = s.split(";")[0].split()
        if sec == "[OPTIONS]" and tok and tok[0] in ("END_DATE", "END_TIME"):
            line = f"{tok[0]:<20} {t:%m/%d/%Y}\n" if tok[0] == "END_DATE" else f"{tok[0]:<20} {t:%H:%M:%S}\n"
            n += 1
        out.append(line)
    assert n == 2, n
    path.write_text("".join(out))


def cmd_plan(a):
    z = np.load(ROOT / "dataset.npz")
    ids = sorted(int(i) for i in z["storm_ids"][z["split"] == 2])[:a.n]
    R_med = astro_range_median()
    plan = {"variant": VARIANT, "astro_range_median_ft": R_med, "runs": run_names(), "storms": []}
    for i in ids:
        p = json.loads((ROOT / "inp" / f"{sid(i)}.json").read_text())
        t_i = issue_time(p)
        plan["storms"].append({"storm": i, "t_issue_h": t_i, "t_end_h": t_i + 6.0, "rain_start_h": p["rain_start_h"]})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plan.json").write_text(json.dumps(plan, indent=1))
    print(f"{len(ids)} issue times, {len(plan['runs'])} runs each = {len(ids) * len(plan['runs'])} runs; "
          f"astro 6-h range training median {R_med:.4f} ft")


def simulate(inp: Path, rpt: Path, t_end_h: float):
    from pyswmm import Links, Nodes, Simulation, SystemStats
    from run_storm import node_table, parse_rpt
    names = [n for n, *_ in node_table(inp)]
    sim = Simulation(str(inp), str(rpt), str(rpt) + ".out")
    sim.start()
    m = sim._model
    nodes = Nodes(sim)
    objs = [nodes[n] for n in names]
    out0 = nodes[B.OUTFALL]
    p0 = Links(sim)["P0"]
    ss = SystemStats(sim)
    t_end = t_end_h * 3600.0
    ks, dep, rain, head = [], [], [], []
    p0s = set()
    prev = 0.0
    while True:
        el = m.swmm_stride(60)
        done = el <= 0
        t = t_end if done else el * 86400.0
        p0s.add(round(p0.current_setting, 6))
        k = int(round(t / BS.STEP_S))
        if abs(t - k * BS.STEP_S) < 1e-3 and k >= 1:
            ks.append(k)
            dep.append([o.depth for o in objs])
            r = ss.runoff_stats["rainfall"]
            rain.append(r - prev)
            prev = r
            head.append(out0.head)
        if done:
            break
    flood = ss.routing_stats["flooding"]
    m.swmm_end()
    m.swmm_close()
    Path(str(rpt) + ".out").unlink(missing_ok=True)
    info = parse_rpt(rpt)
    return {"k": np.array(ks), "depth_cm": (np.array(dep) * BS.FT_TO_CM).astype(np.float32), "rain_in": np.array(rain),
            "head_ft": np.array(head), "p0_settings": sorted(p0s), "flood_ft3": flood,
            "cont_err": info["rpt_routing_continuity_err_pct"], "errors": info["errors"], "names": names}


def cmd_one(a):
    plan = json.loads((OUT / "plan.json").read_text())
    st = next(s for s in plan["storms"] if s["storm"] == a.storm)
    p = json.loads((ROOT / "inp" / f"{sid(a.storm)}.json").read_text())
    src = p["src_inp"]
    d = OUT / "runs" / sid(a.storm)
    d.mkdir(parents=True, exist_ok=True)
    inp = d / f"{a.run}.inp"
    rain, tide, desc = drivers(p, st["t_issue_h"], a.run, plan["astro_range_median_ft"], src)
    BS.write_scenario48(inp, rain, tide, src)
    edits = SS.apply_variant(inp, SS.VARIANTS[VARIANT])
    set_end(inp, st["t_end_h"])
    t0 = time.time()
    r = simulate(inp, d / f"{a.run}.rpt", st["t_end_h"])
    np.savez_compressed(d / f"{a.run}.npz", k=r["k"], depth_cm=r["depth_cm"], rain_in=r["rain_in"], head_ft=r["head_ft"],
                        names=np.array(r["names"]))
    (d / f"{a.run}.json").write_text(json.dumps({"storm": a.storm, "run": a.run, "t_issue_h": st["t_issue_h"],
                                                 "t_end_h": st["t_end_h"], **desc, "variant_edits": edits,
                                                 "p0_settings": r["p0_settings"], "flood_ft3": r["flood_ft3"],
                                                 "cont_err_pct": r["cont_err"], "errors": r["errors"],
                                                 "wall_s": time.time() - t0}, indent=1))
    inp.unlink()                                             # reproducible from this script + the storm's params
    (d / f"{a.run}.rpt").unlink(missing_ok=True)


def job(x):
    i, run = x
    d = OUT / "runs" / sid(i)
    f = d / f"{run}.npz"
    if f.exists() and (d / f"{run}.json").exists():
        return i, run, True, 0.0, "kept"
    t0 = time.time()
    r = subprocess.run([PY, str(Path(__file__).resolve()), "_one", "--storm", str(i), "--run", run],
                       capture_output=True, text=True, cwd=HERE)
    ok = r.returncode == 0 and f.exists() and f.stat().st_mtime >= t0
    if not ok:
        (OUT / "failed").mkdir(exist_ok=True)
        (OUT / "failed" / f"{sid(i)}_{run}.log").write_text(r.stdout[-3000:] + "\n" + r.stderr[-3000:])
    return i, run, ok, round(time.time() - t0, 1), "ran"


def cmd_run(a):
    plan = json.loads((OUT / "plan.json").read_text())
    storms = [s["storm"] for s in plan["storms"]][:a.n]
    jobs = [(i, r) for i in storms for r in plan["runs"]]
    t0 = time.time()
    n_ok = n_bad = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for n, (i, r, ok, w, how) in enumerate(ex.map(job, jobs), 1):
            n_ok += ok
            n_bad += not ok
            if n % 100 == 0 or not ok:
                print(f"[{dt.datetime.now():%H:%M:%S}] {n}/{len(jobs)} done, ok {n_ok}, failed {n_bad} (last {sid(i)} {r} {how} {w}s)", flush=True)
    print(f"RUN FINISHED {n_ok}/{len(jobs)} ok, failed {n_bad}, wall {time.time() - t0:.0f} s", flush=True)


def cmd_collect(a):
    plan = json.loads((OUT / "plan.json").read_text())
    runs = plan["runs"]
    storms = plan["storms"]
    zd = np.load(ROOT / "dataset.npz")
    names = [str(x) for x in zd["node_names"]]
    S, R, N = len(storms), len(runs), len(names)
    peak = np.full((S, R, N), np.nan, np.float32)
    series = np.full((S, R, 24, N), np.nan, np.float32)
    pre_max = np.full((S, R), np.nan)
    checks = {"base_vs_dataset_maxabs_cm": [], "p0_not_1": [], "errors": [], "rain_add_err_in": [], "stage_add_err_ft": [],
              "cont_err_pct": [], "wall_s": [], "missing": []}
    for si, st in enumerate(storms):
        i, t_i = st["storm"], st["t_issue_h"]
        k_i = int(round(t_i * 4))
        d = OUT / "runs" / sid(i)
        j = list(zd["storm_ids"]).index(i)
        Z = {}
        for ri, r in enumerate(runs):
            f = d / f"{r}.npz"
            if not f.exists():
                checks["missing"].append(f"{sid(i)}_{r}")
                continue
            z = np.load(f)
            js = json.loads((d / f"{r}.json").read_text())
            assert list(z["k"]) == list(range(1, k_i + 25)), (i, r, z["k"][:3], z["k"][-3:])
            Z[r] = z
            series[si, ri] = z["depth_cm"][k_i:k_i + 24]
            peak[si, ri] = series[si, ri].max(0)
            if js["p0_settings"] != [1.0]:
                checks["p0_not_1"].append(f"{sid(i)}_{r}")
            if js["errors"]:
                checks["errors"].append(f"{sid(i)}_{r}")
            checks["cont_err_pct"].append(js["cont_err_pct"])
            checks["wall_s"].append(js["wall_s"])
        if "base" not in Z:
            continue
        b = Z["base"]
        checks["base_vs_dataset_maxabs_cm"].append(float(np.abs(b["depth_cm"] - zd["depth_cm"][j, :k_i + 24]).max()))
        for ri, r in enumerate(runs):
            if r not in Z:
                continue
            pre_max[si, ri] = float(np.abs(Z[r]["depth_cm"][:k_i] - b["depth_cm"][:k_i]).max())
            js = json.loads((d / f"{r}.json").read_text())
            if js["add_A_in"]:
                dr = Z[r]["rain_in"][k_i:k_i + 24] - b["rain_in"][k_i:k_i + 24]
                checks["rain_add_err_in"].append(float(np.abs(dr - js["add_A_in"] / 24).max()))
            if js["add_s_ft"]:
                ramp = np.clip(np.arange(1, 25) * 0.25, 0, 1)
                dh = Z[r]["head_ft"][k_i:k_i + 24] - b["head_ft"][k_i:k_i + 24]
                checks["stage_add_err_ft"].append(float(np.abs(dh - js["add_s_ft"] * ramp).max()))
    summ = {"n_issue": S, "n_runs_per_issue": R, "missing": len(checks["missing"]),
            "base_vs_dataset_maxabs_cm_max": max(checks["base_vs_dataset_maxabs_cm"]) if checks["base_vs_dataset_maxabs_cm"] else None,
            "pre_issue_maxabs_cm_max": float(np.nanmax(pre_max)), "p0_not_1": checks["p0_not_1"][:20], "n_p0_not_1": len(checks["p0_not_1"]),
            "errors": checks["errors"][:20], "rain_add_err_in_max": max(checks["rain_add_err_in"]) if checks["rain_add_err_in"] else None,
            "stage_add_err_ft_max": max(checks["stage_add_err_ft"]) if checks["stage_add_err_ft"] else None,
            "cont_err_pct": [float(np.min(checks["cont_err_pct"])), float(np.median(checks["cont_err_pct"])), float(np.max(checks["cont_err_pct"]))],
            "wall_s_per_run": [float(np.min(checks["wall_s"])), float(np.median(checks["wall_s"])), float(np.max(checks["wall_s"]))],
            "wall_s_sum": float(np.sum(checks["wall_s"]))}
    np.savez_compressed(OUT / "truth.npz", storm_ids=np.array([s["storm"] for s in storms]),
                        t_issue_h=np.array([s["t_issue_h"] for s in storms]), runs=np.array(runs), names=np.array(names),
                        peak_cm=peak, series_cm=series, pre_issue_maxabs_cm=pre_max,
                        astro_range_median_ft=plan["astro_range_median_ft"], A_grid=np.array(A_GRID), s_grid=np.array(S_GRID))
    (OUT / "truth_checks.json").write_text(json.dumps({"summary": summ, "checks": checks}, indent=1))
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "collect", "_one"])
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--storm", type=int)
    ap.add_argument("--run")
    a = ap.parse_args()
    assert a.workers <= 8
    {"plan": cmd_plan, "run": cmd_run, "collect": cmd_collect, "_one": cmd_one}[a.cmd](a)


if __name__ == "__main__":
    main()
