#!/usr/bin/env python3
"""Generate N seeded 48 h beta storms, simulate them (<= 8 SWMM processes at once), verify, merge into one dataset.

    python simulator/gen_storms.py run     --n 900 --tag s900 --workers 8
    python simulator/gen_storms.py collect --tag s900 --split 600,150,150
    python simulator/gen_storms.py run     --n 10  --tag s10  --workers 8      # a small smoke set

run      writes storms_<tag>/inp/sNNNN.inp + sNNNN.json (all drawn parameters), applies the adopted simulator
         settings (sim_settings.py) and runs run_storm.py on each one (old artifacts are deleted first; a run counts
         only if its .npz/.json are newer than its start)
collect  reads every storm, checks it (read-back, continuity, hashes), and writes
         storms_<tag>/dataset.npz       the 15-min arrays of all storms, the node table, the split
         storms_<tag>/params.json       every drawn parameter, per storm
         storms_<tag>/verify.json       per-storm read-back numbers + aggregates + distribution tables
The split is BY STORM: a seeded permutation of the storm ids (default_rng([MASTER_SEED, 999])).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from sim_paths import HERE, STOCK_COPY, storms_dir  # noqa: E402  (also puts this folder on sys.path)
import beta_inp as B  # noqa: E402
import beta_storms as BS  # noqa: E402
import sim_settings as SS  # noqa: E402

PY = sys.executable
PYSTORMS_STATES = ["J33", "J64", "J98", "J102", "ST0", "ST2"]  # beta.yaml states minus OUT0 (a driver)
CTRL = ("R2", "P0", "W0")


def now():
    return dt.datetime.now().strftime("%H:%M:%S")


def sid_name(i):
    return f"s{i:04d}"


def ensure_stock_copy():
    src = B.stock_inp()
    if not STOCK_COPY.exists() or B.sha256(STOCK_COPY) != B.sha256(src):
        STOCK_COPY.parent.mkdir(exist_ok=True)
        STOCK_COPY.write_bytes(src.read_bytes())
    assert B.sha256(STOCK_COPY) == B.sha256(src)
    return STOCK_COPY


def run_one(job):
    sid, inp, pj, out, mode = job
    for ext in (".npz", ".json"):
        (out.parent / (out.name + ext)).unlink(missing_ok=True)
    t0 = time.time()
    cmd = [PY, str(HERE / "run_storm.py"), "--inp", str(inp), "--params", str(pj), "--out", str(out), "--mode", mode]
    log = out.parent.parent / "logs" / f"{out.parent.name}_{out.name}.log"
    with open(log, "w") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE).returncode
    ok = rc == 0 and all((out.parent / (out.name + e)).exists() and (out.parent / (out.name + e)).stat().st_mtime >= t0
                         for e in (".npz", ".json"))
    return sid, ok, rc, round(time.time() - t0, 1)


def cmd_run(a):
    root = storms_dir(a.tag)
    for d in ("inp", a.runs, "logs"):
        (root / d).mkdir(parents=True, exist_ok=True)
    src = ensure_stock_copy()
    ids = json.loads(Path(a.ids_file).read_text()) if a.ids_file else list(range(a.first, a.first + a.n))
    jobs = []
    for i in ids:
        p = BS.sample_params(i)
        p["src_inp"] = str(src)
        inp = root / "inp" / f"{sid_name(i)}.inp"
        ch = BS.write_scenario48(inp, BS.rain_rows(p, src), BS.tide_rows(p, BS.tide_fit(src)), src)
        p["change_set"] = ch
        p["simulator_variant"] = a.variant
        if a.variant != "V0":                         # the adopted simulator settings (sim_settings.py)
            p["variant_edits"] = SS.apply_variant(inp, SS.VARIANTS[a.variant])
            p["inp_sha256_after_variant"] = B.sha256(inp)
        pj = root / "inp" / f"{sid_name(i)}.json"
        if pj.exists():                               # re-running: the drawn parameters must not change
            old = json.loads(pj.read_text())
            assert all(old[kk] == p[kk] for kk in p if kk not in ("change_set", "variant_edits")) \
                and old["change_set"]["sha256"] == ch["sha256"], \
                f"storm {i}: regenerated .inp/params differ from the ones on disk"
        pj.write_text(json.dumps(p, indent=1))
        jobs.append((i, inp, pj, root / a.runs / sid_name(i), a.mode))
    print(f"[{now()}] wrote {len(jobs)} .inp files under {root}/inp; running with {a.workers} workers, mode {a.mode}",
          flush=True)
    t0 = time.time()
    status = {}
    with ThreadPoolExecutor(a.workers) as ex:
        for n_done, (sid, ok, rc, w) in enumerate(ex.map(run_one, jobs), 1):
            status[sid] = {"ok": ok, "rc": rc, "wall_s": w}
            print(f"[{now()}] {sid_name(sid)} ok={ok} rc={rc} {w}s  ({n_done}/{len(jobs)})", flush=True)
    wall = time.time() - t0
    bad = [s for s, v in status.items() if not v["ok"]]
    (root / f"run_status_{a.runs}_{a.first}_{a.first + a.n - 1}.json").write_text(json.dumps(
        {"ids": [a.first, a.first + a.n - 1], "workers": a.workers, "mode": a.mode, "batch_wall_s": wall,
         "started": dt.datetime.fromtimestamp(t0).isoformat(), "finished": dt.datetime.now().isoformat(),
         "failed": bad, "status": status}, indent=1))
    print(f"[{now()}] RUN FINISHED: {len(jobs) - len(bad)}/{len(jobs)} ok, batch wall {wall:.0f} s, failed {bad}",
          flush=True)


def qtab(x):
    x = np.asarray(x, float)
    return {"min": float(x.min()), "p10": float(np.percentile(x, 10)), "median": float(np.median(x)),
            "p90": float(np.percentile(x, 90)), "max": float(x.max()), "mean": float(x.mean())}


def cmd_collect(a):
    root = storms_dir(a.tag)
    pfiles = sorted(f for f in (root / "inp").glob("s*.json") if f.stem[1:].isdigit())
    ids = [int(f.stem[1:]) for f in pfiles]
    S = len(ids)
    nt = None
    P, V, Z = [], [], []
    for i in ids:
        p = json.loads((root / "inp" / f"{sid_name(i)}.json").read_text())
        js = json.loads((root / "runs" / f"{sid_name(i)}.json").read_text())
        z = np.load(root / "runs" / f"{sid_name(i)}.npz")
        if nt is None:
            from run_storm import node_table
            nt = node_table(js["inp"])
            names = [n for n, *_ in nt]
        assert list(z["names"]) == names, f"node order differs in storm {i}"
        assert js["storm_id"] == i and p["storm_id"] == i
        # the params on disk must still be what the generator draws for this id (the generator is deterministic)
        q = BS.sample_params(i)
        assert all(q[k] == p[k] for k in q), f"storm {i}: params on disk differ from the generator"
        P.append(p), V.append(js), Z.append(z)

    # ---- per-storm verification rows
    rows = []
    for p, js, z in zip(P, V, Z):
        v = js["verify"]
        rows.append({"storm_id": p["storm_id"], **v, "wall_s_sim_loop": js["wall_s_sim_loop"],
                     "wall_s_total": js["wall_s_total"], "warnings": js["rpt"]["warnings"],
                     "errors": js["rpt"]["errors"]})
    hashes = [r["depth_sha256"] for r in rows]
    nominal = [np.abs(BS.applied_rain_per_step(p, p["src_inp"], lag_h=0.0) - z["rain_mm_rule"]).max() for p, z in zip(P, Z)]
    agg = {
        "n_storms": S,
        "mode": sorted({r["mode"] for r in rows}),
        "rain_abs_swmm_minus_generated_in_max": max(abs(r["rain_swmm_minus_generated_in"]) for r in rows),
        "rain_abs_rpt_minus_generated_in_max": max(abs(r["rain_rpt_total_in"] - r["rain_generated_total_in"]) for r in rows),
        "rain_abs_gauge_integral_minus_generated_in_max":
            max(abs(r["rain_gauge_integrated_in"] - r["rain_generated_total_in"]) for r in rows),
        "rain_per_step_stats_minus_rule_mm_max": max(r["rain_per_step_stats_minus_rule_mm_maxabs"] for r in rows),
        "rain_per_step_gauge_minus_rule_mm_max": max(r["rain_per_step_gauge_minus_rule_mm_maxabs"] for r in rows),
        "rain_per_step_rule_minus_nolag_mm_max": float(max(nominal)),
        "tide_head_minus_file_every_call_ft_max": max(r["tide_head_minus_file_every_call_ft_maxabs"] for r in rows),
        "tide_storms_with_any_call_head_ne_file": sum(1 for r in rows if r["tide_calls_head_ne_file_1e-4"] > 0),
        "tide_calls_head_ne_file_total": sum(r["tide_calls_head_ne_file_1e-4"] for r in rows),
        "tide_calls_head_above_file_total": sum(r["tide_calls_head_above_file"] for r in rows),
        "engine_calls_total": sum(r["n_engine_calls"] for r in rows),
        "tide_head_minus_generated_at_samples_ft_max": max(r["tide_head_minus_generated_at_samples_ft_maxabs"] for r in rows),
        "R2_W0_all_1_every_step": all(r["R2_W0_all_1"] for r in rows),
        "P0_all_1_every_step": all(r["settings_min"]["P0"] == r["settings_max"]["P0"] == 1.0 for r in rows),
        "P0_on_hours_min": min(r["P0_on_hours"] for r in rows),
        "settings_min_over_storms": {c: min(r["settings_min"][c] for r in rows) for c in CTRL},
        "settings_max_over_storms": {c: max(r["settings_max"][c] for r in rows) for c in CTRL},
        "routing_continuity_err_pct": qtab([r["routing_continuity_err_pct"] for r in rows]),
        "runoff_continuity_err_pct": qtab([r["runoff_continuity_err_pct"] for r in rows]),
        "flood_steps_sum_vs_total_rel_max": max(abs(r["flood_sum_steps_ft3"] - r["flood_total_ft3"]) / max(r["flood_total_ft3"], 1.0)
                                                for r in rows),
        "flood_node_sum_vs_total_rel": qtab([(r["flood_node_sum_ft3"] - r["flood_total_ft3"]) / max(r["flood_total_ft3"], 1.0)
                                             for r in rows if r["flood_total_ft3"] > 100]),
        "sample_overshoot_s_max": max(r["sample_overshoot_s_max"] for r in rows),
        "distinct_depth_hashes": len(set(hashes)),
        "errors_any": [r["storm_id"] for r in rows if r["errors"]],
        "warnings_union": sorted({w for r in rows for w in r["warnings"]}),
        "wall_s_sim_loop": qtab([r["wall_s_sim_loop"] for r in rows]),
        "wall_s_total": qtab([r["wall_s_total"] for r in rows]),
    }
    st = sorted(root.glob("run_status_runs_*.json"))
    agg["batches"] = [{k: json.loads(f.read_text())[k] for k in ("ids", "workers", "batch_wall_s", "started", "finished", "failed")}
                      for f in st]

    # ---- distributions of the drawn parameters and of the outcomes
    par = {"antecedent_share": float(np.mean([p["antecedent"] for p in P])),
           "antecedent_in (when present)": qtab([p["antecedent_in"] for p in P if p["antecedent"]]),
           "rain_depth_in": qtab([p["rain_depth_in"] for p in P]),
           "rain_total_in": qtab([p["rain_total_in"] for p in P]),
           "rain_start_h": qtab([p["rain_start_h"] for p in P]),
           "tide_phase_h": qtab([p["tide_phase_h"] for p in P]),
           "tide_range_scale": qtab([p["tide_range_scale"] for p in P]),
           "tide_offset_ft": qtab([p["tide_offset_ft"] for p in P]),
           "surge_share": float(np.mean([p["surge"] for p in P])),
           "surge_amp_ft (when present)": qtab([p["surge_amp_ft"] for p in P if p["surge"]]),
           "surge_centre_h (when present)": qtab([p["surge_centre_h"] for p in P if p["surge"]]),
           "surge_sigma_h (when present)": qtab([p["surge_sigma_h"] for p in P if p["surge"]])}
    rim = {n: md for n, _, _, md in nt}
    outc = {"flood_total_m3": qtab([js["routing_stats"]["flooding"] * 0.0283168466 for js in V]),
            "share_storms_any_flooding(>1 m3)": float(np.mean([js["routing_stats"]["flooding"] * 0.0283168466 > 1 for js in V])),
            "outlet_stage_max_ft": qtab([float(np.max(z["astro_cm"] + z["surge_cm"])) / BS.FT_TO_CM for z in Z]),
            "P0_on_hours": qtab([js["verify"]["P0_on_hours"] for js in V])}
    for n in PYSTORMS_STATES:
        pk = np.array([js["node_stats"][n]["max_depth_ft"] for js in V])
        outc[f"peak_depth_ft {n} (rim {rim[n]} ft)"] = qtab(pk)
        outc[f"share_reach_rim {n}"] = float(np.mean(pk >= rim[n] - 1e-3))
        outc[f"share_flooded {n}"] = float(np.mean([js["node_stats"][n]["flood_ft3"] > 0 for js in V]))
    share_all = np.array([np.mean([js["node_stats"][n]["max_depth_ft"] >= rim[n] - 1e-3 for js in V]) for n in names])
    outc["all_state_nodes_share_reach_rim"] = qtab(share_all)
    outc["n_state_nodes_never_reach_rim"] = int((share_all == 0).sum())
    outc["n_state_nodes_reach_rim_in_every_storm"] = int((share_all == 1).sum())

    # ---- split by storm
    sp = [int(x) for x in a.split.split(",")]
    assert sum(sp) == S, f"split {sp} does not add up to {S} storms"
    perm = np.random.default_rng([BS.MASTER_SEED, 999]).permutation(np.array(ids))
    split = {int(s): 0 for s in perm[:sp[0]]}
    split.update({int(s): 1 for s in perm[sp[0]:sp[0] + sp[1]]})
    split.update({int(s): 2 for s in perm[sp[0] + sp[1]:]})

    # ---- merged dataset
    stack = lambda k, dtype=np.float32: np.stack([z[k] for z in Z]).astype(dtype)
    ctrl = np.stack([stack("ctrl_R2"), stack("P0_on"), stack("ctrl_W0")], -1)      # [S, 192, 3] in CTRL order
    pcols = ["antecedent_in", "rain_depth_in", "rain_start_h", "rain_total_in", "tide_phase_h", "tide_range_scale",
             "tide_offset_ft", "surge_amp_ft", "surge_centre_h", "surge_sigma_h"]
    np.savez_compressed(
        root / "dataset.npz",
        storm_ids=np.array(ids), split=np.array([split[i] for i in ids], np.int8), split_names=np.array(["train", "val", "test"]),
        t_h=np.arange(1, BS.N_STEP + 1) * BS.STEP_S / 3600.0,
        depth_cm=stack("depth_cm"), flood_m3=stack("flood_m3"), sysflood_m3=stack("sysflood_m3"),
        rain_mm=stack("rain_mm"), astro_cm=stack("astro_cm"), surge_cm=stack("surge_cm"),
        out_head_cm=stack("out_head_cm"), ctrl=ctrl, ctrl_names=np.array(CTRL), P0_set=stack("P0_set"),
        node_names=np.array(names), node_type=np.array([t for _, t, _, _ in nt]),
        invert_ft=np.array([v for _, _, v, _ in nt]), maxdepth_ft=np.array([m for *_, m in nt]),
        peak_depth_ft=np.array([[js["node_stats"][n]["max_depth_ft"] for n in names] for js in V], np.float32),
        node_flood_total_m3=np.array([[js["node_stats"][n]["flood_ft3"] * 0.0283168466 for n in names] for js in V], np.float32),
        params=np.array([[p[c] for c in pcols] for p in P], np.float64), param_cols=np.array(pcols),
        antecedent=np.array([p["antecedent"] for p in P]), surge=np.array([p["surge"] for p in P]),
        units=np.array(["depth cm (ft x 30.48), rain mm per 15-min step, astro/surge/out_head cm (same datum as node "
                        "inverts x 30.48), flood m3 per step, ctrl: R2/W0 setting, P0 on-fraction of the step"]))
    (root / "params.json").write_text(json.dumps(P, indent=1))
    (root / "verify.json").write_text(json.dumps({"aggregate": agg, "parameters": par, "outcomes": outc,
                                                  "split_counts": {k: int(sum(1 for v in split.values() if v == j))
                                                                   for j, k in enumerate(["train", "val", "test"])},
                                                  "per_storm": rows}, indent=1, default=float))
    print(json.dumps({"aggregate": agg, "parameters": par, "outcomes": outc}, indent=1, default=float))
    print(f"[{now()}] COLLECT FINISHED: {S} storms -> {root / 'dataset.npz'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "collect"])
    ap.add_argument("--tag", default=None, help="storm set name (default $BETA_STORMS_TAG or s900)")
    ap.add_argument("--n", type=int, default=900)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--ids-file", default=None, help="json list of storm ids (overrides --first/--n)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mode", default="stride60", choices=["stride60"])
    ap.add_argument("--runs", default="runs", help="sub-folder for the run outputs (the dataset uses 'runs')")
    ap.add_argument("--variant", default=SS.ADOPTED, choices=list(SS.VARIANTS), help="simulator settings (sim_settings.py)")
    ap.add_argument("--split", default="600,150,150")
    a = ap.parse_args()
    assert a.workers <= 8, "at most 8 parallel SWMM processes"
    {"run": cmd_run, "collect": cmd_collect}[a.cmd](a)


if __name__ == "__main__":
    main()
