#!/usr/bin/env python3
"""Run ONE 48 h beta storm (.inp written by gen_storms.py) and save the 15-min dataset rows plus the read-back.

EPA-SWMM keeps global engine state, so there is one simulation per Python process.  The simulation is driven by
pyswmm directly (Simulation -> start -> swmm_stride / swmm_step), which is all that pystorms' environment does when
no action is ever set (pystorms/environment.py: Simulation(swmm_input), sim.start(), step = swmm_step()).

    python simulator/run_storm.py --inp storms_X/inp/s0000.inp --params storms_X/inp/s0000.json --out storms_X/runs/s0000

--mode stride60   (default) swmm_stride(60): SWMM advances exactly 1 min per call, so every 15th call ends exactly
                  on a 15-min sample time.  The rain (SWMM's cumulative runoff statistics AND the gauge rate), the
                  outfall head and the three control settings are read every minute; per-step drivers are the sum /
                  mean over the 15 minutes of the step.
--mode stride900  swmm_stride(900) and --mode step (swmm_step) are alternative read-out schemes; the storm sets of the
                  paper use stride60 only (gen_storms.py), and the schemes must not be mixed within one dataset.

Per 15-min step k = 1..192 (sample at t_k = 900 k s; drivers over (t_{k-1}, t_k]):
    depth_cm [192, n_state]     node depth (junctions + storages, .inp order), ft x 30.48
    flood_m3 [192, n_state]     node flooding volume during the step (difference of SWMM's cumulative node stats)
    sysflood_m3 [192]           system flooding volume during the step (difference of SWMM's routing stats)
    rain_mm [192]               rain during the step, from SWMM's cumulative runoff statistics (what SWMM applied)
    rain_mm_gauge [192]         the same from the gauge rate read every minute (stride60) / every routing step (step)
    rain_mm_rule [192]          the same computed from the .inp series with the 0.1 h rule (beta_storms)
    astro_cm, surge_cm [192]    the generated outlet-stage components at t_k (what was written into the .inp)
    out_head_cm [192]           OUT0 head read back at the sample
    ctrl_R2, ctrl_W0 [192]      settings at the sample; P0_on [192] fraction of the step P0 was on; P0_set [192] at t_k
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import beta_inp as B  # noqa: E402
import beta_storms as BS  # noqa: E402

from pyswmm import Links, Nodes, RainGages, Simulation, SystemStats  # noqa: E402

FT3_TO_M3 = 0.0283168466
CTRL = ("R2", "P0", "W0")                      # pystorms beta action_space order


def node_table(inp) -> list[tuple[str, str, float, float]]:
    """(name, type, invert ft, max depth ft) of every STATE node: junctions then storages, in .inp order."""
    sec = B.sections(Path(inp).read_text())
    return ([(r[0], "JUNCTION", float(r[1]), float(r[2])) for r in sec["[JUNCTIONS]"]]
            + [(r[0], "STORAGE", float(r[1]), float(r[2])) for r in sec["[STORAGE]"]])


def parse_rpt(path: Path) -> dict:
    txt = path.read_text(errors="replace")
    out = {"warnings": sorted(set(re.findall(r"WARNING \d+:.*", txt))), "errors": re.findall(r"ERROR \d+:.*", txt)}
    m = re.search(r"Total Precipitation \.+\s+([-\d.]+)\s+([-\d.]+)", txt)
    out["rpt_total_precip_in"] = float(m.group(2)) if m else None
    m = re.search(r"Flooding Loss \.+\s+([-\d.]+)\s+([-\d.]+)", txt)
    out["rpt_flooding_acre_ft"] = float(m.group(1)) if m else None
    errs = re.findall(r"Continuity Error \(%\) \.+\s+([-\d.]+)", txt)
    out["rpt_runoff_continuity_err_pct"] = float(errs[0]) if errs else None
    out["rpt_routing_continuity_err_pct"] = float(errs[1]) if len(errs) > 1 else None
    return out


def with_ext(p: Path, ext: str) -> Path:
    """p + ext (never Path.with_suffix: a dot inside the name would be read as a suffix)."""
    return p.parent / (p.name + ext)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--params", required=True, help="the storm's parameter json written by gen_storms.py")
    ap.add_argument("--out", required=True, help="output prefix; writes <out>.npz, <out>.json, <out>.rpt")
    ap.add_argument("--mode", default="stride60", choices=["stride60", "stride900", "step"])
    ap.add_argument("--keep-out", action="store_true", help="keep SWMM's binary .out (deleted by default)")
    a = ap.parse_args()
    inp = Path(a.inp).resolve()
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    p = json.loads(Path(a.params).read_text())
    wall0 = time.time()

    nt = node_table(inp)
    names = [n for n, *_ in nt]
    drv = B.loaded_drivers(inp)                        # the series the opened file points at
    tide_h, tide_v = drv["tide_h"], drv["tide_v"]
    assert np.allclose(np.diff(tide_h), BS.TIDE_DT_H) and tide_h[0] == 0.0
    t_end = BS.SIM_H * 3600.0
    n_step = BS.N_STEP
    rpt, binf = with_ext(out, ".rpt"), with_ext(out, ".out")
    for f in (rpt, binf):
        f.unlink(missing_ok=True)

    sim = Simulation(str(inp), str(rpt), str(binf))
    sim.start()
    assert Path(sim._model.inpfile).resolve() == inp, (sim._model.inpfile, inp)      # read-back 1: the opened file
    assert (sim.end_time - sim.start_time).total_seconds() == t_end, (sim.start_time, sim.end_time)
    model = sim._model
    nodes = Nodes(sim)
    objs = [nodes[n] for n in names]
    out0 = nodes[B.OUTFALL]
    links = Links(sim)
    lk = [links[c] for c in CTRL]
    oc = links[drv["outlet_conduit"]]
    rg = RainGages(sim)[B.RAIN_GAUGE]
    ss = SystemStats(sim)

    N = len(names)
    depth = np.zeros((n_step, N))
    cumflood = np.zeros((n_step, N))
    sysflood_cum = np.zeros(n_step)
    rain_cum_stats = np.zeros(n_step)
    head = np.zeros(n_step)
    sets = np.zeros((n_step, 3))
    p0_q = np.zeros(n_step)
    q_out = np.zeros(n_step)
    t_samp = np.zeros(n_step)
    rain_gauge_in = np.zeros(n_step)                  # gauge rate integrated over the sub-steps (in)
    p0_on_s = np.zeros(n_step)
    set_min = np.full(3, np.inf)
    set_max = np.full(3, -np.inf)
    head_err_max, n_head_bad, n_head_bad_above, n_calls = 0.0, 0, 0, 0
    t_prev, cur, k = 0.0, 0, 0
    sim_wall0 = time.time()

    def take_sample(k, t):
        t_samp[k] = t
        for i, o in enumerate(objs):
            depth[k, i] = o.depth
            cumflood[k, i] = o.statistics["flooding_volume"]
        sysflood_cum[k] = ss.routing_stats["flooding"]
        rain_cum_stats[k] = ss.runoff_stats["rainfall"]
        head[k] = out0.head
        sets[k] = [l.current_setting for l in lk]
        p0_q[k] = lk[1].flow
        q_out[k] = oc.flow

    sub = {"stride60": 60, "stride900": 900}.get(a.mode)
    while True:
        el = model.swmm_step() if sub is None else model.swmm_stride(sub)
        done = el <= 0
        t = t_end if done else el * 86400.0
        n_calls += 1
        rate = rg.total_precip                         # in/h over the interval just simulated
        s = [l.current_setting for l in lk]
        for j in range(3):
            set_min[j] = min(set_min[j], s[j])
            set_max[j] = max(set_max[j], s[j])
        on = 1.0 if s[1] > 0 else 0.0
        h = out0.head
        th = t / 3600.0
        i0 = min(int(th / BS.TIDE_DT_H), len(tide_v) - 2)
        fr = (th - tide_h[i0]) / BS.TIDE_DT_H
        e = h - (tide_v[i0] + fr * (tide_v[i0 + 1] - tide_v[i0]))
        head_err_max = max(head_err_max, abs(e))
        if abs(e) > 1e-4:
            n_head_bad += 1
            n_head_bad_above += int(e > 0)
        seg = t_prev                                   # split rain / pump on-time exactly at the 15-min boundaries
        while cur < n_step:
            bend = (cur + 1) * BS.STEP_S
            if t <= bend + 1e-6:
                rain_gauge_in[cur] += rate * (t - seg) / 3600.0
                p0_on_s[cur] += on * (t - seg)
                break
            rain_gauge_in[cur] += rate * (bend - seg) / 3600.0
            p0_on_s[cur] += on * (bend - seg)
            seg = bend
            cur += 1
        while k < n_step and t >= (k + 1) * BS.STEP_S - 1e-6:
            take_sample(k, t)
            k += 1
        t_prev = t
        if done:
            break
    sim_wall = time.time() - sim_wall0
    assert k == n_step, f"only {k} of {n_step} samples taken"

    rs, ro = ss.routing_stats, ss.runoff_stats
    nstats = {}
    for n, o in zip(names, objs):
        st = o.statistics
        nstats[n] = {"max_depth_ft": st["max_depth"], "flood_ft3": st["flooding_volume"], "flood_h": st["flooding_duration"]}
    model.swmm_end()                                   # writes the mass-balance summary into the .rpt
    model.swmm_close()
    rinfo = parse_rpt(rpt)
    if not a.keep_out:
        binf.unlink(missing_ok=True)

    # ---- assemble the 15-min rows
    t_k = np.arange(1, n_step + 1) * BS.STEP_S / 3600.0
    fit = BS.tide_fit(p["src_inp"])
    astro = BS.astro_ft(p, t_k, fit)
    surge = BS.surge_ft(p, t_k)
    flood_step = np.diff(np.concatenate([np.zeros((1, N)), cumflood]), axis=0)
    sysflood_step = np.diff(np.concatenate([[0.0], sysflood_cum]))
    rain_stats_mm = np.diff(np.concatenate([[0.0], rain_cum_stats])) * BS.IN_TO_MM
    rule = BS.applied_rain_per_step(p, p["src_inp"])
    rain_gauge_mm = rain_gauge_in * BS.IN_TO_MM
    p0_on = p0_on_s / BS.STEP_S
    depth_cm = (depth * BS.FT_TO_CM).astype(np.float32)
    file_stage_at_samples = np.interp(t_samp / 3600.0, tide_h, tide_v)

    gen_total_in = float(p["rain_total_in"])
    ver = {
        "mode": a.mode, "n_engine_calls": n_calls,
        "sample_overshoot_s_max": float((t_samp - t_k * 3600.0).max()),
        "rain_generated_total_in": gen_total_in,
        "rain_swmm_runoff_total_in": float(ro["rainfall"]),
        "rain_rpt_total_in": rinfo["rpt_total_precip_in"],
        "rain_gauge_integrated_in": float(rain_gauge_in.sum()),
        "rain_swmm_minus_generated_in": float(ro["rainfall"] - gen_total_in),
        "rain_per_step_stats_minus_rule_mm_maxabs": float(np.abs(rain_stats_mm - rule).max()),
        "rain_per_step_gauge_minus_rule_mm_maxabs": float(np.abs(rain_gauge_mm - rule).max()),
        "tide_head_minus_file_every_call_ft_maxabs": float(head_err_max),
        "tide_calls_head_ne_file_1e-4": int(n_head_bad),
        "tide_calls_head_above_file": int(n_head_bad_above),
        "tide_head_minus_file_at_samples_ft_maxabs": float(np.abs(head - file_stage_at_samples).max()),
        "tide_head_minus_generated_at_samples_ft_maxabs": float(np.abs(head - (astro + surge)).max()),
        "settings_min": dict(zip(CTRL, set_min.tolist())),
        "settings_max": dict(zip(CTRL, set_max.tolist())),
        "R2_W0_all_1": bool(set_min[0] == set_max[0] == 1.0 and set_min[2] == set_max[2] == 1.0),
        "P0_on_hours": float(p0_on.sum() * BS.STEP_S / 3600.0),
        "flood_total_ft3": float(rs["flooding"]),
        "flood_sum_steps_ft3": float(sysflood_step.sum()),
        "flood_node_sum_ft3": float(sum(v["flood_ft3"] for v in nstats.values())),
        "routing_continuity_err_pct": rinfo["rpt_routing_continuity_err_pct"],
        "runoff_continuity_err_pct": rinfo["rpt_runoff_continuity_err_pct"],
        "depth_sha256": hashlib.sha256(np.ascontiguousarray(depth_cm).tobytes()).hexdigest(),
    }
    np.savez_compressed(with_ext(out, ".npz"), t_sample_s=t_samp, depth_cm=depth_cm,
                        flood_m3=(flood_step * FT3_TO_M3).astype(np.float32),
                        sysflood_m3=sysflood_step * FT3_TO_M3, rain_mm=rain_stats_mm, rain_mm_gauge=rain_gauge_mm,
                        rain_mm_rule=rule, astro_cm=astro * BS.FT_TO_CM, surge_cm=surge * BS.FT_TO_CM,
                        out_head_cm=head * BS.FT_TO_CM, ctrl_R2=sets[:, 0], ctrl_W0=sets[:, 2], P0_set=sets[:, 1],
                        P0_on=p0_on, P0_q_cfs=p0_q, q_outlet_cfs=q_out, names=np.array(names))
    summary = {"storm_id": p["storm_id"], "inp": str(inp), "pyswmm_inpfile": str(sim._model.inpfile),
               "rain_series_in_file": drv["rain_series"], "tide_series_in_file": drv["tide_series"],
               "wall_s_sim_loop": round(sim_wall, 2), "wall_s_total": round(time.time() - wall0, 2),
               "verify": ver, "rpt": rinfo, "routing_stats": rs, "runoff_stats": ro, "node_stats": nstats}
    with_ext(out, ".json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({"storm": p["storm_id"], "mode": a.mode, "calls": n_calls, "wall": round(sim_wall, 1),
                      "flood_ft3": round(rs["flooding"], 1), "rain_in": [gen_total_in, ro["rainfall"]]}))


if __name__ == "__main__":
    main()
