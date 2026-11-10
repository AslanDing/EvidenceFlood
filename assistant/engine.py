"""Query engine of the assistant page: one trained Miami-Dade scenario forecaster (seed 42 by default) on the 2019 test
year, issue times every 6 h, plus the scenario edits the page and the agent's tools use.

Same computations as the batch scripts, for one window at a time:
    model, config, data, graph, stats   floodxai.runs.load_run
    forecast windows                    floodxai.data.WindowDataset(stride=6, rain_forecast=issue-time rain forecast)
    issue-time scenario q0              gate/pump and surge held, rain = the statistical forecast (miami/scenario_grid.py)
    Shapley attribution                 the coalition game of miami/attribution.py, for one window
    minimum crossing rainfall A*        the rain search of miami/scenario_grid.py (41 amounts), for one window
    higher sea                          surge raised by s cm, ramped over 6 h (floodxai.scenario.apply_scenario)
    operation                           one gate or pump command set for the 48-h horizon

Every number comes from the one model loaded in __init__.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from collections import deque
from math import factorial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(REPO), str(REPO / "miami")):
    if p not in sys.path:
        sys.path.insert(0, p)
from floodxai.config import RUNS_DIR  # noqa: E402
from floodxai.data import WindowDataset, to_device  # noqa: E402
from floodxai.runs import load_run  # noqa: E402
from floodxai.scenario import apply_scenario  # noqa: E402
from attribution import median_astro_range  # noqa: E402  (miami/attribution.py)
from scenario_grid import storm_shape  # noqa: E402       (miami/scenario_grid.py)


class C:
    """Settings of the page."""
    MODELS = {"scenario_gnn": "Scenario GNN", "hybrid": "Hybrid forecaster",       # model id -> name on the page
              "physics_residual": "Physics + state residual", "physics_only": "Physics-only model"}
    DEFAULT_MODEL, DEFAULT_SEED = "scenario_gnn", 42
    PERIOD = "test"                                    # 2019 test year
    ISSUE_STEP_H = 6                                   # issue times every 6 h (as attribution.py / scenario_grid.py)
    RUNS = Path(os.environ.get("ASSISTANT_RUNS", str(RUNS_DIR / "miami")))        # <model>_s<seed>/ run folders
    RAIN_FORECAST = Path(os.environ.get("ASSISTANT_RAIN_FORECAST", str(RUNS_DIR / "miami" / "rain_forecast_S_6_p1_h48.npz")))
    RAIN_FACTORS = REPO / "miami" / "data" / "rain_unit_factors_S6p1.json"
    EPS_CM = 1.0                                       # crossing margin of A* (scenario_grid.py --eps)
    N_A_GRID = 41                                      # scenario_grid.py --nA
    TAU_H = 0                                          # the added storm starts at the issue time
    PLAYERS = ("R", "S", "T")                          # rain forecast, held surge, astronomical tide

    @staticmethod
    def run_dir(model: str, seed: int) -> Path:
        assert model in C.MODELS, model
        return C.RUNS / f"{model}_s{int(seed)}"


MIN_TRAIN_HOURS = 100                       # station eligibility for the default station
RECENT_HOURS = 24


class AgentEngine:
    def __init__(self, model: str = C.DEFAULT_MODEL, seed: int = C.DEFAULT_SEED, period: str = C.PERIOD,
                 device: str = "cpu", untrained: bool = False, init_seed: int = 0):
        t_start = time.time()
        self.arch, self.arch_name, self.seed = model, C.MODELS[model], int(seed)
        self.dev = torch.device(device)
        self.run_dir = C.run_dir(model, seed)
        self._apply_scenario = apply_scenario
        model_, cfg, data, graph, st = load_run(self.run_dir, self.dev, untrained, init_seed)
        model_.ctrl_mode = model_.surge_mode = "full"
        assert bool(cfg.future_rain) and cfg.ctrl_mode == "full" and cfg.surge_mode == "full", \
            "the page needs a scenario-input run (trained with the realized future drivers)"
        self.model, self.cfg, self.data, self.graph, self.st = model_, cfg, data, graph, st
        self.Ns, self.Nw, self.L, self.Lin = graph.n_state, graph.n_water, int(cfg.Lout), int(cfg.Lin)
        z = np.load(C.RAIN_FORECAST, allow_pickle=True)
        if [str(x) for x in z["rain_names"]] != list(graph.rain_names):
            raise RuntimeError("rain forecast gauge order does not match the graph")
        if int(z["horizon"]) != self.L:
            raise RuntimeError(f"rain forecast horizon {int(z['horizon'])} != Lout {self.L}")
        self.rain_fc_np = z["pred"]
        self.period = period
        self.ds = WindowDataset(data, graph, period, self.Lin, self.L, stride=C.ISSUE_STEP_H, rain_forecast=self.rain_fc_np)
        self.starts = np.asarray(self.ds.starts)
        dev, L, Nw = self.dev, self.L, self.Nw
        # ---- attribution reference tide and threshold (miami/attribution.py)
        self.med_range = torch.tensor(median_astro_range(data, L), dtype=torch.float32, device=dev)   # [G]
        self.thr = st.p95[:Nw]
        # ---- rain units, storm shape and search range (miami/scenario_grid.py)
        fac = json.load(open(C.RAIN_FACTORS))
        f = np.array([fac.get(n, {}).get("factor_sfb_per_inch", np.nan) for n in graph.rain_names], np.float64)
        f_med = float(np.nanmedian(f))
        self.gauges_without_factor = [n for n, v in zip(graph.rain_names, f) if not np.isfinite(v)]
        f = np.where(np.isfinite(f), f, f_med)
        i0, i1 = data.periods["train"]
        ri = [data.index_of("RAIN", n) for n in graph.rain_names]
        R = data.series["RAIN"][ri].astype(np.float64)                     # [Nr, T] SF2Bench units
        depth_mm = R / f[:, None] * 25.4                                    # per gauge, mm per hour
        g24 = storm_shape(R.mean(0), i0, i1)
        a24 = np.convolve(depth_mm.mean(0)[i0:i1], np.ones(24), "valid")
        A_max = float(np.percentile(a24, 99.9))
        S = data.tide_surge.astype(np.float64)                             # [G, T] cm
        dsr = (S[:, i0 + 48:i1] - S[:, i0:i1 - 48]).ravel()
        self.s_range = (float(np.percentile(dsr, 0.1)), float(np.percentile(dsr, 99.9)))
        self.A_grid = np.linspace(0.0, A_max, C.N_A_GRID)
        self.fac_t = torch.tensor(f / 25.4, dtype=torch.float32, device=dev)   # SF2Bench units per mm
        self.g_t = torch.tensor(g24, device=dev)
        self.f_per_inch, self.f_med, self.g24, self.A_max = f, f_med, g24, A_max
        self.untrained, self.init_seed = bool(untrained), int(init_seed)
        self.versions = {"run": str(self.run_dir), "model": cfg.model, "seed": int(getattr(cfg, "seed", -1)),
                         "untrained": self.untrained, "Lin": self.Lin, "Lout": self.L, "device": str(self.dev),
                         "torch": torch.__version__, "numpy": np.__version__}
        # ---- gate and pump commands in model units (fraction of the training-period maximum)
        d, g = data, graph
        self.ctrl_info: List[Dict] = []
        for j, (name, t) in enumerate(zip(g.ctrl_names, g.ctrl_types)):
            r = d.index_of(t, name)
            x = d.series[t][r, i0:i1].astype(np.float64)
            m = d.masks[t][r, i0:i1].astype(bool) if t in d.masks else np.isfinite(x)
            xm = x[m] if m.sum() >= MIN_TRAIN_HOURS else x[np.isfinite(x)]
            self.ctrl_info.append({"idx": j, "name": name, "type": t.lower(),
                                   "p1": float(np.percentile(xm, 1)), "p50": float(np.percentile(xm, 50)),
                                   "p99": float(np.percentile(xm, 99)), "measured_train_hours": int(m.sum())})
        self.ctrl_by_name = {c["name"]: c for c in self.ctrl_info}
        # ---- station facts and the undirected adjacency over every edge (unified index: state | tide | ext)
        self.water_names = list(g.water_names)
        self.station_index = {n: i for i, n in enumerate(self.water_names)}
        wi = [d.index_of("WATER", n) for n in self.water_names]
        self.train_measured_hours = d.masks["WATER"][wi, i0:i1].sum(1).astype(int)
        self.adj: Dict[int, List[Tuple[int, int]]] = {}
        for e_i, e in enumerate(g.edges):
            self.adj.setdefault(e.a, []).append((e.b, e_i))
            self.adj.setdefault(e.b, []).append((e.a, e_i))
        self.has_ctrl = np.array([bool(self.nearest_controls(n)) for n in self.water_names])
        self.load_seconds = time.time() - t_start

    # ------------------------------------------------------------------ windows and times
    def k_of_t0(self, t0: int) -> int:
        k = np.where(self.starts == int(t0))[0]
        if not len(k):
            raise KeyError(f"window start {t0} is not on the {C.ISSUE_STEP_H}-h issue grid of {self.period}")
        return int(k[0])

    def times(self, k: int) -> Dict[str, str]:
        s = int(self.starts[k])
        tl = self.data.timeline
        return {"window_start_index": s,
                "last_input_hour": str(tl[s + self.Lin - 1]),        # newest history hour the model reads
                "issue_time": str(tl[s + self.Lin]),                 # = first forecast hour
                "horizon_end": str(tl[s + self.Lin + self.L - 1])}

    def batch(self, k: int, blind_future: bool = False) -> Dict[str, torch.Tensor]:
        """One window as a batch of size 1.  blind_future=True overwrites every realized-future field with NaN (a
        check: issue-time answers must not change)."""
        b = to_device(torch.utils.data.default_collate([self.ds[k]]), self.dev)
        b["rain_future_fc"] = b["rain_future"]
        if blind_future:
            for key in ("h_future", "mask_future", "rain_future_true", "ctrl_future", "surge_future"):
                b[key] = torch.full_like(b[key], float("nan"))
        return b

    # ------------------------------------------------------------------ issue-time scenario and its edits
    def _scenario_q0(self, b, add_mm: Optional[torch.Tensor] = None):
        """q0 (+ A * g24 per gauge in SF2Bench units), as scenario_grid.py margin()."""
        bb = dict(b)
        bb["rain_future_fc"] = b["rain_future_fc"]
        o = self._apply_scenario(bb, ctrl="hold", surge="hold", rain="fc", add_surge_cm=None)
        if add_mm is not None:
            g = torch.zeros(self.L, device=self.dev)
            kk = min(len(self.g_t), max(0, self.L - C.TAU_H))
            g[C.TAU_H:C.TAU_H + kk] = self.g_t[:kk]
            o["rain_future"] = o["rain_future"] + (add_mm.view(-1, 1, 1) * self.fac_t.view(1, -1, 1)) * g.view(1, 1, -1)
        return o

    def _scenario(self, b, add_mm: Optional[torch.Tensor] = None, add_surge_cm: Optional[float] = None,
                  ctrl_set: Optional[Tuple[int, float]] = None):
        o = self._scenario_q0(b, add_mm)
        if add_surge_cm is not None:
            s = torch.full((b["surge_future"].shape[0],), float(add_surge_cm), device=self.dev)
            o2 = self._apply_scenario(dict(b), ctrl="hold", surge="hold", rain="fc", add_surge_cm=s)
            o = dict(o)
            o["surge_future"] = o2["surge_future"]
        if ctrl_set is not None:
            idx, val = ctrl_set
            o = dict(o)
            cf = o["ctrl_future"].clone()
            cf[:, int(idx), :] = float(val)
            o["ctrl_future"] = cf
        return o

    def pred(self, b, add_mm: Optional[torch.Tensor] = None) -> torch.Tensor:
        """[B, Ns, L] forecast in cm under q0 (+ added rain)."""
        return self.model(self._scenario_q0(b, add_mm))["pred"]

    def margin(self, b, add_mm: Optional[torch.Tensor] = None) -> torch.Tensor:
        """[B, Nw] peak over the horizon minus the p95 threshold, cm."""
        return self.pred(b, add_mm)[:, :self.Nw].max(2).values - self.thr[None]

    # ------------------------------------------------------------------ Q1: Shapley attribution (attribution.py)
    def shapley(self, b) -> Dict[str, torch.Tensor]:
        """[B, Nw] tensors: v_empty, phi_R, phi_S, phi_T, I_RS, peak_q0, r_q0, check, and every coalition value."""
        model, Nw, thr = self.model, self.Nw, self.thr
        coal = [frozenset(c) for k in range(4) for c in itertools.combinations(C.PLAYERS, k)]
        a = b["astro_future"]
        mu = a.mean(2, keepdim=True)
        cur = (a.max(2, keepdim=True).values - a.min(2, keepdim=True).values).clamp(min=1e-3)
        a_ref = mu + (a - mu) * (self.med_range.view(1, -1, 1) / cur)
        v = {}
        for c in coal:
            bb = dict(b)
            bb["astro_future"] = a if "T" in c else a_ref
            o = self._apply_scenario(bb, ctrl="hold", surge="hold" if "S" in c else "zero", rain="fc" if "R" in c else "zero")
            v[c] = model(o)["pred"][:, :Nw].max(2).values                               # [B, Nw]
        n = len(C.PLAYERS)
        phi = {}
        for p in C.PLAYERS:
            acc = torch.zeros_like(v[frozenset()])
            for c in coal:
                if p in c:
                    continue
                w = factorial(len(c)) * factorial(n - len(c) - 1) / factorial(n)
                acc = acc + w * (v[c | {p}] - v[c])
            phi[p] = acc
        full = v[frozenset(C.PLAYERS)]
        irs = v[frozenset("RST")] - v[frozenset("ST")] - v[frozenset("RT")] + v[frozenset("T")]
        out = {"v_empty": v[frozenset()], "phi_R": phi["R"], "phi_S": phi["S"], "phi_T": phi["T"], "I_RS": irs,
               "peak_q0": full, "r_q0": full - thr[None],
               "check": (v[frozenset()] + phi["R"] + phi["S"] + phi["T"] - full).abs()}
        out["coalitions"] = {"".join(sorted(c)) or "{}": v[c] for c in coal}
        return out

    # ------------------------------------------------------------------ Q3: minimum crossing rainfall (scenario_grid.py)
    def astar(self, b) -> Dict[str, torch.Tensor]:
        """[B, Nw]: A_star (mm), A_status (0 found, 1 none in range, 2 non-monotone), r_q0, and V [K, B, Nw], the margin
        on the 41 added-rain amounts."""
        dev, eps, grid, sign = self.dev, C.EPS_CM, self.A_grid, +1.0
        r0 = self.margin(b)
        B = r0.shape[0]
        vals = [r0]
        for a in grid[1:]:
            vals.append(self.margin(b, add_mm=torch.full((B,), float(a), device=dev)))
        V = torch.stack(vals, 0) * sign                                      # [K, B, Nw]
        hit = V >= eps
        first = torch.where(hit.any(0), hit.float().argmax(0), torch.full_like(hit[0], -1, dtype=torch.long))
        mono = (V[1:] - V[:-1] >= -1e-3).all(0)
        G = torch.tensor(grid, device=dev, dtype=torch.float32)
        k = first.clamp(min=1)
        v_hi = V.gather(0, k[None]).squeeze(0)
        v_lo = V.gather(0, (k - 1)[None]).squeeze(0)
        frac = ((eps - v_lo) / (v_hi - v_lo).clamp(min=1e-6)).clamp(0, 1)
        interp = G[k - 1] + frac * (G[k] - G[k - 1])
        amount = torch.where(first > 0, interp, torch.where(first == 0, torch.zeros_like(interp),
                                                            torch.full_like(interp, float("nan"))))
        status = torch.where(first >= 0, torch.where(mono, 0, 2), torch.where(mono, 1, 2))
        return {"A_star": amount, "A_status": status, "r_q0": r0, "V": V * sign}

    # ------------------------------------------------------------------ one complete query (all stations of a window)
    @torch.no_grad()
    def window_answers(self, k: int, blind_future: bool = False, astar: bool = True) -> Dict[str, np.ndarray]:
        """Every model answer for one issue time, all canal stations; numpy, cm / mm."""
        t = {}
        t0 = time.perf_counter()
        b = self.batch(k, blind_future=blind_future)
        p = self.pred(b)                                                     # q0 forecast, [1, Ns, L]
        t["q0_ms"] = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        sh = self.shapley(b)
        t["shapley_ms"] = (time.perf_counter() - t1) * 1e3
        out = {"q0_pred": p[0].float().cpu().numpy(),
               **{key: sh[key][0].float().cpu().numpy() for key in
                  ("v_empty", "phi_R", "phi_S", "phi_T", "I_RS", "peak_q0", "r_q0", "check")},
               "coalitions": {c: v[0].float().cpu().numpy() for c, v in sh["coalitions"].items()},
               "timing_ms": t}
        if astar:
            t2 = time.perf_counter()
            ast = self.astar(b)
            t["astar_ms"] = (time.perf_counter() - t2) * 1e3
            out.update({"A_star": ast["A_star"][0].float().cpu().numpy(), "A_status": ast["A_status"][0].cpu().numpy(),
                        "r_q0_cf": ast["r_q0"][0].float().cpu().numpy(), "A_curve": ast["V"][:, 0].float().cpu().numpy()})
        return out

    @torch.no_grad()
    def added_rain_forecast(self, k: int, add_mm: float, blind_future: bool = False) -> np.ndarray:
        """[Ns, L] forecast under q0 + add_mm of the A* storm family."""
        b = self.batch(k, blind_future=blind_future)
        return self.pred(b, add_mm=torch.full((1,), float(add_mm), device=self.dev))[0].float().cpu().numpy()

    @torch.no_grad()
    def pred_edit(self, k: int, add_mm: Optional[float] = None, add_surge_cm: Optional[float] = None,
                  ctrl_set: Optional[Tuple[int, float]] = None, blind_future: bool = False,
                  return_batch: bool = False):
        """[Ns, L] forecast in cm under q0 with the requested edits (issue-time information only)."""
        b = self.batch(k, blind_future=blind_future)
        am = None if add_mm is None else torch.full((1,), float(add_mm), device=self.dev)
        o = self._scenario(b, am, add_surge_cm, ctrl_set)
        p = self.model(o)["pred"][0].float().cpu().numpy()
        return (p, o) if return_batch else p

    def held_ctrl(self, k: int, idx: int) -> float:
        """The command q0 holds for the horizon (last value of the history the model reads)."""
        return float(self.ds[k]["ctrl_past"][int(idx), -1])

    def scenario_description(self, k: int) -> Dict:
        """What q0 contains at this issue time.  Rain as a 48-h total depth in mm via the per-gauge factors."""
        s = int(self.starts[k])
        b_ = s + self.Lin
        rate = self.rain_fc_np[:, b_ - 1].astype(np.float64)                 # column of the last past hour
        tot_mm = rate * self.L / self.f_per_inch * 25.4
        surge_held = self.data.tide_surge[:, b_ - 1]
        return {"rain": {"source": str(C.RAIN_FORECAST.name), "rate_sfb_per_h": rate.tolist(), "total_48h_mm": tot_mm.tolist(),
                         "area_mean_total_48h_mm": float(tot_mm.mean()), "gauges": list(self.graph.rain_names)},
                "surge_held_cm": {g: float(v) for g, v in zip(self.data.tide_ids, surge_held)},
                "operations": "gates and pumps held at their last values",
                "astronomical_tide": "computed harmonic tide (treated as known)"}

    def observed(self, k: int) -> Dict[str, np.ndarray]:
        """Realized stage over the horizon and its observed-hour mask (shown after the fact only)."""
        item = self.ds[k]
        return {"h_future": item["h_future"].numpy(), "mask_future": item["mask_future"].numpy()}

    def history(self, k: int, hours: int = 72) -> Dict[str, np.ndarray]:
        item = self.ds[k]
        return {"h_past": item["h_past"][:, -hours:].numpy(), "mask_past": item["mask_past"][:, -hours:].numpy()}

    # ------------------------------------------------------------------ graph look-ups
    def nearest_controls(self, station: str, max_hops: int = 12) -> List[Dict]:
        """Gate/pump edges ordered by hop distance from the station (an edge touching the station has hop 1)."""
        src = self.station_index[station]
        dist = {src: 0}
        q = deque([src])
        found: Dict[int, int] = {}
        while q:
            u = q.popleft()
            if dist[u] >= max_hops:
                continue
            for v, e_i in self.adj.get(u, []):
                e = self.graph.edges[e_i]
                if e.ctrl_idx >= 0 and e.ctrl_idx not in found:
                    found[e.ctrl_idx] = dist[u] + 1
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        out = [dict(self.ctrl_info[c], hops=h) for c, h in found.items()]
        return sorted(out, key=lambda r: (r["hops"], r["idx"]))

    def eligible(self, k: int) -> np.ndarray:
        """[Nw] bool: measured in the last 24 h before the issue time, >= 100 measured training hours, and a gate or
        pump within reach on the graph."""
        mp = self.ds[k]["mask_past"][:self.Nw, -RECENT_HOURS:].numpy()
        return (mp.sum(1) > 0) & (self.train_measured_hours >= MIN_TRAIN_HOURS) & self.has_ctrl
