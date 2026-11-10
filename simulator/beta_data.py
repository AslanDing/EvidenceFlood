"""Beta multi-storm dataset in floodxai's data interface.

    BetaData      the surface of floodxai.data.FloodData that models.Stats(data, graph) reads: series per type, names,
                  index_of, periods (train | val | test as contiguous slices of the storms concatenated in split order),
                  training-period stats, tide_astro / tide_surge, tide_stats.
    BetaWindows   torch Dataset; one item = one forecast window INSIDE one storm, with the keys of
                  floodxai.data.WindowDataset: t0, h_past, h_future, mask_past, mask_future, ctrl_past/future,
                  rain_past/future, rain_future_true, astro_past/future, surge_past/future.

Units (dataset.npz from gen_storms.py collect): depth cm, rain mm per 15-min step (times one rain constant, see
train_beta.py), astro / surge cm (outlet stage, same vertical datum as the node inverts), controls R2 / W0 setting and
P0 on-fraction of the step.  The time step is 15 min, so "hour" in the floodxai names means "step" here.

    from beta_graph import build_beta_graph
    from beta_data import BetaData, BetaWindows
    g = build_beta_graph()
    data = BetaData("runs/simulator/storms_s900/dataset.npz", g)
    ds = BetaWindows(data, "val", Lin=24, Lout=24, stride=2)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

FT_TO_CM = 30.48
PERIODS = ("train", "val", "test")


def beta_rain_p99(npz) -> float:
    """Training-period p99 of RG1 rain (mm per step), computed the way models.Stats computes rain_scale."""
    z = np.load(npz, allow_pickle=False)
    return float(np.percentile(z["rain_mm"][z["split"] == 0].astype(np.float32).reshape(-1), 99))


class BetaData:
    def __init__(self, npz, graph, state: str = "depth", rain_mult: float = 1.0):
        """rain_mult: one constant applied to the rain series before any statistic (beta rain is rescaled so that its
        training p99 equals the median Miami-Dade training rain p99; the value is recorded per run)."""
        z = np.load(npz, allow_pickle=False)
        names = [str(x) for x in z["node_names"]]
        assert names == list(graph.water_names), "dataset node order differs from the graph's state order"
        assert list(graph.well_names) == [] and list(graph.tide_ids) == ["OUT0"]
        assert [str(x) for x in z["ctrl_names"]] == list(graph.ctrl_names) == ["R2", "P0", "W0"]
        split, ids = z["split"], z["storm_ids"]
        order = np.concatenate([np.where(split == j)[0][np.argsort(ids[split == j])] for j in range(3)])
        self.storm_ids = ids[order]
        self.split = split[order]
        self.n_ep, self.T_ep, self.n_node = z["depth_cm"].shape
        n_per = [int((split == j).sum()) for j in range(3)]
        T = self.n_ep * self.T_ep
        self.T = T
        flat = lambda a: a[order].reshape(self.n_ep * self.T_ep, *a.shape[2:])          # [S, T_ep, ...] -> [T, ...]
        h = flat(z["depth_cm"]).T.astype(np.float32)                                    # [N, T]
        if state == "head":
            h = h + (z["invert_ft"] * FT_TO_CM)[:, None].astype(np.float32)
        elif state != "depth":
            raise ValueError(state)
        self.state_kind = state
        ctrl = flat(z["ctrl"]).T.astype(np.float32)                                     # [3, T] R2, P0, W0
        self.series = {"WATER": h, "WELL": np.zeros((0, T), np.float32),
                       "GATE": ctrl[[0, 2]], "PUMP": ctrl[[1]],
                       "RAIN": (flat(z["rain_mm"])[None] * rain_mult).astype(np.float32)}
        self.rain_mult = float(rain_mult)
        self._names = {"WATER": names, "WELL": [], "GATE": ["R2", "W0"], "PUMP": ["P0"], "RAIN": ["RG1"]}
        self.masks = {t: np.ones_like(a, dtype=np.uint8) for t, a in self.series.items()}
        self.tide_astro = flat(z["astro_cm"])[None].astype(np.float32)                  # [1, T]
        self.tide_surge = flat(z["surge_cm"])[None].astype(np.float32)
        self.tide_ids = ["OUT0"]
        b = np.cumsum([0] + n_per) * self.T_ep
        self.periods = {p: (int(b[j]), int(b[j + 1])) for j, p in enumerate(PERIODS)}
        self.t_h = np.tile(z["t_h"], self.n_ep)
        i0, i1 = self.periods["train"]
        assert i1 > i0, "no training storms"
        self.stats = {}
        for t, arr in self.series.items():                                              # as data._train_stats
            tr = arr[:, i0:i1]
            sd = tr.std(1) if arr.shape[0] else np.zeros(0, np.float32)
            e = {"mean": (tr.mean(1) if arr.shape[0] else np.zeros(0)).astype(np.float32),
                 "std": np.where(sd < 1e-3, 1.0, sd).astype(np.float32)}
            if t in ("WATER", "WELL"):
                for q in (90, 95, 99):
                    e[f"p{q}"] = (np.percentile(tr, q, axis=1) if arr.shape[0] else np.zeros(0)).astype(np.float32)
            self.stats[t] = e
        tot = self.tide_astro + self.tide_surge
        sd = tot[:, i0:i1].std(1)
        self.tide_stats = {"mean": tot[:, i0:i1].mean(1).astype(np.float32),
                           "std": np.where(sd < 1e-3, 1.0, sd).astype(np.float32)}
        self.meta = {"npz": str(npz), "n_storms_per_period": dict(zip(PERIODS, n_per)), "step_min": 15,
                     "units": str(z["units"][0]), "rain_mult": self.rain_mult}

    def names(self, t):
        return self._names[t]

    def index_of(self, t, name):
        return self._names[t].index(name)

    def storm_of(self, t0: int) -> int:
        """Storm id of the window starting at global index t0."""
        return int(self.storm_ids[t0 // self.T_ep])


class BetaWindows(torch.utils.data.Dataset):
    """Windows [Lin past | Lout future] that never cross a storm boundary; issue every `stride` steps."""

    def __init__(self, data: BetaData, period: str, Lin: int = 24, Lout: int = 24, stride: int = 2, max_windows=None):
        self.Lin, self.Lout, self.d = Lin, Lout, data
        i0, i1 = data.periods[period]
        e0, e1 = i0 // data.T_ep, i1 // data.T_ep
        last = data.T_ep - Lin - Lout
        starts = np.array([e * data.T_ep + k for e in range(e0, e1) for k in range(0, last + 1, stride)], dtype=np.int64)
        if max_windows is not None and len(starts) > max_windows:
            starts = starts[np.linspace(0, len(starts) - 1, max_windows).round().astype(int)]
        self.starts, self.period = starts, period
        self.state = torch.from_numpy(data.series["WATER"])
        ctrl = np.stack([data.series[t][data.index_of(t, n)] for n, t in zip(("R2", "P0", "W0"), ("GATE", "PUMP", "GATE"))])
        self.ctrl = torch.from_numpy(ctrl)                                              # graph.ctrl_names order
        self.rain = torch.from_numpy(data.series["RAIN"])
        self.astro = torch.from_numpy(data.tide_astro)
        self.surge = torch.from_numpy(data.tide_surge)
        self.n_state = self.state.shape[0]

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, k):
        s = int(self.starts[k])
        a, b, c = s, s + self.Lin, s + self.Lin + self.Lout
        return {"t0": torch.tensor(s), "h_past": self.state[:, a:b], "h_future": self.state[:, b:c],
                "mask_past": torch.ones(self.n_state, self.Lin), "mask_future": torch.ones(self.n_state, self.Lout),
                "ctrl_past": self.ctrl[:, a:b], "ctrl_future": self.ctrl[:, b:c],
                "rain_past": self.rain[:, a:b], "rain_future": self.rain[:, b:c], "rain_future_true": self.rain[:, b:c],
                "astro_past": self.astro[:, a:b], "astro_future": self.astro[:, b:c],
                "surge_past": self.surge[:, a:b], "surge_future": self.surge[:, b:c]}
