"""Data layer: stations, hourly series in physical units, sliding windows.

Units after loading (converted ONCE here, nowhere else):
    WATER, WELL : cm   (raw feet NGVD29 x 30.48)
    TIDE        : cm   (raw metres NAVD88 x 100 + 45.72 cm datum shift, see config.NGVD29_MINUS_NAVD88_CM)
    GATE        : fraction of the station's training-period maximum opening, in [0, 1]
    PUMP        : fraction of the station's training-period maximum, in [0, 1]
    RAIN        : SF2Bench rain units (non-negative); the learnable per-node coefficient a_i absorbs the unit

Time splits are SF2Bench's own (config.SPLIT_DATES); a window is [past Lin hours | future Lout hours] and lies
entirely inside its period.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .config import (ALL_TYPES, CACHE_DIR, FT_TO_CM, M_TO_CM, NGVD29_MINUS_NAVD88_CM, PROCESSED_DIR, TIDE_TZ_SHIFT_H,
                     SPLIT_DATES, map_file, tide_series_dir, tide_spec_file)


# ----------------------------------------------------------------------------- coordinates
def _dms_to_deg(v: float) -> float:
    """loc_info 'Latitude': 261645.292 means 26 deg 16 min 45.292 sec."""
    d = int(v // 10000)
    m = int((v - d * 10000) // 100)
    s = v - d * 10000 - m * 100
    return d + m / 60.0 + s / 3600.0


_TRANSFORMER = None


def _stateplane_to_lonlat(x: float, y: float) -> Optional[Tuple[float, float]]:
    global _TRANSFORMER
    try:
        if _TRANSFORMER is None:
            from pyproj import Transformer
            _TRANSFORMER = Transformer.from_crs("EPSG:2236", "EPSG:4326", always_xy=True)
        lon, lat = _TRANSFORMER.transform(x, y)
        if np.isfinite(lon) and np.isfinite(lat):
            return float(lon), float(lat)
    except Exception:
        return None
    return None


def station_lonlat(loc_json: str) -> Tuple[float, float, str]:
    """Return (lon, lat, source). State-plane (EPSG:2236) is primary; the DMS lat/lon
    fields are the cross-check. If they disagree by > 0.05 deg the DMS value wins and is flagged."""
    dd = json.load(open(loc_json))
    lat_dms = _dms_to_deg(float(dd["Latitude"]))
    lon_dms = -_dms_to_deg(float(dd["Longitude"]))
    sp = _stateplane_to_lonlat(float(dd["X COORD"]), float(dd["Y COORD"]))
    if sp is None:
        return lon_dms, lat_dms, "dms(no-pyproj)"
    lon, lat = sp
    if abs(lon - lon_dms) > 0.05 or abs(lat - lat_dms) > 0.05:
        return lon_dms, lat_dms, "dms(stateplane-disagrees)"
    return lon, lat, "stateplane"


# ----------------------------------------------------------------------------- stations
@dataclass
class Station:
    name: str
    stype: str
    lon: float
    lat: float
    csv: str
    coord_source: str = "stateplane"


def discover_stations(split: str, part: int, types=ALL_TYPES, processed_dir: str = PROCESSED_DIR,
                      restrict_to_map: bool = True) -> Dict[str, List[Station]]:
    """Stations of the region = the SF2Bench map file's lists for that split and part,
    restricted to those that actually exist on disk with a loc_info json."""
    names_by_type: Dict[str, List[str]] = {}
    if restrict_to_map:
        payload = json.load(open(map_file(split, part)))
        for t in types:
            names_by_type[t] = [str(v) for v in payload.get(t, [])]
    else:
        for t in types:
            names_by_type[t] = sorted(os.listdir(f"{processed_dir}/{t}/{split}"))
    out: Dict[str, List[Station]] = {}
    for t in types:
        lst: List[Station] = []
        for name in names_by_type[t]:
            d = f"{processed_dir}/{t}/{split}/{name}"
            csv = f"{d}/{name}.csv"
            loc = f"{d}/{name}-loc_info.json"
            if not (os.path.exists(csv) and os.path.exists(loc)):
                continue
            lon, lat, src = station_lonlat(loc)
            lst.append(Station(name=name, stype=t, lon=lon, lat=lat, csv=csv, coord_source=src))
        out[t] = lst
    return out


# ----------------------------------------------------------------------------- timeline / series
def build_timeline(split: str) -> pd.DatetimeIndex:
    d = SPLIT_DATES[split]
    start = pd.Timestamp(d["train"][0])
    end = pd.Timestamp(d["test"][1]).floor("h")
    return pd.date_range(start, end, freq="h")


def period_bounds(split: str, timeline: pd.DatetimeIndex) -> Dict[str, Tuple[int, int]]:
    """Global hour index [start, end) of each period."""
    out = {}
    for p, (a, b) in SPLIT_DATES[split].items():
        ta, tb = pd.Timestamp(a), pd.Timestamp(b)
        i0 = int(timeline.searchsorted(ta, side="left"))
        i1 = int(timeline.searchsorted(tb, side="right"))
        out[p] = (i0, i1)
    return out


def load_series(csv: str, timeline: pd.DatetimeIndex, shift_hours: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Values aligned to the timeline by TIMESTAMP (never by row index). Returns (values, observed_mask).
    shift_hours moves the file's clock onto the timeline's clock (tide files: UTC -> local, see config.py)."""
    df = pd.read_csv(csv)
    df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"]) + pd.Timedelta(hours=shift_hours)
    df = df.drop_duplicates("TIMESTAMP").set_index("TIMESTAMP")
    v = pd.to_numeric(df["INTERPOLATED_VALUE"], errors="coerce").reindex(timeline)
    if "CONFIDENCE" in df.columns:          # station CSVs; the tide CSVs have no CONFIDENCE column
        c = pd.to_numeric(df["CONFIDENCE"], errors="coerce").reindex(timeline).fillna(0)
        mask = (v.notna() & (c > 0)).to_numpy().astype(np.uint8)
    else:
        mask = v.notna().to_numpy().astype(np.uint8)
    v = v.interpolate(limit_direction="both")
    if v.isna().any():
        v = v.fillna(0.0)
    return v.to_numpy(dtype=np.float32), mask


# ----------------------------------------------------------------------------- container
@dataclass
class FloodData:
    split: str
    part: int
    timeline: pd.DatetimeIndex
    periods: Dict[str, Tuple[int, int]]
    stations: Dict[str, List[Station]]
    series: Dict[str, np.ndarray]          # type -> [n, T] physical units
    masks: Dict[str, np.ndarray]           # type -> [n, T] uint8
    raw_max: Dict[str, np.ndarray]         # GATE/PUMP: training-period max of the raw series (for reference)
    tide_ids: List[str]
    tide_lon: List[float]
    tide_lat: List[float]
    tide_astro: np.ndarray                 # [G, T] cm, includes datum shift
    tide_surge: np.ndarray                 # [G, T] cm
    stats: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)   # type -> {mean, std, p90, p95, p99}
    tide_stats: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def T(self) -> int:
        return len(self.timeline)

    def names(self, t: str) -> List[str]:
        return [s.name for s in self.stations[t]]

    def index_of(self, t: str, name: str) -> int:
        return self.names(t).index(name)

    def tide_total(self) -> np.ndarray:
        return self.tide_astro + self.tide_surge


def _train_stats(arr: np.ndarray, i0: int, i1: int, is_stage: bool) -> Dict[str, np.ndarray]:
    tr = arr[:, i0:i1]
    mean = tr.mean(1)
    std = tr.std(1)
    std = np.where(std < 1e-3, 1.0, std)
    out = {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}
    if is_stage:
        for q in (90, 95, 99):
            out[f"p{q}"] = np.percentile(tr, q, axis=1).astype(np.float32)
        out["p99_9"] = np.percentile(tr, 99.9, axis=1).astype(np.float32)
    return out


def load_flood_data(split: str, part: int = 1, processed_dir: str = PROCESSED_DIR, use_cache: bool = True,
                    verbose: bool = True) -> FloodData:
    cache = CACHE_DIR / (f"data_{split}_part{part}.npz" if TIDE_TZ_SHIFT_H == 0 else f"data_{split}_part{part}_tidetz{TIDE_TZ_SHIFT_H:+d}.npz")
    if use_cache and cache.exists():
        return _load_cache(cache, split, part, processed_dir)
    timeline = build_timeline(split)
    periods = period_bounds(split, timeline)
    i0, i1 = periods["train"]
    stations = discover_stations(split, part, processed_dir=processed_dir)
    series: Dict[str, np.ndarray] = {}
    masks: Dict[str, np.ndarray] = {}
    raw_max: Dict[str, np.ndarray] = {}
    for t in ALL_TYPES:
        vals, ms = [], []
        for s in stations[t]:
            v, m = load_series(s.csv, timeline)
            vals.append(v)
            ms.append(m)
        arr = np.stack(vals, 0) if vals else np.zeros((0, len(timeline)), np.float32)
        msk = np.stack(ms, 0) if ms else np.zeros((0, len(timeline)), np.uint8)
        if t in ("WATER", "WELL"):
            arr = arr * FT_TO_CM
        elif t in ("GATE", "PUMP"):
            mx = arr[:, i0:i1].max(1)
            raw_max[t] = mx.astype(np.float32)
            mx = np.where(mx > 0, mx, 1.0)
            arr = np.clip(arr / mx[:, None], 0.0, None)
        elif t == "RAIN":
            arr = np.clip(arr, 0.0, None)
        series[t] = arr.astype(np.float32)
        masks[t] = msk
        if verbose:
            print(f"[data] {t:5s} n={arr.shape[0]:3d}  T={arr.shape[1]}", flush=True)
    # tide
    spec = json.load(open(tide_spec_file(split)))
    tide_ids, tide_lon, tide_lat, astro, surge = [], [], [], [], []
    tdir = tide_series_dir(split)
    for g in spec["gauges"]:
        gid = str(g["gauge_id"])
        a, _ = load_series(f"{tdir}/{gid}_astro.csv", timeline, shift_hours=TIDE_TZ_SHIFT_H)
        s, _ = load_series(f"{tdir}/{gid}_surge.csv", timeline, shift_hours=TIDE_TZ_SHIFT_H)
        tide_ids.append(gid)
        tide_lon.append(float(g["lon"]))
        tide_lat.append(float(g["lat"]))
        astro.append(a * M_TO_CM + NGVD29_MINUS_NAVD88_CM)
        surge.append(s * M_TO_CM)
    tide_astro = np.stack(astro, 0).astype(np.float32)
    tide_surge = np.stack(surge, 0).astype(np.float32)
    data = FloodData(split=split, part=part, timeline=timeline, periods=periods, stations=stations,
                     series=series, masks=masks, raw_max=raw_max, tide_ids=tide_ids, tide_lon=tide_lon,
                     tide_lat=tide_lat, tide_astro=tide_astro, tide_surge=tide_surge)
    for t in ALL_TYPES:
        data.stats[t] = _train_stats(series[t], i0, i1, is_stage=t in ("WATER", "WELL"))
    data.tide_stats = _train_stats(data.tide_total(), i0, i1, is_stage=False)
    if use_cache:
        _save_cache(data, cache)
    if verbose:
        print(f"[data] split={split} part={part} T={data.T} periods={periods} tide={tide_ids}", flush=True)
    return data


def _save_cache(d: FloodData, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"split": d.split, "part": d.part, "periods": d.periods,
            "stations": {t: [s.__dict__ for s in d.stations[t]] for t in d.stations},
            "tide_ids": d.tide_ids, "tide_lon": d.tide_lon, "tide_lat": d.tide_lat,
            "timeline0": str(d.timeline[0]), "T": d.T}
    arrays = {}
    for t in ALL_TYPES:
        arrays[f"series_{t}"] = d.series[t]
        arrays[f"mask_{t}"] = d.masks[t]
        for k, v in d.stats[t].items():
            arrays[f"stats_{t}_{k}"] = v
    for t, v in d.raw_max.items():
        arrays[f"rawmax_{t}"] = v
    arrays["tide_astro"] = d.tide_astro
    arrays["tide_surge"] = d.tide_surge
    for k, v in d.tide_stats.items():
        arrays[f"tstats_{k}"] = v
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)


def _load_cache(path: Path, split: str, part: int, processed_dir: str) -> FloodData:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    timeline = pd.date_range(pd.Timestamp(meta["timeline0"]), periods=int(meta["T"]), freq="h")
    stations = {t: [Station(**s) for s in lst] for t, lst in meta["stations"].items()}
    series = {t: z[f"series_{t}"] for t in ALL_TYPES}
    masks = {t: z[f"mask_{t}"] for t in ALL_TYPES}
    raw_max = {t: z[f"rawmax_{t}"] for t in ("GATE", "PUMP") if f"rawmax_{t}" in z}
    d = FloodData(split=split, part=part, timeline=timeline,
                  periods={k: tuple(v) for k, v in meta["periods"].items()}, stations=stations,
                  series=series, masks=masks, raw_max=raw_max, tide_ids=meta["tide_ids"],
                  tide_lon=meta["tide_lon"], tide_lat=meta["tide_lat"], tide_astro=z["tide_astro"],
                  tide_surge=z["tide_surge"])
    for t in ALL_TYPES:
        d.stats[t] = {k[len(f"stats_{t}_"):]: z[k] for k in z.files if k.startswith(f"stats_{t}_")}
    d.tide_stats = {k[len("tstats_"):]: z[k] for k in z.files if k.startswith("tstats_")}
    print(f"[data] loaded cache {path}", flush=True)
    return d


# ----------------------------------------------------------------------------- windows
class WindowDataset(torch.utils.data.Dataset):
    """One item = one forecast window. Everything is a float32 tensor in the units documented above.
    The node order is the graph's (state nodes: WATER then WELL; controls, rain gauges, tide gauges as the
    graph lists them) so that every model sees exactly the same series.

    rain_forecast: optional [Nr, T] mean rain rate over the horizon (make_rain_forecast.py), column t = the forecast
    made at t.  When given, "rain_future" is that rate repeated over the horizon (the issue-time rain of q0) and
    "rain_future_true" stays the realized rain."""

    def __init__(self, data: FloodData, graph, period: str, Lin: int, Lout: int, stride: int = 1,
                 max_windows: Optional[int] = None, rain_forecast: Optional[np.ndarray] = None):
        self.Lin, self.Lout = Lin, Lout
        i0, i1 = data.periods[period]
        starts = np.arange(i0, i1 - Lin - Lout + 1, stride, dtype=np.int64)
        if max_windows is not None and len(starts) > max_windows:
            sel = np.linspace(0, len(starts) - 1, max_windows).round().astype(int)
            starts = starts[sel]
        self.starts = starts
        self.period = period
        # gather the series in graph order
        wi = [data.index_of("WATER", n) for n in graph.water_names]
        ei = [data.index_of("WELL", n) for n in graph.well_names]
        st = np.concatenate([data.series["WATER"][wi], data.series["WELL"][ei]], 0)
        sm = np.concatenate([data.masks["WATER"][wi], data.masks["WELL"][ei]], 0)
        self.state = torch.from_numpy(st)
        self.state_mask = torch.from_numpy(sm.astype(np.float32))
        ctrl = []
        for name, t in zip(graph.ctrl_names, graph.ctrl_types):
            ctrl.append(data.series[t][data.index_of(t, name)])
        self.ctrl = torch.from_numpy(np.stack(ctrl, 0)) if ctrl else torch.zeros(0, data.T)
        ri = [data.index_of("RAIN", n) for n in graph.rain_names]
        self.rain = torch.from_numpy(data.series["RAIN"][ri]) if ri else torch.zeros(0, data.T)
        self.tide_astro = torch.from_numpy(data.tide_astro)
        self.tide_surge = torch.from_numpy(data.tide_surge)
        self.rain_fc = torch.from_numpy(np.asarray(rain_forecast, dtype=np.float32)) if rain_forecast is not None else None
        if self.rain_fc is not None and self.rain_fc.shape[0] != self.rain.shape[0]:
            raise ValueError(f"rain forecast has {self.rain_fc.shape[0]} gauges, graph has {self.rain.shape[0]}")

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, k: int) -> Dict[str, torch.Tensor]:
        s = int(self.starts[k])
        a, b, c = s, s + self.Lin, s + self.Lin + self.Lout
        return {
            "t0": torch.tensor(s),
            "h_past": self.state[:, a:b],
            "h_future": self.state[:, b:c],
            "mask_past": self.state_mask[:, a:b],
            "mask_future": self.state_mask[:, b:c],
            "ctrl_past": self.ctrl[:, a:b],
            "ctrl_future": self.ctrl[:, b:c],
            "rain_past": self.rain[:, a:b],
            "rain_future": (self.rain_fc[:, b - 1:b].expand(-1, self.Lout).contiguous()
                            if self.rain_fc is not None else self.rain[:, b:c]),
            "rain_future_true": self.rain[:, b:c],
            "astro_past": self.tide_astro[:, a:b],
            "astro_future": self.tide_astro[:, b:c],
            "surge_past": self.tide_surge[:, a:b],
            "surge_future": self.tide_surge[:, b:c],
        }


def to_device(batch: Dict[str, torch.Tensor], device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}
