"""Paths, units, SF2Bench time splits and small helpers shared by every script.

Paths come from environment variables so that nothing is tied to one machine:

    FLOOD_BASE   folder that holds SFBench/dataset (default: the parent of this repository)
    FLOOD_AHED   AHED canal geometry (GeoJSON); default $FLOOD_BASE/AHED_Canals_and_Streams.geojson
    FLOOD_RUNS   where runs are written (default: <repo>/runs)
    FLOOD_CACHE  data / graph cache (default: <repo>/cache)
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

REPO_DIR = Path(__file__).resolve().parent.parent

# ----------------------------------------------------------------------------- paths
BASE = os.environ.get("FLOOD_BASE", str(REPO_DIR.parent))
DATASET_DIR = f"{BASE}/SFBench/dataset"
PROCESSED_DIR = f"{DATASET_DIR}/Processed"            # SF2Bench hourly station files
TIDE_DIR = f"{DATASET_DIR}/Processed_tide"            # SF2Bench tide boundary files
AHED_GEOJSON = os.environ.get("FLOOD_AHED", f"{BASE}/AHED_Canals_and_Streams.geojson")
RUNS_DIR = Path(os.environ.get("FLOOD_RUNS", str(REPO_DIR / "runs")))
CACHE_DIR = Path(os.environ.get("FLOOD_CACHE", str(REPO_DIR / "cache")))

# ----------------------------------------------------------------------------- units (converted once, in data.py)
FT_TO_CM = 30.48
M_TO_CM = 100.0
# Canal gauges are NGVD29 feet and NOAA tide gauges NAVD88 metres; in South Florida NGVD29 sits about 1.5 ft above
# NAVD88, so the tide is shifted onto the canal datum here (the learnable per-edge offset absorbs any remainder).
NGVD29_MINUS_NAVD88_CM = 1.5 * FT_TO_CM

# ----------------------------------------------------------------------------- SF2Bench time splits (verbatim)
SPLIT_DATES = {
    "S_0": {"train": ["1985-01-01 00:00:00", "1987-12-31 23:59:59"], "val": ["1988-01-01 00:00:00", "1988-12-31 23:59:59"], "test": ["1989-01-01 00:00:00", "1989-12-31 23:59:59"]},
    "S_1": {"train": ["1990-01-01 00:00:00", "1992-12-31 23:59:59"], "val": ["1993-01-01 00:00:00", "1993-12-31 23:59:59"], "test": ["1994-01-01 00:00:00", "1994-12-31 23:59:59"]},
    "S_2": {"train": ["1995-01-01 00:00:00", "1997-12-31 23:59:59"], "val": ["1998-01-01 00:00:00", "1998-12-31 23:59:59"], "test": ["1999-01-01 00:00:00", "1999-12-31 23:59:59"]},
    "S_3": {"train": ["2000-01-01 00:00:00", "2002-12-31 23:59:59"], "val": ["2003-01-01 00:00:00", "2003-12-31 23:59:59"], "test": ["2004-01-01 00:00:00", "2004-12-31 23:59:59"]},
    "S_4": {"train": ["2005-01-01 00:00:00", "2007-12-31 23:59:59"], "val": ["2007-01-01 00:00:00", "2008-12-31 23:59:59"], "test": ["2009-01-01 00:00:00", "2009-12-31 23:59:59"]},
    "S_5": {"train": ["2010-01-01 00:00:00", "2012-12-31 23:59:59"], "val": ["2013-01-01 00:00:00", "2013-12-31 23:59:59"], "test": ["2014-01-01 00:00:00", "2014-12-31 23:59:59"]},
    "S_6": {"train": ["2015-01-01 00:00:00", "2017-12-31 23:59:59"], "val": ["2018-01-01 00:00:00", "2018-12-31 23:59:59"], "test": ["2019-01-01 00:00:00", "2019-12-31 23:59:59"]},
    "S_7": {"train": ["2020-01-01 00:00:00", "2021-12-31 23:59:59"], "val": ["2022-01-01 00:00:00", "2022-12-31 23:59:59"], "test": ["2023-01-01 00:00:00", "2023-12-31 23:59:59"]},
}
# Note: S_4's published validation range overlaps its training range (2007); it is kept verbatim.

STATE_TYPES = ("WATER", "WELL")
CTRL_TYPES = ("GATE", "PUMP")
ALL_TYPES = ("WATER", "WELL", "GATE", "PUMP", "RAIN")

# ----------------------------------------------------------------------------- tide clock
# The Processed_tide files are stamped in UTC, while the SFWMD station files are local standard time all year.
# tide_local(t) = tide_stored(t + 5 h); FLOOD_TIDE_TZ_SHIFT_H=0 turns the shift off.
TIDE_TZ_SHIFT_H = int(os.environ.get("FLOOD_TIDE_TZ_SHIFT_H", "-5"))

LIN_DEFAULT = 168        # hours of history
LOUT_DEFAULT = 48        # forecast horizon (hours)


def map_file(split: str, part: int = 1) -> str:
    return f"{DATASET_DIR}/threeparts_{part}_map_locations_{split[-1]}.json"


def tide_spec_file(split: str) -> str:
    return f"{TIDE_DIR}/tide_boundary_spec_{split}.json"


def tide_series_dir(split: str) -> str:
    return f"{TIDE_DIR}/tide_series_{split}"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    return torch.device(name if torch.cuda.is_available() or name == "cpu" else "cpu")


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def dump_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def lap(self) -> float:
        t = time.time()
        d = t - self.t0
        self.t0 = t
        return d
