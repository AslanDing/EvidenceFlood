#!/usr/bin/env python3
"""Read the pystorms `beta` network file: sections, time series, the drivers a .inp points at, the tide harmonics.

A scenario is always written as a NEW .inp copy (beta_storms.write_scenario48); pystorms builds the SWMM environment
inside its constructor, so changing anything after construction cannot reach the simulator.
"""
from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

import numpy as np

T0 = dt.datetime(2016, 10, 8, 0, 0)          # START_DATE / START_TIME of beta.inp
RAIN_GAUGE, OUTFALL = "RG1", "OUT0"
TIDE_CONST_H = {"M2": 12.4206012, "K1": 23.9344697, "M4": 6.2103006}   # periods (h) used for the tide fit


def stock_inp() -> Path:
    from pystorms.networks import load_network   # the function; pystorms.networks has no class clash
    p = Path(load_network("beta"))
    assert p.is_file(), p
    return p


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------ parsing
def sections(text: str) -> dict[str, list[list[str]]]:
    """{"[SECTION]": [token rows]}; comment lines, blank lines and trailing ';' comments dropped."""
    out, cur = {}, None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            cur = s.upper()
            out.setdefault(cur, [])
            continue
        if cur is None or not s or s.startswith(";"):
            continue
        tok = s.split(";")[0].split()
        if tok:
            out[cur].append(tok)
    return out


def _hours(date: str, time: str) -> float:
    fmt = "%m/%d/%Y %H:%M:%S" if time.count(":") == 2 else "%m/%d/%Y %H:%M"
    return (dt.datetime.strptime(f"{date} {time}", fmt) - T0).total_seconds() / 3600.0


def series(sec: dict, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(hours since T0, values) of one [TIMESERIES] entry (dated rows only - beta uses dates)."""
    rows = [r for r in sec["[TIMESERIES]"] if r[0] == name]
    assert rows, f"no TIMESERIES {name}"
    assert all(len(r) == 4 for r in rows), f"{name}: expected 'name date time value' rows"
    return (np.array([_hours(r[1], r[2]) for r in rows]), np.array([float(r[3]) for r in rows]))


def gauge_row(sec):
    rows = [r for r in sec["[RAINGAGES]"] if r[0] == RAIN_GAUGE]
    assert len(sec["[RAINGAGES]"]) == 1 and len(rows) == 1, sec["[RAINGAGES]"]
    return rows[0]          # [name, format, interval, SCF, 'TIMESERIES', series]


def outfall_row(sec):
    rows = [r for r in sec["[OUTFALLS]"] if r[0] == OUTFALL]
    assert len(sec["[OUTFALLS]"]) == 1 and len(rows) == 1, sec["[OUTFALLS]"]
    return rows[0]          # [name, invert, 'TIMESERIES', series, gated]


def loaded_drivers(inp_path) -> dict:
    """The rain and tide series a given .inp file actually points at (used to check what SWMM applied)."""
    sec = sections(Path(inp_path).read_text())
    g, o = gauge_row(sec), outfall_row(sec)
    assert g[4] == "TIMESERIES" and o[2] == "TIMESERIES", (g, o)
    rh, rv = series(sec, g[5])
    th, tv = series(sec, o[3])
    into = [r for r in sec["[CONDUITS]"] if r[2] == OUTFALL]
    assert len(into) == 1, into
    xs = [r for r in sec["[XSECTIONS]"] if r[0] == into[0][0]][0]
    return {"rain_series": g[5], "rain_format": g[1], "rain_interval_h": float(g[2]), "rain_scf": float(g[3]),
            "rain_h": rh, "rain_v": rv, "tide_series": o[3], "tide_h": th, "tide_v": tv,
            "outfall_invert_ft": float(o[1]), "outfall_gated": o[4], "outlet_conduit": into[0][0],
            "outlet_from_node": into[0][1],
            "outlet_height_ft": float(xs[2]), "outfall_crown_ft": float(o[1]) + float(xs[2])}


def fit_tide(hours, values, consts=("M2", "K1", "M4")) -> dict:
    """Least-squares mean + harmonics fitted to one stock tide cycle, so the cycle can be shifted in phase
    or rescaled beyond the 24 hourly points the .inp provides."""
    cols = [np.ones_like(hours)]
    for c in consts:
        w = 2 * np.pi / TIDE_CONST_H[c]
        cols += [np.cos(w * hours), np.sin(w * hours)]
    A = np.stack(cols, 1)
    coef, *_ = np.linalg.lstsq(A, values, rcond=None)
    resid = values - A @ coef
    return {"consts": list(consts), "coef": coef.tolist(), "mean": float(coef[0]),
            "rms_resid_ft": float(np.sqrt(np.mean(resid ** 2))), "max_abs_resid_ft": float(np.abs(resid).max())}


def tide_eval(fit: dict, hours) -> np.ndarray:
    hours = np.asarray(hours, float)
    v = np.full_like(hours, fit["coef"][0])
    for i, c in enumerate(fit["consts"]):
        w = 2 * np.pi / TIDE_CONST_H[c]
        v += fit["coef"][1 + 2 * i] * np.cos(w * hours) + fit["coef"][2 + 2 * i] * np.sin(w * hours)
    return v


def _ts_line(name: str, h: float, v: float) -> str:
    t = T0 + dt.timedelta(minutes=round(h * 60))
    return f"{name:<16} {t:%m/%d/%Y} {t.hour}:{t.minute:02d}       {v:.10g}\n"     # stock rain has 9 decimals
