#!/usr/bin/env python3
"""Per-gauge conversion between SF2Bench rain units and physical rain depth (input of scenario_grid.py).

SF2Bench's hourly RAIN value is not an hourly depth: its annual total is only 6-11 % of the gauge's measured depth.
To express an added rain amount in millimetres, each gauge gets one factor fitted on the TRAINING period only:

    factor_g = sum_train(SF2Bench value) / sum_train(raw depth, inches)       [SF2Bench units per inch]

so that adding A mm of rain at gauge g means adding (A / 25.4) * factor_g SF2Bench units, spread by the storm shape.
The raw depth is the sum of the DBHYDRO breakpoint records of the gauge's selected RAIN dbkey (inches).  Also
written: the same ratio on val and test (stability check, never used) and the hourly correlation between SF2Bench
and the raw hourly sums.  The factors used in the paper are in miami/data/rain_unit_factors_S6p1.json.

    FLOOD_DBHYDRO_RAW=<folder with station_dbkey_table.csv and raw/data/<station>/*.zip>         python miami/rain_unit_factors.py --graph runs/miami/scenario_gnn_s42/graph.json --out rain_unit_factors_S6p1.json
"""
import argparse
import glob
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodxai.config import BASE, PROCESSED_DIR  # noqa: E402

RAW = os.environ.get("FLOOD_DBHYDRO_RAW", f"{BASE}/external_data/dbhydro_raw")
SFB = f"{PROCESSED_DIR}/RAIN"
PERIODS = {"train": ("2015-01-01", "2017-12-31 23:59"), "val": ("2018-01-01", "2018-12-31 23:59"),
           "test": ("2019-01-01", "2019-12-31 23:59")}


def raw_series(station, table):
    r = table[(table.dbhydro_station == station) & (table.selected == "Y") & (table.parameter == "RAIN")]
    out = []
    for dbk in r.dbkey:
        for f in sorted(glob.glob(f"{RAW}/raw/data/{station}/{dbk}_RAIN_*.zip")):
            z = zipfile.ZipFile(f)
            for n in z.namelist():
                if n.endswith(".csv"):
                    df = pd.read_csv(io.BytesIO(z.read(n)), comment="#", low_memory=False)
                    df["t"] = pd.to_datetime(df.TIMESTAMP)
                    df["v"] = pd.to_numeric(df.VALUE, errors="coerce")
                    out.append((dbk, df[["t", "v"]].dropna().drop_duplicates("t").set_index("t")["v"].sort_index()))
    return out, r[["dbkey", "recorder", "units"]].to_dict("records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--split", default="S_6")
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    names = json.load(open(A.graph))["rain_names"]
    table = pd.read_csv(f"{RAW}/station_dbkey_table.csv", dtype=str)
    res = {}
    for g in names:
        sf = pd.read_csv(f"{SFB}/{A.split}/{g}/{g}.csv")
        sf["t"] = pd.to_datetime(sf.TIMESTAMP)
        sv = sf.set_index("t")["VALUE"].astype(float)
        series, meta = raw_series(g, table)
        if not series:
            res[g] = {"status": "no raw RAIN dbkey", "dbkeys": meta}
            continue
        # one series per gauge: the dbkey with the most records in the training period
        tr0, tr1 = PERIODS["train"]
        dbk, raw = max(series, key=lambda x: len(x[1][tr0:tr1]))
        if str(meta[0].get("units", "")).lower() not in ("inches", "in"):
            res[g] = {"status": f"units {meta}", "dbkeys": meta}
            continue
        rec = {"status": "ok", "dbkey_used": dbk, "dbkeys": meta}
        for p, (a, b) in PERIODS.items():
            rs, ss = float(raw[a:b].sum()), float(sv[a:b].sum())
            rec[f"{p}_raw_inches"] = rs
            rec[f"{p}_sfbench_sum"] = ss
            rec[f"{p}_ratio"] = ss / rs if rs > 0 else float("nan")
        hs = raw.resample("h", label="left", closed="left").sum()
        j = pd.concat([sv, hs.rename("raw")], axis=1, join="inner").dropna()[tr0:tr1]
        rec["train_hourly_corr_with_raw_sum"] = float(j.corr().iloc[0, 1])
        rec["factor_sfb_per_inch"] = rec["train_ratio"]
        res[g] = rec
        print(f"{g:12s} dbkey {dbk:6s} train {rec['train_raw_inches']:7.1f} in -> factor {rec['train_ratio']:.4f} "
              f"(val {rec['val_ratio']:.4f}, test {rec['test_ratio']:.4f}); hourly corr {rec['train_hourly_corr_with_raw_sum']:.3f}",
              flush=True)
    json.dump(res, open(A.out, "w"), indent=1)
    ok = [v for v in res.values() if v.get("status") == "ok"]
    print(f"{len(ok)}/{len(names)} gauges with a factor; wrote {A.out}")


if __name__ == "__main__":
    main()
