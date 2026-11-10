"""Folders of the simulator pipeline.  Everything is written under $BETA_WORK (default <repo>/runs/simulator):

    storms_<tag>/   generated storms (tag: gen_storms.py --tag, default $BETA_STORMS_TAG or "s900"):
                    inp/ (one .inp + parameter json per storm), runs/ (simulated), dataset.npz
    models/         trained forecasters, one folder per model and seed (<model>_s<seed>)
    cf/             paired runs: plan.json, runs/ (simulated), truth.npz, model/ (the models' answers), report.json
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WORK = Path(os.environ.get("BETA_WORK", str(REPO / "runs" / "simulator")))
STOCK_COPY = HERE / "inp" / "beta_stock_copy.inp"          # byte copy of the pystorms 1.0.0 beta.inp
CF_DIR = WORK / "cf"
MODELS_DIR = WORK / "models"
SEEDS = (42, 43, 44)
STORMS_TAG = os.environ.get("BETA_STORMS_TAG", "s900")

for p in (str(HERE), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)


def storms_dir(tag: str = None) -> Path:
    return WORK / f"storms_{tag or STORMS_TAG}"
