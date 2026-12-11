"""Train extra checkpoint seeds for explanation-stability tests.

cv_s{1,2,3}: forward-clean twins, identical recipe to cv_fold10 (seed 0).
all_s{1,2}:  all-window twins of final_all. In-sample by construction; used
             only to ask whether explanations survive a different fit, never
             for performance claims.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data import FEATURE_SETS, build_windows, load_dataset  # noqa: E402
from train import train_model  # noqa: E402

LAB = Path(__file__).resolve().parents[3] / "iter_001_crosshead"
CFG = LAB / "config_48_fixed30.yaml"
DATA = Path(__file__).resolve().parents[3] / "data" / "v1" / "dataset.parquet"
OUT = HERE / "artifacts"
CFG_DATA = yaml.safe_load(CFG.read_text(encoding="utf-8"))


def fit_and_save(seed: int, mode: str):
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    df = load_dataset(DATA)
    cont_cols = [c for c in FEATURE_SETS[cfg["data"]["feature_set"]] if c in df.columns]
    cal_cols = list(cfg["data"]["calendar"])
    data = build_windows(df, cfg["train"]["lookback"], cont_cols, cal_cols,
                         start=int(cfg["data"].get("start", 256)))
    dates = np.asarray(data["dates"])
    if mode == "cv":
        fit = np.where(dates < np.datetime64("2024-10-08"))[0]
        ival = fit[-120:]
        fit = fit[:-120]
        note = "forward-clean twin: trained through 2024-10-07, fixed 30 epochs"
        name = f"cv_fold10_s{seed}"
    else:
        fit = np.arange(len(dates))
        ival = np.arange(max(0, len(dates) - 120), len(dates))
        note = "all-window twin: in-sample, fixed 30 epochs"
        name = f"final_all_s{seed}"
    model, ctx = train_model(data, fit, ival, cfg, seed=seed, verbose=True, tag=name)
    torch.save({
        "state_dict": model.state_dict(),
        "config": cfg,
        "feature_cols": cont_cols,
        "calendar_cols": cal_cols,
        "lookback": int(cfg["train"]["lookback"]),
        "m": ctx["m"],
        "s": ctx["s"],
        "y_std": ctx["y_std"],
        "n_windows": int(len(dates)),
        "last_date": str(dates[-1]),
        "note": note,
        "seed": seed,
    }, OUT / f"{name}.pt")
    print(f"[saved] {OUT / (name + '.pt')}", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in (1, 2, 3):
        fit_and_save(seed, "cv")
    for seed in (1, 2):
        fit_and_save(seed, "all")


if __name__ == "__main__":
    main()
