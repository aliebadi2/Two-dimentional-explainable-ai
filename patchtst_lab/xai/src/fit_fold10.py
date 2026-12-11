"""Fit the forward-clean PatchTST twin (train through 2024-10-07) and save it."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from data import FEATURE_SETS, build_windows, load_dataset
from train import train_model

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT.parent / "iter_001_crosshead" / "config_48_fixed30.yaml"
DATA = ROOT.parent / "data" / "v1" / "dataset.parquet"


def main() -> None:
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    df = load_dataset(DATA)
    cont_cols = [c for c in FEATURE_SETS[cfg["data"]["feature_set"]] if c in df.columns]
    cal_cols = list(cfg["data"]["calendar"])
    data = build_windows(df, cfg["train"]["lookback"], cont_cols, cal_cols,
                         start=int(cfg["data"].get("start", 256)))
    dates = np.asarray(data["dates"])
    fit = np.where(dates < np.datetime64("2024-10-08"))[0]
    ival = fit[-120:]
    fit = fit[:-120]
    model, ctx = train_model(data, fit, ival, cfg, seed=0, verbose=True, tag="cv_fold10")
    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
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
        "note": "forward-clean twin: trained through 2024-10-07, fixed 30 epochs",
    }, out / "cv_fold10.pt")
    print(f"saved {out / 'cv_fold10.pt'}")


if __name__ == "__main__":
    main()
