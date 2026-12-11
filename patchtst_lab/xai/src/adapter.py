"""Adapter for the PatchTST explanation subject.

Loads `final_all.pt` or `cv_fold10.pt`, rebuilds the exact 42-channel window,
applies the checkpoint's train-only normalization, and exposes a scalar score
plus a score-gradient for perturbation methods.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import build_windows, load_dataset
from model import PatchTSTCrossHead

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT.parent / "data" / "v1" / "dataset.parquet"


def build_from_checkpoint(ckpt: dict) -> PatchTSTCrossHead:
    cfg = ckpt["config"]["train"]
    n_patches = (int(ckpt["lookback"]) - int(cfg["patch_len"])) // int(cfg["stride"]) + 1
    model = PatchTSTCrossHead(
        n_cont=len(ckpt["feature_cols"]),
        disc_vocabs=[13, 2, 2],
        n_patches=n_patches,
        patch_len=int(cfg["patch_len"]),
        stride=int(cfg["stride"]),
        d_model=int(cfg["d_model"]),
        n_layers=int(cfg["n_layers"]),
        n_heads=int(cfg["n_heads"]),
        ffn_dim=int(cfg["ffn_dim"]),
        dropout=float(cfg["dropout"]),
        head=str(cfg.get("head", "last_direct")),
        head_hidden=int(cfg.get("head_hidden", 32)),
        channel_embed=bool(cfg.get("channel_embed", False)),
        layerscale=bool(cfg.get("layerscale", False)),
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class Adapter:
    def __init__(self, checkpoint: str | Path, data_path: str | Path | None = None,
                 device: str = "cpu", start: int = 48):
        self.device = device
        self.ckpt_path = Path(checkpoint)
        self.ckpt = torch.load(self.ckpt_path, map_location=device, weights_only=False)
        self.model = build_from_checkpoint(self.ckpt).to(device)
        self.lookback = int(self.ckpt["lookback"])
        self.feature_cols = list(self.ckpt["feature_cols"])
        self.calendar_cols = list(self.ckpt["calendar_cols"])
        self.m = np.asarray(self.ckpt["m"], dtype=np.float32)
        self.s = np.asarray(self.ckpt["s"], dtype=np.float32)
        self.y_std = float(self.ckpt["y_std"])

        path = Path(data_path) if data_path is not None else DEFAULT_DATA
        df = load_dataset(path)
        data = build_windows(df, self.lookback, self.feature_cols,
                             self.calendar_cols, start=start)
        self.dates = pd.to_datetime(data["dates"])
        self.target = data["target"].astype(np.float32)
        self.cont = self._normalize(data["cont"])
        self.disc = data["disc"].astype(np.int64)
        self.cont_t = torch.from_numpy(self.cont)
        self.disc_t = torch.from_numpy(self.disc)
        self.target_t = torch.from_numpy(self.target)
        self.test_idx = np.where((self.dates >= "2025-01-01") &
                                 (self.dates <= "2026-08-19"))[0]
        self.train_idx = np.where(self.dates < "2024-10-08")[0]
        self.all_idx = np.arange(len(self.dates))

    def _normalize(self, cont: np.ndarray) -> np.ndarray:
        m = self.m[None, :, None]
        s = self.s[None, :, None]
        return ((np.where(np.isfinite(cont), cont, m) - m) / s).astype(np.float32)

    def score(self, cont, disc, idx) -> np.ndarray:
        idx = np.asarray(idx, dtype=int)
        c = torch.as_tensor(np.asarray(cont), dtype=torch.float32, device=self.device)
        d = torch.as_tensor(np.asarray(disc), dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.model(c, d)
        return (out.detach().cpu().numpy() * self.y_std).astype(float)

    def score_grad(self, cont, disc, idx=None) -> torch.Tensor:
        c = cont if torch.is_tensor(cont) else torch.as_tensor(np.asarray(cont), dtype=torch.float32)
        d = disc if torch.is_tensor(disc) else torch.as_tensor(np.asarray(disc), dtype=torch.long)
        return self.model(c.to(self.device), d.to(self.device))

    def score_windows(self, cont, idx) -> np.ndarray:
        idx = np.asarray(idx, dtype=int)
        if len(idx) == 1 and len(cont) > 1:
            idx = np.full(len(cont), int(idx[0]), dtype=int)
        disc = self.disc[idx] if len(idx) == len(cont) else np.repeat(self.disc[idx[:1]], len(cont), axis=0)
        return self.score(cont, disc, idx)

    def snapshot(self, idx) -> np.ndarray:
        idx = np.asarray(idx, dtype=int)
        return self.cont[idx][:, :, -1]  # (N, 42)
