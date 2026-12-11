"""Exact occlusion keys for the PatchTST explanation subject.

All keys are signed deletion effects on the model's raw prediction:
    effect = direction * (base - masked)
positive = the feature supports the call; negative = it suppresses it.

Levels:
  channel   (42,)          zero all 48 days of one channel
  patch     (42, 12)       zero one 4-day patch of one channel
  snapshot  (42,)          zero one feature in the last row (day 47)
  region    (C, Fb, Tb)    zero a time-frequency region after STFT
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch


def _base(adapter, idx):
    return adapter.score(adapter.cont[idx], adapter.disc[idx], idx)


def channel_effects(adapter, idx) -> dict:
    idx = np.asarray(idx, dtype=int)
    base = _base(adapter, idx)
    direction = np.sign(base)
    direction[direction == 0] = 1.0
    C = adapter.cont.shape[1]
    out = np.zeros((len(idx), C), dtype=np.float32)
    for c in range(C):
        x = torch.from_numpy(adapter.cont[idx]).clone()
        x[:, c, :] = 0.0
        s = adapter.score(x.numpy(), adapter.disc[idx], idx)
        out[:, c] = direction * (base - s)
    return {"effect": out, "base": base, "direction": direction,
            "names": adapter.feature_cols}


def patch_effects(adapter, idx) -> dict:
    idx = np.asarray(idx, dtype=int)
    base = _base(adapter, idx)
    direction = np.sign(base)
    direction[direction == 0] = 1.0
    C = adapter.cont.shape[1]
    L = adapter.cont.shape[2]
    patch, stride = 4, 4
    n_patch = (L - patch) // stride + 1
    out = np.zeros((len(idx), C, n_patch), dtype=np.float32)
    t0 = time.time()
    for c in range(C):
        for p in range(n_patch):
            x = torch.from_numpy(adapter.cont[idx]).clone()
            x[:, c, p * stride:p * stride + patch] = 0.0
            s = adapter.score(x.numpy(), adapter.disc[idx], idx)
            out[:, c, p] = direction * (base - s)
        print(f"[key:patch] channel {c+1}/{C} {time.time()-t0:.1f}s", flush=True)
    return {"effect": out, "base": base, "direction": direction,
            "names": adapter.feature_cols, "patch_len": patch, "stride": stride}


def snapshot_effects(adapter, idx) -> dict:
    idx = np.asarray(idx, dtype=int)
    base = _base(adapter, idx)
    direction = np.sign(base)
    direction[direction == 0] = 1.0
    C = adapter.cont.shape[1]
    out = np.zeros((len(idx), C), dtype=np.float32)
    for c in range(C):
        x = torch.from_numpy(adapter.cont[idx]).clone()
        x[:, c, -1] = 0.0
        s = adapter.score(x.numpy(), adapter.disc[idx], idx)
        out[:, c] = direction * (base - s)
    return {"effect": out, "base": base, "direction": direction,
            "names": adapter.feature_cols}


def last_patch_effects(adapter, idx, patch_len: int = 4) -> dict:
    """Exact effect of zeroing each (day, feature) cell in the last patch."""
    idx = np.asarray(idx, dtype=int)
    base = _base(adapter, idx)
    direction = np.sign(base)
    direction[direction == 0] = 1.0
    C = adapter.cont.shape[1]
    out = np.zeros((len(idx), patch_len, C), dtype=np.float32)
    for d in range(patch_len):
        for c in range(C):
            x = torch.from_numpy(adapter.cont[idx]).clone()
            x[:, c, -patch_len + d] = 0.0
            s = adapter.score(x.numpy(), adapter.disc[idx], idx)
            out[:, d, c] = direction * (base - s)
    return {"effect": out, "base": base, "direction": direction,
            "names": adapter.feature_cols, "patch_len": patch_len}


def _stft(x: torch.Tensor, n_fft: int = 16, hop: int = 8) -> torch.Tensor:
    B, C, L = x.shape
    win = torch.hann_window(n_fft)
    z = torch.stft(x.permute(0, 2, 1).reshape(B * C, L), n_fft=n_fft, hop_length=hop,
                   win_length=n_fft, window=win, center=True, pad_mode="constant",
                   return_complex=True)
    return z.reshape(B, C, n_fft // 2 + 1, -1)


def _istft(z: torch.Tensor, L: int, n_fft: int = 16, hop: int = 8) -> torch.Tensor:
    B, C, F, T = z.shape
    win = torch.hann_window(n_fft)
    x = torch.istft(z.reshape(B * C, F, T), n_fft=n_fft, hop_length=hop,
                    win_length=n_fft, window=win, center=True, length=L)
    return x.reshape(B, C, L)


def region_effects(adapter, idx, region_shape: tuple[int, int] = (3, 1),
                   n_fft: int = 16, hop: int = 8) -> dict:
    idx = np.asarray(idx, dtype=int)
    base = _base(adapter, idx)
    direction = np.sign(base)
    direction[direction == 0] = 1.0
    x = torch.from_numpy(adapter.cont[idx])
    Z = _stft(x, n_fft, hop)
    B, C, F, T = Z.shape
    rh, rw = region_shape
    if F % rh or T % rw:
        raise ValueError(f"region {region_shape} does not divide F={F}, T={T}")
    Fb, Tb = F // rh, T // rw
    out = np.zeros((len(idx), C, Fb, Tb), dtype=np.float32)
    Zf = Z.clone()
    t0 = time.time()
    for c in range(C):
        for bi in range(Fb):
            for tj in range(Tb):
                z = Zf.clone()
                z[:, c, bi * rh:(bi + 1) * rh, tj * rw:(tj + 1) * rw] = 0.0
                xm = _istft(z, adapter.cont.shape[2], n_fft, hop)
                s = adapter.score(xm.numpy(), adapter.disc[idx], idx)
                out[:, c, bi, tj] = direction * (base - s)
        print(f"[key:region] channel {c+1}/{C} {time.time()-t0:.1f}s", flush=True)
    return {"effect": out, "base": base, "direction": direction,
            "names": adapter.feature_cols, "region_shape": list(region_shape),
            "n_fft": n_fft, "hop": hop, "F": F, "T": T,
            "Fb": Fb, "Tb": Tb}


def save_keys(path: str | Path, **keys) -> None:
    np.savez_compressed(path, **{k: v for k, v in keys.items() if isinstance(v, np.ndarray)})
