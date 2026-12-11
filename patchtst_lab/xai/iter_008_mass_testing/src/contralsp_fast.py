"""ContraLSP with the same triplet objective and a fast 2-means backend."""
from __future__ import annotations

import numpy as np
import torch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from contralsp import ContraLSP  # noqa: E402
from fast_kmeans import kmeans2  # noqa: E402


class FastContraLSP(ContraLSP):
    def _triplet_loss(self, xr, margin=1.0, k_frac=0.2, seed=None, mode="scaled"):
        N = xr.shape[0]
        if N < 4:
            return torch.zeros((), device=xr.device)
        if mode == "unit":
            scale = xr.detach().abs().mean(dim=(1, 2), keepdim=True) + 1e-6
            ref = xr / scale
        else:
            ref = xr
        pts = ref.detach().reshape(N, -1).cpu().numpy()
        if np.unique(pts, axis=0).shape[0] < 4:
            return torch.zeros((), device=xr.device)
        labels = kmeans2(pts, seed=0 if seed is None else seed, n_init=10)
        rng = np.random.default_rng(seed)
        total = torch.zeros((), device=xr.device)
        for i in (0, 1):
            idx_i = np.where(labels == i)[0]
            if len(idx_i) < 2:
                continue
            center = pts[idx_i].mean(axis=0)
            dist = np.linalg.norm(pts[idx_i] - center, axis=1)
            order = idx_i[np.argsort(dist)]
            anchor = order[0]
            kp = max(1, int(len(idx_i) * k_frac))
            pos = order[1:1 + kp]
            other = np.where(labels != i)[0]
            if len(other) < 2 or len(pos) < 1:
                continue
            kn = max(1, int(len(other) * k_frac))
            neg = rng.choice(other, size=min(kn, len(other)), replace=False)
            a = ref[anchor]
            d_an = (a.unsqueeze(0) - ref[neg]).abs().mean()
            d_ap = (a.unsqueeze(0) - ref[pos]).abs().mean()
            margin_eff = margin if mode == "unit" else margin * xr.abs().mean().detach()
            total = total + torch.clamp(d_an - d_ap - margin_eff, min=0.0) / 2
        return total
