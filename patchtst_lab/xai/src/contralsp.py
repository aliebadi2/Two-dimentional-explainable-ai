"""ContraLSP adapted to the 42-channel PatchTST.

Faithful to the existing port (iter_012): bi-GRU phi, sample-specific sparse
gates, trend MLP, L0-like erf gate, contrastive triplet, preservation loss, and
the optional NEC / det / unit-trip repairs. The channel space is the only change:
42 continuous inputs, no price/aux split.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn


class Phi(nn.Module):
    def __init__(self, n_channels, hidden=64):
        super().__init__()
        self.gru = nn.GRU(n_channels, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, n_channels)
        nn.init.normal_(self.out.weight, std=1e-3)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h, _ = self.gru(x)
        return self.out(h)


class Trend(nn.Module):
    def __init__(self, n_channels, length, hidden=32):
        super().__init__()
        self.nets = nn.ModuleList([
            nn.Sequential(nn.Linear(length, hidden), nn.ReLU(), nn.Linear(hidden, length))
            for _ in range(n_channels)])

    def forward(self, x):
        B, T, C = x.shape
        out = torch.empty_like(x)
        for c in range(C):
            out[:, :, c] = self.nets[c](x[:, :, c])
        return out


class ChannelSpace42:
    def __init__(self, adapter):
        self.adapter = adapter
        self.n_price = len(adapter.feature_cols)
        self.n_aux = 0
        self.n_spectral = self.n_price
        self.aux_excluded = []

    def windows(self, adapter, ctx):
        x = adapter.cont[np.asarray(ctx, dtype=int)]
        return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 2, 1)))


class ContraLSP:
    def __init__(self, adapter, cfg, channels=None, score_fn=None, device="cpu"):
        self.adapter = adapter
        self.cfg = cfg
        self.channels = channels or ChannelSpace42(adapter)
        self.score_fn = score_fn
        self.device = device

    def _g(self, W, idx):
        if self.score_fn is not None:
            return self.score_fn(W, idx)
        idx = np.asarray(idx, dtype=int)
        disc = self.adapter.disc[idx]
        if len(idx) == 1 and len(W) > 1:
            disc = np.repeat(disc, len(W), axis=0)
        Wm = W.transpose(1, 2)  # (N,T,C) -> (N,C,T)
        return self.adapter.score_grad(Wm, disc, idx)

    def _triplet_loss(self, xr, margin=1.0, k_frac=0.2, seed=None, mode="scaled"):
        from sklearn.cluster import KMeans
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
        km = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(pts)
        rng = np.random.default_rng(seed)
        total = torch.zeros((), device=xr.device)
        for i in range(2):
            idx_i = np.where(km.labels_ == i)[0]
            if len(idx_i) < 2:
                continue
            center = km.cluster_centers_[i]
            dist = np.linalg.norm(pts[idx_i] - center, axis=1)
            order = idx_i[np.argsort(dist)]
            anchor = order[0]
            kp = max(1, int(len(idx_i) * k_frac))
            pos = order[1:1 + kp]
            other = np.where(km.labels_ != i)[0]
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

    def fit(self, ctx, epochs=200, lr=1e-2, alpha=1.0, beta=1.0, delta=0.5,
            margin=1.0, k_frac=0.2, hidden=64, seed=0, tag="", verbose=True,
            l1_weight=1.0, nec_weight=0.0, tau_nec=0.5, det_weight=0.0,
            trip_mode="scaled", residual_phi=False, mean_residual=False, mu_init=0.5):
        ctx = np.asarray(ctx, dtype=int)
        N = len(ctx)
        X = self.channels.windows(self.adapter, ctx).to(self.device)
        T, C = X.shape[1], X.shape[2]
        phi = Phi(C, hidden).to(self.device)
        trend = Trend(C, T).to(self.device)
        mu = nn.Parameter(torch.full((N, T, C), float(mu_init), device=self.device))
        params = [mu] + list(phi.parameters()) + list(trend.parameters())
        opt = torch.optim.Adam(params, lr=lr)
        idx = torch.as_tensor(ctx, dtype=torch.long, device=self.device)

        with torch.no_grad():
            base = self._g(X, idx)
            resp_rng = np.random.default_rng(seed)
            deltas = []
            for _ in range(16):
                m_rand = torch.as_tensor((resp_rng.random(X.shape) < 0.5).astype(np.float32),
                                         device=self.device)
                deltas.append(self._g(m_rand * X, idx) - base)
            resp_var = torch.mean(torch.stack(deltas) ** 2)
            response_scale2 = float(torch.clamp(resp_var, min=1e-16))
        response_std = response_scale2 ** 0.5
        if verbose:
            print(f"[contralsp{tag}] base_var={float(torch.var(base)):.3e} "
                  f"response_scale2={response_scale2:.3e}", flush=True)

        t0 = time.time()
        history = []
        for ep in range(1, epochs + 1):
            mu_prime = mu * torch.sigmoid(trend(X) * mu)
            eps = torch.randn_like(mu_prime)
            m = torch.clamp(mu_prime + delta * eps, 0.0, 1.0)
            phi_out = phi(X)
            if mean_residual:
                xr = X.mean(dim=0, keepdim=True) + phi_out
            elif residual_phi:
                xr = X + phi_out
            else:
                xr = phi_out
            x_pert = m * X + (1.0 - m) * xr
            pred = self._g(x_pert, idx)
            main = torch.mean((pred - base) ** 2) / response_scale2
            reg = (0.5 + 0.5 * torch.erf(mu_prime / (np.sqrt(2.0) * delta))).mean()
            l1 = phi_out.abs().mean()
            triplet = self._triplet_loss(xr, margin=margin, k_frac=k_frac, seed=seed,
                                         mode=trip_mode)
            nec = torch.zeros((), device=X.device)
            nec_gap_d = None
            if nec_weight:
                xr_only = self._g(xr, idx)
                nec_gap = (xr_only - base).abs().mean() / response_std
                nec_gap_d = float(nec_gap.detach())
                nec = torch.relu(tau_nec - nec_gap)
            det = torch.zeros((), device=X.device)
            if det_weight:
                m_det = torch.clamp(mu_prime, 0.0, 1.0)
                pred_det = self._g(m_det * X + (1.0 - m_det) * xr, idx)
                det = torch.mean((pred_det - base) ** 2) / response_scale2
            loss = (main + alpha * reg + beta * (triplet + l1_weight * l1)
                    + nec_weight * nec + det_weight * det)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            item = {"epoch": ep, "loss": float(loss.detach()),
                    "main": float(main.detach()), "reg": float(reg.detach()),
                    "triplet": float(triplet.detach()), "l1": float(l1.detach()),
                    "nec": float(nec.detach()), "det": float(det.detach()),
                    "nec_gap": nec_gap_d}
            history.append(item)
            if verbose and (ep == 1 or ep % max(1, epochs // 10) == 0 or ep == epochs):
                extra = ""
                if nec_weight:
                    extra += f" nec={item['nec']:.4f}(gap={item['nec_gap']:.3f})"
                if det_weight:
                    extra += f" det={item['det']:.4f}"
                if trip_mode != "scaled":
                    extra += f" trip[{trip_mode}]"
                print(f"[contralsp{tag}] ep {ep}/{epochs} loss={item['loss']:.5f} "
                      f"main={item['main']:.6f} reg={item['reg']:.4f} "
                      f"trip={item['triplet']:.4f} l1={item['l1']:.4f} "
                      f"elapsed={time.time()-t0:.1f}s{extra}", flush=True)

        with torch.no_grad():
            mu_prime = mu * torch.sigmoid(trend(X) * mu)
            m_inf = torch.clamp(mu_prime, 0.0, 1.0)
            phi_out = phi(X)
            if mean_residual:
                xr = X.mean(dim=0, keepdim=True) + phi_out
            elif residual_phi:
                xr = X + phi_out
            else:
                xr = phi_out
            pred_pert = self._g(m_inf * X + (1.0 - m_inf) * xr, idx)
            xr_only = self._g(xr, idx)
            blank_only = self._g(torch.zeros_like(X), idx)
        metrics = {
            "n_samples": int(N), "epochs": int(epochs), "lr": lr,
            "alpha": alpha, "beta": beta, "delta": delta, "margin": margin,
            "l1_weight": float(l1_weight), "nec_weight": float(nec_weight),
            "tau_nec": float(tau_nec), "det_weight": float(det_weight),
            "trip_mode": trip_mode,
            "residual_phi": bool(residual_phi), "mean_residual": bool(mean_residual),
            "mu_init": float(mu_init),
            "mask_mean": float(m_inf.mean()),
            "mask_gt_half": float((m_inf > 0.5).float().mean()),
            "mask_kept_cells_per_day": float((m_inf > 0.5).sum(dim=(1, 2)).float().mean()),
            "counterfactual_l1_mean": float(phi_out.abs().mean()),
            "preservation_rmse": float(torch.sqrt(torch.mean((pred_pert - base) ** 2))),
            "pred_scale": float(base.abs().mean()),
            "pred_var": float(torch.var(base)),
            "response_scale2": response_scale2,
            "response_std": response_std,
            "necessity_gap": float((xr_only - base).abs().mean() / response_std),
            "blank_gap": float((blank_only - base).abs().mean() / response_std),
            "history": history,
        }
        return {"xr": xr.detach().cpu().numpy(), "mask": m_inf.detach().cpu().numpy(),
                "metrics": metrics}
