"""Staged ContraLSP: learn the counterfactual first, then the sparse mask."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from contralsp import Phi, Trend


def staged_fit(adapter, grid, score_fn, ctx, stage1_epochs=150, stage2_epochs=150,
               lr=1e-2, delta=0.5, alpha=1.0, beta=1.0, nec_weight=1.0,
               tau_nec=0.5, l1_weight=0.1, mu_init=0.5, hidden=64, seed=0,
               tag="", verbose=True):
    ctx = np.asarray(ctx, dtype=int)
    N = len(ctx)
    X = grid.windows(adapter, ctx)
    T, C = X.shape[1], X.shape[2]
    idx = torch.as_tensor(ctx, dtype=torch.long)
    phi = Phi(C, hidden)
    trend = Trend(C, T)
    mu = nn.Parameter(torch.full((N, T, C), float(mu_init)))

    def g(W):
        return score_fn(W, idx) if score_fn is not None else adapter.score_grad(
            W, adapter.disc[ctx], ctx)

    with torch.no_grad():
        base = g(X)
        rng = np.random.default_rng(seed)
        deltas = []
        for _ in range(16):
            m = torch.as_tensor((rng.random(X.shape) < 0.5).astype(np.float32))
            deltas.append(g(m * X) - base)
        response_scale2 = float(torch.clamp(torch.mean(torch.stack(deltas) ** 2), min=1e-16))
    response_std = response_scale2 ** 0.5
    if verbose:
        print(f"[staged{tag}] base_var={float(torch.var(base)):.3e} "
              f"response_scale2={response_scale2:.3e}", flush=True)

    # ---- stage 1: counterfactual with mask fixed at 0.5 ----
    opt1 = torch.optim.Adam(phi.parameters(), lr=lr)
    t0 = time.time()
    for ep in range(1, stage1_epochs + 1):
        phi_out = phi(X)
        xr = X + phi_out
        x_pert = 0.5 * X + 0.5 * xr
        pred = g(x_pert)
        main = torch.mean((pred - base) ** 2) / response_scale2
        xr_only = g(xr)
        gap = (xr_only - base).abs().mean() / response_std
        nec = torch.relu(tau_nec - gap)
        l1 = phi_out.abs().mean()
        loss = main + nec_weight * nec + l1_weight * l1
        opt1.zero_grad(); loss.backward(); opt1.step()
        if verbose and (ep == 1 or ep % max(1, stage1_epochs // 5) == 0 or ep == stage1_epochs):
            print(f"[staged{tag}] s1 ep {ep}/{stage1_epochs} loss={float(loss):.4f} "
                  f"main={float(main):.4f} nec={float(nec):.4f} gap={float(gap):.3f} "
                  f"l1={float(l1):.4f} {time.time()-t0:.1f}s", flush=True)

    # ---- stage 2: freeze phi, learn the sparse mask ----
    with torch.no_grad():
        phi_out = phi(X)
        xr = X + phi_out
        l1_fixed = float(phi_out.abs().mean())
    for p in phi.parameters():
        p.requires_grad_(False)
    opt2 = torch.optim.Adam([mu] + list(trend.parameters()), lr=lr)
    t1 = time.time()
    for ep in range(1, stage2_epochs + 1):
        mu_prime = mu * torch.sigmoid(trend(X) * mu)
        eps = torch.randn_like(mu_prime)
        m = torch.clamp(mu_prime + delta * eps, 0.0, 1.0)
        x_pert = m * X + (1.0 - m) * xr
        pred = g(x_pert)
        main = torch.mean((pred - base) ** 2) / response_scale2
        reg = (0.5 + 0.5 * torch.erf(mu_prime / (np.sqrt(2.0) * delta))).mean()
        loss = main + alpha * reg + beta * l1_fixed
        opt2.zero_grad(); loss.backward(); opt2.step()
        if verbose and (ep == 1 or ep % max(1, stage2_epochs // 5) == 0 or ep == stage2_epochs):
            print(f"[staged{tag}] s2 ep {ep}/{stage2_epochs} loss={float(loss):.4f} "
                  f"main={float(main):.5f} reg={float(reg):.4f} "
                  f"l1={l1_fixed:.4f} {time.time()-t1:.1f}s", flush=True)

    with torch.no_grad():
        mu_prime = mu * torch.sigmoid(trend(X) * mu)
        m_inf = torch.clamp(mu_prime, 0.0, 1.0)
        phi_out = phi(X)
        xr = X + phi_out
        pred_pert = g(m_inf * X + (1.0 - m_inf) * xr)
        xr_only = g(xr)
        blank_only = g(torch.zeros_like(X))
    metrics = {
        "n_samples": int(N), "stage1_epochs": int(stage1_epochs),
        "stage2_epochs": int(stage2_epochs), "lr": lr, "delta": delta,
        "alpha": alpha, "beta": beta, "nec_weight": nec_weight,
        "tau_nec": tau_nec, "l1_weight": l1_weight, "mu_init": mu_init,
        "mask_mean": float(m_inf.mean()),
        "mask_gt_half": float((m_inf > 0.5).float().mean()),
        "mask_kept_cells_per_day": float((m_inf > 0.5).sum(dim=(1, 2)).float().mean()),
        "counterfactual_l1_mean": float(phi_out.abs().mean()),
        "preservation_rmse": float(torch.sqrt(torch.mean((pred_pert - base) ** 2))),
        "pred_scale": float(base.abs().mean()),
        "pred_var": float(torch.var(base)),
        "response_scale2": response_scale2, "response_std": response_std,
        "necessity_gap": float((xr_only - base).abs().mean() / response_std),
        "blank_gap": float((blank_only - base).abs().mean() / response_std),
    }
    return {"mask": m_inf.detach().cpu().numpy(), "xr": xr.detach().cpu().numpy(),
            "metrics": metrics}
