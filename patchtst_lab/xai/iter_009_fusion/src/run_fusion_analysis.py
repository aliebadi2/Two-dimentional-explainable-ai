"""Fusion analysis for iter_009.

All inputs are existing 322-day artifacts. Nothing here changes a prior file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, rankdata

HERE = Path(__file__).resolve().parents[1]
XAI = HERE.parent
SX = XAI / "iter_008_mass_testing" / "results"
sys.path.insert(0, str(XAI / "src"))
from metrics import aup, topk_overlap  # noqa: E402

OUT = HERE / "results"

FILES = {
    "sx8": SX / "sx_cv_fold10_stft8_4_5x1_4000_s0.npz",       # time-local, 13 frames
    "sx32": SX / "sx_cv_fold10_stft32_16_1x4_4000_s0.npz",    # band-local, 17 bands
    "cl_snap": SX / "cl_cv_fold10_snapshot_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "cl_4": SX / "cl_cv_fold10_scope4_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "cl_16": SX / "cl_cv_fold10_scope16_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "cl_32": SX / "cl_cv_fold10_scope32_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "cl_48": SX / "cl_cv_fold10_scope48_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
}


def load():
    z = {k: np.load(v, allow_pickle=True) for k, v in FILES.items()}
    ctx = np.asarray(z["sx8"]["ctx"])
    for k in z:
        if not np.array_equal(np.asarray(z[k]["ctx"]), ctx):
            raise ValueError(f"{k} is not aligned")
    return z, ctx


def region(score, key, k=8):
    score = np.asarray(score).ravel()
    key = np.asarray(key).ravel()
    return {
        "aup": aup(score, key, top_k=k),
        "topk": topk_overlap(score, key, k=min(k, len(score))),
        "top1": float(np.argmax(score) == np.argmax(np.abs(key))),
        "rho": float(spearmanr(score, key).statistic),
    }


def channel_metrics(score, key, k=3):
    return {
        "aup": aup(score, key, top_k=k),
        "top1": float(np.argmax(score) == np.argmax(key)),
        "top3": topk_overlap(score, key, k=3),
        "rho": float(spearmanr(score, key).statistic),
    }


def mean_metrics(rows):
    out = {}
    for m in rows[0]:
        x = np.asarray([r[m] for r in rows], dtype=float)
        x = x[np.isfinite(x)]
        out[m] = float(np.mean(x)) if len(x) else float("nan")
    return out


def selected_subset_region(z, sx_key, ch_score, k, B=100, seed=0):
    """Region metrics restricted to CL top-k channels vs random and oracle."""
    imp = np.asarray(z[sx_key]["imp"])
    key = np.asarray(z[sx_key]["region_key"])
    C = key.shape[1]
    N = len(imp)
    rpc = int(np.prod(key.shape[1:]) // C)
    rng = np.random.default_rng(seed)
    cl_rows, rand_rows, orac_rows = [], [], []
    for i in range(N):
        imp_i = imp[i].reshape(C, rpc)
        key_i = key[i].reshape(C, rpc)
        order = np.argsort(-np.asarray(ch_score[i]))
        selected = order[:k]
        oracle = np.argsort(-np.asarray(z[sx_key]["channel_key"][i]))[:k]
        for name, chans, acc in (("cl", selected, cl_rows),
                                 ("oracle", oracle, orac_rows)):
            mask = np.zeros(C, dtype=bool); mask[chans] = True
            acc.append(region(imp_i[mask], key_i[mask], 8))
        vals = []
        for _ in range(B):
            chans = rng.choice(C, size=k, replace=False)
            mask = np.zeros(C, dtype=bool); mask[chans] = True
            vals.append(region(imp_i[mask], key_i[mask], 8))
        rand_rows.append(mean_metrics(vals))
    return mean_metrics(cl_rows), mean_metrics(rand_rows), mean_metrics(orac_rows)


def within_channel(z, sx_key, ch_score, k=3):
    """Per-channel band/time top-1, top-3, Spearman inside CL top-k channels."""
    imp = np.asarray(z[sx_key]["imp"])
    key = np.asarray(z[sx_key]["region_key"])
    C = key.shape[1]
    N = len(imp)
    cl_rows, rand_rows, orac_rows = [], [], []
    rng = np.random.default_rng(42)
    for i in range(N):
        imp_i = imp[i].reshape(C, -1)
        key_i = key[i].reshape(C, -1)
        channels = np.argsort(-np.asarray(ch_score[i]))[:k]
        oracle = np.argsort(-np.asarray(z[sx_key]["channel_key"][i]))[:k]
        for name, chans, acc in (("cl", channels, cl_rows),
                                 ("oracle", oracle, orac_rows)):
            for c in chans:
                acc.append(region(imp_i[c], key_i[c], 3))
        for c in rng.choice(C, size=k, replace=False):
            rand_rows.append(region(imp_i[c], key_i[c], 3))
    return mean_metrics(cl_rows), mean_metrics(rand_rows), mean_metrics(orac_rows)


def top_region_channel_overlap(z, sx_key, ch_score, k=3):
    imp = np.asarray(z[sx_key]["imp"])
    C = 42
    rpc = imp.shape[1] // C
    rows = []
    for i in range(len(imp)):
        top = np.argsort(-imp[i])[:8] // rpc
        rows.append(float(np.mean([c in np.argsort(-np.asarray(ch_score[i]))[:k]
                                   for c in top])))
    return float(np.mean(rows))


def gate_grid(z, sx_key, ch_scores, alphas=(0.5, 1.0, 2.0), floors=(0.0, 0.1, 0.3)):
    imp = np.asarray(z[sx_key]["imp"])
    key = np.asarray(z[sx_key]["region_key"])
    C = key.shape[1]
    N = len(imp)
    imp_r = imp.reshape(N, C, -1)
    norm = imp_r / (imp_r.max(axis=2, keepdims=True) + 1e-12)
    out = {}
    for cname, ch in ch_scores.items():
        ranks = np.vstack([rankdata(ch[i]) / (C - 1) for i in range(N)])
        for alpha in alphas:
            for floor in floors:
                gate = floor + (1 - floor) * ranks ** alpha
                gated = norm * gate[:, :, None]
                flat = gated.reshape(N, -1)
                kflat = key.reshape(N, -1)
                rows = [region(flat[i], kflat[i], 8) for i in range(N)]
                ch_g = gated.sum(axis=2)
                ch_rows = [channel_metrics(ch_g[i], z[sx_key]["channel_key"][i]) for i in range(N)]
                frac = np.mean([np.mean([c in np.argsort(-ch[i])[:3] for c in
                                         (np.argsort(-flat[i])[:8] // (flat.shape[1] // C))])
                                for i in range(N)])
                out[f"{cname}_a{alpha}_f{floor}"] = {
                    "region": mean_metrics(rows), "channel": mean_metrics(ch_rows),
                    "top8_in_cl_top3": float(frac),
                }
    return out


def channel_fusion(z):
    key = np.asarray(z["cl_snap"]["channel_key"])
    N = len(key)
    scores = {
        "CL snapshot": np.asarray(z["cl_snap"]["ch_score"]),
        "CL 4-day": np.asarray(z["cl_4"]["ch_score"]),
        "CL 16-day": np.asarray(z["cl_16"]["ch_score"]),
        "CL 48-day": np.asarray(z["cl_48"]["ch_score"]),
        "SX 8/4": np.asarray(z["sx8"]["ch_score"]),
        "SX 32/16": np.asarray(z["sx32"]["ch_score"]),
    }
    ranks = {k: np.vstack([rankdata(v[i]) for i in range(N)]) for k, v in scores.items()}
    years = np.asarray(z["cl_snap"]["dates"]).astype("datetime64[Y]").astype(int) + 1970
    mask25, mask26 = years == 2025, years == 2026
    out = {"baselines": {}, "grid": [], "fit25_test26": []}
    for k, v in scores.items():
        out["baselines"][k] = mean_metrics([channel_metrics(v[i], key[i]) for i in range(N)])
    # three-way CL grid + SX weight
    names = ["CL snapshot", "CL 4-day", "CL 16-day"]
    for w1 in np.arange(0, 1.01, 0.1):
        for w2 in np.arange(0, 1.01 - w1, 0.1):
            w3 = 1.0 - w1 - w2
            for wsx in (0.0, 0.1, 0.2, 0.3):
                wsum = 1.0 - wsx
                fused_rank = (w1 * ranks[names[0]] + w2 * ranks[names[1]]
                              + w3 * ranks[names[2]]) * wsum + wsx * ranks["SX 32/16"]
                for split, m in (("all", np.ones(N, bool)), ("2025", mask25),
                                 ("2026", mask26)):
                    vals = [channel_metrics(fused_rank[i], key[i]) for i in range(N) if m[i]]
                    out["grid"].append({"w_snap": float(w1), "w_4": float(w2),
                                        "w_16": float(w3), "w_sx": float(wsx),
                                        "split": split, **mean_metrics(vals)})
    # select on 2025, report 2026
    g25 = [r for r in out["grid"] if r["split"] == "2025"]
    best = max(g25, key=lambda r: r["aup"])
    out["best25"] = best
    best26 = [r for r in out["grid"] if r["split"] == "2026" and
              all(abs(r[k] - best[k]) < 1e-9 for k in ("w_snap", "w_4", "w_16", "w_sx"))]
    out["best25_on_2026"] = best26[0] if best26 else None
    return out


def cascade(z, sx_key):
    imp = np.asarray(z[sx_key]["imp"])
    key = np.asarray(z[sx_key]["region_key"])
    ch_key = np.asarray(z[sx_key]["channel_key"])
    C = key.shape[1]
    rpc = int(np.prod(key.shape[1:]) // C)
    kflat = key.reshape(len(key), -1)
    rows = []
    for k in (1, 3, 5, 8):
        for m in (8, 16, 32):
            cov_r, cov_c, budget = [], [], []
            for i in range(len(imp)):
                cl_ch = np.argsort(-np.asarray(z["cl_snap"]["ch_score"][i]))[:k]
                sx_top = np.argsort(-imp[i])[:m]
                pool = set()
                for c in cl_ch:
                    pool.update(range(c * rpc, (c + 1) * rpc))
                pool.update(sx_top.tolist())
                true = set(np.argsort(-np.abs(kflat[i]))[:8].tolist())
                cov_r.append(len(true & pool) / 8)
                ch_pool = set(cl_ch.tolist()) | set((sx_top // rpc).tolist())
                true_ch = set(np.argsort(-ch_key[i])[:3].tolist())
                cov_c.append(len(true_ch & ch_pool) / 3)
                budget.append(len(pool))
            rows.append({"k_channels": k, "m_regions": m,
                         "region_coverage": float(np.mean(cov_r)),
                         "channel_coverage": float(np.mean(cov_c)),
                         "budget": float(np.mean(budget))})
    return rows


def agreement(z):
    key = np.asarray(z["cl_snap"]["channel_key"])
    sx_time = np.asarray(z["sx8"]["patch_score"]).sum(axis=2)          # (N,12)
    cl_time = np.asarray(z["cl_16"]["patch_score"]).sum(axis=2)       # (N,4)
    sx4 = sx_time[:, -4:]
    rows = []
    for i in range(len(key)):
        a = rankdata(sx4[i]); b = rankdata(cl_time[i])
        rho = float(spearmanr(a, b).statistic)
        top1 = float(np.argmax(a) == np.argmax(b))
        top2 = len(set(np.argsort(-a)[:2]) & set(np.argsort(-b)[:2])) / 2
        rows.append({"rho": rho, "top1": top1, "top2": top2,
                     "sx_region": float(z["sx8"]["perday_aup"][i]),
                     "cl_ch": float(z["cl_snap"]["perday_ch_aup"][i]),
                     "cl_joint": float(z["cl_16"]["perday_aup"][i])})
    r = {m: np.asarray([x[m] for x in rows]) for m in rows[0]}
    out = {"all": {m: float(np.mean(v)) for m, v in r.items()}}
    q = np.quantile(r["rho"], [1/3, 2/3])
    for name, mask in (("agree_low", r["rho"] <= q[0]), ("agree_high", r["rho"] >= q[1]),
                       ("top1_match", r["top1"] > 0.5), ("top1_miss", r["top1"] <= 0.5)):
        out[name] = {m: float(np.mean(v[mask])) for m, v in r.items()}
        out[name]["n"] = int(mask.sum())
    return out


def amplitude_probe(z):
    sys.path.insert(0, str(XAI / "src"))
    from adapter import Adapter
    ad = Adapter(XAI / "artifacts" / "cv_fold10.pt")
    ctx = np.asarray(z["sx8"]["ctx"])
    amp = np.std(ad.cont[ctx], axis=2)                 # (N,C) ex-ante window amplitude
    ch = np.asarray(z["sx8"]["ch_score"])
    key = np.asarray(z["sx8"]["channel_key"])
    raw_rho, amp_rho, resid_rho = [], [], []
    for i in range(len(ch)):
        raw_rho.append(spearmanr(ch[i], key[i]).statistic)
        amp_rho.append(spearmanr(ch[i], amp[i]).statistic)
        ra, rb = rankdata(ch[i]), rankdata(amp[i])
        coef = np.polyfit(rb, ra, 1)
        resid = ra - np.polyval(coef, rb)
        resid_rho.append(spearmanr(resid, key[i]).statistic)
    return {"raw_ch_rho": float(np.mean(raw_rho)),
            "amp_rho": float(np.mean(amp_rho)),
            "residual_ch_rho": float(np.mean(resid_rho)),
            "amp_mean_by_channel": amp.mean(axis=0).tolist()}


def main():
    z, ctx = load()
    out = {"ctx": ctx.tolist(),
           "dates": [str(x)[:10] for x in z["sx8"]["dates"]],
           "n_days": int(len(ctx))}
    methods = {"CL snapshot": np.asarray(z["cl_snap"]["ch_score"]),
               "CL 4-day": np.asarray(z["cl_4"]["ch_score"]),
               "CL 16-day": np.asarray(z["cl_16"]["ch_score"]),
               "CL 32-day": np.asarray(z["cl_32"]["ch_score"])}
    out["selection"] = {}
    for name, ch in methods.items():
        rows = []
        for i in range(len(ch)):
            exact = np.argsort(-np.asarray(z["cl_snap"]["channel_key"][i]))[:3]
            order = np.argsort(-ch[i])
            rows.append({"top1": float(order[0] in exact),
                         "recall3": len(set(order[:3]) & set(exact)) / 3,
                         "recall5": len(set(order[:5]) & set(exact)) / 3,
                         "recall8": len(set(order[:8]) & set(exact)) / 3})
        out["selection"][name] = mean_metrics(rows)

    out["conditioned"] = {}
    for sx_name, ch_name in (("sx8", "CL snapshot"), ("sx8", "CL 4-day"),
                             ("sx32", "CL snapshot"), ("sx32", "CL 4-day")):
        for k in (1, 3, 5, 8):
            cl, rand, orac = selected_subset_region(z, sx_name, methods[ch_name], k)
            out["conditioned"][f"{sx_name}|{ch_name}|k{k}"] = {
                "cl": cl, "random": rand, "oracle": orac}
    out["top_region_channel_overlap"] = {
        f"{sx}|{cl}|k{k}": top_region_channel_overlap(z, sx, methods[cl], k)
        for sx in ("sx8", "sx32") for cl in ("CL snapshot", "CL 4-day", "CL 16-day")
        for k in (3, 5)
    }
    out["within_channel"] = {}
    for sx_name, ch_name in (("sx32", "CL snapshot"), ("sx32", "CL 4-day"),
                             ("sx8", "CL snapshot"), ("sx8", "CL 4-day"),
                             ("sx8", "CL 16-day")):
        for k in (1, 3, 5):
            cl, rand, orac = within_channel(z, sx_name, methods[ch_name], k)
            out["within_channel"][f"{sx_name}|{ch_name}|k{k}"] = {
                "cl": cl, "random": rand, "oracle": orac}
    out["gating"] = gate_grid(z, "sx8", methods)
    out["gating_32"] = gate_grid(z, "sx32", methods)
    out["channel_fusion"] = channel_fusion(z)
    out["cascade"] = {"sx8": cascade(z, "sx8"), "sx32": cascade(z, "sx32")}
    out["agreement"] = agreement(z)
    out["amplitude"] = amplitude_probe(z)
    (OUT / "fusion_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", OUT / "fusion_results.json")
    print("selection", json.dumps(out["selection"], indent=2))
    print("amplitude", {k: round(v, 4) for k, v in out["amplitude"].items()
                        if k != "amp_mean_by_channel"})
    print("best channel fusion 2025", out["channel_fusion"]["best25"])
    print("on 2026", out["channel_fusion"]["best25_on_2026"])


if __name__ == "__main__":
    main()
