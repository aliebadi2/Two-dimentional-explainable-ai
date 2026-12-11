"""Shared utilities for the iter_008 stress-test campaign.

Every run writes a JSON summary plus an NPZ with per-day scores so that later
analyses (regimes, fusion, placebos, seed agreement) reuse the same numbers.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # .../patchtst_lab/xai
LAB = ROOT.parent                                   # .../patchtst_lab
sys.path.insert(0, str(ROOT / "src"))

from metrics import aup, topk_overlap, spearman, placebo  # noqa: E402


HERE = Path(__file__).resolve().parents[1]          # .../iter_008_mass_testing
RESULTS = HERE / "results"
ARTIFACTS = HERE / "artifacts"
RESULTS.mkdir(parents=True, exist_ok=True)
ARTIFACTS.mkdir(parents=True, exist_ok=True)

CKPTS = {
    "cv_fold10": ROOT / "artifacts" / "cv_fold10.pt",
    "final_all": LAB / "iter_001_crosshead" / "artifacts" / "final_all.pt",
    "cv_s1": ARTIFACTS / "cv_fold10_s1.pt",
    "cv_s2": ARTIFACTS / "cv_fold10_s2.pt",
    "cv_s3": ARTIFACTS / "cv_fold10_s3.pt",
    "all_s1": ARTIFACTS / "final_all_s1.pt",
}


def ckpt_path(tag: str) -> Path:
    return CKPTS[tag]


def keys_path(tag: str) -> Path:
    return RESULTS / ("keys322.npz" if tag == "cv_fold10" else f"keys322_{tag}.npz")


def load_keys(tag: str) -> dict:
    p = keys_path(tag)
    if not p.exists():
        raise FileNotFoundError(f"missing key cache {p}; run build_keys_all.py first")
    return dict(np.load(p, allow_pickle=True))


def stats(x) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"),
                "std": float("nan"), "p5": float("nan"), "p95": float("nan"),
                "min": float("nan"), "max": float("nan"), "win": float("nan")}
    return {"n": int(len(x)), "mean": float(np.mean(x)), "median": float(np.median(x)),
            "std": float(np.std(x)), "p5": float(np.percentile(x, 5)),
            "p95": float(np.percentile(x, 95)), "min": float(np.min(x)),
            "max": float(np.max(x)), "win": float(np.mean(x > 0))}


def bootstrap_ci(x, n=2000, seed=0, alpha=0.05):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    means = np.array([np.mean(rng.choice(x, size=len(x), replace=True)) for _ in range(n)])
    return [float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))]


def rank_scores(sel, n, k=8):
    s = np.zeros(n, dtype=np.float32)
    for rank, r in enumerate(sel):
        s[int(r)] = k - rank
    return s


def grade_vec(score, key, k=3):
    return {"aup": aup(score, key, top_k=k),
            "topk": topk_overlap(score, key, k=k),
            "spearman": spearman(score, key)}


def summarise(rows: list[dict]) -> dict:
    out = {}
    for key in rows[0]:
        vals = [r[key] for r in rows]
        out[key] = stats(vals)
        out[key]["ci95"] = bootstrap_ci(vals, seed=12345)
    return out


def save_run(name: str, summary: dict, arrays: dict | None = None, meta: dict | None = None):
    summary = dict(summary)
    summary.setdefault("name", name)
    summary["saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if meta:
        summary.update(meta)
    (RESULTS / f"{name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if arrays:
        np.savez_compressed(RESULTS / f"{name}.npz", **arrays)
    print(f"[saved] {name}", flush=True)


def load_run(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def exclude_regions(sx, imp, ch_score, c, k=8):
    """Top-k within channel c, for channel-restricted sanity checks."""
    idx = np.where(sx.region_of_cell.numpy() // sx.regions_per_channel == c)[0]
    return idx[np.argsort(-imp[idx])[:k]]
