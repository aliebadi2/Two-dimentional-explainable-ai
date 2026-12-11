"""Metrics for grading explanations against exact keys."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score
from scipy.stats import spearmanr


def _flat(a):
    return np.asarray(a, dtype=float).reshape(-1)


def spearman(score, key) -> float:
    s, k = _flat(score), _flat(key)
    m = np.isfinite(s) & np.isfinite(k)
    if m.sum() < 4:
        return float("nan")
    return float(spearmanr(s[m], k[m]).statistic)


def aup(score, key, top_k: int | None = None) -> float:
    s, k = _flat(score), _flat(key)
    m = np.isfinite(s) & np.isfinite(k)
    s, k = s[m], k[m]
    if len(s) < 4:
        return float("nan")
    if top_k is None:
        top_k = max(1, len(k) // 8)
    order = np.argsort(-np.abs(k))[:top_k]
    binary = np.zeros(len(k), dtype=int)
    binary[order] = 1
    if binary.sum() == 0 or binary.sum() == len(binary):
        return float("nan")
    return float(average_precision_score(binary, s))


def topk_overlap(score, key, k: int = 3) -> float:
    s, kk = _flat(score), _flat(key)
    m = np.isfinite(s) & np.isfinite(kk)
    s, kk = s[m], kk[m]
    if len(s) < k:
        return float("nan")
    true_top = set(np.argsort(-np.abs(kk))[:k])
    pred_top = set(np.argsort(-s)[:k])
    return float(len(true_top & pred_top) / k)


def first_hit(score, key, k: int = 20) -> float:
    s, kk = _flat(score), _flat(key)
    m = np.isfinite(s) & np.isfinite(kk)
    s, kk = s[m], kk[m]
    if len(s) < 1:
        return float("nan")
    true_top = set(np.argsort(-np.abs(kk))[:k])
    return float(int(np.argmax(s)) in true_top)


def placebo(score, key, n_draws: int = 20, seed: int = 0, top_k: int | None = None) -> dict:
    rng = np.random.default_rng(seed)
    vals = []
    s = _flat(score)
    for _ in range(n_draws):
        vals.append(aup(rng.permutation(s), key, top_k=top_k))
    vals = np.asarray(vals, dtype=float)
    return {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals)),
            "p95": float(np.nanpercentile(vals, 95)), "draws": vals.tolist()}


def score_report(score, key, k: int = 3, top_k: int | None = None) -> dict:
    return {
        "spearman": spearman(score, key),
        "aup": aup(score, key, top_k=top_k),
        "topk_overlap": topk_overlap(score, key, k=k),
        "first_hit": first_hit(score, key),
        "placebo": placebo(score, key, top_k=top_k),
    }
