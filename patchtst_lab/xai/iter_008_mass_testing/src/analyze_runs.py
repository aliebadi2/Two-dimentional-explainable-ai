"""Aggregate campaign runs: tables, regime splits, seed agreement, extremes."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_lib import RESULTS, stats, bootstrap_ci  # noqa: E402
from metrics import aup, topk_overlap, spearman  # noqa: E402

NAMES = None


def names():
    global NAMES
    if NAMES is None:
        k = np.load(RESULTS / "keys322.npz", allow_pickle=True)
        NAMES = [str(x) for x in k["names"]]
    return NAMES


def load_runs(prefix):
    out = []
    for p in sorted(glob.glob(str(RESULTS / f"{prefix}_*.json"))):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        if "seed" not in d and "cfg" in d:
            d["seed"] = d["cfg"].get("seed", 0)
        d["_path"] = p
        d["_npz"] = str(Path(p).with_suffix(".npz"))
        out.append(d)
    return out


def metric_array(d, metric):
    z = np.load(d["_npz"], allow_pickle=True)
    key = f"perday_{metric}"
    return z[key] if key in z.files else None


def exact_channel_metrics(z):
    """Channel scores graded against the exact channel-occlusion key."""
    cs = z["ch_score"]
    key = z["channel_key"]
    rows = []
    for i in range(len(cs)):
        rows.append({"ch_aup": aup(cs[i], key[i], top_k=3),
                     "ch_top1": float(np.argmax(cs[i]) == np.argmax(key[i])),
                     "ch_top3": topk_overlap(cs[i], key[i], k=3),
                     "ch_rho": spearman(cs[i], key[i])})
    return {m: np.asarray([r[m] for r in rows]) for m in rows[0]}


def vote_channel_metrics(z):
    """Sparse top-8-region vote readout, comparable across front-ends."""
    sel = z["sel"]
    key = z["channel_key"]
    C = key.shape[1]
    rpc = int(np.prod(np.asarray(z["region_key"]).shape[1:]) // C)
    rows = []
    for i in range(len(sel)):
        cs = np.zeros(C, dtype=float)
        for rank, r in enumerate(sel[i]):
            cs[int(r) // rpc] += 8 - rank
        rows.append({"chv_aup": aup(cs, key[i], top_k=3),
                     "chv_top1": float(np.argmax(cs) == np.argmax(key[i])),
                     "chv_top3": topk_overlap(cs, key[i], k=3),
                     "chv_rho": spearman(cs, key[i])})
    return {m: np.asarray([r[m] for r in rows]) for m in rows[0]}


def cl_time_metrics(z):
    ps = z["patch_score"]
    key = np.asarray(z["key"])
    nb = ps.shape[1]
    rows = []
    if nb == 1:
        return {"time_aup": np.array([np.nan]), "time_top3": np.array([np.nan])}
    k = 1 if nb == 2 else min(3, nb)
    for i in range(len(ps)):
        ts, tk = ps[i].sum(axis=1), key[i].sum(axis=1)
        rows.append({"time_aup": aup(ts, tk, top_k=k),
                     "time_top3": topk_overlap(ts, tk, k=k)})
    return {m: np.asarray([r[m] for r in rows]) for m in rows[0]}


def subset_stats(arr, mask):
    x = np.asarray(arr, dtype=float)[mask]
    x = x[np.isfinite(x)]
    return {"n": int(len(x)), "mean": float(np.mean(x)) if len(x) else float("nan"),
            "ci": bootstrap_ci(x) if len(x) >= 3 else [float("nan")] * 2}


def regime_table(d, metric="ch_aup", override=None):
    z = np.load(d["_npz"], allow_pickle=True)
    arr = override if override is not None else z[f"perday_{metric}"]
    y = z["y"]
    if "base" in z.files:
        base = z["base"]
    else:
        kk = np.load(RESULTS / "keys322.npz", allow_pickle=True)
        bmap = dict(zip(np.asarray(kk["ctx"]).tolist(),
                        np.asarray(kk["base"]).tolist()))
        base = np.asarray([bmap[int(c)] for c in z["ctx"]])
    vol = z["vol"]
    dates = z["dates"].astype("datetime64[Y]").astype(int) + 1970
    groups = {
        "all": np.ones(len(arr), bool),
        "2025": dates == 2025,
        "2026": dates == 2026,
        "up": y > 0,
        "down": y <= 0,
        "pred_up": base > 0,
        "pred_down": base <= 0,
        "correct": np.sign(base) == np.sign(y),
        "wrong": np.sign(base) != np.sign(y),
    }
    try:
        qv = np.nanquantile(vol, [1 / 3, 2 / 3])
        groups["vol_low"] = vol <= qv[0]
        groups["vol_high"] = vol >= qv[1]
        qb = np.nanquantile(np.abs(base), [1 / 3, 2 / 3])
        groups["conf_low"] = np.abs(base) <= qb[0]
        groups["conf_high"] = np.abs(base) >= qb[1]
        qe = np.nanquantile(np.abs(base - y), [1 / 3, 2 / 3])
        groups["err_low"] = np.abs(base - y) <= qe[0]
        groups["err_high"] = np.abs(base - y) >= qe[1]
    except Exception:
        pass
    return {g: subset_stats(arr, m) for g, m in groups.items()}


def seed_agreement(runs, family):
    out = []
    if family == "sx":
        groups = {}
        for d in runs:
            k = (d["fe"], d["P"])
            groups.setdefault(k, {})[d["seed"]] = d
        for k, seeds in sorted(groups.items()):
            if len(seeds) < 2:
                continue
            keys = sorted(seeds)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    a = np.load(seeds[keys[i]]["_npz"], allow_pickle=True)
                    b = np.load(seeds[keys[j]]["_npz"], allow_pickle=True)
                    jac = [len(set(a["sel"][d]) & set(b["sel"][d])) /
                           len(set(a["sel"][d]) | set(b["sel"][d]))
                           for d in range(len(a["sel"]))]
                    out.append({"fe": k[0], "P": k[1], "seed_a": keys[i], "seed_b": keys[j],
                                "top8_jaccard": float(np.mean(jac)),
                                "ch_rank_corr": float(np.mean([
                                    np.corrcoef(np.argsort(np.argsort(-a["ch_score"][d])),
                                                np.argsort(np.argsort(-b["ch_score"][d])))[0, 1]
                                    for d in range(len(a["ch_score"]))]))})
    else:
        groups = {}
        for d in runs:
            seed = d.get("seed", d.get("cfg", {}).get("seed", 0))
            groups.setdefault((d["mode"], d["days"]), {})[seed] = d
        for k, seeds in sorted(groups.items()):
            keys = sorted(seeds)
            if len(keys) < 2:
                continue
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    a = np.load(seeds[keys[i]]["_npz"], allow_pickle=True)
                    b = np.load(seeds[keys[j]]["_npz"], allow_pickle=True)
                    ma, mb = a["mask"], b["mask"]
                    corr = [np.corrcoef(ma[d].ravel(), mb[d].ravel())[0, 1]
                            for d in range(len(ma))]
                    iou = [((ma[d] > .5) & (mb[d] > .5)).sum() /
                           max(1, ((ma[d] > .5) | (mb[d] > .5)).sum())
                           for d in range(len(ma))]
                    out.append({"mode": k[0], "days": k[1], "seed_a": keys[i],
                                "seed_b": keys[j],
                                "mask_corr": float(np.nanmean(corr)),
                                "mask_iou": float(np.mean(iou))})
    return out


def extremes(d, metric="ch_aup", n=5, override=None):
    z = np.load(d["_npz"], allow_pickle=True)
    arr = override if override is not None else z[f"perday_{metric}"]
    order = np.argsort(-arr)
    nm = names()
    if "base" in z.files:
        base = z["base"]
    else:
        kk = np.load(RESULTS / "keys322.npz", allow_pickle=True)
        bmap = dict(zip(np.asarray(kk["ctx"]).tolist(),
                        np.asarray(kk["base"]).tolist()))
        base = np.asarray([bmap[int(c)] for c in z["ctx"]])
    rows = []
    for i in list(order[:n]) + list(order[-n:]):
        cs = z["ch_score"][i]
        key = z["channel_key"][i]
        rows.append({"date": str(z["dates"][i])[:10], "metric": float(arr[i]),
                     "y_bp": float(z["y"][i]) * 10000, "base_bp": float(base[i]) * 10000,
                     "pred_top3": [nm[j] for j in np.argsort(-cs)[:3]],
                     "true_top3": [nm[j] for j in np.argsort(-key)[:3]]})
    return rows


def main():
    sx = load_runs("sx")
    cl = load_runs("cl")
    out = {"sx": {}, "cl": {}, "seed_agreement": {}, "extremes": {}}
    for d in sx:
        name = d["name"]
        z = np.load(d["_npz"], allow_pickle=True)
        votes = vote_channel_metrics(z)
        ex = exact_channel_metrics(z)
        d["_votes"] = votes
        d["_exact"] = ex
        for m in ex:
            d[m] = {**stats(ex[m]), "ci95": bootstrap_ci(ex[m])}
        out["sx"][name] = {
            "fe": d["fe"], "P": d["P"], "seed": d["seed"],
            "aup": d["aup"], "ch_aup": d["ch_aup"], "ch_top1": d["ch_top1"],
            "ch_top3": d["ch_top3"], "ch_rho": d["ch_rho"],
            "pa_aup": d["pa_aup"],
            "vote": {m: stats(votes[m]) for m in votes},
            "coverage": d.get("coverage"), "regimes": {
                "aup": regime_table(d, "aup"),
                "ch_aup": regime_table(d, "ch_aup", ex["ch_aup"]),
                "ch_top1": regime_table(d, "ch_top1", ex["ch_top1"]),
                "ch_top3": regime_table(d, "ch_top3", ex["ch_top3"]),
                "pa_aup": regime_table(d, "pa_aup")}}
    for d in cl:
        name = d["name"]
        z = np.load(d["_npz"], allow_pickle=True)
        tm = cl_time_metrics(z)
        out["cl"][name] = {
            "mode": d["mode"], "days": d["days"],
            "time": {m: stats(tm[m]) for m in tm},
            "aup": d["aup"], "top3": d["topk"], "ch_aup": d["ch_aup"],
            "ch_top1": d["ch_top1"], "ch_top3": d["ch_top3"], "pa_aup": d["pa_aup"],
            "mask_mean": d["mask_mean"], "kept_per_day": d["kept_per_day"],
            "preservation": d["preservation"], "necessity_gap": d["necessity_gap"],
            "regimes": {m: regime_table(d, m)
                        for m in ("aup", "ch_aup", "ch_top1", "pa_aup")}}
    out["seed_agreement"]["sx"] = seed_agreement(sx, "sx")
    out["seed_agreement"]["cl"] = seed_agreement(cl, "cl")
    for d in sx + cl:
        metric = "ch_aup" if "ch_aup" in d else "aup"
        ov = d.get("_exact", {}).get("ch_aup") if "_exact" in d else None
        out["extremes"][d["name"]] = extremes(d, metric=metric, override=ov)

    (RESULTS / "analysis_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # markdown tables
    lines = ["# Campaign tables", "",
             "## SpectralX", "",
             "| run | fe | P | seed | region AUP | channel AUP | top1 | top3 | patch AUP | coverage |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d in sx:
        lines.append(f"| {d['name']} | {d['fe']} | {d['P']} | {d['seed']} | "
                     f"{d['aup']['mean']:.3f} | {d['ch_aup']['mean']:.3f} | "
                     f"{d['ch_top1']['mean']:.3f} | {d['ch_top3']['mean']:.3f} | "
                     f"{d['pa_aup']['mean']:.3f} | "
                     f"{d.get('coverage', {}).get('mean', float('nan')):.3f} |")
    lines += ["", "## ContraLSP", "",
              "| run | mode | days | region/patch AUP | top3 | channel AUP | top1 | top3 | kept/day | preservation |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d in cl:
        lines.append(f"| {d['name']} | {d['mode']} | {d['days']} | {d['aup']['mean']:.3f} | "
                     f"{d['topk']['mean']:.3f} | {d['ch_aup']['mean']:.3f} | "
                     f"{d['ch_top1']['mean']:.3f} | {d['ch_top3']['mean']:.3f} | "
                     f"{d['kept_per_day']:.1f} | {d['preservation']:.3f} |")
    lines += ["", "## Seed agreement", "", "```json",
              json.dumps(out["seed_agreement"], indent=2), "```"]
    (RESULTS / "analysis_tables.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {RESULTS/'analysis_summary.json'} and analysis_tables.md")
    print(f"sx runs={len(sx)} cl runs={len(cl)}")


if __name__ == "__main__":
    main()
