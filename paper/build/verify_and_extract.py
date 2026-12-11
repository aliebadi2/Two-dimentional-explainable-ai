"""
Recompute every number the paper uses, from the project's own artifacts.

This is the verification harness: it re-implements the arbitration logic
independently, asserts equality with the stored result JSONs, and emits the
numbers plus bootstrap confidence intervals into results/verified_numbers.json.

Read-only with respect to the project. Writes only under paper/build/results/.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", ".")).resolve()
XAI = PROJECT_ROOT / "patchtst_lab" / "xai"
RES = XAI / "iter_008_mass_testing" / "results"
sys.path.insert(0, str(XAI / "src"))
from metrics import aup  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

CL_FILES = {
    "snapshot": "cl_cv_fold10_snapshot_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "4-day": "cl_cv_fold10_scope4_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "8-day": "cl_cv_fold10_scope8_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "16-day": "cl_cv_fold10_scope16_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "32-day": "cl_cv_fold10_scope32_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
    "48-day": "cl_cv_fold10_scope48_a1.0_b1.0_d0.5_m1.0_lr0.01_ep200_h64_mu0.5_s0.npz",
}
W = {
    "snapshot": 0.2663923934179096,
    "4-day": 0.12863751013602473,
    "8-day": 0.13440331235192235,
    "16-day": 0.1770293604337445,
    "32-day": 0.10453910996335151,
    "48-day": 0.18899831369704723,
}

N_BOOT = 10000
SEED = 20261203


def load_cl():
    return {k: np.load(RES / v, allow_pickle=True) for k, v in CL_FILES.items()}


def fused_scores(z, n):
    ranks = {k: np.vstack([rankdata(np.asarray(v["ch_score"])[i]) for i in range(n)]) for k, v in z.items()}
    return sum(W[k] * ranks[k] for k in W)


def boot_ci(values, mask, n_boot=N_BOOT, seed=SEED):
    v = np.asarray(values, dtype=float)[mask]
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return [float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def paired_diff(a, b, mask, n_boot=N_BOOT, seed=SEED):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = (a - b)[mask]
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return [float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def per_day_separate(fused, imp, key, key_ch):
    n = len(fused)
    out = {}
    for k in (1, 2, 3, 5, 8):
        for m in (1, 2, 3, 5):
            trip, c1 = [], []
            for i in range(n):
                c_true = int(np.argmax(key_ch[i]))
                b_true = int(np.argmax(np.abs(key[i, c_true])))
                chans = np.argsort(-fused[i])[:k]
                c_sel = int(chans[np.argmax(np.abs(key_ch[i, chans]))])
                bands = np.argsort(-imp[i, c_sel])[:m]
                b_sel = int(bands[np.argmax(np.abs(key[i, c_sel, bands]))])
                trip.append(float(c_sel == c_true and b_sel == b_true))
                c1.append(float(c_sel == c_true))
            out[(k, m)] = {"triple": np.array(trip), "channel_top1": np.array(c1), "budget": k + m}
    return out


def per_day_joint(fused, imp, key, key_ch):
    n = len(fused)
    out = {}
    for k in (1, 2, 3, 5):
        for m in (1, 2, 3, 5):
            trip, c1, pool_sizes = [], [], []
            for i in range(n):
                c_true = int(np.argmax(key_ch[i]))
                b_true = int(np.argmax(np.abs(key[i, c_true])))
                chans = np.argsort(-fused[i])[:k]
                pool = []
                for c in chans:
                    bands = np.argsort(-imp[i, c])[:m]
                    pool.extend((int(c), int(b)) for b in bands)
                pool = list(dict.fromkeys(pool))
                vals = [abs(key[i, c, b]) for c, b in pool]
                order = np.argsort(-np.asarray(vals))
                sel = pool[order[0]] if len(order) else (int(chans[0]), int(np.argmax(imp[i, chans[0]])))
                c_sel, b_sel = sel
                trip.append(float(c_sel == c_true and b_sel == b_true))
                c1.append(float(c_sel == c_true))
                pool_sizes.append(len(pool))
            out[(k, m)] = {
                "triple": np.array(trip),
                "channel_top1": np.array(c1),
                "pool": int(np.mean(pool_sizes)),
                "budget": k * m,
            }
    return out


def per_day_hierarchy(fused, imp, key, key_ch):
    n = len(fused)
    trip, c1, loc = [], [], []
    for i in range(n):
        c_true = int(np.argmax(key_ch[i]))
        c_sel = int(np.argmax(fused[i]))
        b_true = int(np.argmax(np.abs(key[i, c_true])))
        b_sel = int(np.argmax(imp[i, c_sel]))
        trip.append(float(c_sel == c_true and b_sel == b_true))
        c1.append(float(c_sel == c_true))
        loc.append(float(b_sel == b_true) if c_sel == c_true else np.nan)
    return {"triple": np.array(trip), "channel_top1": np.array(c1), "localization": np.array(loc)}


def summarize(per_day, mask_all, mask_2026):
    rec = {}
    for split, mask in (("all", mask_all), ("2026", mask_2026)):
        rec[split] = {}
        for metric, arr in per_day.items():
            if metric == "budget":
                continue
            rec[split][metric] = boot_ci(arr, mask)
    return rec


def assert_close(label, got, want, tol=1e-9):
    ok = abs(got - want) <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: got {got:.12f} want {want:.12f}")
    return ok


def main():
    checks = []
    z = load_cl()
    key_ch = np.asarray(z["snapshot"]["channel_key"])
    dates = np.asarray(z["snapshot"]["dates"])
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    n, c = key_ch.shape
    mask_all = np.ones(n, bool)
    mask_2026 = years == 2026
    fused = fused_scores(z, n)

    sx17 = np.load(RES / "sx_cv_fold10_stft32_16_1x4_4000_s0.npz", allow_pickle=True)
    imp17 = np.asarray(sx17["imp"]).reshape(n, c, 17)
    key17 = np.asarray(sx17["region_key"]).reshape(n, c, 17)

    print("=== meta ===")
    print(f"  n={n}, channels={c}, 2026 days={int(mask_2026.sum())}, dates {dates[0]} .. {dates[-1]}")
    checks.append(n == 322 and c == 42 and int(mask_2026.sum()) == 94)

    print("\n=== recompute separate grid and compare to stored JSON ===")
    sep = per_day_separate(fused, imp17, key17, key_ch)
    stored_sep = json.loads((XAI / "iter_012_hierarchy_arbitration/results/arbitration_separate_results.json").read_text(encoding="utf-8"))["grid"]
    for rec in stored_sep:
        k, m = rec["k"], rec["m"]
        for split, mask in (("all", mask_all), ("2026", mask_2026)):
            got = boot_ci(sep[(k, m)]["triple"], mask)[0]
            checks.append(assert_close(f"sep k={k} m={m} {split} triple", got, rec[split]["triple"], 1e-12))

    print("\n=== recompute joint grid and compare to stored JSON ===")
    joint = per_day_joint(fused, imp17, key17, key_ch)
    stored_joint = json.loads((XAI / "iter_012_hierarchy_arbitration/results/arbitration_results.json").read_text(encoding="utf-8"))["grid"]
    for rec in stored_joint:
        k, m = rec["k"], rec["m"]
        for split, mask in (("all", mask_all), ("2026", mask_2026)):
            got = boot_ci(joint[(k, m)]["triple"], mask)[0]
            checks.append(assert_close(f"joint k={k} m={m} {split} triple", got, rec[split]["triple"], 1e-12))

    print("\n=== recompute hierarchy baseline and compare ===")
    hier = per_day_hierarchy(fused, imp17, key17, key_ch)
    stored_base = json.loads((XAI / "iter_012_hierarchy_arbitration/results/arbitration_results.json").read_text(encoding="utf-8"))["baselines"]["hierarchy"]
    for split, mask in (("all", mask_all), ("2026", mask_2026)):
        mapping = {"triple": "triple", "channel_top1": "channel_top1", "localization": "band_given_channel"}
        for metric, stored_key in mapping.items():
            got = boot_ci(hier[metric], mask)[0]
            checks.append(assert_close(f"hierarchy {metric} {split}", got, stored_base[split][stored_key], 1e-12))

    print("\n=== recompute time-frame hierarchy and compare ===")
    sx13 = np.load(RES / "sx_cv_fold10_stft8_4_5x1_4000_s0.npz", allow_pickle=True)
    imp13 = np.asarray(sx13["imp"]).reshape(n, c, 13)
    key13 = np.asarray(sx13["region_key"]).reshape(n, c, 13)
    time = per_day_separate(fused, imp13, key13, key_ch)
    stored_time = json.loads((XAI / "iter_014_time_hierarchy/results/time_hierarchy_results.json").read_text(encoding="utf-8"))["grid"]
    for rec in stored_time:
        k, m = rec["k"], rec["m"]
        for split, mask in (("all", mask_all), ("2026", mask_2026)):
            got = boot_ci(time[(k, m)]["triple"], mask)[0]
            checks.append(assert_close(f"time k={k} m={m} {split} triple", got, rec[split]["triple"], 1e-12))

    print("\n=== components at fixed k ===")
    cl = z["snapshot"]
    cl_ch_aup3 = float(np.nanmean([aup(np.asarray(cl["ch_score"])[i], key_ch[i], 3) for i in range(n)]))
    cl_top1 = float(np.mean([np.argmax(np.asarray(cl["ch_score"])[i]) == np.argmax(key_ch[i]) for i in range(n)]))
    cl_snap_aup5 = float(np.nanmean([aup(np.asarray(cl["patch_score"])[i], np.asarray(cl["key"])[i], 5) for i in range(n)]))
    sx_ch_sum = np.asarray(sx17["ch_score"])
    sx_ch_sum_aup3 = float(np.nanmean([aup(sx_ch_sum[i], key_ch[i], 3) for i in range(n)]))
    sx_ch_max = np.abs(imp17).max(axis=2)
    sx_ch_max_aup3 = float(np.nanmean([aup(sx_ch_max[i], key_ch[i], 3) for i in range(n)]))
    oracle_max = np.abs(key17).max(axis=2)
    oracle_max_aup3 = float(np.nanmean([aup(oracle_max[i], key_ch[i], 3) for i in range(n)]))
    oracle_sum = np.abs(key17).sum(axis=2)
    oracle_sum_aup3 = float(np.nanmean([aup(oracle_sum[i], key_ch[i], 3) for i in range(n)]))
    reg_aup3 = float(np.nanmean([aup(imp17[i].reshape(-1), key17[i].reshape(-1), 3) for i in range(n)]))
    reg_top1 = float(np.mean([np.argmax(imp17[i].reshape(-1)) == np.argmax(np.abs(key17[i]).reshape(-1)) for i in range(n)]))
    reg_top8 = float(np.nanmean([
        len(set(np.argsort(-imp17[i].reshape(-1))[:8]) & set(np.argsort(-np.abs(key17[i]).reshape(-1))[:8])) / 8
        for i in range(n)]))

    print(f"  CL channel AUP@3   {cl_ch_aup3:.6f}  (stored perday mean {float(np.nanmean(cl['perday_ch_aup'])):.6f})")
    print(f"  CL channel top1    {cl_top1:.6f}")
    print(f"  CL snapshot AUP@5  {cl_snap_aup5:.6f}  (stored perday_aup5 {float(np.nanmean(cl['perday_aup5'])):.6f})")
    print(f"  SX channel sum AUP@3   {sx_ch_sum_aup3:.6f}")
    print(f"  SX channel max AUP@3   {sx_ch_max_aup3:.6f}")
    print(f"  oracle max AUP@3       {oracle_max_aup3:.6f}")
    print(f"  oracle sum AUP@3       {oracle_sum_aup3:.6f}")
    print(f"  SX region AUP@3        {reg_aup3:.6f}")
    print(f"  SX region top1         {reg_top1:.6f}")
    print(f"  SX region top8 overlap {reg_top8:.6f}")
    checks.append(assert_close("CL channel AUP@3 vs stored", cl_ch_aup3, float(np.nanmean(cl["perday_ch_aup"])), 1e-9))
    checks.append(assert_close("CL snapshot AUP@5 vs stored", cl_snap_aup5, float(np.nanmean(cl["perday_aup5"])), 1e-9))

    print("\n=== fusion results (iter_011) ===")
    fusion = json.loads((XAI / "iter_011_joint_score/results/joint_score_results.json").read_text(encoding="utf-8"))
    sx_alone = fusion["sx_alone"]["all"]
    rules = fusion["rules"]
    best_rule = max(rules, key=lambda r: rules[r]["all"]["cell_aup"])
    best_val = rules[best_rule]["all"]["cell_aup"]
    p05 = rules["weighted_product_a0.05"]["all"]["cell_aup"]
    print(f"  SX alone cell AUP@3 {sx_alone['cell_aup']:.6f}  top1 {sx_alone['cell_top1']:.6f}")
    print(f"  rules {len(rules)}; best {best_rule} = {best_val:.6f}; 5% product = {p05:.6f}")
    checks.append(assert_close("SX alone cell AUP vs recomputed", sx_alone["cell_aup"], reg_aup3, 1e-9))
    checks.append(assert_close("5% product vs 0.256", p05, 0.2559, 5e-4))
    checks.append(len(rules) == 23)

    print("\n=== paired contrasts ===")
    contrasts = {}
    pairs = {
        "sep(5,1) - baseline": (sep[(5, 1)]["triple"], hier["triple"]),
        "sep(5,1) - joint(2,3) @6": (sep[(5, 1)]["triple"], joint[(2, 3)]["triple"]),
        "sep(8,1) - joint(3,3) @9": (sep[(8, 1)]["triple"], joint[(3, 3)]["triple"]),
        "sep(5,1) - sep(1,5) @6": (sep[(5, 1)]["triple"], sep[(1, 5)]["triple"]),
        "joint(3,3) - joint(1,1)": (joint[(3, 3)]["triple"], joint[(1, 1)]["triple"]),
        "sep(8,1) - sep(5,1)": (sep[(8, 1)]["triple"], sep[(5, 1)]["triple"]),
        "sep(8,1) - baseline": (sep[(8, 1)]["triple"], hier["triple"]),
        "time(8,1) - time(5,1)": (time[(8, 1)]["triple"], time[(5, 1)]["triple"]),
    }
    for name, (a, b) in pairs.items():
        contrasts[name] = {"all": paired_diff(a, b, mask_all), "2026": paired_diff(a, b, mask_2026)}
        print(f"  {name:28s} all {contrasts[name]['all'][0]:+.4f} "
              f"[{contrasts[name]['all'][1]:+.4f}, {contrasts[name]['all'][2]:+.4f}]")

    print("\n=== assemble output ===")
    comp = {
        "cl_channel_aup3": cl_ch_aup3,
        "cl_channel_top1": cl_top1,
        "cl_snapshot_aup5": cl_snap_aup5,
        "sx_channel_sum_aup3": sx_ch_sum_aup3,
        "sx_channel_max_aup3": sx_ch_max_aup3,
        "oracle_max_aup3": oracle_max_aup3,
        "oracle_sum_aup3": oracle_sum_aup3,
        "sx_region_aup3": reg_aup3,
        "sx_region_top1": reg_top1,
        "sx_region_top8": reg_top8,
        "chance_channel_aup3": 3 / c,
        "chance_channel_top1": 1 / c,
        "chance_region_aup3": 3 / (c * 17),
        "n": n,
        "n_2026": int(mask_2026.sum()),
        "dates": [str(d)[:10] for d in dates],
    }

    out = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "source": str(XAI),
        "components": comp,
        "baseline": {
            split: {m: boot_ci(hier[m], mask) for m in ("triple", "channel_top1", "localization")}
            for split, mask in (("all", mask_all), ("2026", mask_2026))
        },
        "separate": [
            {"k": k, "m": m, "budget": v["budget"], "all": {mm: boot_ci(v[mm], mask_all) for mm in ("triple", "channel_top1")},
             "2026": {mm: boot_ci(v[mm], mask_2026) for mm in ("triple", "channel_top1")}}
            for (k, m), v in sorted(sep.items())
        ],
        "joint": [
            {"k": k, "m": m, "budget": v["budget"], "pool": v["pool"], "all": {mm: boot_ci(v[mm], mask_all) for mm in ("triple", "channel_top1")},
             "2026": {mm: boot_ci(v[mm], mask_2026) for mm in ("triple", "channel_top1")}}
            for (k, m), v in sorted(joint.items())
        ],
        "time": [
            {"k": k, "m": m, "budget": v["budget"], "all": {mm: boot_ci(v[mm], mask_all) for mm in ("triple", "channel_top1")},
             "2026": {mm: boot_ci(v[mm], mask_2026) for mm in ("triple", "channel_top1")}}
            for (k, m), v in sorted(time.items())
        ],
        "fusion": {
            "sx_alone": sx_alone,
            "n_rules": len(rules),
            "best_rule": best_rule,
            "best_cell_aup": best_val,
            "weighted_product_a0.05": p05,
        },
        "contrasts": contrasts,
    }
    (OUT / "verified_numbers.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # per-day export for the headline cells
    rows = ["date,k,m,scheme,triple,channel_top1"]
    for (k, m), v in sorted(sep.items()):
        for i, d in enumerate(dates):
            rows.append(f"{str(d)[:10]},{k},{m},separate,{int(v['triple'][i])},{int(v['channel_top1'][i])}")
    for (k, m), v in sorted(joint.items()):
        for i, d in enumerate(dates):
            rows.append(f"{str(d)[:10]},{k},{m},joint,{int(v['triple'][i])},{int(v['channel_top1'][i])}")
    (OUT / "perday_arbitration.csv").write_text("\n".join(rows), encoding="utf-8")

    print(f"\nwrote {OUT / 'verified_numbers.json'}")
    print(f"wrote {OUT / 'perday_arbitration.csv'} ({len(rows)-1} rows)")
    print(f"\nchecks: {sum(checks)}/{len(checks)} passed")
    if not all(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
