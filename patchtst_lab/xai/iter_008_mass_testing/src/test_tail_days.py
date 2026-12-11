"""Confirm a ContraLSP tail scope on the full 322-day set."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter import Adapter
from contralsp import ContraLSP
from run_contralsp_sweep import TailGrid, make_tail_score_fn, grade

OUT = Path(__file__).resolve().parents[1] / "results"
CKPT = ROOT / "artifacts" / "cv_fold10.pt"


def main():
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    alpha = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    keys = np.load(OUT / "keys100.npz", allow_pickle=True)  # ctx is 100; rebuild 322
    ad = Adapter(CKPT)
    rng = np.random.default_rng(seed)
    # use the full 322-day test set, fixed order
    ctx = np.asarray(ad.test_idx, dtype=int)
    ch_key = None
    # keys are cached for 100 days only; compute the needed keys on the fly
    from exact_keys import channel_effects, patch_effects
    ch_key = channel_effects(ad, ctx)["effect"]
    pa_key = patch_effects(ad, ctx)["effect"]
    print(f"days={len(ctx)} scope={days} seed={seed} alpha={alpha} epochs={epochs}", flush=True)
    cl = ContraLSP(ad, {}, channels=TailGrid(ad, days),
                   score_fn=make_tail_score_fn(ad, days))
    out = cl.fit(ctx, epochs=epochs, lr=1e-2, alpha=alpha, beta=1.0, delta=0.5,
                 margin=1.0, hidden=64, mu_init=0.5, nec_weight=1.0,
                 tau_nec=0.5, seed=seed, tag=f":tail{days}s{seed}", verbose=False)
    m = out["metrics"]
    g, rows = grade(out["mask"], ch_key, pa_key, days)
    rec = {"days": days, "seed": seed, "alpha": alpha, "epochs": epochs,
           "mask_mean": m["mask_mean"], "kept": m["mask_kept_cells_per_day"],
           "preservation": m["preservation_rmse"], "nec": m["necessity_gap"], **g}
    print(json.dumps(rec, indent=2), flush=True)
    (OUT / f"tail_{days}_s{seed}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
