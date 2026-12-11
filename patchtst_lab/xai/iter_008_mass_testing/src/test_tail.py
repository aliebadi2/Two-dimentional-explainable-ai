"""Verify the fixed gradient path on a 48-day tail grid."""
from __future__ import annotations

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
    keys = np.load(OUT / "keys100.npz", allow_pickle=True)
    ctx = keys["ctx"]
    ad = Adapter(CKPT)
    cl = ContraLSP(ad, {}, channels=TailGrid(ad, 48), score_fn=make_tail_score_fn(ad, 48))
    out = cl.fit(ctx, epochs=200, lr=1e-2, alpha=1.0, beta=1.0, delta=0.5,
                 margin=1.0, hidden=64, mu_init=0.5, nec_weight=1.0,
                 tau_nec=0.5, seed=0, tag=":tail", verbose=False)
    m = out["metrics"]
    g, _ = grade(out["mask"], keys["channel"], keys["patch"], 48)
    print({k: round(v, 5) for k, v in m.items() if isinstance(v, float)})
    print(g)


if __name__ == "__main__":
    main()
