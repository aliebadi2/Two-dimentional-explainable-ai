"""Test-set quality of each checkpoint used in the explanation-transfer study."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_lib import RESULTS, ckpt_path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from adapter import Adapter  # noqa: E402


def main():
    out = {}
    for tag in ("cv_fold10", "cv_s1", "cv_s2", "cv_s3", "final_all", "all_s1"):
        p = ckpt_path(tag)
        if not p.exists():
            print("missing", tag)
            continue
        ad = Adapter(p)
        idx = np.asarray(ad.test_idx, dtype=int)
        pred = ad.score(ad.cont[idx], ad.disc[idx], idx)
        y = ad.target[idx]
        out[tag] = {
            "n": int(len(idx)),
            "r": float(pearsonr(pred, y).statistic),
            "direction": float(np.mean(np.sign(pred) == np.sign(y))),
            "rmse_bp": float(np.sqrt(np.mean((pred - y) ** 2)) * 1e4),
            "pred_sd_bp": float(np.std(pred) * 1e4),
            "y_sd_bp": float(np.std(y) * 1e4),
            "note": str(ad.ckpt.get("note", "")),
        }
        print(tag, {k: round(v, 4) if isinstance(v, float) else v
                    for k, v in out[tag].items() if k != "note"})
    (RESULTS / "checkpoint_quality.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
