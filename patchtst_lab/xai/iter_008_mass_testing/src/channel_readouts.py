"""Channel readout comparison: sum / max / top-3 over region importance."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_lib import RESULTS  # noqa: E402
from metrics import aup, topk_overlap  # noqa: E402


def main():
    out = {}
    for p in sorted(glob.glob(str(RESULTS / "sx_*.npz"))):
        z = np.load(p, allow_pickle=True)
        imp = z["imp"]
        key = z["channel_key"]
        C = key.shape[1]
        rows = {"sum": [], "max": [], "top3": []}
        for i in range(len(imp)):
            r = imp[i].reshape(C, -1)
            for name, sc in (("sum", r.sum(1)), ("max", r.max(1)),
                             ("top3", np.sort(r, 1)[:, -3:].mean(1))):
                rows[name].append({
                    "aup": aup(sc, key[i], top_k=3),
                    "top1": float(np.argmax(sc) == np.argmax(key[i])),
                    "top3": topk_overlap(sc, key[i], k=3)})
        out[Path(p).stem] = {
            name: {m: float(np.nanmean([x[m] for x in vals])) for m in vals[0]}
            for name, vals in rows.items()}
    (RESULTS / "channel_readouts.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k, v in out.items():
        print(k, {m: {x: round(y, 3) for x, y in d.items()} for m, d in v.items()})


if __name__ == "__main__":
    main()
