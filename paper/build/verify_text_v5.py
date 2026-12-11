"""Check v3 manuscript numbers against the verified extract."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXT = (HERE / "paper_v5.md").read_text(encoding="utf-8")
DATA = json.loads((HERE / "results" / "verified_numbers.json").read_text(encoding="utf-8"))


def norm(s: str) -> str:
    return (s.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
             .replace("\u200c", "").lower())


TEXT_N = norm(TEXT)

REQUIRED = [
    # abstract / front matter
    "0.886", "0.378", "0.372", "0.532", "0.256", "0.270",
    "0.332 to 0.696", "0.748", "0.426 to 0.798", "0.809",
    "0.745", "237", "578", "17 times", "42 times", "0.0014",
    "692,669", "5,099", "4,064", "51.2%",
    # components
    "0.267 (sum) / **0.378** (max)", "AUP@5 0.694",
    "95.7% of days above its permutation null", "jaccard of 0.997",
    "0.404", "22.7% of days",
    # fusion and grid
    "0.525 [0.469, 0.578]", "0.618 [0.565, 0.671]",
    "0.696 [0.643, 0.745]", "0.748 [0.699, 0.795]",
    "0.267 [0.217, 0.317]", "0.220 [0.177, 0.267]", "0.205 [0.161, 0.252]",
    "+0.363", "+0.311", "+0.419", "+0.416", "+0.360", "+0.472",
    "-0.112", "-0.165", "-0.056", "+0.429", "+0.376", "+0.484",
    "+0.528", "+0.584",
    # setup / other
    "13,793", "every 48-day input window begins after the model",
    "0.523, 0.418, 0.300, and 0.252", "188 basis points", "61.7", "0.857",
    "5% channel weight in a weighted product", "weighted geometric rank product",
]

FORBIDDEN = [
    "eleven joint", "0.28-0.38", "+0.365", "+0.470", "0.8863",
    "near chance", "2026 holdout", "ends before the model",
    "5% injection", "structural ceiling", "figure 3 sweeps",
    "0.857 of the days", "raastgoo", "oracle bound", "mostly noise",
]

fail = 0
print("required strings:")
for s in REQUIRED:
    ok = norm(s) in TEXT_N
    fail += 0 if ok else 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {s[:80]}")

print("\nforbidden strings:")
for s in FORBIDDEN:
    ok = norm(s) not in TEXT_N
    fail += 0 if ok else 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {s}")

contrast = DATA["contrasts"]["sep(5,1) - baseline"]["all"]
lo, hi = contrast[1], contrast[2]
print(f"\npaired gain from JSON: {contrast[0]:+.4f} [{lo:+.4f}, {hi:+.4f}]")
for formula in (f"+{contrast[0]:.3f}", f"+{lo:.3f}", f"+{hi:.3f}"):
    ok = formula in TEXT_N
    fail += 0 if ok else 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {formula}")

print(f"\nresult: {'PASS' if fail == 0 else 'FAIL'} ({fail} failures)")
sys.exit(0 if fail == 0 else 1)
