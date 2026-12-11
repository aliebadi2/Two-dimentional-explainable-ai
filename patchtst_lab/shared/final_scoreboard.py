"""Print the final scoreboard from saved result directories."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
I1 = ROOT / "iter_001_crosshead" / "results"
I3 = ROOT / "iter_003_controls" / "results"

def r(path):
    p = Path(path) / "summary.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return d["splits"][0]

print("PATCHTST FIXED30")
for tag in ["fixed30_2023", "fixed30_2024", "fixed30_2025", "fixed30_2026", "fixed30_fold10"]:
    s = r(I1 / tag)
    if s:
        print(f"  {s['split']:<12} {s['model']['r']:+.4f}  dir={s['model']['dir']:.3f}")

print("\nBREADTH ONLY")
for tag in ["breadth_2023", "ablate_cross_2024", "breadth_2025", "breadth_2026", "ablate_cross_fold10"]:
    s = r(I1 / tag)
    if s:
        print(f"  {s['split']:<12} {s['model']['r']:+.4f}")

print("\nTIMESTEP FIXED30")
for tag in ["tsf30_2023", "tsf30_2024", "tsf30_2025", "tsf30_2026", "tsf30_fold10"]:
    s = r(I3 / tag)
    if s:
        print(f"  {s['split']:<12} {s['model']['r']:+.4f}")

print("\nLAGGED SENTIMENT")
for tag in ["lag2023", "lag2024", "lagfold10"]:
    s = r(I1 / tag)
    if s:
        print(f"  {s['split']:<12} {s['model']['r']:+.4f}")

print("\nABLATIONS 2024 / fold10")
for tag in ["ablate_old23_2024", "ablate_old23_fold10", "ablate_index_2024", "ablate_index_fold10"]:
    s = r(I1 / tag)
    if s:
        print(f"  {tag:<24} {s['model']['r']:+.4f}")
