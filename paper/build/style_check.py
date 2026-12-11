"""Rough human-style check for the paper prose. Not a detector; a mirror."""
from __future__ import annotations

import re
import sys
from pathlib import Path

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "paper_v3.md"
lines = src.read_text(encoding="utf-8").splitlines()

prose = []
in_refs = False
for line in lines:
    s = line.strip()
    if s.startswith("## References"):
        in_refs = True
        continue
    if in_refs:
        continue
    if not s or s.startswith("#") or s.startswith("|") or s.startswith("[[FIG") or s == "---":
        continue
    if s.startswith("**Table"):
        continue
    if s.startswith("**Ali Ebadi") or s.startswith("Department of Electrical"):
        continue
    prose.append(s)

text = " ".join(prose)
# protect common abbreviations before sentence splitting
text = re.sub(r"\b(et al|e\.g|i\.e|vs|Dr|Mr|Ms|No)\.", r"\1<DOT>", text)
sentences = [s.strip().replace("<DOT>", ".") for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
words = re.findall(r"[A-Za-z0-9%×–—/\-]+", text)
lengths = [len(re.findall(r"[A-Za-z0-9%×–—/\-]+", s)) for s in sentences]

avg = sum(lengths) / len(lengths)
var = sum((x - avg) ** 2 for x in lengths) / len(lengths)
std = var ** 0.5
short = sum(1 for x in lengths if x < 15) / len(lengths)
long = sum(1 for x in lengths if x > 35) / len(lengths)

function_words = set("the of and to in a is that for it as with be on by this are or from at an not but have has was were which can will their its we our".split())
fw = sum(1 for w in words if w.lower() in function_words) / len(words)

tells = ["delve", "crucial", "landscape", "moreover", "furthermore", "additionally",
         "it is important to note", "in conclusion", "overall", "robust", "seamless",
         "leverage", "underscore", "pivotal", "notably", "comprehensive"]
text_l = text.lower()
tell_counts = {t: text_l.count(t) for t in tells}
total_tells = sum(tell_counts.values())

print(f"file: {src}")
print(f"sentences: {len(sentences)}  words: {len(words)}")
print(f"avg sentence length: {avg:.1f}")
print(f"std: {std:.1f}")
print(f"short (<15): {short:.1%}  long (>35): {long:.1%}")
print(f"function-word rate: {fw:.1%}")
print(f"AI tells: {total_tells}  {({k:v for k,v in tell_counts.items() if v})}")
print("\nlongest sentences:")
for s, n in sorted(zip(sentences, lengths), key=lambda x: x[1], reverse=True)[:8]:
    print(f"  {n:3d}  {s[:180]}")
