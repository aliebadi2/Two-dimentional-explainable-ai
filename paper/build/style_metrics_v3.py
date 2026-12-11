"""Detector-style metrics for the paper prose."""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "paper_v3.md"
lines = src.read_text(encoding="utf-8").splitlines()

prose = []
in_refs = False
for line in lines:
    s = line.strip()
    if s.startswith("## References"):
        in_refs = True
    if in_refs:
        continue
    if not s or s.startswith("#") or s.startswith("|") or s.startswith("[[FIG") or s == "---" or s.startswith("**Table"):
        continue
    if s.startswith("**Ali Ebadi") or s.startswith("Department of Electrical"):
        continue
    prose.append(s)

text = " ".join(prose)
text = re.sub(r"\b(et al|e\.g|i\.e|vs|Dr|Mr|Ms|No)\.", r"\1<DOT>", text)
sentences = [s.strip().replace("<DOT>", ".") for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
word_re = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
words = word_re.findall(text)
lengths = [len(word_re.findall(s)) for s in sentences]

avg = sum(lengths) / len(lengths)
var = sum((x - avg) ** 2 for x in lengths) / len(lengths)
std = var ** 0.5
very_short = sum(1 for x in lengths if x < 8) / len(lengths)
short = sum(1 for x in lengths if x < 15) / len(lengths)
long = sum(1 for x in lengths if x > 35) / len(lengths)
very_long = sum(1 for x in lengths if x >= 41) / len(lengths)

function_words = set("""the of and to in a is that for it as with be on by this are or from at an not but
have has was were which can will their its we our you they he she his her them these those there here
what who whom whose when where why how all any both each few more most other some such no nor only own
same so than too very just now do does did doing done if then else because while during before after
above below between into through without within along across behind beyond plus except up down out off
over under again further once about against among around as at before behind below beneath beside
besides between beyond but by despite down during except for from in inside into like near of off on
onto out outside over past since through throughout till to toward under underneath until up upon with
within without""".split())
fw = sum(1 for w in words if w.lower() in function_words) / len(words)
mean_word_len = sum(len(w) for w in words) / len(words)

# repeated 3-gram rate
toks = [w.lower() for w in words]
trigrams = list(zip(toks, toks[1:], toks[2:]))
c = Counter(trigrams)
repeated = sum(v - 1 for v in c.values() if v > 1)
tri_rate = repeated / len(trigrams)

tells = ["delve", "crucial", "landscape", "moreover", "furthermore", "additionally",
         "it is worth noting", "it is important to note", "in conclusion", "overall",
         "robust", "seamless", "leverage", "underscore", "pivotal", "notably",
         "comprehensive", "nuanced", "realm", "tapestry", "this is why",
         "this qualification is useful", "the bottleneck must be", "substantive",
         "methodological", "our contributions", "first, second", "not only"]
tl = text.lower()
tell_counts = {t: tl.count(t) for t in tells}
total_tells = sum(tell_counts.values())

print(f"file: {src}")
print(f"sentences: {len(sentences)} words: {len(words)}")
print(f"avg: {avg:.1f}  std: {std:.1f}  uniformity std/avg: {std/avg:.2f}")
print(f"very short <8: {very_short:.1%}  short <15: {short:.1%}")
print(f"long >35: {long:.1%}  very long >=41: {very_long:.1%}")
print(f"function-word rate: {fw:.1%}")
print(f"mean word length: {mean_word_len:.2f}")
print(f"repeated 3-gram rate: {tri_rate:.2%}")
print(f"AI tells: {total_tells}  {({k:v for k,v in tell_counts.items() if v})}")
print("\n>=41-word sentences:")
for s, n in sorted(zip(sentences, lengths), key=lambda x: x[1], reverse=True):
    if n < 41:
        break
    print(f"  {n:3d}  {s[:220]}")
