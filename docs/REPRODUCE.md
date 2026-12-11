# Reproduction notes

## 1. Environment

Python 3.11 or 3.12. A CUDA GPU is optional; the verification harness and figure build run on CPU once the artifacts exist.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# POSIX:   source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Private artifacts

Place the excluded data and checkpoints under `PROJECT_ROOT` as described in `docs/DATA.md`. Then set:

```bash
export PROJECT_ROOT=/absolute/path/to/private/workspace
# PowerShell: $env:PROJECT_ROOT = "C:\path\to\private\workspace"
```

The default is the current directory, so running from a workspace that already has the data tree also works.

## 3. Recompute the paper's values

```bash
python paper/build/verify_and_extract.py
```

Expected output ends with:

```text
checks: 114/114 passed
wrote .../paper/build/results/verified_numbers.json
wrote .../paper/build/results/perday_arbitration.csv
```

This is the main evidence harness. It reads the private NPZ/JSON artifacts, recomputes the arbitration grids independently, asserts equality with the stored results, and writes the verified extract and per-day outcomes.

## 4. Rebuild the figures

```bash
python paper/build/make_figures_v5.py
```

Outputs go to `paper/figures_v5/` as PDF and PNG. The script reads `paper/build/results/verified_numbers.json`; run step 3 first.

## 5. Rebuild the manuscript

You need the manuscript source `paper/build/paper_v5.md` (not part of this code-only release) and the figures from step 4.

```bash
export PAPER_MD=paper/build/paper_v5.md
export PAPER_OUT=paper/paper_v5.docx
export PAPER_FIG=paper/figures_v5
python paper/build/build_docx.py

# Windows + Microsoft Word:
powershell -ExecutionPolicy Bypass -File thesis/src/render.ps1 \
  -Docx paper/paper_v5.docx -Pdf paper/paper_v5.pdf
```

The renderer uses Word COM and updates fields/TOC before exporting the PDF.

## 6. Check manuscript numbers

If the manuscript source is present:

```bash
python paper/build/verify_text_v5.py
```

Expected: `result: PASS (0 failures)`.

## 7. Data-build pipeline

The market/news feature build is under `Main model/pipeline/`. The scripts use relative `data/raw` and `data/processed` paths, so run them from the release root with the private raw files in place. The sentiment score file `alpha_all_days.csv` is an input; the external GLM scoring call is not included and no API key is stored here.

## 8. What will not reproduce

- Raw data acquisition depends on provider access and terms.
- The GLM sentiment scoring step is external; the released code consumes its daily output.
- Exact numbers depend on the private checkpoint and explanation artifacts identified by hash in `docs/DATA.md`.
- The Word/PDF export is Windows-specific.

## 9. Sanity checks

```bash
# No data or keys should be present
find . -type f \( -name "*.npz" -o -name "*.pt" -o -name "*.csv" -o -name "*.parquet" -o -name ".env" \)

# Key/secret scan (should print nothing)
grep -RInE "sk-[A-Za-z0-9_-]{20,}|api[_-]?key[[:space:]]*=[[:space:]]*['\"][^'\"]+" .
```
