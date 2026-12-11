# Sanitization record

This directory is a copy. The original project tree was not modified.

## Removed

- Raw and derived data: market series, news text, `alpha_all_days.csv`, parquet/CSV files.
- Result artifacts: NPZ keys, JSON extracts, per-day arbitration CSV, figures.
- Model artifacts: `.pt` checkpoints.
- Manuscript and report files: DOCX, PDF, Markdown drafts, reports.
- Environments and caches: `.venv`, `venv310`, `__pycache__`, compiled files.
- Secrets: `.env` files, API keys, tokens, credentials.

## Sanitized in copied code

- `paper/build/verify_and_extract.py` now resolves the private workspace through `PROJECT_ROOT` instead of a hard-coded user path.
- Absolute `C:\Users\Ali\...` paths were removed from the copied code. A post-copy scan found none.
- A post-copy scan for key/token assignments and Bearer strings found none.
- No API keys are required to import or inspect the code. The external sentiment-scoring call is not included.

## Preserved deliberately

- Relative data paths such as `data/raw`, `data/processed`, `artifacts/`, and `results/`. These are the expected locations for private artifacts.
- Method and experiment code, including unused variants that were part of the research record.
- Reference to the external score file `alpha_all_days.csv`; the file itself is not included.
- Word COM export via `thesis/src/render.ps1`; it is Windows-specific and requires Microsoft Word.

## Not a turnkey product

The scripts are research code. They assume the private artifact layout in `docs/DATA.md`; they are not a packaged service. Read the script header before running a campaign.
