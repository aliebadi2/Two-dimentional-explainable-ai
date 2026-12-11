# complete commit

Code snapshot for the paper *Two-Dimensional Explanations for Financial Time-Series Forecasters*.

This is research code, not a package. No data, checkpoints, figures, or API keys are included. The private files stay private; `docs/DATA.md` shows where they belong.

## Run

```bash
python -m venv .venv
pip install -r requirements.txt
export PROJECT_ROOT=/path/to/private/workspace

python paper/build/verify_and_extract.py   # expect: checks: 114/114 passed
python paper/build/make_figures_v5.py
```

The first script needs the private artifacts described in `docs/DATA.md`. The second writes the five figures to `paper/figures_v5/`.

## Layout

- `patchtst_lab/xai/src/` — exact keys and the two explainer ports
- `patchtst_lab/xai/iter_*/src/` — fusion, arbitration, and card code
- `Main model/pipeline/` — market and news data build
- `paper/build/` — verification, figures, DOCX build

More detail is in `docs/CODE_MAP.md`, `docs/DATA.md`, and `docs/REPRODUCE.md`.

The license is not finalized yet. See `LICENSE`.
