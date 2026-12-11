# Data layout and availability

No data are included in this code release. The scripts expect the private artifacts at the original relative paths under `PROJECT_ROOT`.

## What the paper used

- TSETMC: official index closes, 455-stock panel, 52 local indices.
- TGJU: semi-official USD, coin, and gold series.
- Donya-e-Eqtesad: Persian news archive (raw text not redistributable).
- Yahoo Finance: Brent and gold comparison series.
- Derived daily score file: `alpha_all_days.csv` (sentiment score, narrative, token counts).

The paper's data statement is the authority on what can be shared. Derived features, sentiment scores, exact keys, and result files may be shareable subject to provider terms; raw news and restricted source series are not.

## Expected private layout

Set `PROJECT_ROOT` to a workspace with this shape:

```text
$PROJECT_ROOT/
├── patchtst_lab/
│   └── xai/
│       ├── artifacts/
│       │   └── cv_fold10.pt
│       ├── iter_008_mass_testing/
│       │   └── results/
│       │       ├── cl_cv_fold10_*.npz
│       │       ├── sx_cv_fold10_*.npz
│       │       └── ...
│       ├── iter_011_joint_score/
│       │   └── results/
│       │       └── joint_score_results.json
│       ├── iter_012_hierarchy_arbitration/
│       │   └── results/
│       │       ├── arbitration_results.json
│       │       └── arbitration_separate_results.json
│       └── iter_014_time_hierarchy/
│           └── results/
│               └── time_hierarchy_results.json
├── Main model/
│   └── data/
│       └── raw/
│           ├── alpha_all_days.csv
│           ├── idx_manifest.csv
│           ├── idx_*.csv
│           └── ...
└── data/
    ├── raw/
    └── processed/
```

The exact filenames expected by the verification harness are in `paper/build/verify_and_extract.py` (`CL_FILES` and the `sx_*` / JSON paths).

## Hashes

From Supplement S1:

- Checkpoint SHA-256: `484C38B567CA762664C60034FA158AF7E5036D713F39F4B646B4F32FBBA11321`
- Dataset SHA-256 (v1): `55F2BF7BC9DCAA87CF0BFF97F329DB3A8B68CC82AAE55A974EBBD4136B99DC84`

These identify the private artifacts; they are not included here.

## What not to commit

Do not add raw news, market files, checkpoints, NPZ/CSV/parquet outputs, figures, DOCX/PDF builds, `.env` files, or API keys to the release. The `.gitignore` excludes them.
