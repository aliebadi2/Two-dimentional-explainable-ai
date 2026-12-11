# Third-party notices

This release contains independent research code that ports ideas from the following papers. It does not vendor the upstream repositories.

- **SpectralX** — Chung, Jo, Kwon, and Choi, “Time is not enough: Time-frequency based explanation for time-series black-box models,” CIKM 2024. DOI: 10.1145/3627673.3679844.
- **ContraLSP** — Liu et al., “Explaining time series via contrastive and locally sparse perturbations,” ICLR 2024. arXiv:2401.08552.
- **PatchTST** — Nie, Nguyen, Sinthong, and Kalagnanam, “A time series is worth 64 words: Long-term forecasting with transformers,” ICLR 2023.

The ports in `patchtst_lab/xai/src/spectralx.py` and `contralsp.py` are adapted to this project's 42-channel forecaster. Use the original papers and repositories for the authors' reference implementations and their license terms.

Runtime dependencies are installed separately via `requirements.txt`; each retains its own license. The Word/PDF export path uses Microsoft Word through COM and is optional.
