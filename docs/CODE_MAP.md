# Code map — paper claim to implementation

All paths are relative to the release root.

## Measurement and keys

| Paper element | Code |
|---|---|
| Frozen PatchTST subject, 13,793 parameters | `patchtst_lab/xai/src/model.py`, `adapter.py`, `fit_fold10.py`, `train.py` |
| Exact channel keys | `patchtst_lab/xai/src/exact_keys.py` (`channel_effects`) |
| Exact patch keys | `exact_keys.py` (`patch_effects`) |
| Exact snapshot / last-patch keys | `exact_keys.py` (`snapshot_effects`, `last_patch_effects`) |
| Exact time–frequency region keys | `exact_keys.py` (`region_effects`) |
| AUP, top-k overlap, permutation null, oracle aggregation | `patchtst_lab/xai/src/metrics.py` |
| Mass-testing campaign and key caches | `patchtst_lab/xai/iter_008_mass_testing/src/build_keys*.py`, `run_*.py` |

## Explainer ports

| Paper element | Code |
|---|---|
| SpectralX region map, STFT/ISTFT, RBP, FIA | `patchtst_lab/xai/src/spectralx.py`, `dense_fia.py` |
| ContraLSP counterfactual mask, gates, preservation/contrastive losses | `patchtst_lab/xai/src/contralsp.py`, `staged.py` |
| Channel marginal from the ContraLSP mask | `contralsp.py` and the campaign runners |
| Placebo and seed checks | `iter_008_mass_testing/src/analyze_placebo.py`, `analyze_runs.py` |

## Fusion and negative ledger

| Paper element | Code |
|---|---|
| Weight sweep on the region map | `iter_009_fusion/src/run_fusion_analysis.py` |
| Channel score mixture | `iter_009_fusion/src/run_fusion_analysis.py`, `run_selector_sweep.py` |
| 23 joint cell rules | `iter_011_joint_score/src/run_joint_score.py` |
| Supervised stacking | `iter_010_stack_selector/src/run_stack.py`, `run_stack_ablation.py` |
| Confidence router | `iter_013_adaptive_budget/src/run_router.py`, `run_rule_router.py` |
| Temporal smoothing | `iter_016_temporal_smoothing/src/run_smoothing.py` |

## Hierarchy and arbitration

| Paper element | Code |
|---|---|
| Separate vs joint arbitration grid | `iter_012_hierarchy_arbitration/src/run_arbitration.py` |
| Budget curves and per-day outcomes | `iter_012_hierarchy_arbitration/src/run_arbitration.py` |
| Time-frame transfer | `iter_014_time_hierarchy/src/run_time_hierarchy.py` |
| Region-arbitration check | `iter_015_region_arbitration/src/run_region_arbitration.py` |
| Paired contrasts and bootstrap intervals | `paper/build/verify_and_extract.py` |

## Card and fallback

| Paper element | Code |
|---|---|
| Deterministic card, vocabulary, templates | `iter_017_translator/src/translate.py`, `vocabulary.py` |
| Card v2 calibration and band wording | `iter_018_translator_v2/src/translate_v2.py`, `vocabulary.py` |
| Card v3 verification | `iter_020_card_v3/src/translate_v3.py`, `verify_v3.py` |
| Fallback views and counterfactual checks | `iter_021_fallback_views/src/translate_v4.py`, `iter_017_translator/src/check_counterfactual.py` |

## Data and sentiment

| Paper element | Code |
|---|---|
| Market/index/stock fetch | `Main model/pipeline/fetch/` |
| Feature build from price, breadth, index, sentiment | `Main model/pipeline/features/build_features.py` |
| Narrative feature extraction / embeddings | `Main model/pipeline/features/extract_narrative.py`, `embed_narrative.py` |
| Dataset build and validation | `patchtst_lab/shared/build_dataset*.py`, `validate_dataset.py` |
| Linear screens / scoreboard | `patchtst_lab/shared/linear_screen*.py`, `final_scoreboard.py` |

The external GLM sentiment scoring call is not included as code; the project consumed the resulting daily score file. The feature-build code reads that file, and the audit numbers are reported in the paper. Do not add a key to this repository.

## Paper build and verification

| Paper element | Code |
|---|---|
| Recompute 114 values, CIs, paired contrasts | `paper/build/verify_and_extract.py` |
| Check manuscript numbers against the extract | `paper/build/verify_text_v5.py` |
| Five figures | `paper/build/make_figures_v5.py` |
| DOCX layout | `paper/build/build_docx.py` |
| Word/PDF export | `thesis/src/render.ps1` |
| Style metrics | `paper/build/style_metrics_v3.py`, `style_check.py` |

## Reproducibility boundary

The code is the research implementation, not a turnkey product. It expects the private artifact layout documented in `docs/DATA.md`. The raw news corpus and restricted market series are not redistributable; see the paper's data statement.
