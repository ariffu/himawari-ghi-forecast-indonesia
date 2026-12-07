# Changelog

## v0.2.0 — 2026-12-07

**Accompanies manuscript version 6a**, *Improved Hour-Ahead Solar Irradiance Forecasts at Six Indonesian Stations Based on Himawari-8/9 Cloud Retrievals*. Database version 6.10 is unchanged, and all code and results of v0.1.0 are retained. `Manuskrip_versi6a/README.md` maps every number that is new or corrected in version 6a to its script and result file.

**Correction: walk-forward test (Table S12).** The six-station walk-forward runs behind manuscript version 6 were not part of v0.1.0. They split the daytime record into blocks by origin count, so the last five training origins before each test block had target hours that overlapped the first forecasts of that block; the three-architecture comparison had the same overlap at its internal training–validation boundary. `a6_walkforward_6situs.py` and `a7_walkforward_arsitektur.py` now use an earlier origin only if its target hour has ended when the first forecast of the following block or part is issued. With this rule CLP raised R² in all 30 station-folds, by +0.0066 to +0.0459, and exceeded the spread of LightGBM, CatBoost and LSTM in 26 of them (29 in the uncorrected runs).

**Correction: Table 3.** The skill score against the CP reference is computed from full-precision RMSE: 0.154 instead of 0.155 at Bengkulu; the other stations are unchanged at three decimals.

**Added**
- Stage 114: `a6`–`a8` (six-station walk-forward with the target-hour boundary, summary for Table S12; results in `a6a7_batas/`) and `a9` (sensitivity of the Banten CLP gain to the AWS-based GHI estimates; results in `a9_sensitivitas_banten/`); `asal_a6a7.json` records the sources and every change; `jalankan.ps1` passes arguments to the scripts.
- Stage 118 (`paper_v2_clpbanten/118_audit_provenance_kausal/`): audit of the database version chain, causality tests and the causal rebuild of the quality-control decisions with retraining of trees and neural networks.
- Stage 79: the AWS-based estimator of Banten GHI, `h3_estimasi_aws.py`. It uses AWS values up to 20 min after the filled slot and is therefore not causal.
- `Manuskrip_versi6a/`: further CLP delay of 10–60 min with five seeds and its independent verification (S15), added error by tercile of the $k_c$ variability (S16), wind-direction and AWS checks (S14a–b), DNI checks (S13), and the scripts and results of the audit of 6 December 2026.
- `Manuskrip_versi6/pycharm_manuskrip_v6/skrip/_env.py`, the shared environment imported by the version-6a scripts.

**Documentation and metadata**
- README: manuscript title and author list of version 6a; study design, headline results and the manuscript-item table updated to version 6a (supplement numbering S11–S16, walk-forward at six stations, 0.002 in R² as a descriptive reference, CLP delay with five seeds, combination gain 1.3–3.5%); the phrase "leakage-free protocol" removed; data-request route aligned with the manuscript.
- Keywords: *source attribution* replaces *value of information*.
- Creators: Prawito Prajitno and Muhammad Rezza Ferdiansyah added, matching the author list of manuscript version 6a.

**Not distributed** (unchanged policy, plus): scripts that build or edit the manuscript and the authors' notes; the audit's sentence and cell registers, which contain manuscript text; the read and build scripts and notes of stage 79, which contain personal storage paths and internal notes on the provider's database; the narrative summary of stage 118; logs.

## v0.1.0 — 2026-11-17

**Pre-submission release under a new name.** The repository is renamed from `ghi-forecast-benchmark-6sites` to `himawari-ghi-forecast-indonesia`, and the version series restarts at 0 because the manuscript has not yet been submitted. The archived version of record will be issued as v1.0.0 after acceptance.

**Content:** identical code and derived results to v3.0.0 of the previous repository — the code behind manuscript version 6 (database version 6.10). No numerical result, script or figure changed.

**Metadata changes**
- Title now names the method rather than the repository slug: *Hour-ahead GHI forecasting benchmark for six humid tropical Indonesian stations, with Himawari-8/9 cloud retrievals*.
- Manuscript title updated to its current form, *Improved Hour-Ahead Solar Irradiance Forecasts in Indonesia Based on Himawari-8/9 Cloud Retrievals*.
- Affiliation corrected to the official English name of the faculty, *Faculty of Mathematics and Natural Sciences, Universitas Indonesia* (previously written without "Natural"). Applied in `CITATION.cff` and `.zenodo.json`.
- Ariffudin's affiliation in `CITATION.cff` and `.zenodo.json` now lists both affiliations (Universitas Indonesia and BMKG), matching the manuscript title page.
- Keywords extended with *value of information* and *retrieval latency*.
- README: added a headline-results table, a note on the relationship to the earlier four-station and six-station repositories, and the Table S13 source.

**Not distributed** (unchanged policy): station observations, the harmonised database and model frames, clear-sky caches, prediction archives (`*.npz`, `*.npy`), trained models, the Himawari extraction archives, the manuscript and the authors' document builder.

## v3.0.0 — 2026-11-09

Accompanies manuscript version 6, *Himawari-8/9 cloud retrievals improve hour-ahead irradiance forecasts in Indonesia when the sky changes*. Every number in that manuscript was recomputed from database version 6.10; the numbers of v2.0.0 no longer match the manuscript.

**Layout**
- `pipeline/` (v2.0.0) is replaced by a copy of the working directories that produced manuscript version 6: `paper_v2_clpbanten/` (shared helpers, reused stage scripts, database stages 93–113, supporting analyses in stage 114), `Manuskrip_versi6/` (training protocol, analysis, results), `training mirip/` (synthetic-signal control) and `data_versions/` (README of each database version). Relative paths inside the scripts resolve in this layout.
- Figures renamed to their manuscript numbers (`Fig1`–`Fig5`, `FigS1`–`FigS2`), PNG and PDF.

**Data changes (database 6.10)**
- Radiation series identical to the harmonised series behind the previous manuscript version.
- Clear-sky irradiance averaged over each 10-min slot, like GHI.
- Himawari-8/9 CLP re-extracted at all six stations from boxes of 11 × 11 pixels centred on the station coordinates (Jambi now at the radiometer site), with the box cloud fraction.
- AWS meteorology checked against SYNOP (units and pressure levels matched, causal 7-day bias correction) and rebuilt with a causal estimator; rainfall from the AWS 24-h accumulation (reset at 00 UTC); SYNOP reports kept for 50 min; total cloud cover N at all stations.

**Method changes**
- 44 predictors: the 43 of v2.0.0 plus the CLP cloud fraction.
- All eight architectures trained with one protocol (residual target, five seeds), as in the manuscript.
- Box statistics rebuilt from the version-6 extraction (stage 113, verified pixel by pixel against Himawari chips); six statistics, because the cloud fraction is now a predictor.
- Supporting analyses recomputed on version 6.10 (stage 114): walk-forward test, SHAP attribution, synthetic-signal control, hyperparameter search (default = the main protocol, reproduced exactly) and predictor-selection check.
- A number checker (`Manuskrip_versi6/analisis/v6_05_cek_angka.py`) recomputes every number quoted in the manuscript from the result files.

**Not distributed** (unchanged policy): station observations, the harmonised database and model frames, clear-sky caches, prediction archives (`*.npz`, `*.npy`), trained models, the Himawari extraction archives, the manuscript and the authors' document builder.

## v2.0.0 — 2026-10-12

Complete pipeline behind the revised manuscript *Hour-ahead irradiance forecasting in the humid tropics: model choice versus data sources at six Indonesian stations*. The numbers in v1.0.x no longer match the manuscript.

**Layout**
- `scripts/` + `results/` replaced by `pipeline/`, a copy of the working directory in which every stage script writes its own result folder. The released code is the code that produced the manuscript numbers; the only edits replace the authors' local database paths in `00_build_data.py`, `28_clp_spatial.py` and `55_clearsky_ineichen.py` with required environment variables (`GHI_DB`, `GHI_DB_OLD`); the scripts stop with a message if they are unset.
- Figures renamed to their manuscript numbers (`Fig1`–`Fig6`, `FigS1`–`FigS4`).

**Method changes reflected in the results**
- Model frames are built from the harmonised database (`00_build_data.py`): the Himawari-8/9 file labelled $t-10$ min is used at origin $t$ at every station; steps without a valid retrieval are set to missing before lags and rolling statistics; the CLP cloud flag is recomputed uniformly as mean optical thickness ≥ 1 (the source database used different definitions at different stations).
- Clear-sky irradiance and smart persistence use the Ineichen–Perez model with a monthly Linke turbidity climatology (stage 55), replacing $1100\,\sin h$.
- 43 predictors in four groups, retained from 104 candidates by rules fixed in advance (stage 50).
- Confidence intervals from a paired bootstrap resampling whole forecast days (stage 27); 0.002 in R² as the threshold of practical relevance.
- New analyses: ridge-regression reference and skill against smart persistence (60), multi-seed neural runs (36/37), hyperparameter-tuning check (61), satellite latency (31), missing-retrieval treatment (19), spatial texture of the cloud field (28), observed-vs-predicted figure (62), post-hoc AWS subgroups (63), clearness-index reference (64).
- The probabilistic and conformal layers (11, 12b) are kept for provenance but are no longer part of the manuscript.

**Not distributed** (unchanged policy): station observations, model frames (`00_data*/`), clear-sky caches, prediction archives (`*.npz`, `*.npy`, which contain observed values), trained models, and the authors' document builders.

## v1.0.1 — 2026-09-25

Updated README, `CITATION.cff` and `.zenodo.json`; removed intermediate diagnostic figures (`figures/01_*`–`08_*`), keeping the manuscript figures.

## v1.0.0 — 2026-09-24

Initial six-site release.
