# Hour-ahead GHI forecasting in Indonesia with Himawari-8/9 cloud retrievals

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24316670.svg)](https://doi.org/10.5281/zenodo.24316670)

Analysis code and derived per-site results supporting the manuscript:

> **Improved Hour-Ahead Solar Irradiance Forecasts at Six Indonesian Stations Based on Himawari-8/9 Cloud Retrievals.**
> Ariffudin, A. Sopaheluwakan, A. Sudarmaji, P. Prajitno, M. R. Ferdiansyah, S. A. Pawiro (in preparation).

The study covers six BMKG climatological stations in Indonesia, named by province: Banten, Bengkulu, Jambi, Yogyakarta, West Kalimantan and Central Java. It uses a 10-min grid for 2022–2025 and forecasts hour-ahead GHI.

It asks whether hour-ahead skill in the humid tropical Maritime Continent is limited by the model or by the information available to it, and when the most informative source, Himawari-8/9 cloud properties, adds skill. All architectures and predictor sets share one protocol with a chronological split and 2025 held out for testing; the study is not a model ranking.

**No observational data are distributed here** (see *Data availability*).

> [!IMPORTANT]
> **Version 0.2.0 — pre-submission release for manuscript version 6a.** This repository and its Zenodo record are being prepared ahead of journal submission, which is why the version series starts at 0. The numbers in manuscript version 6a and its Online Resource 1 were computed from database version 6.10. The code behind numbers that are new or corrected in version 6a, including the corrected walk-forward test, is listed in `Manuskrip_versi6a/README.md`. The archived version of record will be issued as **v1.0.0** once the manuscript is accepted. See `CHANGELOG.md`.

> [!NOTE]
> **Relationship to earlier repositories.** This project began as a four-station benchmark (`ghi-forecast-benchmark-4sites`), which was **never submitted** to a journal. It was superseded by the six-station analysis released as `ghi-forecast-benchmark-6sites` v3.0.0 (concept DOI 10.5281/zenodo.22929571). Both earlier repositories are retained unchanged for provenance but should not be cited for this manuscript; use the DOI of the present record.

## Study design (summary)

| Aspect | Setting |
|---|---|
| **Target** | Mean GHI over the hour after the origin, $\bar G(t)=\frac16\sum_{j=1}^{6}G(t+10j)$; the GHI of a 10-min slot is the mean of 1-min logger values |
| **Split** | Chronological: train 2022–2023 · validation 2024 · test 2025; five-fold expanding-window walk-forward test at all six stations, in which an earlier origin is used only if its target hour has ended when the first forecast of the following block is issued |
| **Origins** | Daytime (solar elevation > 5°) |
| **Reference forecasts** | Smart persistence (Ineichen–Perez clear-sky irradiance with monthly Linke turbidity, averaged over each 10-min slot); optimal convex combination of climatology and persistence (Yang 2019; Yang et al. 2020) |
| **Satellite data** | Himawari-8/9 L2 cloud product (CLP) in an 11 × 11-pixel box (±30 km; 10 × 11 at West Kalimantan) centred on each station: mean optical thickness, cloud-top height and effective radius of cloudy pixels, retrieval coverage, and a cloud indicator. The file labelled $t-10$ min is used at origin $t$; steps without a valid retrieval are set to missing. |
| **Surface data** | AWS meteorology checked against the co-located SYNOP observations and gap-filled with a causal estimator, so no filled value depends on later observations. Some quality-control decisions used later reports; rebuilding them causally and retraining changed R² by at most 0.0015 (stage 118). SYNOP reports, including total cloud cover N, are kept for 50 min |
| **Predictors** | 44 in four groups: core (18), satellite cloud CLP (9), SYNOP (6), surface meteorology AWS (11) |
| **Architectures (8)** | LightGBM, CatBoost, XGBoost, MLP, LSTM, Transformer, LSTM-hybrid, Transformer-hybrid at all six sites; five seeds; ridge regression as linear reference |
| **Source ablation** | LightGBM, repeated with CatBoost: core; core + CLP, AWS or SYNOP cloud; AWS or SYNOP cloud on top of core + CLP |
| **Uncertainty** | Day-block bootstrap over whole test days (2,000 resamples). An R² difference of 0.002, twice the largest standard error of a five-seed mean, serves as a descriptive reference, not as an equivalence margin |
| **Supporting analyses** | Convergence diagnostics and stacking; synthetic-signal control; hyperparameter search (30 configurations each for LightGBM and the LSTM); six-station walk-forward test; further CLP delay of 10–60 min (five seeds); box statistics; missing-retrieval treatment; logger-only evaluation sample and sensitivity to the AWS-based Banten GHI estimates; causal rebuild of the quality control; SHAP attribution |

## Headline results

| Finding | Value |
|---|---|
| Spread of the eight architectures in R² | 0.003–0.008 at each station |
| Error removed by combining all eight (weights cross-fitted within 2025) | 1.3–3.5% |
| Gain from adding satellite cloud (CLP) | ΔR² = +0.012 to +0.029, significant at all six stations |
| Surface meteorology on top of CLP | at most +0.005 |
| SYNOP cloud on top of CLP | nothing detectable |
| Walk-forward test, 30 station-folds: CLP gain positive / larger than the spread of LightGBM, CatBoost and LSTM | 30 of 30 / 26 of 30 |
| CLP gain retained with a further 10-min retrieval delay (mean of five seeds) | 77–85% |
| CatBoost test R² (hourly-mean target) | 0.846–0.909 |

## Repository layout

```
README.md  CHANGELOG.md  LICENSE  CITATION.cff  .zenodo.json  environment.yml  .gitignore  .gitattributes
paper_v2_clpbanten/
  _common.py, _blockboot.py        data preparation, predictor sets, targets, split; day-block bootstrap
  27_block_bootstrap.py, 18b_*, 63_*, 01b_*, 02b_*, 61_*, 28_*, 31_*
                                   stage scripts whose code is reused by the analysis (see Manuskrip_versi6/analisis)
  93_versi6/ … 112_audit_v6_10/    build and audit of database versions 6 to 6.10 (scripts, design and summary notes, aggregate checks)
  113_kotak_chips/                 CLP box statistics, verified pixel by pixel against Himawari chips
  114_pendukung_v610/              supporting analyses recomputed on version 6.10 (walk-forward, SHAP, synthetic-signal
                                   control, hyperparameter search, predictor selection); six-station walk-forward with the
                                   target-hour boundary (a6–a8, results in a6a7_batas/) and Banten GHI-estimate sensitivity (a9)
  118_audit_provenance_kausal/     audit of the database version chain, causality tests and causal rebuild of the quality control
  79_banten_rebuild/               AWS-based estimator of Banten GHI (h3_estimasi_aws.py) and its accuracy
Manuskrip_versi6/
  protokol/                        training of 8 architectures × 5 seeds × 6 stations, metrics per run, result checklist
  analisis/                        manuscript analyses, figures, table filling and the number checker (v6_05_cek_angka.py)
  pipeline/                        source ablation, CLP fill, SYNOP, box statistics, latency, ridge, CP reference, AWS subgroups
  hasil/                           derived results for the text, tables and figures (CSV/JSON)
  DESAIN_v6.md                     run order and design notes
  pycharm_manuskrip_v6/skrip/_env.py   shared environment imported by the version-6a scripts
Manuskrip_versi6a/                 code and results behind numbers new or corrected in manuscript version 6a (CLP delay,
                                   wind direction, DNI checks, audit of 6 December 2026); see its README
training mirip/07_sinyal_sintetis.py   original synthetic-signal control (copied into stage 114 a3)
data_versions/                     README of each database version (6 to 6.10) and of the box statistics
figures/                           Fig1–Fig5 and FigS1–FigS2 of the manuscript (PNG, PDF)
```

Comments, design notes (`DESAIN_*.md`) and summaries (`RINGKASAN_*.md`) are in Indonesian. Design notes record decision rules fixed before the corresponding results were computed. Several scripts are generated copies of earlier scripts. Their headers and `asal_*.json` files record the SHA-256 of the source and every text replacement.

## Running the analysis

The scripts read the database through environment variables:

```
DATA_DIR=<…>/Balai_data_v6_10/00_data
CLEARSKY_DIR=<…>/Balai_data_v6_10/clearsky
CLP_EKSTRA_DIR=<…>/Balai_data_v6_10/clp_ekstra
FEATSET=P2F
```

Some scripts also contain absolute paths to the authors' local data folders (for example `C:\Users\ariff\Documents\Balai_data_v6_10`, the Himawari box extraction archives and the box statistics `Balai_kotak_v6_10`); adapt them to your copy.

Run order (see `Manuskrip_versi6/DESAIN_v6.md`):

1. `Manuskrip_versi6/protokol/jalankan.ps1 pohon|nn`, then `protokol/04_daftar_periksa.py`;
2. `Manuskrip_versi6/analisis/01_pipeline_v6.py`;
3. `paper_v2_clpbanten/114_pendukung_v610/jalankan.ps1 a1 … a5`;
4. `analisis/v6_01_analisis_tanpa_latih.py`, `v6_02_data_dan_sampel.py`;
5. `v6_08_gambar_alur_kerja.py`, `v6_13_gambar_peta.py`, `v6_03_gambar.py`;
6. `v6_04_isi_tabel.py`;
7. `v6_05_cek_angka.py`, which recomputes every number quoted in the text of manuscript version 6 from the result files;
8. for manuscript version 6a, the steps in `Manuskrip_versi6a/README.md` (stage 114 a6–a9 run in this layout).

Training and the stage-114 runs are resumable: completed model × seed combinations are skipped.

## Manuscript item → results

| Manuscript item | Source |
|---|---|
| Table 1 (stations) | `Manuskrip_versi6/hasil/sumber_ghi.csv` |
| Table 3, Tables S4–S6 (accuracy, errors, seeds) | `Manuskrip_versi6/protokol/hasil/daftar_periksa/` (`tabel3_baru.csv`, `catboost_baru.csv`, `tabelS4_baru.csv`, `tabelS6b_baru.csv`, `uji_berpasangan_per_seed.csv`), `protokol/hasil/{pohon,nn}/metrik_*.csv`; skill against the CP reference from full-precision RMSE in `Manuskrip_versi6a/audit_20261206/skill_cp.csv` |
| Fig. 4, Table S9 (source ablation with LightGBM and CatBoost) | `Manuskrip_versi6/pipeline/27_block_bootstrap/replication_ablation_block.csv`, `hasil/ablasi_catboost_residual.csv` |
| Fig. 3, Table S7, Fig. S1 (convergence) | `Manuskrip_versi6/hasil/a_konvergensi.csv`, `hasil/angka_gambar.json` |
| Fig. 5, Table S10 (where the satellite helps) | `Manuskrip_versi6/hasil/b_galat_kelas.csv`, `hasil/c_clp_kelas.csv` |
| Table S1 (CLP fill, box statistics) | `Manuskrip_versi6/pipeline/19_sens_clp_fill/`, `28_clp_spatial/` |
| Table S2 (predictors and availability) | generated by `analisis/v6_04_isi_tabel.py` |
| Table S8 (synthetic-signal control) | `paper_v2_clpbanten/114_pendukung_v610/a3_sintetis/` |
| Table S11 (hyperparameter search) | `paper_v2_clpbanten/114_pendukung_v610/a4_tuning/` |
| Table S12 (walk-forward test) | `paper_v2_clpbanten/114_pendukung_v610/a6a7_batas/tabel_S12.csv` (a6–a8); Bengkulu single-model run in `a1_walkforward_bengkulu.csv` |
| Table S13 (sources of GHI, logger-only sample, Banten estimates) | `Manuskrip_versi6/hasil/sumber_ghi.csv`, `hasil/sampel_logger.csv`, `paper_v2_clpbanten/79_banten_rebuild/estimasi_aws_akurasi.csv`, `114_pendukung_v610/a9_sensitivitas_banten/` |
| Table S14 (AWS and SYNOP: subgroups, wind direction, causal quality control) | `Manuskrip_versi6/pipeline/63_aws_subkelompok/`, `Manuskrip_versi6a/v6a_latensi/uji_arah.csv`, `paper_v2_clpbanten/118_audit_provenance_kausal/` (`w10b_latih.json`, `w11b_banding.json`) |
| Tables S15–S16 (further CLP delay, strata of the added error) | `Manuskrip_versi6a/v6a_latensi/` (`latensi_ci.csv`, `ulang/b03_lima_seed.csv`, `penalti_strata.csv`) |
| Fig. S2 (SHAP, Bengkulu) | `paper_v2_clpbanten/114_pendukung_v610/a2_shap/` |
| Numbers quoted in the text | `Manuskrip_versi6/hasil/angka_*.json` and the files above, checked for manuscript version 6 by `analisis/v6_05_cek_angka.py`; scores, ablation intervals and table values of version 6a recomputed by `Manuskrip_versi6a/audit_20261206/verifikasi.py` |

## Data availability

**Not distributed:**
- station observations;
- the harmonised database (`Balai_data_v6_10`) and the model frames;
- clear-sky caches;
- prediction archives (`*.npz`, `*.npy`), which contain observed values;
- trained models;
- the Himawari box extraction archives;
- the manuscript and the authors' document builder.

The harmonised BMKG station data are available from BMKG on reasonable request through the first author. Himawari-8/9 cloud products are available through the JAXA P-Tree system (https://www.eorc.jaxa.jp/ptree/).

## Environment

See `environment.yml`: Python 3.14 with LightGBM, CatBoost, XGBoost, PyTorch (CPU), scikit-learn, pandas, pyarrow, DuckDB and pvlib.

## License and citation

Code and results are released under CC BY 4.0 (see `LICENSE`). Please cite this Zenodo record; the DOI is given in `CITATION.cff` once minted, and the concept DOI in this repository's Zenodo badge always resolves to the latest version.
