# Manuscript version 6a: code behind the new and corrected numbers

Manuscript version 6a revises version 6 after co-author review. Database version 6.10 is unchanged. This file lists the code and results behind every number that is new or corrected in version 6a; all other numbers come from the version-6 code described in the root `README.md`.

## Manuscript item → source

| Manuscript v6a item | Scripts | Results |
|---|---|---|
| Sects. 3.1–3.2 and Table S12: five-fold walk-forward test at six stations, with the target-hour boundary | `paper_v2_clpbanten/114_pendukung_v610/a6_walkforward_6situs.py`, `a7_walkforward_arsitektur.py`, `a8_ringkas_walkforward.py` | `114_pendukung_v610/a6a7_batas/` (`tabel_S12.csv`, `hasil_30_fold.csv`, one CSV per station and script) |
| Sect. 2.1 and S13: AWS-based estimates of Banten GHI and their effect on the CLP gain | `paper_v2_clpbanten/79_banten_rebuild/h3_estimasi_aws.py` (estimator); `114_pendukung_v610/a9_sensitivitas_banten.py` (sensitivity test) | `79_banten_rebuild/estimasi_aws_akurasi.csv`; `114_pendukung_v610/a9_sensitivitas_banten/` |
| Table 3: skill score against the CP reference from full-precision RMSE | `audit_20261206/verifikasi.py` | `audit_20261206/skill_cp.csv` |
| Sect. 2.1 and S14: causality of the quality control (rebuild with causal decisions, retraining) | `paper_v2_clpbanten/118_audit_provenance_kausal/` (w9–w11b) | `w10b_latih.json` (trees), `w11b_banding.json` (neural networks, per seed and five-seed ensemble) |
| S14a–b: AWS subgroups on top of CLP; source of the wind direction | `v6a_latensi/a05`–`a10` | `v6a_latensi/uji_arah.csv`; subgroups in `Manuskrip_versi6/pipeline/63_aws_subkelompok/` |
| Sects. 2.1, 3.3 and S15: further CLP delay of 10–60 min | `v6a_latensi/a01_latensi_v6a.py`, `a02_ringkas.py`, `b01_ulang_bersih.py`, `b03_lima_seed.py` | `v6a_latensi/latensi_ci.csv` (seed 42), `v6a_latensi/ulang/b03_lima_seed.csv` (five seeds) |
| S15 verification: independent recomputation and time stamps of the CLP files | `v6a_latensi/b02_independen.py`, `b04_audit_waktu.py`, `b05_audit_waktu_sumber.py` | `v6a_latensi/ulang/b02_independen.csv` |
| Sect. 3.3 and S16: added error by tercile of the 60-min variability of $k_c$ | `v6a_latensi/a01_latensi_v6a.py` | `v6a_latensi/penalti_strata.csv` |
| S13: checks behind the DHI/DNI statements and the logger-only sample (Jambi DNI channel, effect of the DNI and DHI predictors, share of targets with non-logger GHI) | `v6a_latensi/c01_dni_jambi.py`, `e02_tanpa_dni.py`, `e01_target_nonlogger.py` | `v6a_latensi/tanpa_dni.csv` |
| Audit of 6 December 2026 (recomputation of scores, ablation intervals, splits; CLP gain minus architecture spread) | `audit_20261206/verifikasi.py`, `perbandingan_clp_spread.py` | `audit_20261206/*.csv` |

`audit_20261206/ulang_fold.py` and `sensitivitas_banten.py` are the audit scripts that first produced the corrected walk-forward results and the Banten sensitivity test. The stage-114 scripts a6, a7 and a9 contain the same computations in a form that runs in this repository; `114_pendukung_v610/asal_a6a7.json` records the sources and every change.

## Running

Stage 114 runs in this layout (environment variables as in the root `README.md`):

```
pwsh -File paper_v2_clpbanten/114_pendukung_v610/jalankan.ps1 a6 --situs banten --threads 2
pwsh -File paper_v2_clpbanten/114_pendukung_v610/jalankan.ps1 a7 --situs banten --threads 2 --tag banten
(repeat for bengkulu, jambi, jogja, kalbar, semarang)
pwsh -File paper_v2_clpbanten/114_pendukung_v610/jalankan.ps1 a8
pwsh -File paper_v2_clpbanten/114_pendukung_v610/jalankan.ps1 a9
```

The manuscript numbers were produced with one process per station and two threads; a7 resumes from its output file, so delete `a6a7_batas/a7_walkforward_arsitektur_<station>.csv` before a fresh run.

The scripts in `v6a_latensi/` and `audit_20261206/` were run in the authors' working folders and are copied unchanged. They contain absolute paths to an Obsidian vault whose `solardata_new_v2/` folder corresponds to the root of this repository, to the frozen database `Balai_data_v6_10` and to raw archives that are not distributed; adapt these paths to your copy. Several of them import `Manuskrip_versi6/pycharm_manuskrip_v6/skrip/_env.py`. `asal_salinan_v6a.json` lists the source path and SHA-256 of every copied file.

## Not distributed

- Prediction archives (`*.npz`, `*.npy`) and trained models, as in earlier versions; scripts that read them document the computation but need the archives to run.
- Scripts that build or edit the manuscript, its supplement and the authors' notes, and the audit's sentence and cell registers, which contain manuscript text.
- The read and build scripts and the notes of stage 79, which contain personal storage paths and internal notes on the provider's database; only the estimator `h3_estimasi_aws.py` is included.
- Logs (`*.txt`).
