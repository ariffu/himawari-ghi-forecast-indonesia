Accompanies manuscript version 6a, *Improved Hour-Ahead Solar Irradiance Forecasts at Six Indonesian Stations Based on Himawari-8/9 Cloud Retrievals*. Database version 6.10 is unchanged; all code and results of v0.1.0 are retained.

**This is a pre-submission release (v0.2.0).** The manuscript has not yet been submitted; the version of record will be issued as v1.0.0 after acceptance.

- **Corrected:** the six-station walk-forward test (Table S12) now uses an earlier origin only if its target hour has ended when the first forecast of the following block is issued. CLP raised R² in 30 of 30 station-folds and exceeded the spread of three architectures in 26 of them. Table 3: skill against the CP reference from full-precision RMSE (Bengkulu 0.154).
- **Added:**
  - stage 114 `a6`–`a9` (walk-forward with the boundary, Table S12 summary, Banten GHI-estimate sensitivity);
  - stage 118 (causal rebuild of the quality control and retraining);
  - the AWS-based Banten GHI estimator from stage 79;
  - `Manuskrip_versi6a/` (further CLP delay with five seeds, strata of the added error, wind-direction and DNI checks, audit scripts of 6 December 2026).
- **Metadata:** creators Prawito Prajitno and Muhammad Rezza Ferdiansyah added, matching the manuscript author list; keyword *source attribution* replaces *value of information*.
- **Not distributed:** station observations, database and model frames, prediction archives, trained models, extraction archives, manuscript files and the scripts that build or edit them, files with personal storage paths, logs.

See `CHANGELOG.md` and `Manuskrip_versi6a/README.md` for details.
