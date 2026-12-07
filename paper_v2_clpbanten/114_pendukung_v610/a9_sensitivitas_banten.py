# -*- coding: utf-8 -*-
"""Tahap 114 a9 (v0.2.0): sensitivitas manfaat CLP di Banten terhadap isian GHI berbasis AWS (naskah v6a Sect. S13).

Slot GHI berlabel "estimasi_aws" pada provenance V6.10 diisi oleh model CatBoost di 79_banten_rebuild/h3_estimasi_aws.py.
Prediktornya memuat AWS hingga dua slot (20 menit) sesudah slot yang diisi, jadi isian ini tidak kausal.
Origin dibuang dari bagian latih, validasi dan uji bila ada isian di 18 slot sampai origin (riwayat k_c tiga jam) atau di enam
slot target. LightGBM konfigurasi ablasi (lgbm() dan groups() diambil dari 27_block_bootstrap.py, n_jobs=2) dilatih ulang untuk
set inti dan inti + CLP, dengan early stopping 80 pada validasi tersaring, lalu dinilai pada uji tersaring.
IK 95% dari bootstrap blok-hari (_blockboot.delta_r2: 2000 sampel ulang, seed 11).
Turunan skrip audit 2026-12-06 (sensitivitas_banten.py, SHA-256 di asal_a6a7.json). Bagian yang membaca arsip prediksi
(tidak didistribusikan) dihapus; perhitungan pelatihan ulang tidak berubah.
Keluaran: a9_sensitivitas_banten/banten_filter.csv dan banten_clp_filter.csv. Jalankan: pwsh -File jalankan.ps1 a9
"""
import os, sys
import numpy as np, pandas as pd, lightgbm as lgb

_V = r"C:\Users\ariff\Documents\Balai_data_v6_10"
assert os.environ.get("FEATSET") == "P2F"
for _k, _d in (("DATA_DIR", "00_data"), ("CLEARSKY_DIR", "clearsky"), ("CLP_EKSTRA_DIR", "clp_ekstra")):
    assert os.path.normcase(os.environ.get(_k, "")) == os.path.normcase(os.path.join(_V, _d)), _k
HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(HERE)
sys.path.insert(0, B)
import _common
from _blockboot import delta_r2
assert _common.FEATSET == "P2F" and _common.CLEARSKY == "IP" and len(_common.P2_AKTIF) == 44
_src = open(os.path.join(B, "27_block_bootstrap.py"), encoding="utf-8").read()
exec(_src[_src.index("def lgbm():"):_src.index("def check(")])   # lgbm(), groups() identik tahap 27
OUT = os.path.join(HERE, "a9_sensitivitas_banten")
os.makedirs(OUT, exist_ok=True)

df, features, years = _common.prepare("banten")
raw = pd.read_parquet(os.path.join(_V, "provenance", "banten_provenance.parquet"))
assert np.array_equal(raw.ts_wib, df.ts_wib)
assert (df.ts_wib.diff().dropna() == pd.Timedelta(minutes=10)).all()
fill = raw.ghi_sumber.eq("estimasi_aws")
# Jendela k_c terpanjang 18 slot termasuk origin. Target terdiri dari 6 slot berikut.
affected = pd.concat([fill.shift(k, fill_value=False) for k in range(-6, 18)], axis=1).any(axis=1)
splits = _common.split_idx(df, years, "mean")
selected = [idx[~affected.iloc[idx].to_numpy()] for idx in splits]
summary = []
for label, idx, keep in zip(["train", "validation", "test"], splits, selected):
    summary.append(dict(split=label, original=len(idx), origin_aws_fill=int(fill.iloc[idx].sum()),
                        removed=len(idx) - len(keep), remaining=len(keep)))
counts = pd.DataFrame(summary)
print(counts.to_string(index=False), flush=True)
counts.to_csv(os.path.join(OUT, "banten_filter.csv"), index=False)

it, iv, ie = selected
core, clp, *_ = groups(features)
assert (len(core), len(clp)) == (18, 9)


def fit(fs):
    model = lgbm().set_params(n_jobs=2)
    residual = df.y_mean - df.base_mean
    model.fit(df.iloc[it][fs], residual.iloc[it], eval_set=[(df.iloc[iv][fs], residual.iloc[iv])],
              eval_metric="l2", callbacks=[lgb.early_stopping(80, verbose=False)])
    return df.iloc[ie].base_mean.to_numpy() + model.predict(df.iloc[ie][fs])


y = df.iloc[ie].y_mean.to_numpy()
day = df.iloc[ie].ts_wib.dt.date.astype(str).to_numpy()
base, with_clp = fit(core), fit(core + clp)
r = delta_r2(y, with_clp, base, day, record=False)
rows = [dict(method="refit_filtered_all_splits", **r)]
pd.DataFrame(rows).to_csv(os.path.join(OUT, "banten_clp_filter.csv"), index=False)
print(pd.DataFrame(rows).to_string(index=False))
