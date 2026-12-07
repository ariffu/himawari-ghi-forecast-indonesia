# -*- coding: utf-8 -*-
"""Tahap 114 a6: walk-forward 5-fold di keenam stasiun, dengan batas target (v0.2.0, naskah v6a Sect. S12).

Protokol identik dengan a1_walkforward.py (Bengkulu): data siang (elevasi > 5 deg), target rata-rata jam,
enam blok kronologis berurutan, LightGBM residual smart persistence, 3000 pohon tanpa early stopping, seed 42.
Tambahan: per fold juga dilatih set inti dan inti + CLP dengan konfigurasi yang sama, untuk dR2(CLP) per fold.

Batas target (2026-12-06). Target origin t adalah rata-rata GHI slot t+10..t+60, jadi labelnya baru lengkap pada t+70 menit.
Prakiraan pertama blok uji terbit pada akhir slot origin uji pertama (+10 menit). Origin latih dipakai hanya bila
t + 70 menit <= saat terbit itu; aturan ini membuang lima origin latih terakhir sebelum setiap blok uji.
Versi 2026-11-19 (dipakai naskah v6, tidak dirilis) belum memuat aturan ini. Sumber dan penggantian teks: asal_a6a7.json.

Angka naskah v6a dihasilkan dengan satu proses per stasiun dan 2 utas LightGBM (--threads 2).
Keluaran: a6a7_batas/a6_walkforward_6situs_<situs>.csv. Ringkasan Tabel S12: a8_ringkas_walkforward.py.
Jalankan: pwsh -File jalankan.ps1 a6 --situs banten --threads 2
"""
import os, sys, time, argparse, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

_V = r"C:\Users\ariff\Documents\Balai_data_v6_10"
assert os.environ.get("FEATSET") == "P2F"
for _k, _d in (("DATA_DIR", "00_data"), ("CLEARSKY_DIR", "clearsky"), ("CLP_EKSTRA_DIR", "clp_ekstra")):
    assert os.path.normcase(os.environ.get(_k, "")) == os.path.normcase(os.path.join(_V, _d)), _k
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _common import prepare, SITES
import _common as _c

ap = argparse.ArgumentParser()
ap.add_argument("--situs", nargs="+", default=SITES, choices=SITES)
ap.add_argument("--threads", type=int, default=2)
A = ap.parse_args()
PARAM = dict(n_estimators=3000, learning_rate=0.03, num_leaves=63, min_child_samples=50, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1, random_state=42, n_jobs=A.threads, verbose=-1)
DIR = os.path.join(HERE, "a6a7_batas")
os.makedirs(DIR, exist_ok=True)


def fit_pred(tr, te, cols):
    m = lgb.LGBMRegressor(**PARAM).fit(tr[cols], tr.y_mean - tr.base_mean)
    return te.base_mean.to_numpy() + m.predict(te[cols])


for site in A.situs:
    t0 = time.time()
    rows = []
    df, feats, yr = prepare(site)
    assert len(feats) == 44 and _c.FEATSET == "P2F"
    core = [f for f in feats if not f.startswith(("clp_", "synop_", "aws_"))]
    clp = [f for f in feats if f.startswith("clp_")]
    assert len(core) == 18 and len(clp) == 9, (site, len(core), len(clp))
    m = (df["solar_elev_deg"] > 5) & df["y_mean"].notna() & df["base_mean"].notna() & df["valid_mean"]
    d = df[m].reset_index(drop=True)
    d["blk"] = pd.qcut(np.arange(len(d)), 6, labels=False)
    for k in range(1, 6):
        tr, te = d[d.blk < k], d[d.blk == k]
        n_pool = len(tr)
        first_issue = te.ts_wib.iloc[0] + pd.Timedelta(minutes=10)
        tr = tr[tr.ts_wib + pd.Timedelta(minutes=70) <= first_issue]
        assert tr.ts_wib.max() + pd.Timedelta(minutes=70) <= first_issue
        y = te.y_mean.to_numpy()
        p44, pc, pcc = fit_pred(tr, te, feats), fit_pred(tr, te, core), fit_pred(tr, te, core + clp)
        rows.append(dict(site=site, fold=k, test_start=str(te.index.min() if "time" not in te else te["time"].min()),
                         n_train=len(tr), n_test=len(te),
                         R2=round(r2_score(y, p44), 4), MAE=round(mean_absolute_error(y, p44), 1),
                         RMSE=round(float(np.sqrt(mean_squared_error(y, p44))), 1),
                         R2_core=round(r2_score(y, pc), 4), R2_core_clp=round(r2_score(y, pcc), 4),
                         dR2_CLP=round(r2_score(y, pcc) - r2_score(y, pc), 4),
                         R2_SP=round(r2_score(y, te.base_mean), 4),
                         uji_mulai=str(te.ts_wib.iloc[0]), latih_akhir=str(tr.ts_wib.max()), dibuang=n_pool - len(tr)))
        print(f"{site} fold {k}: R2={rows[-1]['R2']} dR2_CLP={rows[-1]['dR2_CLP']} dibuang={rows[-1]['dibuang']}", flush=True)
    out = os.path.join(DIR, f"a6_walkforward_6situs_{site}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{site} selesai dalam {time.time() - t0:.0f} s -> {out}", flush=True)
