# Tahap 118 / w10b — latih ulang dengan protokol pohon naskah V6 (Manuskrip_versi6/protokol/02_rerun_pohon.py) pada tiga varian data:
#   v610        : Balai_data_v6_10/00_data (pembanding; LightGBM harus mereproduksi pred_<situs>_LightGBM_s42.npy naskah)
#   kausal      : V6.10 dengan kolom MET dari w10 (keputusan F1/F2 kausal)
#   tanpa_meteo : V6.10, 9 prediktor meteo AWS (suhu, RH, tekanan, angin, arah, delta) dikosongkan -> konstan (batas atas sumbangan meteo AWS,
#                 termasuk kebocoran keputusan apa pun di dalamnya, juga QC dua sisi hulu v5_final/V6.2 yang tidak dibangun ulang di w10)
# Model: LightGBM (2500, lr 0,03, 63 daun, ES 200) dan XGBoost (2500, lr 0,03, kedalaman 6, ES 200); target residual ȳ − ŷ_SP; median latih; seed 42.
# Beda pasangan terhadap v610: bootstrap blok harian 2000×, seed 11, pada origin uji 2025.
# Pemakaian: python w10b_latih.py <DIR_KAUSAL_00_data> <DIR_PRED> [json]
import os, sys, json, time, numpy as np, pandas as pd
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.dirname(HERE); ROOT = os.path.dirname(B)
V10 = r"C:\Users\ariff\Documents\Balai_data_v6_10"
os.environ.update(DATA_DIR=os.path.join(V10, "00_data"), CLEARSKY_DIR=os.path.join(V10, "clearsky"), CLP_EKSTRA_DIR=os.path.join(V10, "clp_ekstra"), FEATSET="P2F")
sys.path.insert(0, B)
import _common as C
from sklearn.metrics import r2_score, mean_squared_error
import lightgbm as lgbm, xgboost as xgb
KAUSAL, PRED = sys.argv[1], sys.argv[2]; JS = sys.argv[3] if len(sys.argv) > 3 else __file__[:-3] + ".json"; os.makedirs(PRED, exist_ok=True)
NASKAH = os.path.join(ROOT, "Manuskrip_versi6", "protokol", "hasil", "pohon")
AWS_PRED = ["aws_temp_c", "aws_rh_pct", "aws_pressure_hpa", "aws_wind_speed_ms", "aws_wind_dir_sin", "aws_wind_dir_cos", "aws_temp_delta_60m", "aws_rh_delta_60m", "aws_pressure_delta_60m"]
VAR = [("v610", os.path.join(V10, "00_data"), False), ("kausal", KAUSAL, False), ("tanpa_meteo", os.path.join(V10, "00_data"), True)]
t0 = time.time(); R = []; P = {}

def fit(nama, Xtr, rtr, Xva, rva, Xte):
    if nama == "LightGBM":
        m = lgbm.LGBMRegressor(n_estimators=2500, learning_rate=0.03, num_leaves=63, verbose=-1, random_state=42, n_jobs=2)
        m.fit(Xtr, rtr, eval_set=[(Xva, rva)], callbacks=[lgbm.early_stopping(200, verbose=False)])
    else:
        m = xgb.XGBRegressor(n_estimators=2500, learning_rate=0.03, max_depth=6, early_stopping_rounds=200, eval_metric="rmse", random_state=42, verbosity=0, n_jobs=2)
        m.fit(Xtr, rtr, eval_set=[(Xva, rva)], verbose=False)
    return m.predict(Xte)

for site in C.SITES:
    for var, ddir, kosong in VAR:
        C.DATA = ddir; df, feats, yr = C.prepare(site, l_filter=5); tr, va, te = C.split_idx(df, yr, tgt="mean"); assert len(feats) == 44
        y = df["y_mean"].to_numpy(); b = df["base_mean"].to_numpy(); X = df[feats].copy()
        if kosong: X[AWS_PRED] = np.nan
        med = X.iloc[tr].median().fillna(0.0); Xtr, Xva, Xte = X.iloc[tr].fillna(med), X.iloc[va].fillna(med), X.iloc[te].fillna(med)
        rtr, rva = y[tr] - b[tr], y[va] - b[va]; yt, bt = y[te], b[te]; rsp = np.sqrt(mean_squared_error(yt, bt))
        P[(site, "y")] = yt; P[(site, "hari")] = df["ts_wib"].iloc[te].dt.date.to_numpy()
        for nama in ("LightGBM", "XGBoost"):
            p = bt + fit(nama, Xtr, rtr, Xva, rva, Xte); P[(site, var, nama)] = p; np.save(os.path.join(PRED, f"pred_{site}_{var}_{nama}.npy"), p.astype(np.float32))
            row = dict(situs=site, varian=var, model=nama, n_uji=int(len(te)), R2=round(float(r2_score(yt, p)), 5), RMSE=round(float(np.sqrt(mean_squared_error(yt, p))), 3),
                       skill=round(float(1 - np.sqrt(mean_squared_error(yt, p)) / rsp), 5))
            if var == "v610":
                f = os.path.join(NASKAH, f"pred_{site}_{nama}_s42.npy")
                if os.path.exists(f): q = np.load(f); row["reproduksi_naskah_maks_abs"] = round(float(np.max(np.abs(q.astype(float) - p.astype(np.float32).astype(float)))), 4) if len(q) == len(p) else f"panjang {len(q)} vs {len(p)}"
            R.append(row); print(json.dumps(row, ensure_ascii=False), f"({time.time() - t0:.0f}s)", flush=True)

rng = np.random.default_rng(11); BD = []
for site in C.SITES:
    yt, hari = P[(site, "y")], P[(site, "hari")]; uh, inv = np.unique(hari, return_inverse=True); idx = [np.flatnonzero(inv == k) for k in range(len(uh))]
    samp = [np.concatenate([idx[k] for k in rng.integers(0, len(uh), len(uh))]) for _ in range(2000)]
    for nama in ("LightGBM", "XGBoost"):
        a = P[(site, "v610", nama)]
        for var in ("kausal", "tanpa_meteo"):
            c = P[(site, var, nama)]
            d_r2 = r2_score(yt, c) - r2_score(yt, a); d_rm = np.sqrt(np.mean((c - yt) ** 2)) - np.sqrt(np.mean((a - yt) ** 2))
            bs = np.array([[r2_score(yt[s], c[s]) - r2_score(yt[s], a[s]), np.sqrt(np.mean((c[s] - yt[s]) ** 2)) - np.sqrt(np.mean((a[s] - yt[s]) ** 2))] for s in samp])
            BD.append(dict(situs=site, model=nama, varian=var, dR2=round(float(d_r2), 5), dR2_CI95=[round(float(x), 5) for x in np.percentile(bs[:, 0], [2.5, 97.5])],
                           dRMSE=round(float(d_rm), 3), dRMSE_CI95=[round(float(x), 3) for x in np.percentile(bs[:, 1], [2.5, 97.5])],
                           korelasi_prediksi=round(float(np.corrcoef(a, c)[0, 1]), 6), maks_abs_beda_prediksi=round(float(np.max(np.abs(a - c))), 2)))
            print(json.dumps(BD[-1], ensure_ascii=False), flush=True)
json.dump(dict(metrik=R, beda_vs_v610=BD), open(JS, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"SELESAI {time.time() - t0:.0f}s")
