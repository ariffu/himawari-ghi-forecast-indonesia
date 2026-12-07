# Tahap 118 / w4 — Granger nonlinear (HistGradientBoosting), latih 2022-24 / uji 2025 (atau kronologis 75/25).
# Jalankan: python w4_uji_kausal_gbm.py [keluaran.json]   (default: w4_uji_kausal_gbm.json di folder ini)
# Uji Granger nonlinear: GBM memprediksi x(r0+50m) dari info <= r0 (masa lalu) vs masa lalu + S(r1).
# Latih 2022-2024, uji 2025. Kenaikan R2 uji dari S(r1) = ukuran kebocoran. Kalibrasi: deret interpolasi bocor.
import duckdb, numpy as np, pandas as pd, json, sys
from sklearn.ensemble import HistGradientBoostingRegressor as H
from sklearn.metrics import r2_score
D = "C:/Users/ariff/Documents"
CASES = [("bengkulu", "tekanan"), ("jambi", "tekanan"), ("banten", "tekanan"), ("jogja", "tekanan"),
         ("banten", "suhu"), ("jambi", "suhu"), ("banten", "rh"), ("jambi", "rh"), ("jambi", "angin"), ("bengkulu", "angin")]
VARS = {"suhu": ("aws_temp_c", "synop_temp_c"), "rh": ("aws_rh_pct", "synop_rh_pct"),
        "tekanan": ("aws_pressure_hpa", "synop_pressure_hpa"), "angin": ("aws_wind_speed_ms", "synop_wind_speed_kt")}
con = duckdb.connect(); out = []
for site, v in CASES:
    d = con.sql(f"select * from '{D}/Balai_data_v6_11/00_data/{site}_full.parquet' order by ts_wib").df()
    pv = con.sql(f"select * from '{D}/Balai_data_v6_11/provenance/{site}_provenance.parquet' order by ts_wib").df()
    xc, sc = VARS[v]; x = d[xc].to_numpy(float); s = d[sc].to_numpy(float); ts = pd.to_datetime(d.ts_wib)
    rep = np.flatnonzero(np.isfinite(s)); ok = np.diff(rep, prepend=-99) == 6
    k = np.flatnonzero(ok[3:-1] & ok[2:-2] & ok[1:-3] & (np.diff(rep)[3:] == 6)) + 3
    r1 = rep[k]; r1 = r1[r1 - 6 >= 36]; r0 = r1 - 6
    nolog = (pv[f"mulus_mode_{v}"].to_numpy() != 0).astype(int); c = np.concatenate([[0], np.cumsum(nolog)])
    m = (c[r1 + 6] - c[r0]) == (r1 + 6 - r0); r1, r0 = r1[m], r0[m]; t = r0 + 5
    past = np.column_stack([s[r0 - 6 * j] for j in range(4)] + [x[r0 - j] for j in range(13)] +
                           [ts.dt.hour.to_numpy()[t], ts.dt.month.to_numpy()[t], ts.dt.dayofyear.to_numpy()[t]])
    yr = ts.dt.year.to_numpy()[t]; tr, te = yr <= 2024, yr == 2025
    if te.sum() < 100: q = int(len(t) * 0.75); tr = np.arange(len(t)) < q; te = ~tr
    res = {"situs": site, "var": v, "split": "2022-24/2025" if (yr == 2025).sum() >= 100 else "kronologis 75/25", "n_latih": int(tr.sum()), "n_uji": int(te.sum())}
    for nama, y in [("v6_11", x[t]), ("kalibrasi_bocor", s[r0] + (s[r1] - s[r0]) * 5 / 6)]:
        sc_ = {}
        for lbl, X in [("masa_lalu", past), ("masa_lalu+S(r1)", np.column_stack([past, s[r1]]))]:
            g = np.isfinite(y)
            mdl = H(max_iter=400, learning_rate=0.05, random_state=0).fit(X[tr & g], y[tr & g])
            sc_[lbl] = r2_score(y[te & g], mdl.predict(X[te & g]))
        res[nama] = {k2: round(v2, 5) for k2, v2 in sc_.items()}
        res[nama]["gain_R2"] = round(sc_["masa_lalu+S(r1)"] - sc_["masa_lalu"], 5)
        # porsi varians residu yang dijelaskan S(r1)
        res[nama]["gain_relatif_residu"] = round((sc_["masa_lalu+S(r1)"] - sc_["masa_lalu"]) / max(1e-9, 1 - sc_["masa_lalu"]), 4)
    out.append(res); print(json.dumps(res), flush=True)
json.dump(out, open((sys.argv[1] if len(sys.argv) > 1 else __file__[:-3] + ".json"), "w"), indent=1)

