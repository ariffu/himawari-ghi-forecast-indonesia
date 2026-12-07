# Tahap 118 / w3 — pembeda bocor vs artefak persistensi: kontrol dasar vs kaya, profil menit +10..+50, kalibrasi interpolasi bocor.
# Jalankan: python w3_uji_kausal_kontrol.py [keluaran.json]   (default: w3_uji_kausal_kontrol.json di folder ini)
# Diagnostik pembeda "bocor" vs "artefak persistensi" (V6.11, slot tanpa logger r0..r1+5).
# r parsial x(r0+k) ~ S(r1) | info <= r0, k = 1..5 (10..50 mnt), dua himpunan kontrol:
#   dasar : S(r0), S(r0-1j), S(r0-2j), x(r0), x(r0-1j), clim_x(t), clim_S(r1)
#   kaya  : S(r0..r0-5j) [6 laporan], x(r0..r0-60m) [7 slot], clim_x(t), clim_S(r1), clim_x(r0)
# Bocor  -> r tidak turun dengan kontrol kaya & naik menuju 1 dengan k (pola interpolasi).
# Artefak-> r turun menuju 0 dengan kontrol kaya, profil datar/tak naik.
# Kalibrasi: deret interpolasi linear S(r0)->S(r1) (pasti bocor) dengan kontrol yang sama.
import duckdb, numpy as np, pandas as pd, json, sys
D = "C:/Users/ariff/Documents"
SITES = ["banten", "bengkulu", "jambi", "jogja", "kalbar", "semarang"]
VARS = {"suhu": ("aws_temp_c", "synop_temp_c"), "rh": ("aws_rh_pct", "synop_rh_pct"),
        "tekanan": ("aws_pressure_hpa", "synop_pressure_hpa"), "angin": ("aws_wind_speed_ms", "synop_wind_speed_kt")}
con = duckdb.connect(); rows = []

def pr(y, s, X):
    m = np.isfinite(y) & np.isfinite(s) & np.all(np.isfinite(X), axis=1)
    if m.sum() < 200: return None, int(m.sum())
    y, s, X = y[m], s[m], X[m]; X1 = np.column_stack([np.ones(len(y)), X])
    ry = y - X1 @ np.linalg.lstsq(X1, y, rcond=None)[0]; rs = s - X1 @ np.linalg.lstsq(X1, s, rcond=None)[0]
    return round(float(np.corrcoef(ry, rs)[0, 1]), 3), int(m.sum())

for site in SITES:
    d = con.sql(f"select * from '{D}/Balai_data_v6_11/00_data/{site}_full.parquet' order by ts_wib").df()
    pv = con.sql(f"select * from '{D}/Balai_data_v6_11/provenance/{site}_provenance.parquet' order by ts_wib").df()
    ts = pd.to_datetime(d.ts_wib); hm = (ts.dt.month * 1000 + ts.dt.hour * 10 + ts.dt.minute // 10).to_numpy()
    train = (ts.dt.year <= 2023).to_numpy()
    for v, (xc, sc) in VARS.items():
        x = d[xc].to_numpy(float); s = d[sc].to_numpy(float)
        cx = pd.Series(x[train]).groupby(hm[train]).mean().reindex(hm).to_numpy()
        cs_ = pd.Series(s[train]).groupby(hm[train]).mean().reindex(hm).to_numpy()
        rep = np.flatnonzero(np.isfinite(s)); ok = np.diff(rep, prepend=-99) == 6
        k = np.flatnonzero(ok[3:-1] & ok[2:-2] & ok[1:-3] & (np.diff(rep)[3:] == 6)) + 3
        r1 = rep[k]; r0 = r1 - 6
        r1 = r1[r0 >= 36]; r0 = r1 - 6
        nolog = (pv[f"mulus_mode_{v}"].to_numpy() != 0).astype(int); c = np.concatenate([[0], np.cumsum(nolog)])
        msk = (c[r1 + 6] - c[r0]) == (r1 + 6 - r0)
        if msk.sum() < 200: continue
        r1, r0 = r1[msk], r0[msk]
        prof = []
        for lag in range(1, 6):
            t = r0 + lag
            Xb = np.column_stack([s[r0], s[r0 - 6], s[r0 - 12], x[r0], x[r0 - 6], cx[t], cs_[r1]])
            Xk = np.column_stack([s[r0 - 6 * j] for j in range(6)] + [x[r0 - j] for j in range(7)] + [cx[t], cs_[r1], cx[r0]])
            leak = s[r0] + (s[r1] - s[r0]) * lag / 6
            a, n = pr(x[t], s[r1], Xb); b, nk = pr(x[t], s[r1], Xk)
            lb, _ = pr(leak, s[r1], Xb); lk, _ = pr(leak, s[r1], Xk)
            rows.append(dict(situs=site, var=v, menit=10 * lag, n_dasar=n, n_kaya=nk,
                             v6_11_dasar=a, v6_11_kaya=b, bocor_dasar=lb, bocor_kaya=lk))
            prof.append((10 * lag, a, b, lb, lk))
        print(site, v, f"n={msk.sum()}", prof, flush=True)
json.dump(rows, open((sys.argv[1] if len(sys.argv) > 1 else __file__[:-3] + ".json"), "w"), indent=1)
