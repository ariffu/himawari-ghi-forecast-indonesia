# Tahap 118 / w8 — kausalitas jalur koreksi bias logger V6.5 (read-only).
# Kode (102_v6_5/l1_bangun_v65.py): b = rolling('7D', min_periods=20).median(AWS - SYNOP*) di jam laporan (jendela pandas (t-7h, t]),
# lalu ke_semua = ffill ke semua slot -> kausal secara konstruksi. Uji empiris:
#  1. Replikasi: b_rep dari V6.3 (AWS) dan SYNOP V6.11 dengan aturan yang sama; banding dengan met_bias_* tersimpan di provenance V6.11.
#  2. Granger: r parsial(met_bias(r), E_depan | b_rep(r)) di jam laporan, E_depan = median residu (r, r+7h].
#     Kalibrasi: b_terpusat = median residu (r-3,5h, r+3,5h] (pasti bocor) dengan uji yang sama.
# Suhu, RH, tekanan aditif (b dikurangkan); angin multiplikatif (k = sum S / sum AWS, 7 hari).
import os, sys, json, duckdb, numpy as np, pandas as pd
OUT = sys.argv[1] if len(sys.argv) > 1 else __file__[:-3] + ".json"
D = r"C:\Users\ariff\Documents"; con = duckdb.connect(); rows = []
SITES = ["banten", "bengkulu", "jambi", "jogja", "kalbar", "semarang"]
VARS = {"suhu": ("aws_temp_c", "synop_temp_c"), "rh": ("aws_rh_pct", "synop_rh_pct"), "tekanan": ("aws_pressure_hpa", "synop_pressure_hpa"), "angin": ("aws_wind_speed_ms", "synop_wind_speed_kt")}

def pr(y, s, X):
    m = np.isfinite(y) & np.isfinite(s) & np.all(np.isfinite(X), axis=1)
    if m.sum() < 300: return None, int(m.sum())
    y, s, X = y[m], s[m], X[m]; X1 = np.column_stack([np.ones(len(y)), X])
    ry = y - X1 @ np.linalg.lstsq(X1, y, rcond=None)[0]; rs = s - X1 @ np.linalg.lstsq(X1, s, rcond=None)[0]
    if ry.std() < 1e-9 or rs.std() < 1e-9: return 0.0, int(m.sum())
    return round(float(np.corrcoef(ry, rs)[0, 1]), 3), int(m.sum())

def fwd(series, days):
    """statistik jendela (t, t+days] dari deret berindeks waktu, via pembalikan waktu."""
    r = series[::-1]; r.index = pd.Timestamp("2100-01-01") - r.index
    out = r.rolling(f"{days}D", closed="left", min_periods=20).median() if days else None
    out = out[::-1]; out.index = series.index; return out

for s in SITES:
    a = con.sql(f"select * from '{D}/Balai_data_v6_11/00_data/{s}_full.parquet' order by ts_wib").df()
    o = con.sql(f"select * from '{D}/Balai_data_v6_3/00_data/{s}_full.parquet' order by ts_wib").df()
    p = con.sql(f"select * from '{D}/Balai_data_v6_11/provenance/{s}_provenance.parquet' order by ts_wib").df()
    t = pd.DatetimeIndex(a.ts_wib)
    for v, (xc, sc) in VARS.items():
        A = o[xc].to_numpy(float); S = a[sc].to_numpy(float) * (0.514444 if v == "angin" else 1.0)
        mb = p[f"met_bias_{v}"].to_numpy(float); netral = 1.0 if v == "angin" else 0.0
        aktif = np.isfinite(mb) & (np.abs(mb - netral) > 1e-6)
        rep = np.isfinite(S) & np.isfinite(A) & (S >= 1 if v == "angin" else True)
        if aktif.sum() < 1000: continue
        if v == "angin":
            R = pd.DataFrame({"s": S, "a": A}, index=t)[rep]
            brep = (R.s.rolling("7D", min_periods=20).sum() / R.a.rolling("7D", min_periods=20).sum()).clip(0.5, 2.0)
            e = pd.Series(np.log(R.s / R.a.clip(lower=0.1)).to_numpy(), index=R.index)
        else:
            e = pd.Series(A - S, index=t)[rep]; brep = e.rolling("7D", min_periods=20).median()
        bfull = brep.reindex(t).ffill().to_numpy()
        # 1. replikasi (tekanan: SYNOP* = SYNOP + c, c konstan -> bandingkan sesudah konstanta dihilangkan)
        k = aktif & np.isfinite(bfull)
        off = float(np.median(mb[k] - bfull[k])) if v == "tekanan" else 0.0
        dif = mb[k] - (bfull[k] + off)
        tol = 0.02 if v != "angin" else 0.02
        # 2. Granger di jam laporan
        ri = np.flatnonzero(rep & aktif); tr = t[ri]
        E = e.reindex(tr).to_numpy()
        es = e.copy(); depan = fwd(es, 7).reindex(tr).to_numpy()
        terpusat = es.rolling("7D", center=True, min_periods=20).median().reindex(tr).to_numpy() if hasattr(es.rolling("7D", center=True, min_periods=20), "median") else None
        X = np.column_stack([bfull[ri]])
        g, n = pr(mb[ri], depan, X); gc, _ = pr(terpusat, depan, X)
        rows.append(dict(situs=s, var=v, slot_terkoreksi=int(aktif.sum()), replikasi_r=round(float(np.corrcoef(mb[k], bfull[k])[0, 1]), 5),
            replikasi_sama_tol=round(float((np.abs(dif) < tol).mean()), 4), konstanta_tekanan=round(off, 3) if v == "tekanan" else None,
            granger_n=n, r_parsial_bias_vs_depan=g, kalibrasi_terpusat_bocor=gc))
        print(rows[-1], flush=True)
json.dump(rows, open(OUT, "w", encoding="utf-8"), indent=1)
print("SELESAI")
