# Tahap 118 / w7 — kausalitas hujan isian maju V6.8 (Jogja, Semarang), read-only.
#  1. Replikasi deterministik: hujan di slot isian = laju laporan SYNOP terakhir T <= t (RR3/18 bila t-T < 180 mnt,
#     selain itu RR6/36 bila t-T < 360 mnt), dari tabel SYNOP L4. Hanya memakai T <= t -> kausal bila cocok.
#  2. Uji antisipasi: r parsial hujan(t) ~ RR3(T1) [laporan berikutnya] | RR3(T0), RR3(T0-3j), RR6(T0).
#     Kalibrasi: V6.7 (isian mundur 'synop_disagg', bocor menurut DESAIN_107) pada slot yang sama.
#  3. RR3 L4 Jogja vs berkas mentah Mlati (rainfall_last_mm, UTC).
import os, sys, json, duckdb, numpy as np, pandas as pd
OUT = sys.argv[1] if len(sys.argv) > 1 else __file__[:-3] + ".json"
D = r"C:\Users\ariff\Documents"
L4 = os.path.join(D, r"Balai Obsidian\Balai\solardata_new_v2\solar_harmonised_clpbanten_v2.duckdb")
SRC = dict(jogja=("jogja.synop_jogja", "timestamp_wib"), semarang=("semarang.synop_semarang", "data_timestamp_wib"))
con = duckdb.connect(); c4 = duckdb.connect(L4, read_only=True); res = {"replikasi": [], "antisipasi": [], "mlati": None}

def pr(y, s, X):
    m = np.isfinite(y) & np.isfinite(s) & np.all(np.isfinite(X), axis=1)
    if m.sum() < 100: return None, int(m.sum())
    y, s, X = y[m], s[m], X[m]; X1 = np.column_stack([np.ones(len(y)), X])
    ry = y - X1 @ np.linalg.lstsq(X1, y, rcond=None)[0]; rs = s - X1 @ np.linalg.lstsq(X1, s, rcond=None)[0]
    return round(float(np.corrcoef(ry, rs)[0, 1]), 3), int(m.sum())

for s, (tab, tc) in SRC.items():
    d = con.sql(f"select ts_wib, aws_rain_mm from '{D}/Balai_data_v6_11/00_data/{s}_full.parquet' order by ts_wib").df()
    d7 = con.sql(f"select ts_wib, aws_rain_mm r7 from '{D}/Balai_data_v6_7/00_data/{s}_full.parquet' order by ts_wib").df()
    p = con.sql(f"select ts_wib, hujan_isi_maju from '{D}/Balai_data_v6_11/provenance/{s}_provenance.parquet' order by ts_wib").df()
    t = pd.DatetimeIndex(d.ts_wib).as_unit("ns")          # asi8 dalam nanodetik (DuckDB -> pandas memberi mikrodetik)
    S = c4.sql(f"select {tc} as t, synop_rainfall_last_mm rr3, synop_rainfall_6h_mm rr6 from {tab}").df()
    S["t"] = pd.to_datetime(S.t); S = S.drop_duplicates("t").set_index("t").reindex(t)
    rr3 = S.rr3.where((S.rr3 >= 0) & (S.rr3 < 300)).to_numpy(float); rr6 = S.rr6.where((S.rr6 >= 0) & (S.rr6 < 400)).to_numpy(float)
    # 1. replikasi independen aturan isian maju
    exp = np.full(len(t), np.nan)
    for rr, n, w in ((rr6, 36, 360), (rr3, 18, 180)):     # RR3 menimpa RR6
        last = pd.Series(np.where(np.isfinite(rr), rr / n, np.nan)).ffill().to_numpy()
        t0 = pd.Series(np.where(np.isfinite(rr), t.asi8, np.nan)).ffill().to_numpy()
        age = (t.asi8 - t0) / 6e10
        ok = np.isfinite(age) & (age < w); exp = np.where(ok, last, exp)
    fill = p.hujan_isi_maju.fillna(False).to_numpy(bool); x = d.aws_rain_mm.to_numpy(float)
    k = fill & np.isfinite(x)
    res["replikasi"].append(dict(situs=s, slot_isian=int(fill.sum()), terisi=int(k.sum()),
        sama_dengan_aturan_kausal=round(float(np.mean(np.isclose(x[k], exp[k], atol=1e-6))), 5),
        isian_kosong=int((fill & ~np.isfinite(x)).sum())))
    # 2. antisipasi: laporan RR3 berikutnya
    rep = np.flatnonzero(np.isfinite(rr3)); idx = np.flatnonzero(fill)
    j1 = np.searchsorted(rep, idx, side="right"); j0 = j1 - 1
    v = (j0 >= 1) & (j1 < len(rep)); idx, j0, j1 = idx[v], j0[v], j1[v]
    T0, T1, Tm = rep[j0], rep[j1], rep[j0 - 1]
    v = (T1 - idx) <= 18; idx, T0, T1, Tm = idx[v], T0[v], T1[v], Tm[v]   # t berada dalam periode yang dilaporkan T1
    r6l = pd.Series(rr6).ffill().to_numpy()
    X = np.column_stack([rr3[T0], rr3[Tm], r6l[T0]])
    a, n = pr(x[idx], rr3[T1], X); b, _ = pr(d7.r7.to_numpy(float)[idx], rr3[T1], X)
    res["antisipasi"].append(dict(situs=s, n=n, r_v6_11=a, r_v6_7_bocor=b))
    print(s, res["replikasi"][-1], res["antisipasi"][-1], flush=True)
    if s == "jogja":
        R = pd.read_csv(r"C:\Users\ariff\Downloads\synop staklim mlati 22-25.csv", usecols=["data_timestamp", "rainfall_last_mm", "rainfall_6h_rrr"], low_memory=False)
        R["t"] = pd.to_datetime(R.data_timestamp, errors="coerce") + pd.Timedelta(hours=7); R = R.dropna(subset=["t"]).drop_duplicates("t").set_index("t")
        m = pd.DataFrame({"l4": S.rr3, "l4_6": S.rr6}).join(R, how="inner")
        b3 = m.l4.notna() & pd.to_numeric(m.rainfall_last_mm, errors="coerce").notna()
        b6 = m.l4_6.notna() & pd.to_numeric(m.rainfall_6h_rrr, errors="coerce").notna()
        res["mlati"] = dict(rr3_keduanya=int(b3.sum()), rr3_sama=int((b3 & (np.abs(m.l4 - pd.to_numeric(m.rainfall_last_mm, errors="coerce")) < 0.05)).sum()),
                            rr6_keduanya=int(b6.sum()), rr6_sama=int((b6 & (np.abs(m.l4_6 - pd.to_numeric(m.rainfall_6h_rrr, errors="coerce")) < 0.05)).sum()))
        print("mlati", res["mlati"], flush=True)
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
print("SELESAI")
