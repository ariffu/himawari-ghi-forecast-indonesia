# Tahap 118 / w9 — uji potong memakai fungsi build asli V6.5 (102_v6_5/l1_bangun_v65.proses), di memori, read-only.
# Beda dengan uji internal tahap 102: (1) AWS DAN SYNOP sesudah titik potong T dihapus; (2) keputusan 'minggu rusak' (gagal)
# DIHITUNG ULANG dari data terpotong, tidak dioper dari run penuh; (3) titik potong di tengah minggu yang benar-benar 'gagal'
# (Rabu 12.05) selain titik acak. Parameter tahun latih (klimatologi, konstanta c) dioper (sah).
# Kausal penuh -> semua keluaran dan met_bias_* untuk t <= T identik dengan run penuh.
# Jalankan dengan PYTHONDONTWRITEBYTECODE=1 agar tidak membuat __pycache__ di folder tahap 100/102.
import os, sys, json, copy, numpy as np, pandas as pd
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(B, "102_v6_5")); sys.path.insert(0, os.path.join(B, "100_meteo_synop"))
import l1_bangun_v65 as L65                       # blok __main__ tidak dijalankan -> tidak ada berkas yang ditulis
OUT = sys.argv[1] if len(sys.argv) > 1 else __file__[:-3] + ".json"
V3 = r"C:\Users\ariff\Documents\Balai_data_v6_3"; rows = []
AWS = ["aws_temp_c", "aws_rh_pct", "aws_pressure_hpa", "aws_wind_speed_ms", "aws_wind_dir_deg"]
ACAK = ["2024-03-04 08:15", "2024-03-07 13:35", "2025-06-19 12:25"]
KEY = dict(suhu="T", rh="H", tekanan="P", angin="W")

def rabu(kw):
    y, w = divmod(int(kw), 100); return pd.Timestamp.fromisocalendar(y, w, 3) + pd.Timedelta(hours=12, minutes=5)

for s in L65.S_:
    d0 = pd.read_parquet(os.path.join(V3, "00_data", f"{s}_full.parquet")); pv3 = pd.read_parquet(os.path.join(V3, "provenance", f"{s}_provenance.parquet"))
    X, PV, gagal, Lg, ref, TT = L65.proses(d0, s, prov=pv3); t = pd.DatetimeIndex(d0.ts_wib)
    kun = t.isocalendar().year.to_numpy() * 100 + t.isocalendar().week.to_numpy(); lat = np.asarray(t.year <= 2023)
    TT2 = copy.deepcopy(TT)
    for v, k in KEY.items():                      # klimatologi cadangan bila data terpotong memunculkan minggu gagal baru
        if v not in TT2["klim"]: TT2["klim"][v] = L65.klim(np.asarray(X[k], float), t, lat & np.isfinite(np.asarray(X[k], float)))
    cuts = [(c, "acak") for c in ACAK]
    for v in ("suhu", "rh", "tekanan", "angin"):
        wk = sorted(w for w in gagal.get(v, set()) if 202201 < w < 202552)
        for w in [wk[i] for i in np.linspace(0, len(wk) - 1, min(3, len(wk))).astype(int)] if wk else []:
            cuts.append((str(rabu(w)), f"tengah minggu gagal {v} {w}"))
    for cut, jenis in cuts:
        T = pd.Timestamp(cut); cc = np.asarray(t > T); dc = d0.copy()
        for c in [c for c in d0.columns if c.startswith("synop_")] + AWS: dc.loc[cc, c] = np.nan
        for mode, g_in in (("gagal_dioper (uji asli)", gagal), ("gagal_dihitung_ulang", None)):
            Xc, PVc, gc, *_ = L65.proses(dc, s, g_in, TT2, pv3)
            pre = ~cc; wkT = kun == kun[np.flatnonzero(pre)[-1]]
            row = dict(situs=s, potong=cut, jenis=jenis, mode=mode, total_beda=0)
            for k_ in X:
                a, b = np.asarray(X[k_], float)[pre], np.asarray(Xc[k_], float)[pre]
                beda = ~np.isclose(a, b, atol=1e-9, equal_nan=True); row["total_beda"] += int(beda.sum())
                if beda.any(): row[f"beda_{k_}"] = int(beda.sum()); row[f"beda_{k_}_minggu_T"] = int((beda & wkT[pre]).sum()); row[f"beda_{k_}_paling_awal_jam_sebelum_T"] = round(float((T - t[pre][beda].min()) / pd.Timedelta(hours=1)), 1)
            for k_ in [k for k in PV if k.startswith("met_bias")]:
                n = int((~np.isclose(np.asarray(PV[k_], float)[pre], np.asarray(PVc[k_], float)[pre], atol=1e-7, equal_nan=True)).sum())
                row["total_beda"] += n
                if n: row[f"beda_{k_}"] = n
            if g_in is None:
                wT = int(kun[np.flatnonzero(pre)[-1]])
                row["minggu_T_gagal_penuh_vs_terpotong"] = {v: [wT in gagal[v], wT in gc[v]] for v in gagal}
            rows.append(row); print(json.dumps(row, default=str), flush=True)
json.dump(rows, open(OUT, "w", encoding="utf-8"), indent=1, default=str)
R = pd.DataFrame(rows); print("\nRINGKAS:\n", R.groupby(["mode", R.jenis.str.startswith("tengah")]).total_beda.agg(["count", "sum", "max"]))
print("SELESAI")
