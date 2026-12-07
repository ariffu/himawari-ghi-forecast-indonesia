# Tahap 118 / w6b — penelusuran selisih radiasi V6.11 vs logger (lanjutan w6 bagian B), read-only.
#  (i)  GHI 'logger' yang tidak cocok dengan median antarberkas: apakah sama dengan rata [t, t+9] SALAH SATU berkas (pilihan berkas)?
#  (ii) DHI/DNI berstatus 'asli' (nilai DB v2): konvensi waktu mana yang paling cocok?
#       [t, t+9] rata, [t-5, t+4] rata, [t-9, t] rata, menit t, menit t-1, menit t+9.
import os, sys, json, zipfile, glob, warnings, duckdb, numpy as np, pandas as pd
warnings.simplefilter("ignore")
OUT = sys.argv[1] if len(sys.argv) > 1 else __file__[:-3] + ".json"
D = r"C:\Users\ariff\Documents"; V = os.path.join(D, "Balai_data_v6_11"); WL = os.path.join(D, r"_Arsip_Balai_v5\data\work_logger_long")
ZD = os.path.join(D, "6site_data_asrs"); SITES = ["banten", "bengkulu", "jambi", "jogja", "kalbar", "semarang"]
con = duckdb.connect(); res = {"ghi_pilihan_berkas": [], "konvensi_dhi_dni": []}

def long_of(s):
    L = pd.read_parquet(os.path.join(WL, "logger_long_79.parquet" if s == "banten" else f"logger_long_{s}.parquet"), columns=["ts", "ghi", "dhi", "dni", "file"])
    L["file"] = L.file.astype(str)
    if s == "bengkulu":
        Z = zipfile.ZipFile(next(z for z in glob.glob(os.path.join(ZD, "*.zip")) if "BENGKULU" in z)); tb = next(i.filename for i in Z.infolist() if "tb_data_log" in i.filename)
        t = pd.read_csv(Z.open(tb), sep=";", na_values=["NULL"], low_memory=False, usecols=["local_date_time", "ch_1", "ch_2", "ch_3"])
        t["ts"] = pd.to_datetime(t.local_date_time, errors="coerce"); t = t.dropna(subset=["ts"]).drop_duplicates("ts")
        L = pd.concat([L[~L.file.str.contains("tb_data_log")], pd.DataFrame(dict(ts=t.ts, ghi=pd.to_numeric(t.ch_1, errors="coerce"),
              dhi=pd.to_numeric(t.ch_2, errors="coerce"), dni=pd.to_numeric(t.ch_3, errors="coerce"), file="tb_data_log(ch_1)"))])
    cad = L.groupby("file").ts.apply(lambda v: v.sort_values().diff().dt.total_seconds().median() / 60)
    return L[L.file.map(cad) < 5]

def slot_series(m, idx, kind):
    """m: deret 1 menit (asfreq). Kembalikan nilai per slot label t menurut konvensi."""
    if kind == "rata[t,t+9]": r = m.rolling(10, min_periods=8).mean(); return r.reindex(idx + pd.Timedelta(minutes=9)).to_numpy()
    if kind == "rata[t-5,t+4]": r = m.rolling(10, min_periods=8).mean(); return r.reindex(idx + pd.Timedelta(minutes=4)).to_numpy()
    if kind == "rata[t-9,t]": r = m.rolling(10, min_periods=8).mean(); return r.reindex(idx).to_numpy()
    k = {"menit t": 0, "menit t-1": -1, "menit t+9": 9}[kind]; return m.reindex(idx + pd.Timedelta(minutes=k)).to_numpy()

KINDS = ["rata[t,t+9]", "rata[t-5,t+4]", "rata[t-9,t]", "menit t", "menit t-1", "menit t+9"]
if __name__ == "__main__":
    for s in SITES:
        L = long_of(s)
        F = con.sql(f"select ts_wib, ghi_wm2, dhi_wm2, dni_wm2, ghi_origin, solar_elev_deg e from '{V}/00_data/{s}_full.parquet' order by ts_wib").df().set_index("ts_wib")
        P = con.sql(f"select ts_wib, dhi_status, dni_status from '{V}/provenance/{s}_provenance.parquet' order by ts_wib").df().set_index("ts_wib")
        idx = F.index
        # (i) GHI: median antarberkas vs tiap berkas
        med = L.dropna(subset=["ghi"]).groupby("ts").ghi.median().asfreq("1min")
        Rm = slot_series(med, idx, "rata[t,t+9]")
        q = F.ghi_origin.eq("logger").to_numpy() & (F.e > 5).to_numpy() & np.isfinite(Rm) & F.ghi_wm2.notna().to_numpy()
        bad = q & (np.abs(F.ghi_wm2.to_numpy() - Rm) >= 1.5)
        best = np.full(len(idx), np.inf); which = np.full(len(idx), "", dtype=object)
        for fn, g in L.dropna(subset=["ghi"]).groupby("file"):
            m = g.drop_duplicates("ts").set_index("ts").ghi.sort_index().asfreq("1min")
            for kind in ("rata[t,t+9]", "rata[t-5,t+4]", "menit t"):
                r = slot_series(m, idx, kind); dlt = np.abs(F.ghi_wm2.to_numpy() - r)
                upd = bad & np.isfinite(dlt) & (dlt < best); best[upd] = dlt[upd]; which[upd] = f"{kind}"
        yr = idx.year.to_numpy()
        for th in sorted(set(yr[bad])):
            k = bad & (yr == th)
            exp = pd.Series(which[k & (best < 1.5)]).value_counts().to_dict()
            res["ghi_pilihan_berkas"].append(dict(situs=s, tahun=int(th), slot_logger=int((q & (yr == th)).sum()), tidak_cocok_median=int(k.sum()),
                sama_salah_satu_berkas_1p5=int((k & (best < 1.5)).sum()), konvensi_berkas_yang_cocok=exp, tetap_tak_terjelaskan=int((k & (best >= 1.5)).sum())))
        print("i", s, [(r["tahun"], r["tidak_cocok_median"], r["sama_salah_satu_berkas_1p5"], r["konvensi_berkas_yang_cocok"]) for r in res["ghi_pilihan_berkas"] if r["situs"] == s], flush=True)
        # (ii) DHI/DNI asli: konvensi waktu
        for ch, col, st in [("dhi", "dhi_wm2", "dhi_status"), ("dni", "dni_wm2", "dni_status")]:
            mm = L.dropna(subset=[ch]).groupby("ts")[ch].median().asfreq("1min")
            mask = P[st].reindex(idx).eq("asli").to_numpy() & (F.e > 5).to_numpy() & F[col].notna().to_numpy()
            for th in sorted(set(yr[mask])):
                k = mask & (yr == th); row = dict(situs=s, kanal=ch, tahun=int(th), slot_asli=int(k.sum()))
                for kind in KINDS:
                    r = slot_series(mm, idx, kind)[k]; v = F[col].to_numpy()[k]; ok = np.isfinite(r)
                    row[kind] = round(float((np.abs(v[ok] - r[ok]) < 1.5).mean()), 3) if ok.sum() > 100 else None
                res["konvensi_dhi_dni"].append(row)
        print("ii", s, [(r["kanal"], r["tahun"], max(KINDS, key=lambda z: r[z] or 0), max(r[z] or 0 for z in KINDS)) for r in res["konvensi_dhi_dni"] if r["situs"] == s], flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, default=str)
    print("SELESAI")
