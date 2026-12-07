# Tahap 118 / w6 — kecocokan V6.11 dengan arsip mentah (read-only).
#  A. zip -> logger_long: parse independen sampel berkas TOA5 1 menit langsung dari zip 6site_data_asrs, bandingkan per menit.
#  B. logger_long -> V6.11: semua slot ghi_origin='logger' (dan DHI/DNI berstatus asli) vs rata [t, t+9] median antarberkas per menit.
#     Bengkulu: berkas tb_data_log dibaca langsung dari zip (kanal benar ch_1..ch_4, tahap 83/84).
#  C. SYNOP: nilai laporan V6.11 vs std.synop_clean_hourly (L4) vs berkas mentah pengguna (Bengkulu job_13401, Jogja Mlati; UTC).
# Jalankan: python w6_arsip_mentah.py [keluaran.json]
import os, sys, io, csv, glob, json, zipfile, warnings, duckdb, numpy as np, pandas as pd
warnings.simplefilter("ignore")
OUT = sys.argv[1] if len(sys.argv) > 1 else __file__[:-3] + ".json"
D = r"C:\Users\ariff\Documents"; V = os.path.join(D, "Balai_data_v6_11")
ZD = os.path.join(D, "6site_data_asrs"); WL = os.path.join(D, r"_Arsip_Balai_v5\data\work_logger_long")
L4 = os.path.join(D, r"Balai Obsidian\Balai\solardata_new_v2\solar_harmonised_clpbanten_v2.duckdb")
DL = r"C:\Users\ariff\Downloads"
SITES = ["banten", "bengkulu", "jambi", "jogja", "kalbar", "semarang"]
ZIPKEY = dict(banten="BANTEN", bengkulu="BENGKULU", jambi="JAMBI", jogja="YOGYAKARTA", kalbar="KALIMANTAN", semarang="JAWA TENGAH")
res = {"A_zip_vs_logger_long": [], "B_v611_vs_logger": [], "C_synop": []}
zips = {s: next(z for z in glob.glob(os.path.join(ZD, "*.zip")) if ZIPKEY[s] in z) for s in SITES}
base = lambda p: p.replace("\\", "/").rsplit("/", 1)[-1].lower()

def long_of(s):
    f = os.path.join(WL, "logger_long_79.parquet" if s == "banten" else f"logger_long_{s}.parquet")
    L = pd.read_parquet(f, columns=["ts", "ghi", "dhi", "dni", "file"]); L["file"] = L.file.astype(str)
    return L

def toa5(Z, name):
    raw = Z.open(name).read().decode("utf-8", "replace").splitlines()
    if len(raw) < 6 or not raw[0].startswith('"TOA5"'): return None, "bukan TOA5"
    hdr = next(csv.reader([raw[1]])); row = next(csv.reader([raw[4]]))
    if len(hdr) != len(row): return None, f"header {len(hdr)} != baris {len(row)}"
    g = [c for c in hdr if "global" in c.lower() and "avg" in c.lower()]
    if not g: return None, "tanpa kolom global avg"
    it, ig, nh = hdr.index("TIMESTAMP"), hdr.index(g[0]), len(hdr); ts, gv, bad = [], [], 0
    for r in csv.reader(raw[4:]):
        if len(r) != nh: bad += 1; continue
        ts.append(r[it]); gv.append(r[ig])
    d = pd.DataFrame({"ts": pd.to_datetime(ts, errors="coerce"), "g": pd.to_numeric(pd.Series(gv).replace("NAN", np.nan), errors="coerce")})
    return d.dropna(subset=["ts"]), f"{g[0]} (baris rusak dilewati {bad})"

# ---------- A. sampel zip -> logger_long
rng = np.random.default_rng(118)
for s in SITES:
    Z = zipfile.ZipFile(zips[s]); L = long_of(s); L["b"] = L.file.map(base)
    cands = [i.filename for i in Z.infolist() if i.filename.lower().endswith((".csv", ".dat", ".txt")) and "tb_data_log" not in i.filename]
    by_year = {}
    for n in cands:
        y = next((p for p in n.split("/") if p.isdigit() and len(p) == 4), "?"); by_year.setdefault(y, []).append(n)
    for y, ns in sorted(by_year.items()):
        for n in rng.permutation(ns)[:3]:
            try: d, info = toa5(Z, n)
            except Exception as ex: d, info = None, f"galat baca: {str(ex)[:80]}"
            row = dict(situs=s, tahun=y, berkas=n.rsplit("/", 1)[-1], kolom=info)
            if d is None: res["A_zip_vs_logger_long"].append({**row, "status": "dilewati"}); continue
            l = L[L.b == base(n)]
            if l.empty: res["A_zip_vs_logger_long"].append({**row, "status": "tidak ada di logger_long", "n_menit": len(d)}); continue
            best = None
            for off in (0, 7, -7):
                m = d.assign(ts=d.ts + pd.Timedelta(hours=off)).merge(l[["ts", "ghi"]], on="ts")
                m = m[m.g.notna() & m.ghi.notna()]
                if len(m) and (best is None or len(m) > best[1]):
                    best = (off, len(m), float((np.abs(m.g - m.ghi) <= 0.01).mean()), float(np.abs(m.g - m.ghi).max()))
            res["A_zip_vs_logger_long"].append({**row, "status": "dibandingkan", "n_menit_zip": len(d), "geser_jam": best[0] if best else None,
                "n_cocok_waktu": best[1] if best else 0, "porsi_sama_0p01": round(best[2], 5) if best else None, "selisih_maks": round(best[3], 3) if best else None})
    print("A", s, pd.DataFrame([r for r in res["A_zip_vs_logger_long"] if r["situs"] == s]).groupby("status").size().to_dict(), flush=True)

# ---------- B. logger_long (+ tb_data_log Bengkulu dari zip) -> V6.11
con = duckdb.connect()
for s in SITES:
    L = long_of(s)
    if s == "bengkulu":
        Z = zipfile.ZipFile(zips[s]); tb = next(i.filename for i in Z.infolist() if "tb_data_log" in i.filename)
        t = pd.read_csv(Z.open(tb), sep=";", na_values=["NULL"], low_memory=False, usecols=["local_date_time", "ch_1", "ch_2", "ch_3"])
        t["ts"] = pd.to_datetime(t.local_date_time, errors="coerce"); t = t.dropna(subset=["ts"]).drop_duplicates("ts")
        L = pd.concat([L[~L.file.str.contains("tb_data_log")], pd.DataFrame(dict(ts=t.ts, ghi=pd.to_numeric(t.ch_1, errors="coerce"),
              dhi=pd.to_numeric(t.ch_2, errors="coerce"), dni=pd.to_numeric(t.ch_3, errors="coerce"), file="tb_data_log(ch_1, dari zip)"))])
    cad = L.groupby("file").ts.apply(lambda v: v.sort_values().diff().dt.total_seconds().median() / 60)
    M = L[L.file.map(cad) < 5]
    F = con.sql(f"select ts_wib, ghi_wm2, dhi_wm2, dni_wm2, ghi_origin, solar_elev_deg e from '{V}/00_data/{s}_full.parquet' order by ts_wib").df().set_index("ts_wib")
    P = con.sql(f"select ts_wib, dhi_status, dni_status from '{V}/provenance/{s}_provenance.parquet' order by ts_wib").df().set_index("ts_wib")
    for ch, col, mask in [("ghi", "ghi_wm2", F.ghi_origin.eq("logger")), ("dhi", "dhi_wm2", P.dhi_status.reindex(F.index).eq("asli")), ("dni", "dni_wm2", P.dni_status.reindex(F.index).eq("asli"))]:
        gm = M.dropna(subset=[ch]).groupby("ts")[ch].median().asfreq("1min")
        R = gm.rolling(10, min_periods=8).mean().reindex(F.index + pd.Timedelta(minutes=9)); R.index = F.index
        q = F[mask & (F.e > 5)].copy(); q["r"] = R.reindex(q.index); q["th"] = q.index.year
        for th, g in q.groupby("th"):
            k = g.r.notna() & g[col].notna(); dif = (g[col] - g.r)[k]
            res["B_v611_vs_logger"].append(dict(situs=s, kanal=ch, tahun=int(th), slot_siang=len(g), ada_logger_1m=round(float(k.mean()), 4),
                cocok_1p5=round(float((dif.abs() < 1.5).mean()), 4) if len(dif) else None, cocok_5=round(float((dif.abs() < 5).mean()), 4) if len(dif) else None,
                rmse=round(float(np.sqrt((dif ** 2).mean())), 2) if len(dif) else None, bias=round(float(dif.mean()), 2) if len(dif) else None))
    print("B", s, [(r["kanal"], r["tahun"], r["cocok_1p5"], r["rmse"]) for r in res["B_v611_vs_logger"] if r["situs"] == s], flush=True)

# ---------- C. SYNOP
c4 = duckdb.connect(L4, read_only=True)
SH = c4.sql("select * from std.synop_clean_hourly").df()
COLS = ["synop_temp_c", "synop_rh_pct", "synop_pressure_hpa", "synop_wind_speed_kt", "synop_wind_dir_deg", "synop_cloud_cover_oktas", "synop_visibility_km", "synop_cl", "synop_cm", "synop_ch", "synop_present_weather_ww"]
RAWU = {"bengkulu": (os.path.join(DL, "job_13401.csv"), {"synop_temp_c": "temp_drybulb_c_tttttt", "synop_rh_pct": "relative_humidity_pc", "synop_pressure_hpa": "pressure_qff_mb_derived", "synop_wind_speed_kt": "wind_speed_ff"}),
        "jogja": (os.path.join(DL, "synop staklim mlati 22-25.csv"), {"synop_temp_c": "temp_drybulb_c_tttttt", "synop_rh_pct": "relative_humidity_pc", "synop_pressure_hpa": "pressure_qfe_mb_derived", "synop_wind_speed_kt": "wind_speed_ff", "synop_cloud_cover_oktas": "cloud_cover_oktas_m"})}
for s in SITES:
    F = con.sql(f"select ts_wib, {', '.join(COLS)} from '{V}/00_data/{s}_full.parquet'").df()
    P = con.sql(f"select * from '{V}/provenance/{s}_provenance.parquet'").df()
    F = F.merge(P[["ts_wib"] + [c for c in P.columns if c.startswith(("met_synop_dibuang", "synop_awan", "synop_okta"))]], on="ts_wib")
    rep = F[P.synop_asof_umur_mnt.eq(0).to_numpy()]
    H = SH[SH.site_id == s].drop(columns=["site_id"]).add_suffix("_l4").rename(columns={"ts_wib_l4": "ts_wib"})
    m = rep.merge(H, on="ts_wib", how="left")
    for c in COLS:
        a, b = pd.to_numeric(m[c], errors="coerce"), pd.to_numeric(m.get(c + "_l4"), errors="coerce")
        both = a.notna() & b.notna(); same = both & (np.abs(a - b) < 1e-6)
        diffm = both & ~same
        why = {}
        for flag in [x for x in m.columns if x.startswith(("met_synop_dibuang", "synop_awan", "synop_okta"))]:
            fl = m[flag]; fl = fl.astype(bool) if fl.dtype == bool else fl.notna() & fl.astype(str).ne("False") & fl.astype(str).ne("")
            k = int((diffm & fl).sum())
            if k: why[flag] = k
        res["C_synop"].append(dict(situs=s, kolom=c, banding="V6.11 vs std.synop_clean_hourly", laporan=int(len(m)), keduanya_ada=int(both.sum()),
            sama=int(same.sum()), beda=int(diffm.sum()), hanya_v611=int((a.notna() & b.isna()).sum()), hanya_l4=int((a.isna() & b.notna()).sum()), beda_dijelaskan_penanda=why))
    if s in RAWU:
        f, mp = RAWU[s]; R = pd.read_csv(f, low_memory=False)
        R["ts_wib"] = pd.to_datetime(R.data_timestamp, errors="coerce") + pd.Timedelta(hours=7); R = R.dropna(subset=["ts_wib"]).drop_duplicates("ts_wib")
        m2 = rep.merge(R, on="ts_wib", how="inner")
        for c, rc in mp.items():
            if rc not in m2: continue
            a, b = pd.to_numeric(m2[c], errors="coerce"), pd.to_numeric(m2[rc], errors="coerce"); both = a.notna() & b.notna()
            res["C_synop"].append(dict(situs=s, kolom=c, banding=f"V6.11 vs {os.path.basename(f)}:{rc}", laporan=int(len(m2)), keduanya_ada=int(both.sum()),
                sama=int((both & (np.abs(a - b) < 0.05)).sum()), beda=int((both & (np.abs(a - b) >= 0.05)).sum()),
                beda_median=round(float((a - b)[both & (np.abs(a - b) >= 0.05)].median()), 3) if (both & (np.abs(a - b) >= 0.05)).any() else 0))
    print("C", s, [(r["kolom"], r["banding"][:22], r["sama"], r["beda"]) for r in res["C_synop"] if r["situs"] == s], flush=True)

json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, default=str)
print("SELESAI", OUT)
