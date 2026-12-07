# Tahap 118 / w6c — sifat selisih radiasi yang tidak cocok di w6/w6b (read-only).
#  (a) DHI/DNI berstatus 'asli' vs logger: r, RMSE, rasio jumlah per konvensi waktu -> geser waktu, skala, atau nilai hasil perbaikan DB v2?
#      Dibandingkan juga dengan nilai DB v2 di L4 (std.model_base_10min) untuk memastikan 'asli' = DB v2.
#  (b) GHI Bengkulu 2022: V6.11 vs tb_data_log kanal ch_1 dan ch_5, geser -60..+60 menit; vs DB v2 (L4).
import os, sys, json, zipfile, glob, warnings, duckdb, numpy as np, pandas as pd
warnings.simplefilter("ignore"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w6b_telusur_radiasi import long_of, slot_series, KINDS, V, D, ZD
OUT = sys.argv[1] if len(sys.argv) > 1 else __file__[:-3] + ".json"
L4 = os.path.join(D, r"Balai Obsidian\Balai\solardata_new_v2\solar_harmonised_clpbanten_v2.duckdb")
con = duckdb.connect(); c4 = duckdb.connect(L4, read_only=True); res = {"a_dhi_dni": [], "b_bengkulu_2022": []}
B4 = c4.sql("select site_id, ts_wib, dhi_wm2 dhi_l4, dni_wm2 dni_l4, ghi_wm2 ghi_l4 from std.model_base_10min").df()
for s in ["bengkulu", "jambi", "jogja", "kalbar", "semarang"]:
    L = long_of(s)
    F = con.sql(f"select ts_wib, ghi_wm2, dhi_wm2, dni_wm2, solar_elev_deg e from '{V}/00_data/{s}_full.parquet' order by ts_wib").df().set_index("ts_wib")
    P = con.sql(f"select ts_wib, dhi_status, dni_status from '{V}/provenance/{s}_provenance.parquet' order by ts_wib").df().set_index("ts_wib")
    b4 = B4[B4.site_id == s].set_index("ts_wib").reindex(F.index); idx = F.index; yr = idx.year.to_numpy()
    for ch, col, st in [("dhi", "dhi_wm2", "dhi_status"), ("dni", "dni_wm2", "dni_status")]:
        mm = L.dropna(subset=[ch]).groupby("ts")[ch].median().asfreq("1min")
        mask = P[st].reindex(idx).eq("asli").to_numpy() & (F.e > 5).to_numpy() & F[col].notna().to_numpy()
        same_l4 = np.isclose(F[col].to_numpy(), b4[f"{ch}_l4"].to_numpy(), atol=1e-6)
        for th in sorted(set(yr[mask])):
            k = mask & (yr == th); v = F[col].to_numpy()
            row = dict(situs=s, kanal=ch, tahun=int(th), slot_asli=int(k.sum()), sama_dengan_L4=round(float(same_l4[k].mean()), 4))
            best = None
            for kind in KINDS:
                r = slot_series(mm, idx, kind); ok = k & np.isfinite(r)
                if ok.sum() < 200: continue
                rr = float(np.corrcoef(v[ok], r[ok])[0, 1]); rm = float(np.sqrt(np.mean((v[ok] - r[ok]) ** 2))); ra = float(v[ok].sum() / max(r[ok].sum(), 1e-9))
                if best is None or rr > best[1]: best = (kind, rr, rm, ra, float((np.abs(v[ok] - r[ok]) < 5).mean()))
            if best: row.update(konvensi_terbaik=best[0], r=round(best[1], 4), rmse=round(best[2], 1), rasio_jumlah=round(best[3], 3), cocok_5wm2=round(best[4], 3))
            res["a_dhi_dni"].append(row)
    print("a", s, [(r["kanal"], r["tahun"], r.get("konvensi_terbaik"), r.get("r"), r.get("rmse"), r.get("rasio_jumlah"), r["sama_dengan_L4"]) for r in res["a_dhi_dni"] if r["situs"] == s], flush=True)
# (b) Bengkulu 2022
Z = zipfile.ZipFile(next(z for z in glob.glob(os.path.join(ZD, "*.zip")) if "BENGKULU" in z)); tb = next(i.filename for i in Z.infolist() if "tb_data_log" in i.filename)
t = pd.read_csv(Z.open(tb), sep=";", na_values=["NULL"], low_memory=False, usecols=["local_date_time", "ch_1", "ch_5"])
t["ts"] = pd.to_datetime(t.local_date_time, errors="coerce"); t = t.dropna(subset=["ts"]).drop_duplicates("ts").set_index("ts").sort_index()
cad = float(t.index.to_series().diff().dt.total_seconds().median() / 60)
F = con.sql(f"select ts_wib, ghi_wm2, ghi_origin, solar_elev_deg e from '{V}/00_data/bengkulu_full.parquet' order by ts_wib").df().set_index("ts_wib")
b4 = B4[B4.site_id == "bengkulu"].set_index("ts_wib").reindex(F.index)
k = (F.index.year == 2022) & F.ghi_origin.eq("logger").to_numpy() & (F.e > 5).to_numpy()
res["b_bengkulu_2022"].append(dict(tb_data_log_cadence_menit=cad, slot_logger_2022=int(k.sum()),
    sama_dengan_DBv2_L4=round(float(np.isclose(F.ghi_wm2[k], b4.ghi_l4[k], atol=0.01).mean()), 4)))
for chn in ("ch_1", "ch_5"):
    m = pd.to_numeric(t[chn], errors="coerce").asfreq("1min")
    for sh in (-60, -10, 0, 10, 60):
        r = m.rolling(10, min_periods=8).mean().reindex(F.index + pd.Timedelta(minutes=9 + sh)).to_numpy()
        ok = k & np.isfinite(r)
        if ok.sum() < 100: continue
        dlt = F.ghi_wm2.to_numpy()[ok] - r[ok]
        res["b_bengkulu_2022"].append(dict(kanal=chn, geser_menit=sh, n=int(ok.sum()), cocok_1p5=round(float((np.abs(dlt) < 1.5).mean()), 4),
            rmse=round(float(np.sqrt(np.mean(dlt ** 2))), 2), r=round(float(np.corrcoef(F.ghi_wm2.to_numpy()[ok], r[ok])[0, 1]), 4)))
print("b", res["b_bengkulu_2022"], flush=True)
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, default=str)
print("SELESAI")
