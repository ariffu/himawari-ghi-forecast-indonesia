# Tahap 118 / w6d — penentu: neraca radiasi GHI ~ DHI + DNI*sin(h) (h tengah interval), elevasi > 20 deg, read-only.
#  Bandingkan neraca V6.11 dengan neraca logger mentah (rata [t, t+9] median antarberkas untuk ketiga kanal).
#  Sumber yang neracanya tertutup (rasio ~1, porsi slot dalam +/-8% tinggi) adalah yang konsisten fisis.
#  Juga: label provenance GHI Bengkulu 2022 (sumber nyata: DB v2 vs logger ch_1).
import os, sys, json, warnings, duckdb, numpy as np, pandas as pd
warnings.simplefilter("ignore"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w6b_telusur_radiasi import long_of, slot_series, V, D
OUT = sys.argv[1] if len(sys.argv) > 1 else __file__[:-3] + ".json"
con = duckdb.connect(); res = {"neraca": [], "label_bengkulu_2022": None}
def ner(g, d, n, sh):
    z = d + n * sh; k = np.isfinite(g) & np.isfinite(z) & (g > 50)
    if k.sum() < 200: return None, None, int(k.sum())
    return round(float(g[k].sum() / z[k].sum()), 3), round(float((np.abs(g[k] / z[k] - 1) < 0.08).mean()), 3), int(k.sum())
for s in ["banten", "bengkulu", "jambi", "jogja", "kalbar", "semarang"]:
    L = long_of(s)
    F = con.sql(f"select ts_wib, ghi_wm2, dhi_wm2, dni_wm2, solar_elev_deg e from '{V}/00_data/{s}_full.parquet' order by ts_wib").df().set_index("ts_wib")
    cs = con.sql(f"select * from '{V}/clearsky/{s}_ineichen.parquet' limit 0").df().columns.tolist()
    idx = F.index; yr = idx.year.to_numpy()
    # sin(h) tengah interval: rata elevasi awal slot t dan t+10 (pendekatan)
    e0 = F.e.to_numpy(); e1 = F.e.shift(-1).to_numpy(); sh = np.sin(np.radians((e0 + e1) / 2))
    lg = {ch: slot_series(L.dropna(subset=[ch]).groupby("ts")[ch].median().asfreq("1min"), idx, "rata[t,t+9]") for ch in ("ghi", "dhi", "dni")}
    for th in range(2022, 2026):
        k = (yr == th) & (e0 > 20)
        a = ner(F.ghi_wm2.to_numpy()[k], F.dhi_wm2.to_numpy()[k], F.dni_wm2.to_numpy()[k], sh[k])
        b = ner(lg["ghi"][k], lg["dhi"][k], lg["dni"][k], sh[k])
        res["neraca"].append(dict(situs=s, tahun=th, v611_rasio=a[0], v611_dalam_8pct=a[1], v611_n=a[2], logger_rasio=b[0], logger_dalam_8pct=b[1], logger_n=b[2]))
    print(s, [(r["tahun"], r["v611_rasio"], r["v611_dalam_8pct"], r["logger_rasio"], r["logger_dalam_8pct"]) for r in res["neraca"] if r["situs"] == s], flush=True)
# label Bengkulu 2022
c4 = duckdb.connect(os.path.join(D, r"Balai Obsidian\Balai\solardata_new_v2\solar_harmonised_clpbanten_v2.duckdb"), read_only=True)
b4 = c4.sql("select ts_wib, ghi_wm2 g4 from std.model_base_10min where site_id='bengkulu'").df().set_index("ts_wib")
F = con.sql(f"select ts_wib, ghi_wm2, ghi_origin, solar_elev_deg e from '{V}/00_data/bengkulu_full.parquet' order by ts_wib").df().set_index("ts_wib")
P = con.sql(f"select * from '{V}/provenance/bengkulu_provenance.parquet' order by ts_wib").df().set_index("ts_wib")
k = (F.index.year == 2022) & F.ghi_origin.eq("logger").to_numpy() & (F.e > 5).to_numpy()
eqdb = np.isclose(F.ghi_wm2.to_numpy(), b4.g4.reindex(F.index).to_numpy(), atol=0.01)
lab = {}
for c in [x for x in P.columns if x.startswith(("ghi_", "qc"))]:
    vc = P.loc[k & eqdb, c].astype(str).value_counts().head(4).to_dict(); vn = P.loc[k & ~eqdb, c].astype(str).value_counts().head(4).to_dict(); lab[c] = {"sama_DBv2": vc, "beda_DBv2": vn}
qc = con.sql(f"select * from '{V}/qc/bengkulu_qc.parquet' order by ts_wib").df().set_index("ts_wib")
lab["qc_ghi"] = {"sama_DBv2": qc.qc_ghi.reindex(F.index)[k & eqdb].value_counts().to_dict(), "beda_DBv2": qc.qc_ghi.reindex(F.index)[k & ~eqdb].value_counts().to_dict()}
# perubahan GHI Bengkulu 2022 antar versi
vers = {"v5_ralat83": r"_Arsip_Balai_v5\data\Balai_data_v5_ralat83", "v5_valid85": r"_Arsip_Balai_v5\AMAN_DIHAPUS\data\Balai_data_v5_valid85"}
for nm, pth in vers.items():
    g = con.sql(f"select ts_wib, ghi_wm2 from '{os.path.join(D, pth, '00_data', 'bengkulu_full.parquet')}'").df().set_index("ts_wib").ghi_wm2.reindex(F.index).to_numpy()
    lab[f"{nm}_sama_DBv2"] = round(float(np.isclose(g[k], b4.g4.reindex(F.index).to_numpy()[k], atol=0.01).mean()), 4)
res["label_bengkulu_2022"] = dict(slot=int(k.sum()), sama_DBv2=int((k & eqdb).sum()), label=lab)
print("label", json.dumps(res["label_bengkulu_2022"], default=str)[:1500], flush=True)
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, default=str)
print("SELESAI")
