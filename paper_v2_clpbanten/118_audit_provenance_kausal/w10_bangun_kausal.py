# Tahap 118 / w10 — uji sensitivitas F1/F2: bangun ulang meteo AWS V6.5 -> V6.6 -> V6.7 dengan keputusan kausal penuh (read-only).
# Varian "asli"  : fungsi build asli (102_v6_5/l1_bangun_v65.proses, 103_meteo_mulus/n2_bangun_v66.bangun, aturan V6.7). Harus mereproduksi
#                  kolom MET V6.10 (V6.8–V6.10 tidak mengubah kolom MET) -> membuktikan jalur bangun ulang benar.
# Varian "kausal": sumber l1_bangun_v65 diubah lewat penggantian teks tercatat (masing-masing harus muncul tepat sekali):
#   F1  keputusan minggu rusak (suhu, rh, tekanan, angin, arah) per minggu ISO -> jendela bergulir 7 hari ke belakang (t-7h, t] di jam laporan,
#       ffill ke semua slot; isian V6.3 angin -> rolling-max 7 hari ke belakang.
#   F2  tetangga() = rerata slot sebelum & sesudah -> slot sebelum saja; lonjakan angin satu slot tanpa syarat slot sesudahnya.
#   Tidak dicakup: QC dua sisi hulu (duri/blok suhu-RH v5_final, lonjakan tekanan V6.2) — sudah tertanam di V6.3; dibatasi oleh ablasi (w10b).
# Uji kausal varian kausal: potong AWS+SYNOP sesudah T, keputusan dihitung ulang -> nilai t <= T harus identik.
# Keluaran: <OUT_DIR>/kausal/00_data/{situs}_full.parquet (= V6.10 dengan kolom MET diganti), w10_bangun_kausal.json.
import os, sys, json, copy, inspect, types, numpy as np, pandas as pd
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.dirname(HERE)
for p in ("102_v6_5", "100_meteo_synop", "103_meteo_mulus"): sys.path.insert(0, os.path.join(B, p))
import l1_bangun_v65 as L65, n2_bangun_v66 as N2
from j2_bangun_v64 import MET, turunan
OUT_DIR = sys.argv[1]; JS = sys.argv[2] if len(sys.argv) > 2 else __file__[:-3] + ".json"
D = r"C:\Users\ariff\Documents"; V3 = os.path.join(D, "Balai_data_v6_3"); V10 = os.path.join(D, "Balai_data_v6_10")

# ---------- varian kausal: penggantian teks pada sumber modul asli ----------
src = inspect.getsource(L65)
GANTI = [
 ("    return np.nanmean(np.c_[np.r_[np.nan, x[:-1]], np.r_[x[1:], np.nan]], axis=1)",
  "    return np.r_[np.nan, x[:-1]]   # KAUSAL F2: slot sebelumnya saja"),
 (" & (np.r_[aW[1:], np.nan] < aW / 2) & ~sis_w", " & ~sis_w"),   # KAUSAL F2: lonjakan angin tanpa syarat slot sesudahnya
 ("""    if gagal is None:
        gagal = {}
        for v, thr in (("suhu", 1.5), ("rh", 10.0), ("tekanan", 1.0)):
            m = rep[v] & np.isfinite(cor[v]) & ~sis[v]; f = pd.Series(np.abs(cor[v] - ref[v])[m] > thr).groupby(kun[m]).agg(["mean", "size"])
            gagal[v] = set(f.index[(f["mean"] > 0.2) & (f["size"] >= 20)]) if v not in RB else set()
        raw = d.aws_wind_speed_ms.to_numpy(float); m = rep_w & np.isfinite(raw)
        g = pd.DataFrame({"z": ((raw == 0) & (sW >= 2))[m], "s2": (sW >= 2)[m], "a": raw[m], "s": sW[m], "k": kun[m]}).groupby("k")
        z = g.z.sum() / g.s2.sum().clip(lower=1); r = g.apply(lambda q_: q_.a.corr(q_.s) if len(q_) >= 20 and q_.a.std() > 0 and q_.s.std() > 0 else np.nan, include_groups=False)
        gagal["angin"] = (set(z.index[z > 0.05]) | set(r.index[r < 0.4]) | set(np.unique(kun[isi3["angin"]]))) if "angin" not in RB else set()
        dd = np.abs((sD - cD) + 180) % 360 - 180; gd = pd.Series(np.abs(dd[okd])).groupby(kun[okd]).agg(["median", "size"]); gagal["arah"] = set(gd.index[(gd["median"] > 45) & (gd["size"] >= 20)])
""",
 """    if gagal is None:   # KAUSAL F1: jendela 7 hari ke belakang (t-7h, t] di jam laporan, ffill ke semua slot
        gagal = {}; NOL = np.zeros(len(t), bool); ffb = lambda ser: ke_semua(ser.astype(float), t, 0.0) > 0.5
        for v, thr in (("suhu", 1.5), ("rh", 10.0), ("tekanan", 1.0)):
            m = rep[v] & np.isfinite(cor[v]) & ~sis[v]
            if v in RB or not m.any(): gagal[v] = NOL.copy(); continue
            mu = pd.Series((np.abs(cor[v] - ref[v])[m] > thr).astype(float), index=t[m]).rolling(W7, min_periods=20).mean(); gagal[v] = ffb(mu > 0.2)
        raw = d.aws_wind_speed_ms.to_numpy(float); m = rep_w & np.isfinite(raw)
        if "angin" in RB or not m.any(): gagal["angin"] = NOL.copy()
        else:
            Q = pd.DataFrame({"z": ((raw == 0) & (sW >= 2))[m].astype(float), "s2": (sW >= 2)[m].astype(float), "a": raw[m], "s": sW[m]}, index=t[m])
            z = Q.z.rolling(W7).sum() / Q.s2.rolling(W7).sum().clip(lower=1); r = Q.a.rolling(W7, min_periods=20).corr(Q.s)
            i3 = pd.Series(isi3["angin"].astype(float), index=t).rolling(W7).max().to_numpy() > 0.5
            gagal["angin"] = ffb((z > 0.05) | (r < 0.4)) | i3
        if okd.any():
            dd = np.abs((sD - cD) + 180) % 360 - 180; G = pd.Series(np.abs(dd[okd]), index=t[okd]).rolling(W7, min_periods=20).median(); gagal["arah"] = ffb(G > 45)
        else: gagal["arah"] = np.zeros(len(t), bool)
"""),
 ("gm = np.isin(kun, list(gagal[v])); x = cor[v].copy()", "gm = np.asarray(gagal[v], bool); x = cor[v].copy()"),
 ('gm = np.isin(kun, list(gagal["arah"])); cD', 'gm = np.asarray(gagal["arah"], bool); cD'),
 ('L["minggu_gagal"] = {v: len(g_) for v, g_ in gagal.items()}', 'L["minggu_gagal"] = {v: int(np.sum(g_)) for v, g_ in gagal.items()}   # varian kausal: jumlah slot'),
]
for a, b in GANTI:
    assert src.count(a) == 1, ("penggantian tidak unik/tidak ada", a[:80]); src = src.replace(a, b)
LK = types.ModuleType("l1_kausal"); LK.__file__ = "<l1_kausal>"; exec(compile(src, "<l1_kausal>", "exec"), LK.__dict__)

def rantai(P, d0, pv3, s):
    """V6.3 -> V6.5 (P.proses) -> V6.6 (N2.bangun) -> V6.7 (aturan arah). Kembalikan frame V6.7-setara + hasil proses."""
    X, PV, gagal, Lg, ref, TT = P.proses(d0, s, prov=pv3)
    d5 = d0.copy(); dt = d0.dtypes
    d5["aws_temp_c"], d5["aws_rh_pct"], d5["aws_pressure_hpa"], d5["aws_wind_speed_ms"] = X["T"], X["H"], X["P"], X["W"]
    ada = np.isfinite(d0.aws_wind_dir_deg.to_numpy(float)).any()
    if ada: d5["aws_wind_dir_deg"] = X["D"]
    d5 = turunan(d5)
    if not ada: d5["aws_wind_dir_sin"], d5["aws_wind_dir_cos"] = d0.aws_wind_dir_sin, d0.aws_wind_dir_cos
    for c in d5.columns:
        if str(dt[c]) != str(d5[c].dtype): d5[c] = d5[c].astype(dt[c])
    p5 = pv3.copy()
    for k in sorted(PV): p5[k] = PV[k]
    OUT, PV6, _, _ = N2.bangun(s, d5, p5, d0, pv3, ref)
    d6 = d5.copy()
    for c, v in OUT.items(): d6[c] = v
    d6 = turunan(d6)
    for c in d6.columns:
        if str(dt[c]) != str(d6[c].dtype): d6[c] = d6[c].astype(dt[c])
    # V6.7 (105_v6_7_arah/q1_bangun_v67.py, disalin apa adanya)
    mode = PV6["mulus_mode_arah"]; tahan = pd.Series(mode == 2); g = (tahan != tahan.shift()).cumsum(); lama = tahan.groupby(g).cumcount().to_numpy() + 1; lama[~tahan.to_numpy()] = 0
    old = d6.copy(); W = d6.aws_wind_speed_ms.to_numpy(float); Dd = d6.aws_wind_dir_deg.to_numpy(float)
    kode = np.zeros(len(d6), np.int8); kode[lama > 6] = 3; kode[Dd == 0] = 2; kode[W < 0.5] = 1; tanpa = kode > 0; ok = np.isfinite(Dd) & ~tanpa
    d6["aws_wind_dir_deg"] = np.where(ok, Dd, np.nan)
    d6["aws_wind_dir_sin"] = np.where(ok, np.sin(np.radians(Dd)), np.where(np.isfinite(Dd) | tanpa, 0.0, np.nan))
    d6["aws_wind_dir_cos"] = np.where(ok, np.cos(np.radians(Dd)), np.where(np.isfinite(Dd) | tanpa, 0.0, np.nan))
    if not np.isfinite(old.aws_wind_dir_deg.to_numpy(float)).any() and not np.isfinite(Dd).any(): d6["aws_wind_dir_sin"], d6["aws_wind_dir_cos"] = old.aws_wind_dir_sin, old.aws_wind_dir_cos
    return d6, (X, PV, gagal, TT)

def sama(a, b): return np.isclose(np.asarray(a, float), np.asarray(b, float), atol=1e-6, rtol=1e-6, equal_nan=True)
AWS = ["aws_temp_c", "aws_rh_pct", "aws_pressure_hpa", "aws_wind_speed_ms", "aws_wind_dir_deg"]
os.makedirs(os.path.join(OUT_DIR, "kausal", "00_data"), exist_ok=True); LAP = {}
for s in L65.S_:
    d0 = pd.read_parquet(os.path.join(V3, "00_data", f"{s}_full.parquet")); pv3 = pd.read_parquet(os.path.join(V3, "provenance", f"{s}_provenance.parquet"))
    d10 = pd.read_parquet(os.path.join(V10, "00_data", f"{s}_full.parquet")); t = pd.DatetimeIndex(d0.ts_wib)
    assert (d10.ts_wib.to_numpy() == d0.ts_wib.to_numpy()).all()
    da, _ = rantai(L65, d0, pv3, s)
    rep = {c: round(float(sama(da[c], d10[c]).mean()), 6) for c in MET}
    dk, (Xk, PVk, gk, TTk) = rantai(LK, d0, pv3, s)
    org = (d10.solar_elev_deg.to_numpy(float) > 5); uji = org & (t.year == 2025)
    beda = {c: dict(semua=round(float((~sama(dk[c], d10[c])).mean()), 4), origin_2025=round(float((~sama(dk[c], d10[c]))[uji].mean()), 4),
                    mae_origin_2025=round(float(np.nanmean(np.abs(dk[c].to_numpy(float) - d10[c].to_numpy(float))[uji])), 4)) for c in MET}
    # uji potong varian kausal (keputusan dihitung ulang)
    TT2 = copy.deepcopy(TTk)
    for v, k in dict(suhu="T", rh="H", tekanan="P", angin="W").items():
        if v not in TT2["klim"]: TT2["klim"][v] = LK.klim(np.asarray(Xk[k], float), t, np.asarray(t.year <= 2023) & np.isfinite(np.asarray(Xk[k], float)))
    potong = []
    gw = {v: sorted(set(t[np.asarray(g_, bool)].strftime("%Y-%m-%d"))) for v, g_ in gk.items()}
    cuts = ["2024-03-04 08:15", "2024-03-07 13:35", "2025-06-19 12:25"]
    for v, hari in gw.items():
        hari = [h for h in hari if "2022-01-10" < h < "2025-12-20"]
        cuts += [h + " 12:05" for h in (hari[i] for i in np.linspace(0, len(hari) - 1, min(2, len(hari))).astype(int))] if hari else []
    for cut in cuts:
        T = pd.Timestamp(cut); cc = np.asarray(t > T); dc = d0.copy()
        for c in [c for c in d0.columns if c.startswith("synop_")] + AWS: dc.loc[cc, c] = np.nan
        Xc, PVc, *_ = LK.proses(dc, s, None, TT2, pv3); pre = ~cc
        nb = sum(int((~sama(np.asarray(Xk[k])[pre], np.asarray(Xc[k])[pre])).sum()) for k in Xk)
        nb += sum(int((~sama(np.asarray(PVk[k], float)[pre], np.asarray(PVc[k], float)[pre])).sum()) for k in PVk if k.startswith(("met_bias", "met_isi")))
        potong.append(dict(potong=cut, beda_sebelum_T=nb))
    out = d10.copy()
    for c in MET: out[c] = dk[c].astype(d10[c].dtype)
    out.to_parquet(os.path.join(OUT_DIR, "kausal", "00_data", f"{s}_full.parquet"), index=False)
    LAP[s] = dict(reproduksi_asli_vs_v610=rep, reproduksi_min=min(rep.values()), kausal_vs_v610=beda,
                  slot_gagal_kausal={v: int(np.sum(g_)) for v, g_ in gk.items()}, uji_potong_kausal=potong,
                  uji_potong_lolos=all(p["beda_sebelum_T"] == 0 for p in potong))
    print(s, json.dumps(dict(reproduksi_min=LAP[s]["reproduksi_min"], uji_potong_lolos=LAP[s]["uji_potong_lolos"], n_potong=len(potong),
          beda_origin_2025={c: beda[c]["origin_2025"] for c in AWS}), ensure_ascii=False), flush=True)
json.dump(dict(penggantian=[[a, b] for a, b in GANTI], hasil=LAP), open(JS, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("SELESAI")
