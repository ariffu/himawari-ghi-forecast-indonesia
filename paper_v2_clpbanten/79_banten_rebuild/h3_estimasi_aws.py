# -*- coding: utf-8 -*-
"""Tahap 79 tambahan: penaksir GHI dari AWS dan SYNOP, uji leave-one-month-out terhadap logger, uji energi harian dengan lama penyinaran SYNOP.
Menulis tabel banten.estimasi_aws pada banten_rebuild_v3.duckdb. DB v2 hanya dibaca; kolom ghi tidak diubah."""
import sys, site, os, time; sys.path.append(site.getusersitepackages())
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import duckdb, numpy as np, pandas as pd
from catboost import CatBoostRegressor
pd.set_option("display.width", 230); pd.set_option("display.max_rows", 200); pd.set_option("display.max_columns", 40)
HERE = os.path.dirname(os.path.abspath(sys.argv[0]))
t0 = time.time()
def log(*a): print(*a, flush=True)
c2 = duckdb.connect(os.path.join(HERE, "..", "..", "solar_harmonised_clpbanten_v2.duckdb"), read_only=True)
RDB = os.path.join(HERE, "banten_rebuild_v3.duckdb")
c = duckdb.connect(RDB, read_only=True)
R = c.execute("select * from banten.asrs_10min order by ts_wib").df(); R["ts_wib"] = pd.to_datetime(R.ts_wib); R = R.set_index("ts_wib")
c.close()
s = c2.execute("select timestamp_wib t, ghi_source, has_solcast_data from banten.aws_banten_sta2062 where timestamp_wib>='2025-01-01' and timestamp_wib<'2026-01-01'").df(); s["t"] = pd.to_datetime(s.t)
log("ghi_source tabel lama aws_banten_sta2062 per bulan 2025:"); log(pd.crosstab(s.t.dt.to_period("M"), s.ghi_source.fillna("?")).to_string())
log("has_solcast_data:", s.has_solcast_data.value_counts(dropna=False).to_dict())

# ---------- fitur ----------
cs = R.ghi_clearsky_v2.clip(lower=20)
F = pd.DataFrame(index=R.index)
F["k_aws"] = R.aws_ghi_v2 / cs
for k in (-2, -1, 1, 2):
    F[f"k_aws_{k}"] = F.k_aws.shift(k)
nb = {}
for n in ["bsd_serpong", "golf_modern", "tmii", "ui"]:
    d = c2.execute(f"select tanggal_wib ts, aws_ghi_wm2 a, aws_ghi_flag f, aws_ghi_max_wm2 m, aws_ghi_max_flag fm from banten.aws_{n} where tanggal_wib>='2022-01-01' and tanggal_wib<'2026-01-02'").df()
    d["ts"] = pd.to_datetime(d.ts); d = d.dropna(subset=["ts"])
    d.loc[d.f.isin([1, 2, 4, 9]) | (d.a.abs() > 1500), "a"] = np.nan
    d.loc[d.fm.isin([1, 2, 4, 9]) | (d.m > 1500) | (d.m < d.a), "m"] = np.nan
    d = d.groupby("ts")[["a", "m"]].mean().resample("10min").mean().reindex(R.index)
    F[f"k_{n}"] = d.a / cs
    F[f"kmax_{n}"] = d.m / cs
    nb[n] = d.a
F["k_nb"] = F[[f"k_{n}" for n in nb]].mean(axis=1)
F["kmax_nb"] = F[[f"kmax_{n}" for n in nb]].mean(axis=1)
F["k_nb_m1"] = F.k_nb.shift(1); F["k_nb_p1"] = F.k_nb.shift(-1)
y = pd.DataFrame(index=R.index)
sy = c2.execute("select ts_wib, synop_cloud_cover_oktas ok, synop_present_weather_ww ww, synop_sunshine_h sun, synop_rainfall_24h_mm rr from std.synop_clean_hourly where site_id='banten' order by ts_wib").df(); sy["ts_wib"] = pd.to_datetime(sy.ts_wib); sy = sy.drop_duplicates("ts_wib").set_index("ts_wib")
ok = sy.ok.where(sy.ok.between(0, 9))
F["oktas"] = ok.reindex(R.index, method="ffill", tolerance=pd.Timedelta("90min"))
F["elev"] = R.elev_deg
F["doy_s"] = np.sin(2 * np.pi * R.index.dayofyear / 365); F["doy_c"] = np.cos(2 * np.pi * R.index.dayofyear / 365)
F["jam"] = R.index.hour + R.index.minute / 60
AWS = ["k_aws", "k_aws_-2", "k_aws_-1", "k_aws_1", "k_aws_2"]
NB = [f"k_{n}" for n in nb] + [f"kmax_{n}" for n in nb] + ["k_nb", "kmax_nb", "k_nb_m1", "k_nb_p1"]
GEO = ["elev", "doy_s", "doy_c", "jam"]
SET = {"B_aws_tetangga": AWS + NB + GEO, "A_aws_tetangga_synop": AWS + NB + GEO + ["oktas"], "C_tetangga_saja": NB + GEO, "E_aws_saja": AWS + GEO}
day = R.elev_deg > 5
tr = (R.sumber == "logger_1m") & R.ghi.notna() & day
tk = (R.ghi / cs).where(tr)
mon = R.index.to_period("M").astype(str)
months = sorted(set(mon[tr]))
log(f"\nslot logger {int(tr.sum())}; bulan {len(months)}; fitur siap [{time.time() - t0:.0f}s]")
OOF = pd.DataFrame(index=R.index[tr])
def fit(X, yy):
    m = CatBoostRegressor(iterations=300, learning_rate=.08, depth=6, l2_leaf_reg=3, random_seed=42, verbose=False, allow_writing_files=False, thread_count=-1)
    m.fit(X, yy); return m
for nm, cols in SET.items():
    p = pd.Series(np.nan, index=OOF.index)
    for mo in months:
        te = tr & (mon == mo); trn = tr & (mon != mo)
        p[R.index[te]] = fit(F.loc[trn, cols], tk[trn]).predict(F.loc[te, cols])
    OOF[nm] = (p.clip(lower=.0) * cs.reindex(p.index))
    log(f"  {nm} selesai [{time.time() - t0:.0f}s]")
# dasar: gain per bin elevasi dari bulan lain
a = R.aws_ghi_v2
bins = pd.cut(R.elev_deg, [5, 15, 30, 45, 60, 91], labels=False)
gain = pd.Series(np.nan, index=OOF.index)
nbm = F.k_nb * cs
gain_nb = pd.Series(np.nan, index=OOF.index)
for mo in months:
    te = tr & (mon == mo); trn = tr & (mon != mo) & a.notna()
    for b in range(5):
        q = trn & (bins == b); t2 = te & (bins == b)
        g = (R.ghi[q] * a[q]).sum() / (a[q] ** 2).sum()
        gain[R.index[t2]] = (a[t2] * g)
        q = tr & (mon != mo) & (bins == b) & nbm.notna()
        g = (R.ghi[q] * nbm[q]).sum() / (nbm[q] ** 2).sum()
        gain_nb[R.index[t2]] = (nbm[t2] * g)
OOF["D_gain_aws"] = gain; OOF["D_gain_tetangga"] = gain_nb
P = pd.read_parquet(sys.argv[1]) if len(sys.argv) > 1 else None
# portal pada slot logger: tabel g2 tidak menyimpannya, jadi dibaca dari kolom bantu
OOF["y"] = R.ghi.reindex(OOF.index)
OOF["PT10M"] = pd.read_csv(sys.argv[2]).pipe(lambda S: pd.Series(pd.to_numeric(S.ghi).values, index=pd.to_datetime(S.period_end, utc=True).dt.tz_convert("Asia/Jakarta").dt.tz_localize(None))).pipe(lambda s_: s_[~s_.index.duplicated()]).reindex(OOF.index)
if P is not None:
    OOF["Portal"] = P.ghi.reindex(OOF.index)
def tgt(s):
    f = s.reindex(R.index)
    return pd.concat([f.shift(-k) for k in range(1, 7)], axis=1).mean(axis=1, skipna=False)
Ty = tgt(OOF.y)
cand = ["D_gain_aws", "D_gain_tetangga", "E_aws_saja", "C_tetangga_saja", "B_aws_tetangga", "A_aws_tetangga_synop"] + (["Portal"] if P is not None else []) + ["PT10M"]
def tab(mask, title):
    rows = []
    for n in cand:
        x = OOF[[n, "y"]][mask.reindex(OOF.index)].dropna()
        if len(x) < 50: continue
        e = x[n] - x.y
        T = pd.concat([Ty, tgt(OOF[n])], axis=1).dropna(); T = T[T.index.isin(x.index)]
        rows.append(dict(sumber=n, n=len(x), r=round(x[n].corr(x.y), 4), RMSE=round(float(np.sqrt((e ** 2).mean())), 1), MAE=round(e.abs().mean(), 1), bias=round(e.mean(), 2), lang=round(x[n].diff().abs().mean() / x.y.diff().abs().mean(), 2),
                         n1j=len(T), r1j=round(T.iloc[:, 0].corr(T.iloc[:, 1]), 4), RMSE1j=round(float(np.sqrt(((T.iloc[:, 1] - T.iloc[:, 0]) ** 2).mean())), 1), bias1j=round((T.iloc[:, 1] - T.iloc[:, 0]).mean(), 2)))
    log(f"\n== {title} =="); log(pd.DataFrame(rows).to_string())
    return pd.DataFrame(rows)
allm = pd.Series(True, index=OOF.index)
T1 = tab(allm, "semua bulan logger, leave-one-month-out")
y25 = pd.Series(OOF.index.year == 2025, index=OOF.index)
T2 = tab(y25, "hanya 2025")
kem = pd.Series(OOF.index.month.isin([7, 8, 9]), index=OOF.index)
T3 = tab(kem, "musim kering Jul-Sep, semua tahun")
fb = pd.Series(OOF.index.month.isin([1, 2]), index=OOF.index)
T4 = tab(fb, "Jan-Feb, semua tahun")
pd.concat([T1.assign(sampel="semua"), T2.assign(sampel="2025"), T3.assign(sampel="Jul-Sep"), T4.assign(sampel="Jan-Feb")]).to_csv(os.path.join(HERE, "estimasi_aws_akurasi.csv"), index=False)

# ---------- pengisian: dilatih pada semua slot logger ----------
best = T1[T1.sumber.isin(["B_aws_tetangga", "A_aws_tetangga_synop"])].set_index("sumber").RMSE1j
pakai_synop = best["A_aws_tetangga_synop"] < .95 * best["B_aws_tetangga"]
utama = "A_aws_tetangga_synop" if pakai_synop else "B_aws_tetangga"
log(f"\npenaksir terpilih menurut aturan RMSE target turun >5%: {utama}; RMSE1j A {best['A_aws_tetangga_synop']}, B {best['B_aws_tetangga']}")
need = day & ~tr
E = pd.DataFrame(index=R.index[need])
m1 = fit(F.loc[tr, SET[utama]], tk[tr]); E["est_utama"] = (np.clip(m1.predict(F.loc[need, SET[utama]]), 0, None) * cs[need].values)
m2 = fit(F.loc[tr, SET["C_tetangga_saja"]], tk[tr]); E["est_tetangga"] = (np.clip(m2.predict(F.loc[need, SET["C_tetangga_saja"]]), 0, None) * cs[need].values)
aws_ok = F.k_aws.reindex(E.index).notna()
E["ghi_estimasi_aws"] = E.est_utama.where(aws_ok, E.est_tetangga)
E["fitur"] = np.where(aws_ok, utama, "C_tetangga_saja")
E["sumber_ghi"] = R.sumber.reindex(E.index)
E = E.drop(columns=["est_utama", "est_tetangga"])
log("slot diisi per sumber_ghi:", E.sumber_ghi.value_counts().to_dict(), "; fitur:", E.fitur.value_counts().to_dict())
log("impor fitur (utama):", dict(sorted(zip(SET[utama], np.round(m1.get_feature_importance(), 1)), key=lambda x: -x[1])[:8]))

# ---------- uji energi harian dengan lama penyinaran ----------
sun = sy.sun.where(sy.sun.between(0, 14))
s1 = sun[sun.index.hour == 7]; s1.index = s1.index.normalize()
if s1.notna().sum() < 300:
    s1 = sun.groupby(sun.index.normalize()).max()
Dt = day
def energi(g):
    x = g.where(Dt)
    n = x.notna().groupby(x.index.normalize()).sum(); N = Dt.groupby(Dt.index.normalize()).sum()
    e = x.groupby(x.index.normalize()).sum() * (10 / 60) / 1000
    return e.where(n >= .9 * N)
Log = energi(R.ghi.where(R.sumber == "logger_1m"))
log("\nlag lama penyinaran terhadap energi logger (r):", {k: round(Log.corr(s1.shift(k, freq="D").reindex(Log.index)), 3) for k in (-2, -1, 0, 1)})
lag = max((-2, -1, 0, 1), key=lambda k: Log.corr(s1.shift(k, freq="D").reindex(Log.index)))
S = s1.shift(lag, freq="D")
pr = pd.concat([Log, S], axis=1).dropna(); pr.columns = ["e", "s"]
b, a0 = np.polyfit(pr.s, pr.e, 1)
sd = (pr.e - (a0 + b * pr.s)).std()
log(f"kalibrasi E = {a0:.2f} + {b:.3f} S (kWh/m2), n {len(pr)}, r {pr.e.corr(pr.s):.3f}, sd residual {sd:.2f}")
est = pd.Series(np.nan, index=R.index); est[E.index] = E.ghi_estimasi_aws
PBL = {"1-14 Feb": ("2025-02-01", "2025-02-15"), "17-31 Mar": ("2025-03-17", "2025-04-01"), "1-8 Jul": ("2025-07-01", "2025-07-09"), "1 Agu-23 Sep": ("2025-08-01", "2025-09-24"), "1 Jan-13 Apr 2022": ("2022-01-01", "2022-04-14")}
rows = []
src = {"DB v2": R.ghi_v2, "seri baru ghi": R.ghi, "estimasi AWS": est.fillna(R.ghi.where(R.sumber == "logger_1m"))}
for nm, (x, z) in PBL.items():
    for sn, g in src.items():
        e = energi(g)
        q = pd.concat([e, S], axis=1).dropna(); q.columns = ["e", "s"]; q = q[(q.index >= x) & (q.index < z)]
        if len(q) < 3: continue
        rs = q.e - (a0 + b * q.s)
        rows.append(dict(blok=nm, seri=sn, hari=len(q), energi=round(q.e.mean(), 2), bias_thd_sunshine=round(rs.mean(), 2), persen=round(100 * rs.mean() / q.e.mean(), 1), r=round(q.e.corr(q.s), 3)))
Y = pd.DataFrame(rows); log("\nuji energi harian terhadap lama penyinaran SYNOP:"); log(Y.to_string()); Y.to_csv(os.path.join(HERE, "estimasi_aws_uji_sunshine.csv"), index=False)

c = duckdb.connect(RDB)
out = E.reset_index(names="ts_wib")
c.register("e", out); c.execute("create or replace table banten.estimasi_aws as select * from e")
c.execute("""create or replace view banten.asrs_10min_estimasi as
  select a.*, e.ghi_estimasi_aws, e.fitur as fitur_estimasi from banten.asrs_10min a left join banten.estimasi_aws e using (ts_wib)""")
log("\ntabel banten.estimasi_aws:", c.execute("select count(*) from banten.estimasi_aws").fetchone()[0], "baris")
c.close()
log(f"selesai {time.time() - t0:.0f}s")
