# -*- coding: utf-8 -*-
"""Verifikasi independen: TANPA _common/_env/_blockboot. Target, smart persistence, k_c, turunan, tunda (gabung menurut stempel waktu,
bukan geser baris), skor (sklearn), bootstrap (seed lain) ditulis ulang dari parquet V6.10. Plus audit waktu CLP (Kalbar)."""
import os, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import r2_score
R = r"C:\Users\ariff\Documents\Balai_data_v6_10"; H = os.path.dirname(os.path.abspath(__file__)); M = pd.Timedelta(minutes=10)
REF = pd.read_csv(os.path.join(H, "latensi_ci.csv")); PEN = pd.read_csv(os.path.join(H, "penalti_strata.csv")); PEN["cls"] = PEN.cls.astype(str)
A = ["ghi_wm2", "dhi_wm2", "dni_wm2", "reflected_wm2"]; Bx = ["decl_noaa_deg", "eot_min", "clear_sky_ghi", "clear_sky_ghi_h1"]
KT = ["kt", "kt_delta_10m", "kt_delta_20m", "kt_delta_30m", "kt_delta_60m", "kt_roll_30m_mean", "kt_roll_30m_std", "kt_roll_60m_mean", "kt_roll_60m_std", "kt_std_3h"]
CL = ["clp_cot", "clp_cth_km", "clp_cer_um", "clp_cloud_present_int", "clp_cot_delta_60m", "clp_cot_roll_180m_mean", "clp_cth_lag_60m", "clp_cth_roll_180m_mean"]
SY = ["synop_visibility_km", "synop_cloud_cover_oktas", "synop_cl", "synop_cm", "synop_ch", "synop_present_weather_ww"]
AW = ["aws_temp_c", "aws_rh_pct", "aws_pressure_hpa", "aws_wind_speed_ms", "aws_wind_dir_sin", "aws_wind_dir_cos", "aws_rain_mm", "aws_temp_delta_60m", "aws_rh_delta_60m", "aws_pressure_delta_60m", "aws_rain_sum_180m"]
out = []; wkt = []
for s in ["banten", "bengkulu", "jambi", "jogja", "kalbar", "semarang"]:
    raw = pd.read_parquet(f"{R}/00_data/{s}_full.parquet"); cols = [c for c in raw.columns if c in A + Bx + KT + CL + SY + AW]
    d = raw.set_index("ts_wib").sort_index(); assert d.index.is_unique
    for c in cols + ["solar_elev_deg"]: d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    at = lambda x, k: pd.Series(x.reindex(d.index + k * M).to_numpy(), index=d.index)     # nilai pada t + k slot
    ktl = d.kt.copy(); cs = pd.read_parquet(f"{R}/clearsky/{s}_ineichen.parquet").set_index("ts_wib").ghi_cs.reindex(d.index)
    kc = (d.ghi_wm2 / cs).where(ktl.notna() & (cs > 0)).clip(0, 2); d["kt"], d["clear_sky_ghi"], d["clear_sky_ghi_h1"] = kc, cs, at(cs, 6)
    for m, n in ((10, 1), (20, 2), (30, 3), (60, 6)): d[f"kt_delta_{m}m"] = kc - at(kc, -n)
    for w, n in ((30, 3), (60, 6)): d[f"kt_roll_{w}m_mean"] = kc.rolling(n, min_periods=1).mean(); d[f"kt_roll_{w}m_std"] = kc.rolling(n, min_periods=1).std()
    d["kt_std_3h"] = kc.rolling(18, min_periods=1).std()
    G = pd.concat([at(d.ghi_wm2, j) for j in range(1, 7)], axis=1); Cc = pd.concat([at(cs, j) for j in range(1, 7)], axis=1)
    y = G.mean(axis=1); b = kc * Cc.mean(axis=1); ok = G.notna().all(axis=1) & Cc.notna().all(axis=1) & b.notna() & (d.solar_elev_deg > 5)
    d["clp_cloud_frac"] = pd.read_parquet(f"{R}/clp_ekstra/{s}_clp_ekstra.parquet").set_index("ts_wib").clp_cloud_frac.reindex(d.index).astype(float)
    o = lambda S: [c for c in raw.columns if c in S]; CLP = o(CL) + ["clp_cloud_frac"]; core = o(A) + o(Bx) + o(KT); feats = cols + ["clp_cloud_frac"]
    assert len(core) == 18 and len(CLP) == 9 and len(feats) == 44, (len(core), len(CLP), len(feats))
    yr = d.index.year; I = [ok & (yr <= 2023), ok & (yr == 2024), ok & (yr == 2025)]
    def fit(x, fs):
        m = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1, random_state=42, n_jobs=-1, verbose=-1)
        m.fit(x.loc[I[0], fs], (y - b)[I[0]], eval_set=[(x.loc[I[1], fs], (y - b)[I[1]])], eval_metric="l2", callbacks=[lgb.early_stopping(80, verbose=False)])
        return b[I[2]].to_numpy() + m.predict(x.loc[I[2], fs])
    Y = y[I[2]].to_numpy(); base = b[I[2]].to_numpy(); pr = {("core", "B"): fit(d, core), ("full", "B"): fit(d, [f for f in feats if f not in CLP])}
    for k in (0, 1, 2, 3, 6):
        x = d.copy()
        if k:
            for c in CLP: x[c] = at(d[c], -k)
        pr["core", k], pr["full", k] = fit(x, core + CLP), fit(x, feats)
    day = d.index[I[2]].normalize(); rng = np.random.default_rng(2026); ud = day.unique(); pos = {u: np.flatnonzero(day == u) for u in ud}
    smp = [np.concatenate([pos[u] for u in rng.choice(ud, len(ud))]) for _ in range(500)]
    sse = lambda p: (Y - p) ** 2
    def r2b(p): e = sse(p); return np.array([1 - e[i].sum() / ((Y[i] - Y[i].mean()) ** 2).sum() for i in smp])
    BB = {q: r2b(p) for q, p in pr.items()}
    for a in ("core", "full"):
        g0 = r2_score(Y, pr[a, 0]) - r2_score(Y, pr[a, "B"]); G0 = BB[a, 0] - BB[a, "B"]
        for k in (0, 1, 2, 3, 6):
            g = r2_score(Y, pr[a, k]) - r2_score(Y, pr[a, "B"]); L = 100 * (1 - g / g0); Lb = 100 * (1 - (BB[a, k] - BB[a, "B"]) / G0)
            q = REF[(REF.site == s) & (REF.set == a) & (REF.d == 10 * k)].iloc[0]
            out.append(dict(site=s, set=a, d=10 * k, n=len(Y), n_ref=q.n, G=g, G_ref=q.G, L=L, L_ref=q.L, Llo=np.percentile(Lb, 2.5), Llo_ref=q.Llo, Lhi=np.percentile(Lb, 97.5), Lhi_ref=q.Lhi, A_sig=np.percentile(G0 - BB[a, k] + BB[a, "B"], 2.5) > 0))
    e = np.abs(Y - base); t = pd.qcut(pd.Series(e).rank(method="first"), 3, labels=False).to_numpy()
    for a in ("core", "full"):
        dd = sse(pr[a, 1]) - sse(pr[a, 0]); c = dd[t == 2].mean() - dd[t == 0].mean(); q = PEN[(PEN.site == s) & (PEN.set == a) & (PEN.d == 10) & (PEN.strat == "sp_error") & (PEN.cls == "2-0")].iloc[0].pen
        print(f"  kontras changing-stable {s} {a}: {c:.1f} (ref {q:.1f})")
    m = d.index.hour.isin(range(8, 16)) & kc.notna() & (d.solar_elev_deg > 15); lc = np.log1p(d.clp_cot.fillna(0)).where(d.clp_cloud_frac.notna())
    r = {k: round(pd.concat([at(lc, k)[m], kc[m]], axis=1).corr().iloc[0, 1], 4) for k in range(-3, 5)}; wkt.append((s, min(r, key=r.get), r)); print(s, "selesai", flush=True)
O = pd.DataFrame(out); O.to_csv(os.path.join(H, "ulang", "b02_independen.csv"), index=False)
print("n sama:", (O.n == O.n_ref).all(), "| maks |dG|", (O.G - O.G_ref).abs().max(), "| maks |dL| (pp)", (O.L - O.L_ref).abs().max(), "| maks beda batas CI L (pp)", max((O.Llo - O.Llo_ref).abs().max(), (O.Lhi - O.Lhi_ref).abs().max()), "| A signifikan semua d>0:", O[O.d > 0].A_sig.all())
print("\nAudit waktu: korelasi log(1+COT) pada t+k slot dengan k_c(t); puncak negatif di k=+1 berarti kolom t berisi berkas t-10")
for w in wkt: print(w)
