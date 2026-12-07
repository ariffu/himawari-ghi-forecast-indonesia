# Tahap 118 / w2 — uji antisipasi (Granger linear, kontrol dasar) V5_final87 vs V6.11 + uji deterministik lag/rolling/SYNOP as-of.
# Jalankan: python w2_uji_kausal.py [keluaran.json]   (default: w2_uji_kausal.json di folder ini)
# Uji kausalitas kotak-hitam meteo AWS (read-only).
# A. Uji antisipasi (Granger): di slot t = r1-10 mnt (sebelum laporan SYNOP r1), apakah x(t) memuat S(r1)
#    sesudah informasi <= r0 dikendalikan? Kausal -> parsial r ~ 0. Kontrol positif: slot r1+50 mnt.
#    Kalibrasi: V5_final87 (diketahui bocor: interpolasi linear SYNOP di Banten/Jambi).
# B. Deterministik: lag/delta/rolling AWS & CLP harus trailing; kolom SYNOP as-of hanya memakai laporan <= t.
import duckdb, numpy as np, pandas as pd, json, sys
D = "C:/Users/ariff/Documents"
VER = {"v5_final87": f"{D}/Balai_data_v5_final87", "v6_11": f"{D}/Balai_data_v6_11"}
SITES = ["banten", "bengkulu", "jambi", "jogja", "kalbar", "semarang"]
VARS = {"suhu": ("aws_temp_c", "synop_temp_c"), "rh": ("aws_rh_pct", "synop_rh_pct"),
        "tekanan": ("aws_pressure_hpa", "synop_pressure_hpa"), "angin": ("aws_wind_speed_ms", "synop_wind_speed_kt")}
con = duckdb.connect()
out = {"antisipasi": [], "deterministik": []}

def load(ver, site, prov=False):
    p = f"{VER[ver]}/{'provenance' if prov else '00_data'}/{site}_{'provenance' if prov else 'full'}.parquet"
    return con.sql(f"select * from '{p}' order by ts_wib").df()

def partial_r(y, s, X):
    m = np.isfinite(y) & np.isfinite(s) & np.all(np.isfinite(X), axis=1)
    y, s, X = y[m], s[m], X[m]
    n, k = len(y), X.shape[1]
    if n < 200: return np.nan, n, np.nan
    X1 = np.column_stack([np.ones(n), X])
    ry = y - X1 @ np.linalg.lstsq(X1, y, rcond=None)[0]
    rs = s - X1 @ np.linalg.lstsq(X1, s, rcond=None)[0]
    r = float(np.corrcoef(ry, rs)[0, 1])
    se = 1.96 / np.sqrt(max(n - k - 3, 1))
    return r, n, se

for ver in VER:
    for site in SITES:
        d = load(ver, site)
        pv = load(ver, site, prov=True) if ver == "v6_11" else None
        ts = pd.to_datetime(d.ts_wib)
        hm = (ts.dt.month * 1000 + ts.dt.hour * 10 + ts.dt.minute // 10).to_numpy()
        train = (ts.dt.year <= 2023).to_numpy()
        for v, (xc, sc) in VARS.items():
            x = d[xc].to_numpy(float); s = d[sc].to_numpy(float)
            clim_x = pd.Series(x[train]).groupby(hm[train]).mean().reindex(hm).to_numpy()
            clim_s = pd.Series(s[train]).groupby(hm[train]).mean().reindex(hm).to_numpy()
            rep = np.flatnonzero(np.isfinite(s))
            if len(rep) < 1000: continue
            # empat laporan berurutan berjarak 60 mnt + laporan sesudahnya
            ok = (np.diff(rep, prepend=-99) == 6)
            k = np.flatnonzero(ok[3:-1] & ok[2:-2] & ok[1:-3] & (np.diff(rep)[3:] == 6)) + 3
            r1 = rep[k]; r0, rm1, rm2 = r1 - 6, r1 - 12, r1 - 18
            tb, ta = r1 - 1, r1 + 5            # 50 mnt sesudah r0 (sebelum r1) ; 50 mnt sesudah r1
            X = np.column_stack([s[r0], s[rm1], s[rm2], x[r0], x[r0 - 6], clim_x[tb], clim_s[r1]])
            Xa = np.column_stack([s[r0], s[rm1], s[rm2], x[r0], x[r0 - 6], clim_x[ta], clim_s[r1]])
            subsets = {"semua_slot": np.ones(len(r1), bool)}
            if pv is not None:
                mode = pv[f"mulus_mode_{v}"].to_numpy()
                nolog = (mode != 0).astype(int)
                # tanpa logger di seluruh r0..ta
                cs = np.concatenate([[0], np.cumsum(nolog)])
                subsets["tanpa_logger"] = (cs[ta + 1] - cs[r0]) == (ta - r0 + 1)
            for nm, msk in subsets.items():
                rb, nb, se = partial_r(x[tb][msk], s[r1][msk], X[msk])
                ra, na, _ = partial_r(x[ta][msk], s[r1][msk], Xa[msk])
                out["antisipasi"].append(dict(versi=ver, situs=site, var=v, subset=nm, n=nb,
                    r_sebelum=round(rb, 3) if rb == rb else None, ci95=round(se, 3) if se == se else None,
                    r_sesudah=round(ra, 3) if ra == ra else None))
                print(ver, site, v, nm, nb, rb, ra, flush=True)

        if ver != "v6_11": continue
        # B. deterministik
        def frac_eq(a, b):
            m = np.isfinite(a) | np.isfinite(b)
            return float(np.mean(np.isclose(a[m], b[m], atol=1e-6, equal_nan=True))) if m.any() else None
        sh = lambda c, k: d[c].shift(k).to_numpy(float)
        g = lambda c: d[c].to_numpy(float)
        tests = {}
        for c, base, k in [("aws_temp_lag_10m", "aws_temp_c", 1), ("aws_temp_lag_30m", "aws_temp_c", 3), ("aws_temp_lag_60m", "aws_temp_c", 6),
                           ("aws_rh_lag_60m", "aws_rh_pct", 6), ("aws_pressure_lag_60m", "aws_pressure_hpa", 6),
                           ("clp_cot_lag_60m", "clp_cot", 6), ("clp_cth_lag_60m", "clp_cth_km", 6), ("ghi_lag_60m", "ghi_wm2", 6)]:
            tests[f"{c} = {base}(t-{10*k}m)"] = frac_eq(g(c), sh(base, k))
        for c, base in [("aws_temp_delta_60m", "aws_temp_c"), ("aws_rh_delta_60m", "aws_rh_pct"), ("aws_pressure_delta_60m", "aws_pressure_hpa"), ("clp_cot_delta_60m", "clp_cot")]:
            tests[f"{c} = x(t)-x(t-60m)"] = frac_eq(g(c), g(base) - sh(base, 6))
        for c, base in [("aws_temp_roll_180m_mean", "aws_temp_c"), ("aws_rh_roll_180m_mean", "aws_rh_pct"),
                        ("aws_wind_speed_roll_180m_mean", "aws_wind_speed_ms"), ("clp_cot_roll_180m_mean", "clp_cot")]:
            best = {}
            for w in (18, 19):
                for mp in (1, w // 2, w):
                    best[f"trailing w={w} minp={mp}"] = frac_eq(g(c), d[base].rolling(w, min_periods=mp).mean().to_numpy(float))
                best[f"CENTERED w={w}"] = frac_eq(g(c), d[base].rolling(w, center=True, min_periods=1).mean().to_numpy(float))
            kb = max(best, key=lambda z: best[z] or 0)
            tests[f"{c}: paling cocok"] = f"{kb} ({best[kb]:.4f}); centered maks {max(v for z, v in best.items() if 'CENTERED' in z):.4f}"
        best = {f"trailing w={w}": frac_eq(g("aws_rain_sum_180m"), d["aws_rain_mm"].rolling(w, min_periods=1).sum().to_numpy(float)) for w in (18, 19)}
        best["CENTERED w=18"] = frac_eq(g("aws_rain_sum_180m"), d["aws_rain_mm"].rolling(18, center=True, min_periods=1).sum().to_numpy(float))
        tests["aws_rain_sum_180m"] = best
        # SYNOP as-of: umur >= 0, slot laporan ada, nilai = nilai di slot laporan (t - umur)
        u = pv["synop_asof_umur_mnt"].to_numpy(float)
        idx = np.arange(len(d)); has = np.isfinite(u)
        src = idx - np.where(has, u / 10, 0).astype(int)
        res = {"umur_negatif": int(np.sum(u[has] < 0)), "umur_maks_mnt": float(np.nanmax(u)),
               "sumber_bukan_slot_laporan": int(np.sum(u[src[has]] != 0))}
        for c in ["synop_visibility_km", "synop_cloud_cover_oktas", "synop_cl", "synop_cm", "synop_ch", "synop_present_weather_ww"]:
            a = d[c].to_numpy(float)
            res[f"{c} != nilai laporan <= t"] = int(np.sum(~np.isclose(a[has], a[src[has]], equal_nan=True)))
            res[f"{c} terisi tanpa laporan <= 60 mnt"] = int(np.sum(np.isfinite(a) & ~has))
        tests["synop_asof"] = res
        out["deterministik"].append({"situs": site, **tests})
        print("det", site, json.dumps(tests, default=str)[:400], flush=True)

json.dump(out, open((sys.argv[1] if len(sys.argv) > 1 else __file__[:-3] + ".json"), "w", encoding="utf-8"), indent=1, default=str)
print("SELESAI")
