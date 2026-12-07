# -*- coding: utf-8 -*-
"""v6a (review R1b, R2a, R2b): latensi CLP untuk inti+CLP dan FULL 44; CI kehilangan; stratifikasi penalti.
Dilatih ulang per skenario (latih/validasi/uji ikut tertunda), semua 9 prediktor CLP mengikuti cutoff yang sama.
Kelas tetap antarskenario (ditetapkan dari data uji, bukan dari penalti). Data V6.10 hanya dibaca."""
import sys, os, time, warnings; warnings.simplefilter("ignore")
P = r"C:\Users\ariff\Documents\Balai Obsidian\Balai\solardata_new_v2\Manuskrip_versi6\pycharm_manuskrip_v6"
sys.path.insert(0, os.path.join(P, "skrip"))
import numpy as np, pandas as pd, lightgbm as lgb
from _env import _common, lgbm, groups, SITES
from _common import split_idx
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),"ulang"); D = [0, 1, 2, 3, 6]; NB = 2000
REF = pd.read_csv(os.path.join(P, "hasil", "r01_kurva_latensi.csv"))
ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
R, K, t0 = [], [], time.time()
for s in SITES:
    df, feats, yr = _common.prepare(s); df = df.copy(); T1, CLP, *_ = groups(feats)
    allclp = [c for c in df.columns if c.startswith("clp_")]
    assert len(CLP) == 9 and len(feats) == 44 and df.ts_wib.diff().dropna().eq(pd.Timedelta(minutes=10)).all()
    it, iv, ie = split_idx(df, yr, "mean"); te = df.iloc[ie]
    y, b = te.y_mean.to_numpy(float), te.base_mean.to_numpy(float)
    ytr, yva = [(df.iloc[i].y_mean - df.iloc[i].base_mean).to_numpy() for i in (it, iv)]
    def fit(x, fs):
        m = lgbm(); m.fit(x.iloc[it][fs], ytr, eval_set=[(x.iloc[iv][fs], yva)], eval_metric="l2", callbacks=[lgb.early_stopping(80, verbose=False)])
        return b + m.predict(x.iloc[ie][fs])
    noclp = [f for f in feats if f not in CLP]
    pr = {("core", "B"): fit(df, T1), ("full", "B"): fit(df, noclp)}
    for k in D:
        x = df.copy()
        if k: x[allclp] = x[allclp].shift(k)
        pr["core", k] = fit(x, T1 + CLP); pr["full", k] = fit(x, feats)
    np.savez_compressed(os.path.join(OUT, f"pred_{s}.npz"), y=y, b=b, ts=te.ts_wib.astype("int64").to_numpy(), seed=42, **{f"{a}_{k}": v for (a, k), v in pr.items()})
    day = te.ts_wib.dt.date.astype(str).to_numpy(); u, inv = np.unique(day, return_inverse=True); nd = len(u)
    rng = np.random.default_rng(11); C = np.array([np.bincount(rng.integers(0, nd, nd), minlength=nd) for _ in range(NB)], float)
    S = lambda v: np.bincount(inv, v, nd)
    sst = C @ S(y * y) - (C @ S(y)) ** 2 / (C @ S(np.ones_like(y))); SST = ((y - y.mean()) ** 2).sum()
    err = {q: (y - p) ** 2 for q, p in pr.items()}
    r2 = {q: 1 - e.sum() / SST for q, e in err.items()}; br = {q: 1 - (C @ S(e)) / sst for q, e in err.items()}
    rsp = np.sqrt(((y - b) ** 2).mean())
    for a in ("core", "full"):
        G0, g0 = r2[a, 0] - r2[a, "B"], br[a, 0] - br[a, "B"]
        for k in D:
            G, g = r2[a, k] - r2[a, "B"], br[a, k] - br[a, "B"]; A, L = G0 - G, 100 * (G0 - G) / G0; rm = np.sqrt(err[a, k].mean())
            r = dict(site=s, set=a, d=10 * k, n=len(y), days=nd, R2=r2[a, k], R2_noclp=r2[a, "B"], RMSE=rm, SS=1 - rm / rsp, G=G, A=A, L=L, minG0=g0.min())
            r.update(zip(("Glo", "Ghi"), ci(g))); r.update(zip(("Alo", "Ahi"), ci(g0 - g))); r.update(zip(("Llo", "Lhi"), ci(100 * (g0 - g) / g0))); R.append(r)
            if a == "core":
                z = REF[(REF.site == s) & (REF.tambahan_menit == 10 * k) & (REF.varian != "naskah")].dR2.iloc[0]; assert abs(z - G) < 1e-4, (s, k, z, G)
    e = np.abs(y - b); v = te.kt_roll_60m_std.to_numpy(float); hr = te.ts_wib.dt.hour.to_numpy()
    def ter(w):
        q = np.nanquantile(w, [1 / 3, 2 / 3]); return np.where(np.isnan(w), -1, (w > q[0]).astype(int) + (w > q[1]))
    for nm, c, labs in (("sp_error", ter(e), [0, 1, 2]), ("kc_std60", ter(v), [0, 1, 2]), ("hour", np.where(hr < 10, 0, np.where(hr < 14, 1, 2)), [0, 1, 2])):
        for a in ("core", "full"):
            for k in (1, 2, 3, 6):
                df_ = err[a, k] - err[a, 0]; tot, btot = df_.sum(), C @ S(df_); pen = {}
                for l in labs:
                    m = (c == l).astype(float); n_ = C @ S(m); bp = (C @ S(df_ * m)) / n_; p = (df_ * m).sum() / m.sum(); pen[l] = (p, bp)
                    sh = 100 * (df_ * m).sum() / tot; bs = 100 * (C @ S(df_ * m)) / btot
                    base = (err[a, 0] * m).sum() / m.sum()
                    K.append(dict(site=s, set=a, d=10 * k, strat=nm, cls=l, n=int(m.sum()), days=len(np.unique(inv[m > 0])), share_n=100 * m.mean(), pen=p, plo=ci(bp)[0], phi=ci(bp)[1], pen_rel=100 * p / base, share=sh, slo=ci(bs)[0], shi=ci(bs)[1], min_tot=btot.min()))
                p = pen[2][0] - pen[0][0]; bb = pen[2][1] - pen[0][1]
                K.append(dict(site=s, set=a, d=10 * k, strat=nm, cls="2-0", pen=p, plo=ci(bb)[0], phi=ci(bb)[1]))
    print(s, round(time.time() - t0), flush=True)
pd.DataFrame(R).to_csv(os.path.join(OUT, "latensi_ci.csv"), index=False); pd.DataFrame(K).to_csv(os.path.join(OUT, "penalti_strata.csv"), index=False)
