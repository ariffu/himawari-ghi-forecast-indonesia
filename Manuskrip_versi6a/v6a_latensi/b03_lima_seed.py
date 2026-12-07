# Ketahanan terhadap seed pelatihan (5 seed): kehilangan L dan kontras penalti
import sys, os, warnings; warnings.simplefilter("ignore")
P = r"C:\Users\ariff\Documents\Balai Obsidian\Balai\solardata_new_v2\Manuskrip_versi6\pycharm_manuskrip_v6"; sys.path.insert(0, os.path.join(P, "skrip"))
import numpy as np, pandas as pd, lightgbm as lgb
from _env import _common, lgbm, groups, SITES
from _common import split_idx
O = []; H = os.path.dirname(os.path.abspath(__file__))
for s in SITES:
    df, feats, yr = _common.prepare(s); df = df.copy(); T1, CLP, *_ = groups(feats); it, iv, ie = split_idx(df, yr, "mean"); te = df.iloc[ie]
    y, b = te.y_mean.to_numpy(float), te.base_mean.to_numpy(float); ytr, yva = [(df.iloc[i].y_mean - df.iloc[i].base_mean).to_numpy() for i in (it, iv)]
    X = {}
    for k in (0, 1, 2, 3, 6):
        x = df.copy()
        if k: x[CLP] = x[CLP].shift(k)
        X[k] = x
    for sd in (42, 1, 2, 3, 4):
        def fit(x, fs):
            m = lgbm().set_params(random_state=sd); m.fit(x.iloc[it][fs], ytr, eval_set=[(x.iloc[iv][fs], yva)], eval_metric="l2", callbacks=[lgb.early_stopping(80, verbose=False)]); return b + m.predict(x.iloc[ie][fs])
        for a, fs, f0 in (("core", T1 + CLP, T1), ("full", feats, [f for f in feats if f not in CLP])):
            r = lambda p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            rb = r(fit(df, f0)); pp = {k: fit(X[k], fs) for k in X}; e = np.abs(y - b); q = np.quantile(e, [1 / 3, 2 / 3])
            for k in X:
                dd = (y - pp[k]) ** 2 - (y - pp[0]) ** 2
                O.append(dict(site=s, set=a, seed=sd, d=10 * k, G=r(pp[k]) - rb, L=100 * (r(pp[0]) - r(pp[k])) / (r(pp[0]) - rb), kontras=dd[e > q[1]].mean() - dd[e <= q[0]].mean(), stabil=dd[e <= q[0]].mean()))
    print(s, flush=True); pd.DataFrame(O).to_csv(os.path.join(H, "ulang", "b03_lima_seed.csv"), index=False)
R = pd.DataFrame(O); m = R.groupby(["set", "d", "site"])[["G", "L", "kontras", "stabil"]].agg(["mean", "std", "min", "max"])
pd.set_option("display.width", 220); print(m[[("G", "mean"), ("G", "std"), ("L", "mean"), ("L", "std"), ("L", "min"), ("L", "max"), ("kontras", "min")]].round(4).to_string())
