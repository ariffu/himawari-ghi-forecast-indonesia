# Pengaruh prediktor DNI/DHI pada model 44 prediktor (LightGBM ablasi, seed 42; V6.10 hanya dibaca)
import sys,warnings; warnings.simplefilter("ignore")
sys.path.insert(0,r"C:\Users\ariff\Documents\Balai Obsidian\Balai\solardata_new_v2\Manuskrip_versi6\pycharm_manuskrip_v6\skrip")
import numpy as np,pandas as pd,lightgbm as lgb
from _env import _common,lgbm,SITES
from _common import split_idx
from _blockboot import delta_r2,r2
from catboost import CatBoostRegressor
R=[]
for s in SITES:
    df,feats,yr=_common.prepare(s); it,iv,ie=split_idx(df,yr,"mean"); tr,va,te=df.iloc[it],df.iloc[iv],df.iloc[ie]; y,b=te.y_mean.to_numpy(float),te.base_mean.to_numpy(float); day=te.ts_wib.dt.date.astype(str).to_numpy()
    P={}
    for n,rm in(("penuh",[]),("-DNI",["dni_wm2"]),("-DHI",["dhi_wm2"]),("-DNI-DHI",["dni_wm2","dhi_wm2"])):
        fs=[f for f in feats if f not in rm]; q=[]
        for sd in(42,1,2,3,4):
            m=lgbm().set_params(random_state=sd); m.fit(tr[fs],tr.y_mean-tr.base_mean,eval_set=[(va[fs],va.y_mean-va.base_mean)],eval_metric="l2",callbacks=[lgb.early_stopping(80,verbose=False)]); q.append(b+m.predict(te[fs]))
        P[n]=np.mean(q,axis=0)
    o=f"{s:9s} SP {r2(y,b):.3f} var {y.std():.0f} penuh {r2(y,P['penuh']):.4f}"
    for n in("-DNI","-DHI","-DNI-DHI"):
        d=delta_r2(y,P[n],P["penuh"],day,record=False); R.append(dict(site=s,uji=n,d=d["dR2"],lo=d["blk_lo"],hi=d["blk_hi"])); o+=f" | {n} {d['dR2']:+.4f} [{d['blk_lo']:+.4f},{d['blk_hi']:+.4f}]"
    print(o,flush=True)
pd.DataFrame(R).to_csv("tanpa_dni.csv",index=False)
