# Sensitivitas gain angin/AWS di atas inti+CLP terhadap arah angin: AWS apa adanya, SYNOP as-of 60 menit, tanpa arah
import sys,warnings; warnings.simplefilter("ignore")
sys.path.insert(0,r"C:\Users\ariff\Documents\Balai Obsidian\Balai\solardata_new_v2\Manuskrip_versi6\pycharm_manuskrip_v6\skrip")
import numpy as np,pandas as pd,lightgbm as lgb
from _env import _common,lgbm,groups
from _common import split_idx
from _blockboot import delta_r2
R=[]
for s in("banten","bengkulu","jambi","jogja","kalbar","semarang"):
    df,feats,yr=_common.prepare(s); df=df.copy(); it,iv,ie=split_idx(df,yr,"mean"); T1,CLP,E,F,*_=groups(feats)
    d=pd.to_numeric(df.synop_wind_dir_deg,errors="coerce").astype(float); k=pd.to_numeric(df.synop_wind_speed_kt,errors="coerce").astype(float)
    ok=d.notna()&k.notna(); calm=ok&((k<=0)|(d<=0)|(d>360))
    sn=np.where(calm,0,np.sin(np.radians(d))); cs=np.where(calm,0,np.cos(np.radians(d)))
    df["sy_sin"]=pd.Series(np.where(ok,sn,np.nan)).ffill(limit=5); df["sy_cos"]=pd.Series(np.where(ok,cs,np.nan)).ffill(limit=5)
    tr,va,te=df.iloc[it],df.iloc[iv],df.iloc[ie]; y,b=te.y_mean.to_numpy(float),te.base_mean.to_numpy(float); day=te.ts_wib.dt.date.astype(str).to_numpy()
    def fit(fs):
        m=lgbm(); m.fit(tr[fs],tr.y_mean-tr.base_mean,eval_set=[(va[fs],va.y_mean-va.base_mean)],eval_metric="l2",callbacks=[lgb.early_stopping(80,verbose=False)]); return b+m.predict(te[fs])
    A=["aws_wind_dir_sin","aws_wind_dir_cos"]; S=["sy_sin","sy_cos"]; V=["aws_wind_speed_ms"]; nd=[f for f in F if f not in A]; B=T1+CLP
    full=[f for f in feats if f not in A]; p={}
    for n,fs in(("base",B),("speed",B+V),("dir_aws",B+A),("dir_synop",B+S),("wind_aws",B+V+A),("wind_synop",B+V+S),("AWS_asis",B+F),("AWS_nodir",B+nd),("AWS_dirsynop",B+nd+S),("full_asis",feats),("full_nodir",full),("full_synop",full+S)): p[n]=fit(fs)
    def r(n,o):
        z=delta_r2(y,p[n],p[o],day,record=False); R.append(dict(site=s,a=n,b=o,d=z["dR2"],lo=z["blk_lo"],hi=z["blk_hi"])); return f"{n}-{o}: {z['dR2']:+.4f} [{z['blk_lo']:+.4f},{z['blk_hi']:+.4f}]"
    print("==",s,f"liputan SYNOP dir uji {te.sy_sin.notna().mean():.2f}")
    for n in("speed","dir_aws","dir_synop","wind_aws","wind_synop","AWS_asis","AWS_nodir","AWS_dirsynop"): print("  ",r(n,"base"))
    print("  ",r("wind_synop","wind_aws")); print("  ",r("AWS_dirsynop","AWS_asis")); print("  ",r("full_nodir","full_asis")); print("  ",r("full_synop","full_asis"),flush=True)
pd.DataFrame(R).to_csv("uji_arah.csv",index=False)
