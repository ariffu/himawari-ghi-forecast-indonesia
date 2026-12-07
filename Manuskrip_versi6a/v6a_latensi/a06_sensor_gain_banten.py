# Uji arah angin AWS vs SYNOP dan gain angin per musim, Banten (V6.10, hanya dibaca)
import sys,warnings; warnings.simplefilter("ignore")
sys.path.insert(0,r"C:\Users\ariff\Documents\Balai Obsidian\Balai\solardata_new_v2\Manuskrip_versi6\pycharm_manuskrip_v6\skrip")
import numpy as np,pandas as pd,lightgbm as lgb,duckdb
from _env import _common,lgbm,groups,V610
from _common import split_idx
c=duckdb.connect()
for n in("qc","provenance"):
    print(n,[r[0] for r in c.execute(f"describe select * from read_parquet('{V610}/{n}/banten_{n}.parquet')").fetchall() if "wind" in r[0] or "arah" in r[0]])
df,feats,yr=_common.prepare("banten"); df=df.copy(); it,iv,ie=split_idx(df,yr,"mean")
q=c.execute(f"select ts_wib,aws_wind_dir_deg a,synop_wind_dir_deg s,synop_wind_speed_kt k from read_parquet('{V610}/00_data/banten_full.parquet') order by ts_wib").df()
q=q[q.ts_wib.dt.minute.eq(0)&q.ts_wib.dt.hour.between(10,13)]; q[["a","s","k"]]=q[["a","s","k"]].astype(float)
m=q.dropna(); m=m[m.k>0]; d=(m.a-m.s+180)%360-180
print("pasangan",len(m),"median selisih",d.median(),"IQR",d.quantile([.25,.75]).tolist(),"|d|<=45 %",(d.abs()<=45).mean()*100)
sec=lambda x:pd.cut((x+45)%360,[-1,90,180,270,360],labels=["N","E","S","W"],right=False)
for y in range(2022,2026):
    z=m[m.ts_wib.dt.year==y]; print(y,len(z),"AWS",sec(z.a).value_counts(normalize=True).mul(100).round(0).to_dict(),"SYNOP",sec(z.s).value_counts(normalize=True).mul(100).round(0).to_dict())
for nm,mo in(("NDJFMA",[11,12,1,2,3,4]),("MJJASO",[5,6,7,8,9,10])):
    z=m[m.ts_wib.dt.month.isin(mo)]; print(nm,len(z),"SYNOP",sec(z.s).value_counts(normalize=True).mul(100).round(0).to_dict(),"AWS",sec(z.a).value_counts(normalize=True).mul(100).round(0).to_dict())
T1,CLP,*_=groups(feats); W=["aws_wind_speed_ms","aws_wind_dir_sin","aws_wind_dir_cos"]
tr,va,te=df.iloc[it],df.iloc[iv],df.iloc[ie]; b=te.base_mean.to_numpy(float); y=te.y_mean.to_numpy(float)
def fit(fs):
    mm=lgbm(); mm.fit(tr[fs],tr.y_mean-tr.base_mean,eval_set=[(va[fs],va.y_mean-va.base_mean)],eval_metric="l2",callbacks=[lgb.early_stopping(80,verbose=False)]); return b+mm.predict(te[fs])
p0,p1=fit(T1+CLP),fit(T1+CLP+W); g=(y-p0)**2-(y-p1)**2; print("dR2 angin",g.sum()/((y-y.mean())**2).sum())
t=te.ts_wib; D=np.degrees(np.arctan2(te.aws_wind_dir_sin,te.aws_wind_dir_cos))%360
calm=(te.aws_wind_dir_sin==0)&(te.aws_wind_dir_cos==0)
wet=t.dt.month.isin([11,12,1,2,3,4]).to_numpy(); mid=t.dt.hour.between(10,13).to_numpy(); w=(D.between(225,315)&~calm).to_numpy()
day=t.dt.date.astype(str).to_numpy(); u,inv=np.unique(day,return_inverse=True); rng=np.random.default_rng(11)
C=np.array([np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u)) for _ in range(2000)],float)
def rep(nm,k):
    s=C@np.bincount(inv,g*k,len(u)); tt=C@np.bincount(inv,g,len(u)); a=100*s/tt
    print(f"{nm}: n={k.sum()} porsi origin {100*k.mean():.0f}% porsi gain {100*g[k].sum()/g.sum():.0f}% [{np.percentile(a,2.5):.0f},{np.percentile(a,97.5):.0f}] gain/origin {g[k].mean():.0f}")
rep("midday",mid); rep("midday W",mid&w); rep("midday W NDJFMA",mid&w&wet); rep("midday W MJJASO",mid&w&~wet); rep("NDJFMA",wet); rep("MJJASO",~wet)
print("share NDJFMA of midday W origins",100*(mid&w&wet).sum()/(mid&w).sum())
