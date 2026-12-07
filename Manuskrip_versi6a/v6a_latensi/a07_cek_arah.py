import duckdb,numpy as np,pandas as pd
R=r"C:\Users\ariff\Documents\Balai_data_v6_10"; c=duckdb.connect()
q=c.execute(f'''select f.ts_wib,f.aws_wind_dir_deg a,f.aws_wind_dir_sin sn,f.aws_wind_dir_cos cs,f.aws_wind_speed_ms sp,f.synop_wind_dir_deg s,f.synop_wind_speed_kt k,p.met_bias_arah b,p.met_isi_arah isi,p.mulus_mode_arah "mode",p.arah_tanpa_arah tanpa from read_parquet('{R}/00_data/banten_full.parquet') f join read_parquet('{R}/provenance/banten_provenance.parquet') p using(ts_wib) order by 1''').df()
q=q[q.ts_wib.dt.hour.between(10,13)]
for x in("a","sn","cs","sp","s","k"): q[x]=q[x].astype(float)
q["d2"]=np.degrees(np.arctan2(q.sn,q.cs))%360
print("beda deg vs sin/cos",((q.a-q.d2+180)%360-180).abs().describe().round(3).to_dict()); print("deg null",q.a.isna().mean())
def sec(x): return np.where(x.isna(),"none",np.where((x>=315)|(x<45),"N",np.where(x<135,"E",np.where(x<225,"S","W"))))
for y in (2022,2023,2024,2025):
    z=q[q.ts_wib.dt.year==y]; zz=z[z.ts_wib.dt.minute==0]
    f=lambda v:pd.Series(sec(v)).value_counts(normalize=True).mul(100).round(0).to_dict()
    print(y,"semua10m",f(z.a),"| menit00",f(zz.a),"| SYNOP00",f(zz.s))
z=q[q.ts_wib.dt.year==2025]
print("menit:",z.assign(n=sec(z.a)=="N").groupby(z.ts_wib.dt.minute).n.mean().round(2).to_dict())
for x in("isi","mode","tanpa"): print(x,z[x].value_counts(dropna=False).head(8).to_dict())
print("SYNOP dir teratas",z[z.ts_wib.dt.minute==0].s.value_counts().head(12).to_dict()); print("AWS dir teratas",z.a.round(0).value_counts().head(12).to_dict()); print(z.a[(z.a>=315)&(z.a<45)].size, "a==315",(z.a==315).mean(),"b",z.b.describe().round(1).to_dict() if z.b.dtype!=object else z.b.value_counts().head())
print(z[["ts_wib","a","s","k","sp","isi","mode"]].iloc[6:26].to_string())
print("=== SYNOP jam h vs AWS menit :50 sebelum dan :10 sesudah (SYNOP>=4 kt)")
r=c.execute(f'select f.ts_wib,f.aws_wind_dir_deg a,f.synop_wind_dir_deg s,f.synop_wind_speed_kt k from read_parquet(\'{R}/00_data/banten_full.parquet\') f order by 1').df()
for x in("a","s","k"): r[x]=r[x].astype(float)
r["p"]=r.a.shift(1); r["n"]=r.a.shift(-1)
h=r[(r.ts_wib.dt.minute==0)&r.ts_wib.dt.hour.between(10,13)&(r.k>=4)].dropna(subset=["s"])
for lo in range(0,360,45):
    z=h[((h.s-lo+22.5)%360)<45].dropna(subset=["p","n"]); e=np.radians(z.n-z.s); m=np.degrees(np.arctan2(np.sin(e).mean(),np.cos(e).mean()))
    print(lo,"n",len(z),"SYNOP->AWS:10 beda sirkular rata2",round(m,1),"R",round(np.hypot(np.sin(e).mean(),np.cos(e).mean()),2),"AWS sektor",pd.Series(sec(z.n)).value_counts(normalize=True).mul(100).round(0).to_dict())
for nm,y in(("2025",[2025]),("2022-25",[2022,2023,2024,2025])):
    z=r[(r.ts_wib.dt.minute==0)&r.ts_wib.dt.hour.between(10,13)&(r.k>0)&r.ts_wib.dt.year.isin(y)].dropna(subset=["s"]); w=z.s.between(225,315); wet=z.ts_wib.dt.month.isin([11,12,1,2,3,4])
    print(nm,"SYNOP: W %",round(100*w.mean(),1),"W di NDJFMA %",round(100*(w&wet).sum()/w.sum(),1),"N%",round(100*((z.s>=315)|(z.s<45)).mean(),1))
    x=r[(r.ts_wib.dt.minute!=0)&r.ts_wib.dt.hour.between(10,13)&r.ts_wib.dt.year.isin(y)].dropna(subset=["a"]); print("  AWS antar-jam N%",round(100*((x.a>=315)|(x.a<45)).mean(),1))
