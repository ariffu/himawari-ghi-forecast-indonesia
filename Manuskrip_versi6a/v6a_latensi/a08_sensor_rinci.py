# Audit arah angin: rekaman antar-jam AWS vs SYNOP, per versi data, per tahun, dan 6 stasiun (hanya baca)
import duckdb,numpy as np,pandas as pd
c=duckdb.connect(); D=r"C:\Users\ariff\Documents\Balai_data_"
def load(v,s):
    q=c.execute(f"select ts_wib,aws_wind_dir_deg a,aws_wind_speed_ms sp,synop_wind_dir_deg s,synop_wind_speed_kt k from read_parquet('{D}{v}/00_data/{s}_full.parquet') order by 1").df()
    for x in("a","sp","s","k"): q[x]=pd.to_numeric(q[x],errors="coerce").astype(float)
    return q
N=lambda x:100*np.mean((x>=315)|(x<45))
q=load("v6_10","banten"); h=q[(q.ts_wib.dt.minute==0)&q.ts_wib.dt.hour.between(10,13)]
print("SYNOP kode0 & k>0:",((h.s==0)&(h.k>0)).sum(),"| kode0&k=0:",((h.s==0)&(h.k==0)).sum(),"| 360:",(h.s==360).sum(),"| 10:",(h.s==10).sum(),"| 350",(h.s==350).sum())
for v in("v6","v6_3","v6_4","v6_6","v6_10"):
    q=load(v,"banten"); d=q[q.ts_wib.dt.hour.between(10,13)]
    for nm,z in(("menit00",d[d.ts_wib.dt.minute==0]),("antar-jam",d[d.ts_wib.dt.minute!=0])):
        z=z[z.a.notna()&(z.a>0)]; print(v,nm,len(z),{y:round(N(g.a),1) for y,g in z.groupby(z.ts_wib.dt.year)})
q=load("v6_3","banten"); z=q[(q.ts_wib.dt.minute!=0)&(q.a>0)&(q.sp>=1)]
print("V6.3 histogram 30° seluruh jam (sp>=1):",np.histogram(z.a,bins=np.arange(0,361,30))[0].tolist()); print("min-max",z.a.min(),z.a.max()); 
print("per 10° sekitar utara:",{int(b):int(n) for b,n in zip(list(range(300,360,10))+list(range(0,70,10)),[((z.a>=b)&(z.a<b+10)).sum() for b in list(range(300,360,10))+list(range(0,70,10))])})
for s in("banten","bengkulu","jambi","jogja","semarang"):
    q=load("v6_10",s); q["n"]=q.a.shift(-1); 
    hh=q[(q.ts_wib.dt.minute==0)&q.ts_wib.dt.hour.between(7,17)&(q.k>=4)&(q.s>0)].dropna(subset=["n"])
    e=(hh.n-hh.s+180)%360-180; nn=hh[(hh.s>=315)|(hh.s<45)]
    ant=q[(q.ts_wib.dt.minute!=0)&q.ts_wib.dt.hour.between(7,17)].dropna(subset=["a"])
    print(s,"pasang",len(hh),"|e|<=45:",round(100*(e.abs()<=45).mean()),"| SYNOP N%",round(N(hh.s),1),"AWS:10 N%",round(N(hh.n),1),"antar-jam N%",round(N(ant.a),1),"| saat SYNOP N (n=%d): AWS N%%=%.0f"%(len(nn),N(nn.n) if len(nn) else -1))
