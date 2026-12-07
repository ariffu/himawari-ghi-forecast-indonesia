# Audit waktu CLP: korelasi silang tanpa siklus harian (anomali dan selisih 10 menit), per stasiun dan tahun, pagi/sore
import numpy as np,pandas as pd
R=r"C:\Users\ariff\Documents\Balai_data_v6_10"; M=pd.Timedelta(minutes=10)
for s in ["banten","bengkulu","jambi","jogja","kalbar","semarang"]:
    d=pd.read_parquet(f"{R}/00_data/{s}_full.parquet").set_index("ts_wib").sort_index(); cs=pd.read_parquet(f"{R}/clearsky/{s}_ineichen.parquet").set_index("ts_wib").ghi_cs.reindex(d.index)
    f=pd.read_parquet(f"{R}/clp_ekstra/{s}_clp_ekstra.parquet").set_index("ts_wib").clp_cloud_frac.reindex(d.index).astype(float)
    kc=(pd.to_numeric(d.ghi_wm2,errors="coerce").astype(float)/cs).clip(0,1.5).where(cs>150); lc=np.log1p(pd.to_numeric(d.clp_cot,errors="coerce").astype(float).fillna(0)).where(f.notna())
    key=[d.index.month,d.index.hour,d.index.minute]; an=lambda x:x-x.groupby(key).transform("mean")
    ka,la=an(kc),an(lc); at=lambda x,k:pd.Series(x.reindex(d.index+k*M).to_numpy(),index=d.index); dk=ka-at(ka,-1); dl=la-at(la,-1)
    c=lambda x,y,m:round(pd.concat([x[m],y[m]],axis=1).corr().iloc[0,1],4); K=range(-4,6); allm=pd.Series(True,index=d.index)
    r=lambda u,v,m:{k:c(at(u,k),v,m) for k in K}
    a,b=r(la,ka,allm),r(dl,dk,allm); p=lambda q:min(q,key=q.get)
    print(s,"anomali puncak",p(a),"| selisih puncak",p(b),b,"| per tahun",{y:p(r(dl,dk,pd.Series(d.index.year==y,index=d.index))) for y in(2022,2023,2024,2025)},"| pagi",p(r(dl,dk,pd.Series(d.index.hour<12,index=d.index))),"sore",p(r(dl,dk,pd.Series(d.index.hour>=12,index=d.index))),flush=True)
