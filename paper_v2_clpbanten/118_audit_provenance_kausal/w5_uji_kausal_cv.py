# Tahap 118 / w5 — Granger nonlinear dengan validasi silang 5 lipat per blok minggu (kasus bersampel kecil).
# Jalankan: python w5_uji_kausal_cv.py [keluaran.json]   (default: w5_uji_kausal_cv.json di folder ini)
import duckdb, numpy as np, pandas as pd, json, sys
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor as H
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
D="C:/Users/ariff/Documents"; con=duckdb.connect()
VARS={"tekanan":("aws_pressure_hpa","synop_pressure_hpa"),"suhu":("aws_temp_c","synop_temp_c")}
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_suffix(".json"); hasil=[]
for site,v in [("jogja","tekanan"),("banten","tekanan"),("kalbar","tekanan"),("kalbar","suhu"),("bengkulu","suhu")]:
    d=con.sql(f"select * from '{D}/Balai_data_v6_11/00_data/{site}_full.parquet' order by ts_wib").df()
    pv=con.sql(f"select * from '{D}/Balai_data_v6_11/provenance/{site}_provenance.parquet' order by ts_wib").df()
    xc,sc=VARS[v]; x=d[xc].to_numpy(float); s=d[sc].to_numpy(float); ts=pd.to_datetime(d.ts_wib)
    rep=np.flatnonzero(np.isfinite(s)); ok=np.diff(rep,prepend=-99)==6
    k=np.flatnonzero(ok[3:-1]&ok[2:-2]&ok[1:-3]&(np.diff(rep)[3:]==6))+3
    r1=rep[k]; r1=r1[r1-6>=36]; r0=r1-6
    nl=(pv[f"mulus_mode_{v}"].to_numpy()!=0).astype(int); c=np.concatenate([[0],np.cumsum(nl)])
    m=(c[r1+6]-c[r0])==(r1+6-r0); r1,r0=r1[m],r0[m]; t=r0+5
    past=np.column_stack([s[r0-6*j] for j in range(4)]+[x[r0-j] for j in range(13)]+[ts.dt.hour.to_numpy()[t],ts.dt.month.to_numpy()[t]])
    grp=(ts.dt.year.to_numpy()[t]*100+ts.dt.isocalendar().week.to_numpy()[t])
    out={}
    for nama,y in [("v6_11",x[t]),("bocor",s[r0]+(s[r1]-s[r0])*5/6)]:
        g=[]
        for a,b in GroupKFold(5).split(past,y,grp):
            r=[]
            for X in (past,np.column_stack([past,s[r1]])):
                mdl=H(max_iter=300,learning_rate=0.05,random_state=0).fit(X[a],y[a]); r.append(r2_score(y[b],mdl.predict(X[b])))
            g.append((r[1]-r[0])/max(1e-9,1-r[0]))
        out[nama]={"gain_relatif_residu_rata2":round(float(np.mean(g)),3),"min":round(float(min(g)),3),"maks":round(float(max(g)),3)}
    hasil.append({"situs":site,"var":v,"n":int(len(t)),"minggu":len(set(grp)),**out})
    print(site,v,"n",len(t),"minggu",len(set(grp)),out,flush=True)
json.dump(hasil,open(OUT,"w",encoding="utf-8"),indent=1)
