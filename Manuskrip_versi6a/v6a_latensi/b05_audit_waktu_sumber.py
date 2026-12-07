# Audit waktu CLP penentu: (1) slot kosong akibat berkas 02:40 UTC yang tidak ada; (2) cocokkan clp_cot dengan CSV sumber menurut geseran
import zipfile,io,re,numpy as np,pandas as pd
R=r"C:\Users\ariff\Documents\Balai_data_v6_10"; Z=zipfile.ZipFile(r"C:\Users\ariff\Documents\chips\6lokasi_output_chips.zip"); nm=[n for n in Z.namelist() if n.lower().endswith(".csv")]
print(len(nm),nm[:8]); h=pd.read_csv(io.BytesIO(Z.read(nm[0])),nrows=3); print(h.T.to_string()[:1500])
for s in ["banten","bengkulu","jambi","jogja","kalbar","semarang"]:
    e=pd.read_parquet(f"{R}/clp_ekstra/{s}_clp_ekstra.parquet"); e["hm"]=e.ts_wib.dt.strftime("%H:%M"); z=e[e.hm.between("09:10","10:30")].groupby("hm").clp_cloud_frac.apply(lambda x:round(100*x.isna().mean(),1)); print(s,z.to_dict())
fol=sorted({n.split("/")[0] for n in nm}); print(fol)
for s,k in (("banten","banten"),("bengkulu","bengkulu"),("jambi","jambi"),("jogja","jogja|mlati|yogya|diy"),("kalbar","kalbar"),("semarang","semarang|jateng")):
    F=[n for n in nm if re.search(k,n.split("/")[0],re.I)]; F=[n for n in F if "_2025-" in n][::6]
    if not F: print(s,"tidak ada"); continue
    c=pd.concat([pd.read_csv(io.BytesIO(Z.read(n))) for n in F]); col=[x for x in c.columns if "CLOT_mean" in x][0]; c=pd.Series(pd.to_numeric(c[col],errors="coerce").to_numpy(),index=pd.to_datetime(c.timestamp))
    d=pd.read_parquet(f"{R}/00_data/{s}_full.parquet",columns=["ts_wib","clp_cot"]).set_index("ts_wib").clp_cot.astype(float); r={}
    for g in (-10,0,10,20):
        x=pd.Series(d.reindex(c.index+pd.Timedelta(minutes=g)).to_numpy(),index=c.index); m=x.notna()&c.notna(); r[g]=round(100*np.isclose(x[m],c[m],atol=1e-3).mean(),1)
    print(s,len(F),"hari; % clp_cot(DB, t=berkas+g) = CLOT_mean(berkas):",r)
