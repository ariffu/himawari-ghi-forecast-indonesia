# Uji penyebab: arah rata-rata vs sesaat (Iklim Mikro Banten) dan simulasi rata-rata 10 menit (AWOS 1 menit Ketapang)
import glob,warnings,duckdb,numpy as np,pandas as pd; warnings.simplefilter("ignore")
G=r"C:/Users/ariff/Documents/_Arsip_Balai_v5/AMAN_DIHAPUS/scratchpad/banten_aws_raw/iklim_mikro/**/*.xlsx"
C=["Tanggal"]+[f"{p}_{h}m" for p in("wd_avg","wd","ws_avg") for h in(4,7,10)]; L=[]
for f in sorted(glob.glob(G,recursive=True)):
    if any(f"_{y}" in f for y in(2022,2023,2024,2025)):
        x=pd.read_excel(f); L.append(x[[c for c in C if c in x]])
m=pd.concat(L); m["t"]=pd.to_datetime(m.Tanggal,utc=True).dt.tz_convert("Asia/Jakarta").dt.tz_localize(None); m=m.drop_duplicates("t").sort_values("t")
for c in m.columns.difference(["Tanggal","t"]): m[c]=pd.to_numeric(m[c],errors="coerce")
N=lambda a:round(100*np.mean((a>=315)|(a<45)),1); d=lambda a:round(100*np.mean(a%1!=0))
print("iklim mikro baris",len(m),m.t.min(),m.t.max())
for h in(4,7,10):
    for p in("wd_avg","wd"):
        c=f"{p}_{h}m"
        if c in m:
            z=m.loc[m[f"ws_avg_{h}m"]>=0.5,c].dropna(); z=z[(z>0)&(z<=360)]
            print(c,"n",len(z),"N%",N(z),"desimal%",d(z),"hist30",np.histogram(z,bins=np.arange(0,361,30))[0].tolist())
q=duckdb.connect().execute(r"select ts_wib t,synop_wind_dir_deg s,synop_wind_speed_kt k,aws_wind_dir_deg a from read_parquet('C:\Users\ariff\Documents\Balai_data_v6_10/00_data/banten_full.parquet') order by 1").df()
for c in("s","k","a"): q[c]=pd.to_numeric(q[c],errors="coerce").astype(float)
q["a10"]=q.a.shift(-1); j=q[(q.k>=4)&(q.s>0)].merge(m,on="t")
r=j[(j.s>=315)|(j.s<45)]; print("saat SYNOP N>=4kt:",{c:(len(r[c].dropna()),N(r[c].dropna())) for c in["a10"]+[x for x in m.columns if x.startswith("wd")]})
c=duckdb.connect(r"C:/Users/ariff/Documents/615OneMinute.AWOS Ketapang/awos_ketapang_2018_2025_pre_filling.duckdb",read_only=True)
w=c.execute("select timestamp_utc t,wind_direction_deg d,wind_speed_ms v from main.observations_1min where wind_direction_deg between 1 and 360 and wind_speed_ms>=1 and year(timestamp_utc)>=2024").df()
w["b"]=w.t.dt.floor("10min"); w["sn"]=np.sin(np.radians(w.d)); w["cs"]=np.cos(np.radians(w.d)); g=w.groupby("b").agg(n=("d","size"),ar=("d","mean"),sn=("sn","mean"),cs=("cs","mean")); g=g[g.n>=9]
vec=np.degrees(np.arctan2(g.sn,g.cs))%360; nv=(vec>=315)|(vec<45)
print("Ketapang 1 mnt: N% per menit",N(w.d),"| vektor",N(vec),"| aritmetika",N(g.ar),"| dari blok vektor N, tetap N pada aritmetika %",N(g.ar[nv]),"n",int(nv.sum()))
