# Musim & sektor angin siang (origin 10:00-13:50 WIB) Banten; V6.10 hanya dibaca
import sys; sys.path.insert(0,r"C:\Users\ariff\Documents\Balai Obsidian\Balai\solardata_new_v2\Manuskrip_versi6\pycharm_manuskrip_v6\skrip")
import numpy as np,pandas as pd
from _env import _common
from _common import split_idx
df,f,yr=_common.prepare("banten"); it,iv,ie=split_idx(df,yr,"mean")
for nm,ix in(("2025",ie),("2022-2025",np.r_[it,iv,ie])):
    d=df.iloc[ix]; d=d[d.ts_wib.dt.hour.between(10,13)].copy()
    d["dir"]=np.degrees(np.arctan2(d.aws_wind_dir_sin,d.aws_wind_dir_cos))%360
    calm=(d.aws_wind_dir_sin==0)&(d.aws_wind_dir_cos==0)
    d["sek"]=np.where(calm,"calm",np.where(d.dir.between(225,315),"W",np.where((d.dir>315)|(d.dir<45),"N",np.where(d.dir<135,"E","S"))))
    print(nm,len(d)); t=pd.crosstab(d.ts_wib.dt.month,d.sek,normalize="index")*100
    t["share_of_all_W"]=100*d[d.sek=="W"].groupby(d.ts_wib.dt.month).size()/(d.sek=="W").sum()
    print(t.round(0).to_string()); print((d.sek.value_counts(normalize=True)*100).round(1).to_dict())
    w=d[d.sek=="W"]; print("W NW-half(270-315)%",round(100*(w.dir>270).mean(),1),"W Nov-Apr %",round(100*w.ts_wib.dt.month.isin([11,12,1,2,3,4]).mean(),1),"DJFM",round(100*w.ts_wib.dt.month.isin([12,1,2,3]).mean(),1))
    h=df.iloc[ix].copy(); h["dir"]=np.degrees(np.arctan2(h.aws_wind_dir_sin,h.aws_wind_dir_cos))%360
    print((h.dir.between(225,315).groupby(h.ts_wib.dt.hour).mean()*100).round(0).to_dict()); print("N",(((h.dir>315)|(h.dir<45))&~((h.aws_wind_dir_sin==0)&(h.aws_wind_dir_cos==0))).groupby(h.ts_wib.dt.hour).mean().mul(100).round(0).to_dict())
