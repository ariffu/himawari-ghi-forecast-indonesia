# Porsi target (y_mean) yang memuat >=1 slot non-logger / tidak terukur, per split (V6.10, hanya baca; definisi "terukur" = v6_02)
import sys,warnings; warnings.simplefilter("ignore")
sys.path.insert(0,r"C:\Users\ariff\Documents\Balai Obsidian\Balai\solardata_new_v2\Manuskrip_versi6\pycharm_manuskrip_v6\skrip")
import numpy as np,pandas as pd
from _env import _common,SITES,V610
from _common import split_idx
src=open(r"C:\Users\ariff\Documents\Balai Obsidian\Balai\solardata_new_v2\Manuskrip_versi6\analisis\v6_02_data_dan_sampel.py",encoding="utf-8").read().split("\n"); print("\n".join(src[22:33]))
for s in SITES:
    df,f,yr=_common.prepare(s); p=pd.read_parquet(f"{V610}/provenance/{s}_provenance.parquet"); assert (p.ts_wib.to_numpy()==df.ts_wib.to_numpy()).all()
    a=p.ghi_sumber.astype(str).to_numpy(); v=p.ghi_origin_v2.astype(str).to_numpy(); lg=a=="logger"
    mal=a=="malam"; uk=np.isin(a,["logger","portal","tabel_10min"])|(np.isin(a,["db","db_trapesium"])&(v=="measured"))
    bad=lambda x:np.array([np.r_[x[i+1:i+7]].any() for i in idx]); r=[]
    for nm,idx in zip(("latih","validasi","uji"),split_idx(df,yr,"mean")):
        r.append(f"{nm}: n={len(idx)} non-logger {100*bad(~lg&~mal).mean():.1f}% tak-terukur {100*bad(~uk&~mal).mean():.1f}%")
    print(s," | ".join(r))
