"""Pengaruh asal GHI Banten. Buang jendela yang menyentuh isian AWS sebelum fit/early stopping/skor."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import r2_score

from verifikasi import DATA, LAT, MODELS, OUT, RUNS, SEEDS, TREES, V6

sys.path.insert(0,str(V6/"pycharm_manuskrip_v6/skrip"))
from _env import _common, groups, lgbm
from _blockboot import delta_r2


df,features,years=_common.prepare("banten")
raw=pd.read_parquet(DATA/"provenance/banten_provenance.parquet")
assert np.array_equal(raw.ts_wib,df.ts_wib)
assert (df.ts_wib.diff().dropna()==pd.Timedelta(minutes=10)).all()
fill=raw.ghi_sumber.eq("estimasi_aws")
# Jendela k_c terpanjang 18 slot termasuk origin. Target terdiri dari 6 slot berikut.
affected=pd.concat([fill.shift(k,fill_value=False) for k in range(-6,18)],axis=1).any(axis=1)
splits=_common.split_idx(df,years,"mean")
selected=[idx[~affected.iloc[idx].to_numpy()] for idx in splits]
summary=[]
for label,idx,keep in zip(["train","validation","test"],splits,selected):
    summary.append(dict(split=label,original=len(idx),origin_aws_fill=int(fill.iloc[idx].sum()),
                        removed=len(idx)-len(keep),remaining=len(keep)))
counts=pd.DataFrame(summary)
print(counts.to_string(index=False),flush=True)
counts.to_csv(OUT/"banten_filter.csv",index=False)

it,iv,ie=selected
core,clp,*_=groups(features)
assert (len(core),len(clp))==(18,9)

def fit(fs):
    model=lgbm().set_params(n_jobs=2)
    residual=df.y_mean-df.base_mean
    model.fit(df.iloc[it][fs],residual.iloc[it],eval_set=[(df.iloc[iv][fs],residual.iloc[iv])],
              eval_metric="l2",callbacks=[lgb.early_stopping(80,verbose=False)])
    return df.iloc[ie].base_mean.to_numpy()+model.predict(df.iloc[ie][fs])

y=df.iloc[ie].y_mean.to_numpy()
day=df.iloc[ie].ts_wib.dt.date.astype(str).to_numpy()
score=lambda p:float(r2_score(y,p))
base,with_clp=fit(core),fit(core+clp)
r=delta_r2(y,with_clp,base,day,record=False)
q=~affected.iloc[splits[2]].to_numpy()
with np.load(LAT/"pred_banten.npz") as z:
    assert np.allclose(z["y"][q],y)
    archived=delta_r2(y,z["core_0"][q],z["core_B"][q],day,record=False)
rows=[dict(method=name,**rr) for name,rr in [("archived_on_filtered_test",archived),("refit_filtered_all_splits",r)]]
pd.DataFrame(rows).to_csv(OUT/"banten_clp_filter.csv",index=False)
mdl=[]
for model in MODELS:
    folder="pohon" if model in TREES else "nn"
    scores=[score(np.load(RUNS/folder/f"pred_banten_{model}_s{seed}.npy")[q]) for seed in SEEDS]
    mdl.append(dict(model=model,mean_R2=np.mean(scores),n=len(y)))
scores=pd.DataFrame(mdl)
scores.to_csv(OUT/"banten_arsitektur_filter.csv",index=False)
print(pd.DataFrame(rows).to_string(index=False))
print(scores.to_string(index=False))
