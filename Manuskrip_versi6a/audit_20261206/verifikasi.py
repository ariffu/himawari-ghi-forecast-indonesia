"""Audit naskah v6a. Jalankan dengan python -X utf8 -B verifikasi.py."""
from pathlib import Path
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
WORK = OUT.parents[1]
V6 = WORK.parents[2] / "solardata_new_v2" / "Manuskrip_versi6"
DATA = Path.home() / "Documents" / "Balai_data_v6_10"
LAT = WORK / "outputs" / "v6a_latensi"
RUNS = V6 / "protokol" / "hasil"
SITES = dict(banten="Banten", bengkulu="Bengkulu", jambi="Jambi",
             jogja="Yogyakarta", kalbar="West Kalimantan", semarang="Central Java")
TREES = ["LightGBM", "CatBoost", "XGBoost"]
MODELS = TREES + ["MLP", "LSTM", "Transformer", "LSTM_hybrid", "Transformer_hybrid"]
SEEDS = [42, 1, 2, 3, 4]
os.environ.update(FEATSET="P2F", CLEARSKY="IP", DATA_DIR=str(DATA / "00_data"),
                  CLEARSKY_DIR=str(DATA / "clearsky"), CLP_EKSTRA_DIR=str(DATA / "clp_ekstra"))
M = (WORK / "MANUSKRIP_v6a.md").read_text(encoding="utf-8").replace("==", "")
E = (WORK / "ESM_v6a.md").read_text(encoding="utf-8").replace("==", "")


def run_data():
    """Susun ulang target per timestamp. Skor lima seed terpisah sebelum dirata-rata."""
    metric_rows, effects, splits, cp_rows, fold_edges = [], [], [], [], []
    ref = pd.read_csv(RUNS / "daftar_periksa" / "metrik_per_seed.csv").set_index(["site","model","seed"])
    effect_names = {"dCLP": ("T1+CLP","T1"), "dAWS": ("T1+AWS","T1"),
                    "dSYNOP": ("T1+SYNcloud","T1"), "dAWS|CLP": ("T1+CLP+AWS","T1+CLP"),
                    "dSYNOP|CLP": ("T1+CLP+SYNcloud","T1+CLP")}
    for site in SITES:
        raw = pd.read_parquet(DATA/"00_data"/f"{site}_full.parquet",
                              columns=["ts_wib","ghi_wm2","solar_elev_deg","kt"]).set_index("ts_wib").sort_index()
        cs = pd.read_parquet(DATA/"clearsky"/f"{site}_ineichen.parquet").set_index("ts_wib").ghi_cs
        assert raw.index.is_unique and raw.index.equals(cs.index)
        assert (raw.index.to_series().diff().dropna()==pd.Timedelta(minutes=10)).all()
        ghi = raw.ghi_wm2.astype(float)
        def future(x):
            return np.column_stack([x.reindex(raw.index + pd.Timedelta(minutes=10*i)) for i in range(1,7)])
        ygrid, cleargrid = future(ghi), future(cs)
        kc = (ghi/cs).where(raw.kt.notna() & (cs>0)).clip(0,2)
        mask = (np.isfinite(ygrid).all(axis=1) & np.isfinite(cleargrid).all(axis=1)
                & kc.notna().to_numpy() & (raw.solar_elev_deg.astype(float)>5).to_numpy())
        years = raw.index.year
        train, valid, test = [raw.index[mask & m] for m in
                              [(years>=2022)&(years<=2023),years==2024,years==2025]]
        h = pd.Timedelta(minutes=70)
        assert train.max()+h <= valid.min() and valid.max()+h <= test.min()
        splits.append(dict(site=site,n_train=len(train),n_val=len(valid),n_test=len(test),
                           train_end=train.max(),val_start=valid.min(),val_end=valid.max(),test_start=test.min()))
        all_times = raw.index[mask]
        blocks = pd.qcut(np.arange(len(all_times)),6,labels=False)
        for fold in range(1,6):
            previous = all_times[blocks<fold]
            following = all_times[blocks==fold]
            cut = round(0.75*len(previous))
            # Akhir target eksklusif t+70, penerbitan prakiraan pada t+10.
            fold_edges.append(dict(site=site,fold=fold,
                n_cross_test=int(sum(previous+h>following[0]+pd.Timedelta(minutes=10))),
                n_cross_val=int(sum(previous[:cut]+h>previous[cut]+pd.Timedelta(minutes=10))),
                test_start=following[0],train_end=previous[-1]))
        idx = mask & (years==2025)
        y, base = ygrid[idx].mean(axis=1), kc[idx].to_numpy()*cleargrid[idx].mean(axis=1)
        days = test.strftime("%Y-%m-%d").to_numpy()
        with np.load(RUNS/"nn"/f"yb_{site}.npz",allow_pickle=True) as z:
            np.testing.assert_allclose(y,z["y"],rtol=0,atol=1e-8)
            np.testing.assert_allclose(base,z["b"],rtol=0,atol=1e-8)
            assert np.array_equal(days,z["day"].astype(str))
        sst = ((y-y.mean())**2).sum()
        sp_rmse = np.sqrt(np.mean((base-y)**2))
        for model in MODELS:
            for seed in SEEDS:
                folder = "pohon" if model in TREES else "nn"
                pred = np.load(RUNS/folder/f"pred_{site}_{model}_s{seed}.npy").astype(float)
                assert pred.shape==y.shape and np.isfinite(pred).all()
                err = pred-y
                rmse = np.sqrt(np.mean(err**2))
                values = dict(R2=1-np.sum(err**2)/sst, RMSE=rmse, MAE=np.abs(err).mean(),
                              bias=err.mean(),skill=1-rmse/sp_rmse,
                              R2_res=1-np.sum(err**2)/np.sum(((y-base)-(y-base).mean())**2))
                row = ref.loc[(site,model,seed)]
                for k,val in values.items():
                    assert abs(row[k]-val)<(1e-6 if k in ["R2","skill","R2_res"] else 1e-4),(site,model,seed,k,row[k],val)
                metric_rows.append(dict(site=site,model=model,seed=seed,**values))
        target = pd.Series(ygrid[mask].mean(axis=1),index=all_times)
        persistence = pd.Series(kc[mask].to_numpy()*cleargrid[mask].mean(axis=1),index=all_times)
        climate = target.loc[train].groupby(train.hour).mean()
        cv = climate.reindex(valid.hour).to_numpy()
        ct = climate.reindex(test.hour).to_numpy()
        fallback = np.nanmean(cv)
        cv,ct = np.nan_to_num(cv,nan=fallback),np.nan_to_num(ct,nan=fallback)
        yv = target.loc[valid].to_numpy()
        bv = persistence.loc[valid].to_numpy()
        weight = min(np.linspace(0,1,101),key=lambda a:np.mean((a*cv+(1-a)*bv-yv)**2))
        denominator = np.sqrt(np.mean((weight*ct+(1-weight)*base-y)**2))
        cb_rmse = np.mean([r["RMSE"] for r in metric_rows if r["site"]==site and r["model"]=="CatBoost"])
        cp_rows.append(dict(site=site,weight=weight,RMSE_CatBoost=cb_rmse,RMSE_CP=denominator,
                            skill_full_precision=1-cb_rmse/denominator,
                            skill_from_rounded_RMSE=1-cb_rmse/round(denominator,1)))
        # Bootstrap berpasangan dengan 2.000 sampel hari yang sama untuk setiap model.
        _, pos = np.unique(days,return_inverse=True)
        nd = pos.max()+1
        rng = np.random.default_rng(11)
        counts = np.array([np.bincount(rng.integers(0,nd,nd),minlength=nd) for _ in range(2000)])
        daily = lambda x: np.bincount(pos,x,minlength=nd)
        bs_sst = counts@daily(y**2) - (counts@daily(y))**2/(counts@daily(np.ones(len(y))))
        for model,archive,source in [
            ("LightGBM",V6/"pipeline/27_block_bootstrap"/f"preds_replication_{site}.npz",
             V6/"pipeline/27_block_bootstrap/replication_ablation_block.csv"),
            ("CatBoost",V6/"hasil"/f"preds_ablasi_cb_{site}.npz",V6/"hasil/ablasi_catboost_residual.csv")]:
            refs = pd.read_csv(source).set_index(["site","effect"])
            with np.load(archive,allow_pickle=True) as a:
                assert np.allclose(a["y"],y) and np.array_equal(a["day"].astype(str),days)
                for label,(new,old) in effect_names.items():
                    delta = (a[old].astype(float)-y)**2 - (a[new].astype(float)-y)**2
                    point = delta.sum()/sst
                    lo,hi = np.percentile((counts@daily(delta))/bs_sst,[2.5,97.5])
                    row = refs.loc[(site,label)]
                    np.testing.assert_allclose([point,lo,hi],row[["dR2","blk_lo","blk_hi"]].astype(float),atol=1e-7,rtol=0)
                    effects.append(dict(site=site,model=model,seed=42,comparison=label,dR2=point,lo=lo,hi=hi))
    for fn,rows in [("skor_240",metric_rows),("ablasi_60",effects),("split",splits),
                    ("skill_cp",cp_rows),("batas_fold",fold_edges)]:
        pd.DataFrame(rows).to_csv(OUT/(fn+".csv"),index=False)


def check_tables():
    """Bandingkan sel menggunakan pembangkit asli hanya sampai sebelum tahap tulis."""
    f = V6/"analisis/v6_04_isi_tabel.py"
    env = {"__file__":str(f),"__name__":"__main__"}
    src,marker,_ = f.read_text(encoding="utf-8").partition("# ================= tulis =================")
    assert marker
    exec(compile(src,str(f),"exec"),env)
    ledger = []
    def add(block,row,col,observed,expected):
        ledger.append(dict(block=block,row=row,column=col,manuscript=observed,source=expected,
                           match=observed==expected))
    def cells(line):
        return [x.strip() for x in line.strip().strip("|").split("|")]
    all_text = M+"\n"+E
    for k,expected in env["T"].items():
        if k=="TABEL4":  # removed in v6, data in S9
            continue
        pat = rf"<!-- {k}:MULAI -->\n(.*?)\n<!-- {k}:SELESAI -->"
        actual = re.search(pat,all_text,re.S)[1]
        exp_rows,act_rows = expected.splitlines(),actual.splitlines()
        for num,(a,b) in enumerate(zip(act_rows,exp_rows,strict=True),1):
            if not a.startswith("|") or a.startswith("|--"):continue
            aa,bb=cells(a),cells(b)
            if k=="ESM_ROBUST":bb=bb[:-1]  # obsolete latency column removed; S15 replaces it
            for col,(av,bv) in enumerate(zip(aa,bb,strict=True),1):add(k,num,col,av,bv)
    f=LAT/"a02_ringkas.py"
    src,marker,_=f.read_text(encoding="utf-8").partition('open(O+"/tabel_v6a.md.txt","w"')
    assert marker
    env={"__file__":str(f)}
    exec(compile(src,str(f),"exec"),env)
    blocknames=["S15a","S15b","S16a","S16b","S16c","S16d","S16e","S16f"]
    blocks=re.split(r"\n\*\*[^*\n]+\*\*\n","\n".join(env["out"]))[1:]
    assert len(blocks)==len(blocknames)
    station_pattern=r"^\| ("+"|".join(SITES.values())+r") \|"
    def rows(section):
        return [cells(x) for x in section.splitlines() if re.match(station_pattern,x)]
    sleep_tables = rows(E.split("**Table S15**")[1].split("**Table S15c**")[0])
    strata_tables = rows(E.split("**Table S16**")[1])
    for i,(block,expected) in enumerate(zip(blocknames,blocks,strict=True)):
        actual = sleep_tables[i*30:(i+1)*30] if i<2 else strata_tables[(i-2)*6:(i-1)*6]
        for j,(a,b) in enumerate(zip(actual,rows(expected),strict=True),1):
            for col,(av,bv) in enumerate(zip(a,b,strict=True),1):add(block,j,col,av,bv)
    wind=pd.read_csv(LAT/"uji_arah.csv").set_index(["site","a","b"])
    seeds=pd.read_csv(LAT/"ulang/b03_lima_seed.csv")
    penalties=pd.read_csv(LAT/"penalti_strata.csv")
    fmt=lambda x,n:f"{x:+.{n}f}".replace("-","−")
    def interval(row,fields,precision):
        d,lo,hi=[fmt(row[k],precision) for k in fields]
        return f"{d} [{lo}, {hi}]"
    wrows=rows(E.split("**Table S14b**")[1].split("## S15")[0])
    srows=rows(E.split("**Table S15c**")[1].split("## S16")[0])
    for j,(site,label) in enumerate(SITES.items()):
        for col,(a,b) in enumerate([("AWS_asis","base"),("AWS_nodir","base"),("AWS_dirsynop","base"),("full_synop","full_asis")],1):
            assert wrows[j][0]==label
            add("S14b",label,col,wrows[j][col],interval(wind.loc[(site,a,b)],["d","lo","hi"],4))
        assert srows[j][0]==label
        for col,(lag,setting) in enumerate([(10,"core"),(10,"full"),(60,"core"),(60,"full"),(10,"core"),(10,"full")],1):
            sample=seeds[(seeds.site==site)&(seeds.d==lag)&(seeds["set"]==setting)]
            assert sorted(sample.seed)==sorted(SEEDS)
            contrast=sample.kontras
            value=(f"{sample.L.mean():.1f} ({sample.L.std():.1f})" if col<=4 else
                   f"{contrast.mean():.0f} [{contrast.min():.0f}, {contrast.max():.0f}]".replace("-","−"))
            add("S15c",label,col,srows[j][col],value)
        assert strata_tables[36+j][0]==label
        for col,setting in enumerate(["core","full"],1):
            q=penalties[(penalties.site==site)&(penalties["set"]==setting)&(penalties.d==60)&
                        (penalties.strat=="kc_std60")&(penalties.cls=="2-0")].squeeze()
            add("S16g",label,col,strata_tables[36+j][col],interval(q,["pen","plo","phi"],0))
    result=pd.DataFrame(ledger)
    result.to_csv(OUT/"jejak_sel.csv",index=False,encoding="utf-8-sig")
    print("Table checks",len(result),"\n",result[~result.match].to_string(index=False))


if __name__=="__main__":
    warnings.filterwarnings("ignore",category=pd.errors.PerformanceWarning)
    run_data()
    check_tables()
