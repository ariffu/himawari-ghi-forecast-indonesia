# -*- coding: utf-8 -*-
"""Tahap 114 a7: walk-forward multi-arsitektur di keenam stasiun, dengan batas target (v0.2.0, naskah v6a Sect. S12).

Tujuan: menguji apakah konvergensi arsitektur (spread R² kecil) bertahan lintas periode, bukan hanya pada tahun uji 2025.
Blok dan fold identik a6/a1: data siang (elevasi > 5 deg, target rata-rata jam valid), enam blok kronologis berukuran sama,
fold k memprediksi blok k dari semua blok sebelumnya (k = 1..5).
Di dalam tiap fold, kumpulan latih (blok < k) dibagi kronologis: 75% pertama = latih, 25% terakhir = validasi untuk early stopping
(protokol utama memakai validasi 2024; di walk-forward validasi harus berada sebelum blok uji). Normalisasi dan imputasi median
dari bagian latih saja.
Batas target (2026-12-06): origin di bagian latih atau validasi dipakai hanya bila target jamnya (berakhir t + 70 menit) sudah
lengkap saat prakiraan pertama bagian berikutnya terbit (origin pertama bagian itu + 10 menit). Versi 2026-11-19 (naskah v6,
tidak dirilis) belum memuat aturan ini. Sumber dan penggantian teks: asal_a6a7.json.
Model dan hiperparameter identik protokol/ (Tabel S3), seed 42, target residual smart persistence:
  LightGBM: 2500 pohon, lr 0,03, 63 daun, early stopping 200          (protokol/02_rerun_pohon.py)
  CatBoost: 2500 iterasi, lr 0,03, kedalaman 6, ES 200, use_best_model   (protokol/02_rerun_pohon.py)
  LSTM    : 2 lapis x 96, jendela 12 x 14 kanal, Adam 7e-4, batch 256, ReduceLROnPlateau, ES patience 10, maks 100 epoch
            (protokol/01_rerun_jaringan_saraf.py; arsitektur dan pelatihan disalin apa adanya)
Angka naskah v6a: satu proses per stasiun, --threads 2, --tag <situs>.
Keluaran: a6a7_batas/a7_walkforward_arsitektur[_<tag>].csv (satu baris per stasiun x fold x model; bisa dilanjutkan bila terputus).
Jalankan: pwsh -File jalankan.ps1 a7 --situs banten --threads 2 --tag banten
"""
import os, sys, time, argparse, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import r2_score, mean_squared_error

_V = r"C:\Users\ariff\Documents\Balai_data_v6_10"
assert os.environ.get("FEATSET") == "P2F"
for _k, _d in (("DATA_DIR", "00_data"), ("CLEARSKY_DIR", "clearsky"), ("CLP_EKSTRA_DIR", "clp_ekstra")):
    assert os.path.normcase(os.environ.get(_k, "")) == os.path.normcase(os.path.join(_V, _d)), _k
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _common import prepare, SITES
import _common as _c
import lightgbm as lgbm
from catboost import CatBoostRegressor

ap = argparse.ArgumentParser(); ap.add_argument("--situs", nargs="+", default=SITES); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--tag", default="", help="akhiran berkas keluaran bila dua proses berjalan paralel (digabung sesudahnya)")
A = ap.parse_args(); torch.set_num_threads(A.threads); t0 = time.time(); SEED = 42
os.makedirs(os.path.join(HERE, "a6a7_batas"), exist_ok=True)
OUT = os.path.join(HERE, "a6a7_batas", f"a7_walkforward_arsitektur{('_' + A.tag) if A.tag else ''}.csv")
def log(*a): print(*a, flush=True)

# ---- LSTM: identik protokol/01_rerun_jaringan_saraf.py ----
CH = ["ghi_wm2", "dhi_wm2", "dni_wm2", "kt", "clp_cot", "clp_cth_km", "clp_ctt_k", "clp_cer_um",
      "aws_temp_c", "aws_rh_pct", "aws_pressure_hpa", "aws_wind_speed_ms", "aws_rain_mm", "solar_elev_deg"]; L = 12
P = dict(lr=7e-4, batch=256, maks_epoch=100, patience=10, min_delta=1e-5, lr_faktor=0.5, lr_patience=2, lr_min=1e-5, clip=1.0)
class LSTMN(nn.Module):
    def __init__(s, c, h=96): super().__init__(); s.l = nn.LSTM(c, h, 2, batch_first=True, dropout=0.1); s.h = nn.Sequential(nn.Linear(h, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x): o, _ = s.l(x); return s.h(o[:, -1]).squeeze(-1)
def prediksi(net, x):
    with torch.no_grad(): return np.concatenate([net(x[i:i + 4096]).numpy() for i in range(0, len(x), 4096)])
def latih(net, xtr, ytr, xva, yva):
    opt = torch.optim.Adam(net.parameters(), lr=P["lr"]); lf = nn.MSELoss()
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=P["lr_faktor"], patience=P["lr_patience"], min_lr=P["lr_min"])
    Y = torch.tensor(ytr, dtype=torch.float32); best, state, bad, eb, ep = np.inf, None, 0, 0, 0
    for ep in range(1, P["maks_epoch"] + 1):
        net.train(); perm = torch.randperm(len(Y))
        for i in range(0, len(Y), P["batch"]):
            j = perm[i:i + P["batch"]]; opt.zero_grad(); lf(net(xtr[j]), Y[j]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), P["clip"]); opt.step()
        net.eval(); v = float(np.mean((prediksi(net, xva) - yva) ** 2)); sch.step(v)
        if v < best - P["min_delta"]: best, state, bad, eb = v, {k: t.clone() for k, t in net.state_dict().items()}, 0, ep
        else:
            bad += 1
            if bad >= P["patience"]: break
    net.load_state_dict(state); net.eval(); return net, eb, ep

done = set()
if os.path.exists(OUT): M0 = pd.read_csv(OUT); done = set(zip(M0.site, M0.fold, M0.model))
for site in A.situs:
    if all((site, k, m) in done for k in range(1, 6) for m in ("LightGBM", "CatBoost", "LSTM")): log(f"{site}: semua sudah selesai"); continue
    df, feats, yr = prepare(site); assert len(feats) == 44 and _c.FEATSET == "P2F"
    m = ((df["solar_elev_deg"] > 5) & df["y_mean"].notna() & df["base_mean"].notna() & df["valid_mean"]).to_numpy()
    idx = np.where(m)[0]; blk = pd.qcut(np.arange(len(idx)), 6, labels=False)
    y = df["y_mean"].to_numpy(); b = df["base_mean"].to_numpy(); X = df[feats]
    Xw = df[CH].to_numpy(float); n = len(df); W = np.full((n, L, len(CH)), np.nan, dtype=np.float32); ar = np.arange(n)
    for t in range(L):
        k_ = L - 1 - t; W[:, t, :] = np.where((ar >= k_)[:, None], np.roll(Xw, k_, axis=0), np.nan)
    log(f"\n===== {site}: {len(idx)} origin siang ({time.time() - t0:.0f}s)")
    for k in range(1, 6):
        pool, te = idx[blk < k], idx[blk == k]; ncut = int(round(0.75 * len(pool))); tr, va = pool[:ncut], pool[ncut:]
        timestamps = df.ts_wib.to_numpy()
        def eligible(indices, next_indices):
            selected = indices[timestamps[indices] + np.timedelta64(70, "m") <= timestamps[next_indices[0]] + np.timedelta64(10, "m")]
            assert timestamps[selected[-1]] + np.timedelta64(70, "m") <= timestamps[next_indices[0]] + np.timedelta64(10, "m")
            return selected
        tr = eligible(tr, va)
        va = eligible(va, te)
        yt, bt = y[te], b[te]; rtr, rva = y[tr] - b[tr], y[va] - b[va]; r2sp = r2_score(yt, bt)
        rows = []
        if (site, k, "LightGBM") not in done or (site, k, "CatBoost") not in done:
            med = X.iloc[tr].median().fillna(0.0); Xtr, Xva, Xte = X.iloc[tr].fillna(med), X.iloc[va].fillna(med), X.iloc[te].fillna(med)
        for nama in ("LightGBM", "CatBoost", "LSTM"):
            if (site, k, nama) in done: continue
            t1 = time.time()
            if nama == "LightGBM":
                mdl = lgbm.LGBMRegressor(n_estimators=2500, learning_rate=0.03, num_leaves=63, verbose=-1, random_state=SEED, n_jobs=A.threads)
                mdl.fit(Xtr, rtr, eval_set=[(Xva, rva)], callbacks=[lgbm.early_stopping(200, verbose=False)]); p = bt + mdl.predict(Xte); it = int(mdl.best_iteration_)
            elif nama == "CatBoost":
                mdl = CatBoostRegressor(iterations=2500, learning_rate=0.03, depth=6, loss_function="RMSE", verbose=0, random_seed=SEED,
                                        thread_count=A.threads, allow_writing_files=False)
                mdl.fit(Xtr, rtr, eval_set=(Xva, rva), early_stopping_rounds=200, use_best_model=True); p = bt + mdl.predict(Xte); it = int(mdl.tree_count_)
            else:
                trd = df.iloc[tr]; medC = trd[CH].median().fillna(0.0); muC = trd[CH].fillna(medC).mean().to_numpy(); sdC = trd[CH].fillna(medC).std().replace(0, 1).fillna(1).to_numpy()
                medw = np.nan_to_num(np.nanmedian(W[tr].reshape(-1, len(CH)), axis=0), nan=0.0)
                def ps(ind):
                    Aw = W[ind].copy(); mm = np.isnan(Aw); Aw[mm] = np.take(medw, np.where(mm)[2]); return torch.tensor(((Aw - muC) / sdC).astype(np.float32))
                mu_r, sd_r = rtr.mean(), rtr.std()
                torch.manual_seed(SEED); np.random.seed(SEED); net = LSTMN(len(CH))
                net, eb, el = latih(net, ps(tr), ((rtr - mu_r) / sd_r).astype(np.float32), ps(va), ((rva - mu_r) / sd_r).astype(np.float32))
                p = bt + mu_r + sd_r * prediksi(net, ps(te)); it = eb
            row = dict(site=site, fold=k, model=nama, n_train=len(tr), n_val=len(va), n_test=len(te), R2=round(r2_score(yt, p), 4),
                       RMSE=round(float(np.sqrt(mean_squared_error(yt, p))), 1), R2_SP=round(r2_score(yt, bt), 4), iterasi=it, detik=round(time.time() - t1, 1))
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            log(f"  {site:9s} fold {k} {nama:9s} R² {row['R2']:.4f}  (iter {it}; {row['detik']:.0f}s; total {time.time() - t0:.0f}s)")
    del W
log(f"SELESAI {time.time() - t0:.0f}s")
