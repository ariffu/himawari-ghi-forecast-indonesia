# -*- coding: utf-8 -*-
"""Tahap 114 a8 (v0.2.0): ringkasan walk-forward enam stasiun untuk Tabel S12 dan Sect. 3.1–3.2 naskah v6a.

Membaca a6a7_batas/a6_walkforward_6situs_<situs>.csv dan a6a7_batas/a7_walkforward_arsitektur_<situs>.csv, lalu menulis
  a6a7_batas/hasil_30_fold.csv  satu baris per stasiun x fold: skor a6, spread tiga arsitektur a7 dan dR2(CLP) - spread
  a6a7_batas/tabel_S12.csv      kolom Tabel S12; R² tahun uji = rerata lima seed LightGBM protokol utama (metrik_pohon.csv)
dan mencetak angka yang dikutip di Sect. 3.1–3.2. Format angka mengikuti generator v6 (Manuskrip_versi6/analisis/v6_04_isi_tabel.py):
rerata ± SD (ddof = 1), rentang min–maks, ΔR² bertanda empat desimal. Spread = R² tertinggi − terendah dari LightGBM, CatBoost
dan LSTM pada fold yang sama (satu seed). Tidak melatih model. Jalankan: pwsh -File jalankan.ps1 a8
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "a6a7_batas")
ROOT = os.path.dirname(os.path.dirname(HERE))
SITES = ["banten", "bengkulu", "jambi", "jogja", "kalbar", "semarang"]
LAB = {"banten": "Banten", "bengkulu": "Bengkulu", "jambi": "Jambi", "jogja": "Yogyakarta",
       "kalbar": "West Kalimantan", "semarang": "Central Java"}
M3 = ["LightGBM", "CatBoost", "LSTM"]
sg = lambda x: f"{x:+.4f}"

W6 = pd.concat([pd.read_csv(os.path.join(DIR, f"a6_walkforward_6situs_{s}.csv")) for s in SITES], ignore_index=True)
W7 = pd.concat([pd.read_csv(os.path.join(DIR, f"a7_walkforward_arsitektur_{s}.csv")) for s in SITES], ignore_index=True)
assert len(W6) == 30 and (W6.groupby("site").size() == 5).all()
assert len(W7) == 90 and not W7.duplicated(["site", "fold", "model"]).any()
P7 = W7.pivot_table(index=["site", "fold"], columns="model", values="R2")
P7["spread"] = P7[M3].max(axis=1) - P7[M3].min(axis=1)
P7["lowest"] = P7[M3].idxmin(axis=1)
H = W6.set_index(["site", "fold"]).join(P7[["spread", "lowest"]]).reset_index()
H["difference"] = H.dR2_CLP - H.spread
H.to_csv(os.path.join(DIR, "hasil_30_fold.csv"), index=False)

MP = pd.read_csv(os.path.join(ROOT, "Manuskrip_versi6", "protokol", "hasil", "pohon", "metrik_pohon.csv"))
TEST = MP[MP.model == "LightGBM"].groupby("site").R2.mean()
assert (MP[MP.model == "LightGBM"].groupby("site").size() == 5).all()

rows = []
for s in SITES:
    x = H[H.site == s]
    rows.append({"Station": LAB[s],
                 "Fold R², mean ± SD": f"{x.R2.mean():.3f} ± {x.R2.std(ddof=1):.3f}",
                 "Fold R², range": f"{x.R2.min():.3f}–{x.R2.max():.3f}",
                 "Test-year R², LightGBM": f"{TEST[s]:.3f}",
                 "Smart persistence R², fold range": f"{x.R2_SP.min():.3f}–{x.R2_SP.max():.3f}",
                 "ΔR²(CLP), mean": sg(x.dR2_CLP.mean()),
                 "ΔR²(CLP), range": f"{sg(x.dR2_CLP.min())} to {sg(x.dR2_CLP.max())}",
                 "Folds with ΔR²(CLP) > 0": f"{int((x.dR2_CLP > 0).sum())} of 5",
                 "Spread of three architectures, mean (range)": f"{x.spread.mean():.3f} ({x.spread.min():.3f}–{x.spread.max():.3f})",
                 "Folds with LSTM least accurate": f"{int((x.lowest == 'LSTM').sum())} of 5"})
T = pd.DataFrame(rows)
T.to_csv(os.path.join(DIR, "tabel_S12.csv"), index=False, encoding="utf-8")
print(T.to_string(index=False))

gm, gs = H.groupby("site").R2.mean(), H.groupby("site").R2.std(ddof=1)
gt = H.dR2_CLP > H.spread
print()
print(f"Sect. 3.1: rerata R² {gm.min():.3f}–{gm.max():.3f}; SD {gs.min():.3f}–{gs.max():.3f}; "
      f"R² tahun uji {TEST.min():.3f}–{TEST.max():.3f}")
print(f"Sect. 3.1: spread tiga arsitektur {H.spread.min():.3f}–{H.spread.max():.3f}, median {H.spread.median():.3f}; "
      f"LSTM terendah {int((H.lowest == 'LSTM').sum())}/{len(H)}")
print("Rerata spread per fold:", {int(k): round(float(v), 4) for k, v in H.groupby("fold").spread.mean().items()})
print(f"Sect. 3.2: ΔR²(CLP) {sg(H.dR2_CLP.min())} sampai {sg(H.dR2_CLP.max())}; positif {int((H.dR2_CLP > 0).sum())}/{len(H)}; "
      f"melampaui spread {int(gt.sum())}/{len(H)}")
print("Pengecualian (ΔR²(CLP) <= spread):")
print(H.loc[~gt, ["site", "fold", "dR2_CLP", "spread", "difference"]].to_string(index=False))
mx = H.loc[H.groupby("site").spread.idxmax(), ["site", "fold", "spread"]]
print("Fold dengan spread terbesar per stasiun:")
print(mx.to_string(index=False))
