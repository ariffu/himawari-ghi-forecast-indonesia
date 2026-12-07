# Tahap 118 / w11b — banding jaringan saraf varian kausal F1/F2 (w11_nn.py) dengan prediksi naskah V6.10 (Manuskrip_versi6/protokol/hasil/nn).
# Per situs × model: ΔR² per seed (berpasangan, seed sama), rerata 5 seed, sebaran antar-seed naskah (acuan derau),
# ΔR² ensambel 5 seed dengan bootstrap blok harian (2000×, seed 11). Jambi: data varian kausal identik V6.10 -> tidak dilatih (Δ = 0).
# Pemakaian: python w11b_banding.py <DIR_PRED_VARIAN> [json] [situs,dipisah,koma]  (dipakai juga untuk ablasi tanpa meteo, w12)
import os, sys, json, numpy as np
from sklearn.metrics import r2_score
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
K = sys.argv[1]; JS = sys.argv[2] if len(sys.argv) > 2 else __file__[:-3] + ".json"
N = os.path.join(ROOT, "Manuskrip_versi6", "protokol", "hasil", "nn")
SITES = sys.argv[3].split(",") if len(sys.argv) > 3 else ["banten", "bengkulu", "jogja", "kalbar", "semarang"]; MOD = ["MLP", "LSTM", "Transformer", "LSTM_hybrid", "Transformer_hybrid"]; SEED = [42, 1, 2, 3, 4]
rng = np.random.default_rng(11); R = []
for s in SITES:
    yb = np.load(os.path.join(N, f"yb_{s}.npz"), allow_pickle=True); yk = np.load(os.path.join(K, f"yb_{s}.npz"), allow_pickle=True)
    y = yb["y"]; assert np.array_equal(y, yk["y"]) and np.array_equal(yb["b"], yk["b"]), s
    uh, inv = np.unique(yb["day"], return_inverse=True); idx = [np.flatnonzero(inv == k) for k in range(len(uh))]
    samp = [np.concatenate([idx[k] for k in rng.integers(0, len(uh), len(uh))]) for _ in range(2000)]
    for m in MOD:
        a = {sd: np.load(os.path.join(N, f"pred_{s}_{m}_s{sd}.npy")).astype(float) for sd in SEED}
        c = {sd: np.load(os.path.join(K, f"pred_{s}_{m}_s{sd}.npy")).astype(float) for sd in SEED}
        ra = np.array([r2_score(y, a[sd]) for sd in SEED]); rc = np.array([r2_score(y, c[sd]) for sd in SEED]); d = rc - ra
        ea, ec = np.mean([a[sd] for sd in SEED], 0), np.mean([c[sd] for sd in SEED], 0)
        bs = np.array([r2_score(y[q], ec[q]) - r2_score(y[q], ea[q]) for q in samp])
        R.append(dict(situs=s, model=m, R2_naskah_rerata=round(float(ra.mean()), 5), R2_kausal_rerata=round(float(rc.mean()), 5),
                      dR2_per_seed=[round(float(x), 5) for x in d], dR2_rerata=round(float(d.mean()), 5),
                      sd_antar_seed_naskah=round(float(ra.std(ddof=1)), 5),
                      dR2_ensambel=round(float(r2_score(y, ec) - r2_score(y, ea)), 5), dR2_ensambel_CI95=[round(float(x), 5) for x in np.percentile(bs, [2.5, 97.5])]))
        print(json.dumps(R[-1], ensure_ascii=False), flush=True)
dm = np.array([r["dR2_rerata"] for r in R]); de = np.array([r["dR2_ensambel"] for r in R])
RING = dict(n=len(R), dR2_rerata_min=float(dm.min()), dR2_rerata_maks=float(dm.max()), dR2_rerata_median=float(np.median(dm)),
            dR2_ensambel_min=float(de.min()), dR2_ensambel_maks=float(de.max()), n_dR2_ensambel_negatif=int((de < 0).sum()),
            n_CI_ensambel_memuat_nol=int(sum(r["dR2_ensambel_CI95"][0] <= 0 <= r["dR2_ensambel_CI95"][1] for r in R)),
            n_abs_dR2_rerata_lebih_kecil_dari_sd_seed=int(sum(abs(r["dR2_rerata"]) < r["sd_antar_seed_naskah"] for r in R)))
print("RINGKAS", json.dumps(RING)); json.dump(dict(ringkas=RING, rinci=R), open(JS, "w", encoding="utf-8"), indent=1, ensure_ascii=False); print("SELESAI")
