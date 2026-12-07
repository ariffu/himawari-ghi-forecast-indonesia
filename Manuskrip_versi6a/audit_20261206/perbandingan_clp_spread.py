"""Bootstrap hari berpasangan untuk manfaat CLP dikurangi spread delapan arsitektur."""
import numpy as np
import pandas as pd

from verifikasi import MODELS, OUT, RUNS, SEEDS, SITES, TREES, V6


def compare(site, reference):
    with np.load(RUNS / "nn" / f"yb_{site}.npz", allow_pickle=True) as observations:
        y = observations["y"].astype(float)
        days, inv = np.unique(observations["day"].astype(str), return_inverse=True)
    daily = lambda values: np.bincount(inv, weights=values, minlength=len(days))
    sse = []
    for model in MODELS:
        folder = RUNS / ("pohon" if model in TREES else "nn")
        per_seed = []
        for seed in SEEDS:
            pred = np.load(folder / f"pred_{site}_{model}_s{seed}.npy").astype(float)
            per_seed.append(daily((y - pred) ** 2))
        sse.append(np.mean(per_seed, axis=0))
    with np.load(V6 / "pipeline/27_block_bootstrap" / f"preds_replication_{site}.npz", allow_pickle=True) as z:
        np.testing.assert_allclose(z["y"], y, rtol=0, atol=1e-8)
        assert np.array_equal(z["day"].astype(str), days[inv])
        reduction = daily((y - z["T1"]) ** 2 - (y - z["T1+CLP"]) ** 2)
    assert len(days) == 365
    rng = np.random.default_rng(11)
    draws = np.array([np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days))
                      for _ in range(2000)])
    weights = np.vstack([np.ones(len(days)), draws])
    sst = weights @ daily(y**2) - (weights @ daily(y))**2 / (weights @ daily(np.ones_like(y)))
    gain = weights @ reduction / sst
    spread = np.ptp(weights @ np.asarray(sse).T, axis=1) / sst
    delta = gain - spread
    gain_lo, gain_hi = np.quantile(gain[1:], [0.025, 0.975])
    np.testing.assert_allclose([gain[0], gain_lo, gain_hi], reference.loc[site, ["dR2","lo","hi"]],
                               atol=1e-7, rtol=0)
    lo, hi = np.quantile(delta[1:], [0.025, 0.975])
    return dict(site=site, gain=gain[0], spread=spread[0], gain_lo=gain_lo, delta=delta[0], lo=lo, hi=hi)


if __name__ == "__main__":
    ref = pd.read_csv(OUT / "ablasi_60.csv").query("model=='LightGBM' and comparison=='dCLP'").set_index("site")
    results = pd.DataFrame([compare(site, ref[["dR2","lo","hi"]]) for site in SITES])
    results.to_csv(OUT / "perbandingan_clp_spread.csv", index=False)
    print(results.round(6).to_string(index=False))
