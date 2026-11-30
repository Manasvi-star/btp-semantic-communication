import numpy as np, pandas as pd
R = "phase2_results/"
rng = np.random.default_rng(0)
def load(m, ch):
    return pd.read_csv(R + f"{m}_{ch}_examples.csv", keep_default_na=False).sort_values(["snr_db"], kind="stable").reset_index(drop=True)
rows = []
for ch in ["awgn", "rayleigh"]:
    d = {m: load(m, ch) for m in ["deepsc", "ut", "ut_snr"]}
    assert (d["ut"].reference.values == d["ut_snr"].reference.values).all() and (d["ut"].snr_db.values == d["deepsc"].snr_db.values).all()
    for a, b in [("ut_snr", "ut"), ("deepsc", "ut"), ("deepsc", "ut_snr")]:
        for metric in ["bleu1", "meteor"]:
            da, db = d[a].copy(), d[b].copy()
            da["sid"] = da.groupby("snr_db").cumcount(); db["sid"] = db.groupby("snr_db").cumcount()
            assert (da.sid.values == db.sid.values).all()
            # one value per test sentence: its score difference averaged over the 7 SNRs
            diff = (da[metric].values - db[metric].values)
            diff = pd.Series(diff).groupby(da.sid.values).mean().values
            n = len(diff)
            boots = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(2000)])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
            rows.append(dict(channel=ch, comparison=f"{a} - {b}", metric=metric, mean_diff=diff.mean(), ci_low=lo, ci_high=hi,
                             p_boot=max(p, 1 / 2000), n=n))
out = pd.DataFrame(rows)
out.to_csv(R + "significance_paired_bootstrap.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(4).to_string(index=False))
