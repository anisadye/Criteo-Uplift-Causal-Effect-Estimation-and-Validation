"""Synthetic Criteo-like data for testing Person B's code.
FOR TESTING ONLY. Never use these numbers in the final results."""
import numpy as np
import pandas as pd
from scipy.special import expit

COVS = [f"f{i}" for i in range(12)]


def make_randomized(n=100_000, seed=0, treat_share=0.85):
    """Randomized data: 12 correlated features, ~85% treated, low visit rate.
    The true effect varies with f3. Column _true_cate is the true effect for each
    user (probability scale). NEVER pass it to an estimator."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 1))
    X = 0.5 * z + rng.normal(size=(n, 12))
    df = pd.DataFrame(X, columns=COVS)
    T = rng.binomial(1, treat_share, size=n)
    base = -3.3 + 0.5 * df["f0"] + 0.4 * df["f1"] + 0.2 * df["f2"]
    tau = 0.25 + 0.15 * df["f3"]
    p0, p1 = expit(base), expit(base + tau)
    u = rng.uniform(size=n)
    y0, y1 = (u < p0).astype(int), (u < p1).astype(int)
    df["treatment"] = T
    df["visit"] = np.where(T == 1, y1, y0)
    df["_true_cate"] = p1 - p0
    return df


def make_confounded(df, seed=1, strength=0.5, conf_cols=("f0", "f1"),
                    e_lo=0.5, e_hi=0.97):
    """Importance subsampling (plan, section 2).
    Keep a treated user with prob proportional to e*(X)/e and a control user with
    prob proportional to (1-e*(X))/(1-e). Afterwards P(T=1 | X) = e*(X) and the
    covariate distribution is unchanged, so the true ATE is unchanged."""
    rng = np.random.default_rng(seed)
    e = df["treatment"].mean()
    s = strength * 0.5 * df[list(conf_cols)].sum(axis=1).values
    lo, hi = -10.0, 10.0                      # calibrate intercept so mean(e*) ~ e
    for _ in range(60):
        a = (lo + hi) / 2
        if expit(a + s).mean() > e:
            hi = a
        else:
            lo = a
    estar = np.clip(expit(a + s), e_lo, e_hi)
    T = df["treatment"].values
    ratio = np.where(T == 1, estar / e, (1 - estar) / (1 - e))
    k = 1.0 / ratio.max()
    keep = rng.uniform(size=len(df)) < k * ratio
    out = df.loc[keep].reset_index(drop=True)
    out.attrs["retention"] = float(keep.mean())
    return out


def true_ate(df):
    return float(df["_true_cate"].mean())