"""Randomization checks: sample ratio mismatch (SRM) and covariate balance."""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt


def srm_test(df, expected_share, treat="treatment"):
    """Chi-square test of treated/control counts against the expected treated share.
    expected_share = the documented Criteo treatment share. Flag if p < 0.001."""
    n1 = int((df[treat] == 1).sum())
    n0 = int((df[treat] == 0).sum())
    n = n1 + n0
    chi2, p = stats.chisquare([n1, n0], [n * expected_share, n * (1 - expected_share)])
    return {"n_treated": n1, "n_control": n0, "observed_share": n1 / n,
            "expected_share": expected_share, "chi2": float(chi2),
            "p_value": float(p), "srm_flag": bool(p < 0.001)}


def standardized_mean_differences(df, covs, treat="treatment"):
    """SMD = (mean treated - mean control) / pooled SD. |SMD| < 0.1 is good balance."""
    a, b = df[df[treat] == 1], df[df[treat] == 0]
    rows = []
    for c in covs:
        sd = np.sqrt((a[c].var() + b[c].var()) / 2)
        rows.append((c, (a[c].mean() - b[c].mean()) / sd))
    return pd.DataFrame(rows, columns=["covariate", "smd"])


def smd_between(df_a, df_b, covs):
    """SMD between two samples (e.g. S1 vs S2) to confirm the covariate
    distribution was preserved by the subsampling."""
    rows = []
    for c in covs:
        sd = np.sqrt((df_a[c].var() + df_b[c].var()) / 2)
        rows.append((c, (df_a[c].mean() - df_b[c].mean()) / sd))
    return pd.DataFrame(rows, columns=["covariate", "smd"])


def balance_plot(smd_df, path, title="Covariate balance (SMD)"):
    fig, ax = plt.subplots(figsize=(6, 5))
    d = smd_df.iloc[::-1]
    ax.scatter(d["smd"], d["covariate"], color="#1F3864")
    for x in (-0.1, 0, 0.1):
        ax.axvline(x, color="grey" if x else "black", ls="--" if x else "-", lw=1)
    ax.set_xlabel("Standardized mean difference")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)