"""Classical estimators and diagnostics (Person B).
Every estimator returns ONE row (dict) matching the shared results schema:
scenario, method, estimand, estimate, ci_low, ci_high, ci_method, runtime_sec, notes
NEVER include the 'exposure' column in covs (it is post-treatment)."""
import time
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

Z95 = 1.959964
TREAT, OUTCOME = "treatment", "visit"


def _row(scenario, method, est, se, ci_method, t0, notes=""):
    return {"scenario": scenario, "method": method, "estimand": "ATE",
            "estimate": float(est), "ci_low": float(est - Z95 * se),
            "ci_high": float(est + Z95 * se), "ci_method": ci_method,
            "runtime_sec": round(time.time() - t0, 3), "notes": notes}


# ---------------------------------------------------------------- estimators
def naive_diff(df, covs, scenario, treat=TREAT, y=OUTCOME):
    t0 = time.time()
    a, b = df.loc[df[treat] == 1, y], df.loc[df[treat] == 0, y]
    est = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return _row(scenario, "naive_diff", est, se, "analytic (Welch)", t0,
                "difference in means, no adjustment")


def regression_adjustment(df, covs, scenario, treat=TREAT, y=OUTCOME):
    """OLS with treatment x centered-covariate interactions, HC1 robust SEs.
    With centered covariates the treatment coefficient is the ATE.
    Linear probability model for a binary outcome."""
    t0 = time.time()
    T = df[treat].astype(float).values
    X = df[covs].astype(float)
    Xc = X - X.mean()
    D = pd.concat([pd.DataFrame({"const": 1.0, "T": T}, index=df.index),
                   Xc.add_prefix("x_"),
                   Xc.mul(T, axis=0).add_prefix("Tx_")], axis=1)
    m = sm.OLS(df[y].astype(float).values, D.values).fit(cov_type="HC1")
    j = list(D.columns).index("T")
    return _row(scenario, "regression_adjustment", m.params[j], m.bse[j],
                "analytic (HC1 robust)", t0, "OLS with interactions (linear probability)")


def propensity_scores(df, covs, clip=0.01, treat=TREAT, C=1.0):
    X = df[covs].astype(float).values
    Xs = StandardScaler().fit_transform(X)
    lr = LogisticRegression(C=C, max_iter=1000).fit(Xs, df[treat].values)
    return np.clip(lr.predict_proba(Xs)[:, 1], clip, 1 - clip)


def ipw(df, covs, scenario, clip=0.01, treat=TREAT, y=OUTCOME):
    """Normalized (Hajek) IPW with logistic propensity. CI from the influence
    function, which ignores propensity estimation error (slightly conservative)."""
    t0 = time.time()
    T = df[treat].values.astype(float)
    Y = df[y].values.astype(float)
    e = propensity_scores(df, covs, clip, treat)
    w1, w0 = T / e, (1 - T) / (1 - e)
    mu1, mu0 = (w1 * Y).sum() / w1.sum(), (w0 * Y).sum() / w0.sum()
    psi = w1 * (Y - mu1) / w1.mean() - w0 * (Y - mu0) / w0.mean()
    se = psi.std(ddof=1) / np.sqrt(len(Y))
    return _row(scenario, "ipw", mu1 - mu0, se, "analytic (influence function)", t0,
                f"clip={clip}")


def _outcome_model(kind):
    if kind == "gbm":
        return HistGradientBoostingClassifier(max_iter=100, max_depth=3,
                                              learning_rate=0.1, random_state=0)
    return LogisticRegression(max_iter=1000)


def aipw(df, covs, scenario, clip=0.01, n_splits=5, outcome_model="logit",
         seed=0, treat=TREAT, y=OUTCOME):
    """Doubly robust AIPW with cross-fitting (propensity and both outcome models
    are fit on other folds). CI = SD of the per-user scores / sqrt(n)."""
    t0 = time.time()
    X = df[covs].astype(float).values
    T = df[treat].values.astype(float)
    Y = df[y].values.astype(float)
    n = len(Y)
    e, m1, m0 = np.zeros(n), np.zeros(n), np.zeros(n)
    for tr, te in KFold(n_splits, shuffle=True, random_state=seed).split(X):
        sc = StandardScaler().fit(X[tr])
        Xte = sc.transform(X[te])
        e[te] = LogisticRegression(max_iter=1000).fit(
            sc.transform(X[tr]), T[tr]).predict_proba(Xte)[:, 1]
        for arm, store in ((1, m1), (0, m0)):
            idx = tr[T[tr] == arm]
            mdl = _outcome_model(outcome_model).fit(sc.transform(X[idx]), Y[idx])
            store[te] = mdl.predict_proba(Xte)[:, 1]
    e = np.clip(e, clip, 1 - clip)
    psi = m1 - m0 + T * (Y - m1) / e - (1 - T) * (Y - m0) / (1 - e)
    se = psi.std(ddof=1) / np.sqrt(n)
    return _row(scenario, "aipw", psi.mean(), se, "analytic (influence function)", t0,
                f"clip={clip}, {n_splits}-fold cross-fit, outcome_model={outcome_model}")


def run_all(df, covs, scenario, clip=0.01):
    rows = [naive_diff(df, covs, scenario),
            regression_adjustment(df, covs, scenario),
            ipw(df, covs, scenario, clip=clip),
            aipw(df, covs, scenario, clip=clip)]
    return pd.DataFrame(rows)



# --------------------------------------------------------------- diagnostics
def overlap_plot(e, T, path, title="Propensity overlap"):
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(0, 1, 51)
    ax.hist(e[T == 1], bins=bins, alpha=0.6, density=True, label="treated")
    ax.hist(e[T == 0], bins=bins, alpha=0.6, density=True, label="control")
    ax.set_xlabel("estimated propensity score")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def weight_summary(e, T):
    """Max weight, 99th percentile weight and effective sample size per arm."""
    out = {}
    for arm, name in ((1, "treated"), (0, "control")):
        w = (1 / e if arm == 1 else 1 / (1 - e))[T == arm]
        out[name] = {"n": int(len(w)), "max_w": float(w.max()),
                     "p99_w": float(np.quantile(w, 0.99)),
                     "ess": float(w.sum() ** 2 / (w ** 2).sum())}
    return pd.DataFrame(out).T


def weighted_smd(df, covs, e, treat=TREAT):
    """Covariate balance after ATE weighting (|SMD| should shrink toward 0)."""
    T = df[treat].values
    w = np.where(T == 1, 1 / e, 1 / (1 - e))
    rows = []
    for c in covs:
        x = df[c].values.astype(float)
        m1 = np.average(x[T == 1], weights=w[T == 1])
        m0 = np.average(x[T == 0], weights=w[T == 0])
        sd = np.sqrt((x[T == 1].var(ddof=1) + x[T == 0].var(ddof=1)) / 2)
        rows.append((c, (m1 - m0) / sd))
    return pd.DataFrame(rows, columns=["covariate", "smd_weighted"])


def trimming_table(df, covs, scenario, clips=(0.01, 0.02, 0.05, 0.1)):
    """Re-run IPW and AIPW with different propensity clips (sensitivity to trimming)."""
    rows = []
    for c in clips:
        r1 = ipw(df, covs, scenario, clip=c)
        r1["method"] = f"ipw_clip{c}"
        r2 = aipw(df, covs, scenario, clip=c)
        r2["method"] = f"aipw_clip{c}"
        rows += [r1, r2]
    return pd.DataFrame(rows)