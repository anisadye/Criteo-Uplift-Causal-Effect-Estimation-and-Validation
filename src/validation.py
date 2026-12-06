"""Cross-method validation (Person D).

What this module does
---------------------
1. Light, fast, self-contained estimators (difference in means, Lin regression adjustment,
   Hajek IPW, cross-fitted AIPW) written in numpy so they can be re-run thousands of times.
   They mirror B's estimators in src/classical.py and are checked against results_B.csv.
2. "Population" values: every estimator applied to the FULL 13,979,592-row data set. With the
   full data treated as the population, these are the estimands each estimator targets.
3. A Monte Carlo (MC) study: repeatedly draw fresh S1-sized random samples from the full data,
   rebuild S2/S3 with A's exact importance-subsampling code, and re-estimate. This gives the
   bias, the true sampling SD, CI coverage and analytic-vs-bootstrap CI comparisons, which a
   single draw of S1/S2/S3 cannot give.
4. Sensitivity to unobserved confounding on S3 (Cinelli & Hazlett 2020 omitted-variable-bias
   bounds, E-value of VanderWeele & Ding 2017), validated against the confounder we actually hid.
5. The master comparison table across A, B, C and D.

Everything reads settings from config.py. Heavy steps cache their output in results/.
Run the heavy parts from the repo root with:
    python -m src.validation population      # ~2-4 min, writes results/D_population_values.csv
    python -m src.validation mc --reps 200   # analytic-CI MC study, writes results/D_mc_analytic.csv
    python -m src.validation boot --reps 60  # bootstrap-vs-analytic study, results/D_mc_bootstrap_*.csv
    python -m src.validation mlmc --reps 60  # C's EconML estimators (needs econml), results/D_mc_ml.csv
    python -m src.validation mlmc --reps 30 --methods CausalForestDML
Cached runs used in the notebook: 300 / 60 (B = 200) / 60 / 30 replicates, all with fixed seeds, so
replicate r is the same draw in every study (enables paired comparisons).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402

Z95 = float(stats.norm.ppf(0.975))
RESULTS = C.RESULTS_DIR
FIGURES = C.FIGURES_DIR


# ====================================================================== data access
def resolve_path(p: Path) -> Path:
    """config.py points to <repo>/data/. Some of us keep the data one level up
    (<repo>/../data/). Use whichever exists."""
    p = Path(p)
    if p.exists():
        return p
    alt = ROOT.parent / "data" / p.name
    if alt.exists():
        return alt
    raise FileNotFoundError(f"{p.name} not found in {p.parent} or {alt.parent}")


def load(name: str, columns=None) -> pd.DataFrame:
    """load('S1_PARQUET') etc."""
    return pd.read_parquet(resolve_path(getattr(C, name)), columns=columns)


def arrays(df: pd.DataFrame, covs):
    X = df[covs].to_numpy(dtype=np.float64)
    T = df[C.TREATMENT].to_numpy(dtype=np.float64)
    Y = df[C.OUTCOME].to_numpy(dtype=np.float64)
    return X, T, Y


# ====================================================================== estimators
# Each returns (estimate, analytic standard error).
def dim(X, T, Y):
    """Difference in means with the Neyman (unequal-variance) SE."""
    y1, y0 = Y[T == 1], Y[T == 0]
    return y1.mean() - y0.mean(), np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))


def reg_adjust(X, T, Y):
    """Lin (2013) regression adjustment: OLS of Y on T, centered X and T x centered X,
    HC1 robust SE. With centered X the coefficient on T is the ATE (linear probability model).
    Same specification as B's regression_adjustment."""
    Xc = X - X.mean(0)
    D = np.column_stack([np.ones(len(Y)), T, Xc, Xc * T[:, None]])
    XtX_inv = np.linalg.inv(D.T @ D)
    beta = XtX_inv @ (D.T @ Y)
    e = Y - D @ beta
    n, k = D.shape
    meat = (D * (e ** 2)[:, None]).T @ D
    V = XtX_inv @ meat @ XtX_inv * n / (n - k)
    return beta[1], np.sqrt(V[1, 1])


class Logit:
    """Logistic regression by Newton-Raphson (IRLS) on standardized features.
    Works in chunks so it can be fit on the full 14M-row data set.
    A tiny ridge (1e-6) only guards against singular Hessians."""

    def __init__(self, max_iter=30, tol=1e-9, ridge=1e-6, chunk=1_000_000):
        self.max_iter, self.tol, self.ridge, self.chunk = max_iter, tol, ridge, chunk

    def _Z(self, X):
        return np.column_stack([np.ones(len(X)), (np.asarray(X, np.float64) - self.mu) / self.sd])

    def _loglik(self, X, t, b):
        ll = -0.5 * self.ridge * b @ b
        for s in range(0, len(X), self.chunk):
            eta = self._Z(X[s:s + self.chunk]) @ b
            ll += np.sum(t[s:s + self.chunk] * eta - np.logaddexp(0, eta))
        return ll

    def fit(self, X, t):
        """Damped Newton: a step is halved until the penalized log-likelihood improves
        (plain Newton diverges on these heavy-tailed features with a rare outcome)."""
        s1 = np.zeros(X.shape[1])
        s2 = np.zeros(X.shape[1])
        for s in range(0, len(X), self.chunk):           # chunked moments (memory)
            xc = np.asarray(X[s:s + self.chunk], np.float64)
            s1 += xc.sum(0)
            s2 += (xc ** 2).sum(0)
        self.mu = s1 / len(X)
        self.sd = np.sqrt(np.maximum(s2 / len(X) - self.mu ** 2, 0))
        self.sd[self.sd == 0] = 1.0
        k = X.shape[1] + 1
        b = np.zeros(k)
        pbar = float(np.mean(t, dtype=np.float64))
        b[0] = np.log(pbar / (1 - pbar))
        ll = self._loglik(X, t, b)
        self.converged_ = False
        for self.n_iter_ in range(1, self.max_iter + 1):
            H = self.ridge * np.eye(k)
            g = -self.ridge * b
            for s in range(0, len(X), self.chunk):
                Z = self._Z(X[s:s + self.chunk])
                p = expit(Z @ b)
                H += (Z * (p * (1 - p))[:, None]).T @ Z
                g += Z.T @ (t[s:s + self.chunk] - p)
            step = np.linalg.solve(H, g)
            for _ in range(40):
                ll_new = self._loglik(X, t, b + step)
                if ll_new >= ll - 1e-10:
                    break
                step = step / 2
            b, ll_old, ll = b + step, ll, ll_new
            if np.max(np.abs(step)) < self.tol or abs(ll - ll_old) < 1e-10 * (1 + abs(ll)):
                self.converged_ = True
                break
        self.coef_ = b
        return self

    def predict(self, X):
        out = np.empty(len(X))
        for s in range(0, len(X), self.chunk):
            out[s:s + self.chunk] = expit(self._Z(X[s:s + self.chunk]) @ self.coef_)
        return out


def ipw(X, T, Y, clip=0.01, e=None):
    """Normalized (Hajek) IPW with a logistic propensity (or a supplied propensity e).
    SE from the influence function treating e as known; with an estimated propensity this
    is conservative for the ATE (Hirano, Imbens & Ridder 2003). Same as B's ipw."""
    if e is None:
        e = Logit().fit(X, T).predict(X)
    e = np.clip(e, clip, 1 - clip)
    w1, w0 = T / e, (1 - T) / (1 - e)
    mu1, mu0 = (w1 * Y).sum() / w1.sum(), (w0 * Y).sum() / w0.sum()
    psi = w1 * (Y - mu1) / w1.mean() - w0 * (Y - mu0) / w0.mean()
    return mu1 - mu0, psi.std(ddof=1) / np.sqrt(len(Y))


def aipw(X, T, Y, clip=0.01, n_splits=5, seed=0, return_parts=False):
    """Cross-fitted AIPW (doubly robust): logistic propensity and one logistic outcome model
    per arm, each fit on the other folds. SE = SD(scores)/sqrt(n). Same design as B's aipw
    with outcome_model='logit'."""
    n = len(Y)
    e, m1, m0 = np.empty(n), np.empty(n), np.empty(n)
    folds = np.random.default_rng(seed).permutation(n) % n_splits
    for k in range(n_splits):
        tr, te = folds != k, folds == k
        e[te] = Logit().fit(X[tr], T[tr]).predict(X[te])
        for arm, store in ((1, m1), (0, m0)):
            idx = tr & (T == arm)
            store[te] = Logit().fit(X[idx], Y[idx]).predict(X[te])
    e = np.clip(e, clip, 1 - clip)
    psi1 = m1 + T * (Y - m1) / e
    psi0 = m0 + (1 - T) * (Y - m0) / (1 - e)
    psi = psi1 - psi0
    est, se = psi.mean(), psi.std(ddof=1) / np.sqrt(n)
    if return_parts:
        return est, se, psi1, psi0
    return est, se


ESTIMATORS = {"naive_diff": dim, "regression_adjustment": reg_adjust, "ipw": ipw, "aipw": aipw}


# ====================================================================== population values
def _full_arrays():
    """Full data as compact arrays (X float32, T and Y float32 0/1), read column by column
    so peak memory stays near 0.9 GB."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(resolve_path(C.FULL_PARQUET))
    n = pf.metadata.num_rows
    X = np.empty((n, len(C.FEATURES)), dtype=np.float32)
    for j, f in enumerate(C.FEATURES):
        X[:, j] = pf.read(columns=[f]).column(0).to_numpy()
    T = pf.read(columns=[C.TREATMENT]).column(0).to_numpy().astype(np.float32)
    Y = pf.read(columns=[C.OUTCOME]).column(0).to_numpy().astype(np.float32)
    return X, T, Y


def _dim_large(T, Y):
    t1 = T == 1
    y1, y0 = Y[t1].astype(np.float64), Y[~t1].astype(np.float64)
    return y1.mean() - y0.mean(), np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))


def _reg_adjust_chunked(X, T, Y, chunk=1_000_000):
    """Point estimate of the Lin regression on very large data (normal equations in chunks)."""
    mu = X.mean(0, dtype=np.float64)
    k = 2 + 2 * X.shape[1]
    XtX, Xty = np.zeros((k, k)), np.zeros(k)
    for s in range(0, len(Y), chunk):
        xc = X[s:s + chunk].astype(np.float64) - mu
        t = T[s:s + chunk]
        D = np.column_stack([np.ones(len(t)), t, xc, xc * t[:, None]])
        XtX += D.T @ D
        Xty += D.T @ Y[s:s + chunk]
    return np.linalg.solve(XtX, Xty)[1]


def population_values(cols_sets=None) -> pd.DataFrame:
    """Each estimator on the full data (no cross-fitting needed at n = 14M; nuisance models
    have 13 parameters). Also: full-data balance diagnostics (SMD, propensity AUC)."""
    from sklearn.metrics import roc_auc_score
    X, T, Y = _full_arrays()
    idx = {f: i for i, f in enumerate(C.FEATURES)}
    cols_sets = cols_sets or {"all 12 covariates": C.FEATURES, "without f8 (S3 set)": C.COVARIATES_S3}
    rows = []
    est, se = _dim_large(T, Y)
    rows.append(dict(estimator="naive_diff", covariates="none", estimate=est, se=se))
    sub = np.random.default_rng(C.SEED).choice(len(T), 2_000_000, replace=False)
    for label, covs in cols_sets.items():
        Xs = X if covs == C.FEATURES else X[:, [idx[c] for c in covs]]
        t0 = time.time()
        rows.append(dict(estimator="regression_adjustment", covariates=label,
                         estimate=_reg_adjust_chunked(Xs, T, Y), se=np.nan))
        e = Logit().fit(Xs, T).predict(Xs)
        auc = roc_auc_score(T[sub], e[sub])     # AUC on a 2M random subset (memory)
        w1, w0 = T / e, (1 - T) / (1 - e)
        est_ipw = (w1 * Y).sum(dtype=np.float64) / w1.sum(dtype=np.float64) - \
            (w0 * Y).sum(dtype=np.float64) / w0.sum(dtype=np.float64)
        del w1, w0
        rows.append(dict(estimator="ipw", covariates=label, estimate=est_ipw, se=np.nan,
                         propensity_auc=auc, ps_min=e.min(), ps_max=e.max()))
        t1 = T == 1
        lm1 = Logit().fit(Xs[t1], Y[t1])
        lm0 = Logit().fit(Xs[~t1], Y[~t1])
        ec = np.clip(e, 0.01, 0.99)
        del e
        psi = np.empty(len(T))
        for s in range(0, len(T), 1_000_000):
            sl = slice(s, s + 1_000_000)
            m1, m0 = lm1.predict(Xs[sl]), lm0.predict(Xs[sl])
            t, y, ee = T[sl], Y[sl], ec[sl]
            psi[sl] = m1 - m0 + t * (y - m1) / ee - (1 - t) * (y - m0) / (1 - ee)
        rows.append(dict(estimator="aipw", covariates=label, estimate=psi.mean(),
                         se=psi.std() / np.sqrt(len(psi))))
        del psi, ec
        if Xs is not X:
            del Xs
        print(f"[population] {label}: done in {time.time() - t0:.0f}s", flush=True)
    out = pd.DataFrame(rows)
    # balance diagnostics on the full data
    t1, t0_ = T == 1, T == 0
    smd = []
    for f in C.FEATURES:
        x = X[:, idx[f]].astype(np.float64)
        a, b = x[t1], x[t0_]
        s = np.sqrt((a.var() + b.var()) / 2)
        diff = a.mean() - b.mean()
        z = diff / np.sqrt(a.var() / len(a) + b.var() / len(b))
        smd.append(dict(covariate=f, smd=diff / s, z=z))
    smd = pd.DataFrame(smd)
    smd["n"] = len(T)
    smd["treated_share"] = T.mean()
    return out, smd


# ====================================================================== Monte Carlo study
_G = {}  # filled before forking worker processes (copy-on-write sharing of the full data)


def _init_full():
    if "X" not in _G:
        _G["X"], _G["T"], _G["Y"] = _full_arrays()


def _draw(rep, n):
    """One replicate: an S1-sized random sample of the full data and its S2/S3 versions built
    with A's importance_subsample (identical code and settings to build_scenarios.py)."""
    from src import build_scenarios as bs
    rng = np.random.default_rng(10_000 + rep)
    idx = rng.choice(len(_G["T"]), size=n, replace=False)
    d = pd.DataFrame(_G["X"][idx].astype(np.float64), columns=C.FEATURES)
    d[C.TREATMENT] = _G["T"][idx]
    d[C.OUTCOME] = _G["Y"][idx]
    kept, estar = bs.importance_subsample(d, C.CONF_B, seed=20_000 + rep)
    s2 = d[kept].reset_index(drop=True)
    return {"S1": (d, C.COVARIATES_S1, None), "S2": (s2, C.COVARIATES_S2, estar[kept]),
            "S3": (s2, C.COVARIATES_S3, None)}


def _mc_one(args):
    rep, n = args
    out = []
    for sc, (d, covs, true_ps) in _draw(rep, n).items():
        X, T, Y = arrays(d, covs)
        for name, fn in ESTIMATORS.items():
            t0 = time.time()
            est, se = fn(X, T, Y)
            out.append(dict(rep=rep, scenario=sc, method=name, estimate=est, se=se, n=len(Y),
                            sec=time.time() - t0))
        if true_ps is not None:   # design check: IPW with the TRUE S2 propensity
            est, se = ipw(X, T, Y, e=true_ps, clip=0.0)
            out.append(dict(rep=rep, scenario=sc, method="ipw_true_propensity", estimate=est,
                            se=se, n=len(Y), sec=0.0))
    return out


def _boot_one(args):
    """Bootstrap-vs-analytic CIs for the three fast estimators in one replicate."""
    rep, n, B = args
    rng = np.random.default_rng(30_000 + rep)
    out = []
    fast = {"naive_diff": dim, "regression_adjustment": reg_adjust, "ipw": ipw}
    for sc, (d, covs, _) in _draw(rep, n).items():
        X, T, Y = arrays(d, covs)
        for name, fn in fast.items():
            est, se = fn(X, T, Y)
            boots = np.empty(B)
            for b in range(B):
                i = rng.integers(0, len(Y), len(Y))
                boots[b] = fn(X[i], T[i], Y[i])[0]
            lo_p, hi_p = np.quantile(boots, [0.025, 0.975])
            out.append(dict(rep=rep, scenario=sc, method=name, estimate=est, se_analytic=se,
                            se_boot=boots.std(ddof=1), pct_lo=lo_p, pct_hi=hi_p, n=len(Y), B=B))
    return out


# C's exact settings from notebooks/dev/03_heterogeneous_policy.ipynb (copied, not imported,
# because they live in C's notebook). Used only to re-run C's estimators in the MC study.
C_NUIS = dict(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=200,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=-1)
C_CV = 3
C_FOREST = dict(n_estimators=200, min_samples_leaf=50, max_samples=0.45, n_jobs=-1)


def mc_ml(reps, methods, n, out_csv):
    """MC study of C's EconML estimators (src/ml_estimators.py, C's settings). Sequential:
    each fit already uses all cores. Appends one block per replicate so a timeout loses nothing.
    T/X-learner CIs need a bootstrap of refits, so only their point estimates are studied."""
    import warnings
    warnings.filterwarnings("ignore")
    import src.ml_estimators as M
    _init_full()
    out_csv = Path(out_csv)
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        done = set(zip(prev.rep, prev.method))
    for rep in reps:
        rows = []
        draws = None
        for m in methods:
            if (rep, m) in done:
                continue
            draws = draws or _draw(rep, n)
            for sc, (d, covs, _) in draws.items():
                X, T, Y = arrays(d, covs)
                t0 = time.time()
                est = M.fit_estimator(m, X, T, Y, C_NUIS, C.SEED, C_CV, C_FOREST)
                a, lo, hi, _ = M.ate_with_ci(m, est, X, T, Y, C_NUIS, C.SEED, n_boot=0)
                rows.append(dict(rep=rep, scenario=sc, method=m, estimate=a,
                                 se=(hi - lo) / (2 * Z95) if np.isfinite(lo) else np.nan,
                                 n=len(Y), sec=time.time() - t0))
        if rows:
            pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
            print(f"  rep {rep}: {len(rows)} fits", flush=True)


def run_parallel(fn, tasks, workers=4):
    import multiprocessing as mp
    _init_full()
    ctx = mp.get_context("fork")
    rows = []
    with ctx.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, tasks)):
            rows += r
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(tasks)} replicates", flush=True)
    return pd.DataFrame(rows)


def summarize_mc(mc: pd.DataFrame, pop: pd.DataFrame, refs: dict) -> pd.DataFrame:
    """Bias, sampling SD, SE calibration and coverage per scenario x method.
    target = the estimator's own full-data value (all 12 covariates); for the naive estimator
    and true-propensity IPW the target is the full-data difference in means."""
    own = pop[pop.covariates.isin(["all 12 covariates", "none"])].set_index("estimator").estimate
    rows = []
    for (sc, m), g in mc.groupby(["scenario", "method"]):
        target = own.get(m, refs["naive"]) if m != "ipw_true_propensity" else refs["naive"]
        lo, hi = g.estimate - Z95 * g.se, g.estimate + Z95 * g.se
        r = dict(scenario=sc, method=m, reps=len(g), n_mean=g.n.mean(), own_target=target,
                 mc_mean=g.estimate.mean(), mc_bias_vs_own=g.estimate.mean() - target,
                 mc_bias_se=g.estimate.std(ddof=1) / np.sqrt(len(g)),
                 mc_sd=g.estimate.std(ddof=1), mean_analytic_se=g.se.mean(),
                 se_ratio=g.se.mean() / g.estimate.std(ddof=1),
                 cover_own=((lo <= target) & (target <= hi)).mean(),
                 mean_ci_width=(hi - lo).mean(), mean_sec=g.sec.mean())
        for k, v in refs.items():
            r[f"cover_ref_{k}"] = ((lo <= v) & (v <= hi)).mean()
            r[f"mc_bias_vs_ref_{k}"] = g.estimate.mean() - v
        rows.append(r)
    return pd.DataFrame(rows)


def summarize_boot(bt: pd.DataFrame, pop: pd.DataFrame, refs: dict) -> pd.DataFrame:
    own = pop[pop.covariates.isin(["all 12 covariates", "none"])].set_index("estimator").estimate
    rows = []
    for (sc, m), g in bt.groupby(["scenario", "method"]):
        target = own[m]
        cis = {"analytic": (g.estimate - Z95 * g.se_analytic, g.estimate + Z95 * g.se_analytic),
               "bootstrap percentile": (g.pct_lo, g.pct_hi),
               "bootstrap SE (normal)": (g.estimate - Z95 * g.se_boot, g.estimate + Z95 * g.se_boot)}
        for ci, (lo, hi) in cis.items():
            rows.append(dict(scenario=sc, method=m, ci_type=ci, reps=len(g), n_mean=g.n.mean(),
                             B=int(g.B.iloc[0]), cover_own=((lo <= target) & (target <= hi)).mean(),
                             cover_ref_naive=((lo <= refs["naive"]) & (refs["naive"] <= hi)).mean(),
                             mean_width=(hi - lo).mean(), mc_sd=g.estimate.std(ddof=1),
                             mean_se_analytic=g.se_analytic.mean(), mean_se_boot=g.se_boot.mean()))
    return pd.DataFrame(rows)


def load_mc():
    """All cached MC replicates: parametric (D's numpy estimators = B's methods) and C's ML."""
    par = pd.concat([pd.read_csv(f) for f in sorted(RESULTS.glob("D_mc_analytic_*.csv"))],
                    ignore_index=True)
    ml = pd.read_csv(RESULTS / "D_mc_ml.csv") if (RESULTS / "D_mc_ml.csv").exists() else None
    boot = [pd.read_csv(f) for f in sorted(RESULTS.glob("D_mc_bootstrap_*.csv"))]
    return par, ml, (pd.concat(boot, ignore_index=True) if boot else None)


def scoreboard(mc: pd.DataFrame, refs: dict, own: dict | None = None) -> pd.DataFrame:
    """Reference-free and reference-dependent metrics per method from MC replicates.
    Paired shifts use the SAME replicate draw (S2 and S3 are subsamples of that draw's S1), so
    they isolate what breaking randomization does to each method, independent of the reference."""
    own = own or {}
    rows = []
    for m, g in mc.groupby("method"):
        w = g.pivot_table(index="rep", columns="scenario", values="estimate")
        se = g.pivot_table(index="rep", columns="scenario", values="se")
        r = dict(method=m, reps=len(w))
        for sc in ["S1", "S2", "S3"]:
            if sc not in w:
                continue
            x = w[sc].dropna()
            r[f"mean_{sc}"] = x.mean()
            r[f"sd_{sc}"] = x.std(ddof=1)
            s = se[sc].dropna() if sc in se else pd.Series(dtype=float)
            r[f"se_ratio_{sc}"] = s.mean() / x.std(ddof=1) if len(s) else np.nan
            if len(s):
                lo, hi = x - Z95 * s, x + Z95 * s
                for k, v in refs.items():
                    r[f"cover_{k}_{sc}"] = ((lo <= v) & (v <= hi)).mean()
                if m in own:
                    r[f"cover_own_{sc}"] = ((lo <= own[m]) & (own[m] <= hi)).mean()
            for k, v in refs.items():
                r[f"rmse_{k}_{sc}"] = np.sqrt(((x - v) ** 2).mean())
        for sc in ["S2", "S3"]:
            if sc in w and "S1" in w:
                d = (w[sc] - w["S1"]).dropna()
                r[f"shift_{sc}_S1"] = d.mean()
                r[f"shift_{sc}_S1_se"] = d.std(ddof=1) / np.sqrt(len(d))
        r["mean_sec"] = g.sec.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def paired_rmse_z(mc_all: pd.DataFrame, a: str, b: str, scenario: str, ref: float):
    """Paired comparison of squared errors on the replicates both methods share (same draws).
    Negative z = method a has lower squared error than b."""
    w = mc_all[mc_all.scenario == scenario].pivot_table(index="rep", columns="method", values="estimate")
    x = w[[a, b]].dropna()
    d = (x[a] - ref) ** 2 - (x[b] - ref) ** 2
    return dict(a=a, b=b, scenario=scenario, reps=len(d), rmse_a=np.sqrt(((x[a] - ref) ** 2).mean()),
                rmse_b=np.sqrt(((x[b] - ref) ** 2).mean()), z=d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))


def coverage_mc_se(p, reps):
    """Monte Carlo standard error of an estimated coverage probability."""
    return np.sqrt(p * (1 - p) / reps)


# ====================================================================== bootstrap on the actual samples
def bootstrap_actual(df, covs, scenario, B=200, seed=C.SEED):
    """Analytic vs bootstrap CI for the three fast estimators on one actual analysis sample."""
    X, T, Y = arrays(df, covs)
    rng = np.random.default_rng(seed)
    rows = []
    for name, fn in {"naive_diff": dim, "regression_adjustment": reg_adjust, "ipw": ipw}.items():
        t0 = time.time()
        est, se = fn(X, T, Y)
        boots = np.array([fn(X[i], T[i], Y[i])[0]
                          for i in (rng.integers(0, len(Y), len(Y)) for _ in range(B))])
        lo, hi = np.quantile(boots, [0.025, 0.975])
        rows.append(dict(scenario=scenario, method=name, estimate=est,
                         analytic_lo=est - Z95 * se, analytic_hi=est + Z95 * se,
                         boot_pct_lo=lo, boot_pct_hi=hi, se_analytic=se, se_boot=boots.std(ddof=1),
                         B=B, runtime_sec=time.time() - t0))
    return pd.DataFrame(rows)


# ====================================================================== sensitivity analysis
def _ols(Y, D):
    import statsmodels.api as sm
    return sm.OLS(Y, D).fit()


def partial_r2_of_treatment(df, covs):
    """OLS of Y on T + covs (no interactions; the model the OVB formulas are derived for)."""
    import statsmodels.api as sm
    X, T, Y = arrays(df, covs)
    m = _ols(Y, sm.add_constant(np.column_stack([T, X])))
    t, dof = m.tvalues[1], m.df_resid
    return dict(estimate=m.params[1], se=m.bse[1], t=t, dof=dof, r2_yd_x=t ** 2 / (t ** 2 + dof))


def robustness_value(t, dof, q=1.0, alpha=None):
    """Cinelli & Hazlett (2020) robustness value: the partial R2 that an unobserved confounder
    would need with BOTH treatment and outcome to reduce the estimate by 100q% (alpha=None)
    or to make it statistically insignificant at level alpha."""
    f = q * abs(t) / np.sqrt(dof)
    if alpha is not None:
        f = f - stats.t.ppf(1 - alpha / 2, dof - 1) / np.sqrt(dof - 1)
        if f <= 0:
            return 0.0
    return 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)


def ovb_bias(se, dof, r2_yz_dx, r2_dz_x):
    """Cinelli & Hazlett (2020), eq. for the bias of the OLS treatment coefficient caused by
    omitting Z, written in partial R2 terms: |bias| = se * sqrt(dof * R2_YZ|DX * R2_DZ|X / (1-R2_DZ|X))."""
    return se * np.sqrt(dof * r2_yz_dx * r2_dz_x / (1 - r2_dz_x))


def partial_r2_z(df, covs_obs, z):
    """Partial R2 of covariate z with T (given observed covs) and with Y (given T and covs)."""
    import statsmodels.api as sm
    X, T, Y = arrays(df, covs_obs)
    Z = df[z].to_numpy(np.float64)
    # R2_{D~Z|X}: from regressing T on [X, Z], t-stat of Z
    mt = _ols(T, sm.add_constant(np.column_stack([X, Z])))
    tz_d = mt.tvalues[-1]
    r2_dz_x = tz_d ** 2 / (tz_d ** 2 + mt.df_resid)
    my = _ols(Y, sm.add_constant(np.column_stack([T, X, Z])))
    tz_y = my.tvalues[-1]
    r2_yz_dx = tz_y ** 2 / (tz_y ** 2 + my.df_resid)
    return dict(r2_dz_x=r2_dz_x, r2_yz_dx=r2_yz_dx)


def benchmark_bounds(df, covs_obs, bench, kd=(1, 2, 3)):
    """Cinelli & Hazlett benchmark bounds: how large would the bias be if an unobserved
    confounder were k times as strong as the observed covariate `bench` (in partial R2 terms,
    their Section 6.2 formulas with ky = kd = k)."""
    import statsmodels.api as sm
    others = [c for c in covs_obs if c != bench]
    base = partial_r2_of_treatment(df, covs_obs)
    X, T, Y = arrays(df, others)
    Zb = df[bench].to_numpy(np.float64)
    mt = _ols(T, sm.add_constant(np.column_stack([X, Zb])))
    r2_dxj = mt.tvalues[-1] ** 2 / (mt.tvalues[-1] ** 2 + mt.df_resid)
    my = _ols(Y, sm.add_constant(np.column_stack([T, X, Zb])))
    r2_yxj = my.tvalues[-1] ** 2 / (my.tvalues[-1] ** 2 + my.df_resid)
    rows = []
    for k in kd:
        r2_dz = k * r2_dxj / (1 - r2_dxj)
        if r2_dz >= 1:
            rows.append(dict(k=k, r2_dz_x=np.nan, r2_yz_dx=np.nan, bias_bound=np.nan,
                             adjusted_estimate=np.nan, note="implausible (R2 >= 1)"))
            continue
        # sensemakr / Cinelli & Hazlett (2020) eq. for R2_{Z~Xj|X_{-j},D} with ky = kd = k
        r2_zxj = k * r2_dxj ** 2 / ((1 - k * r2_dxj) * (1 - r2_dxj))
        r2_yz = ((np.sqrt(k) + np.sqrt(r2_zxj)) / np.sqrt(1 - r2_zxj)) ** 2 * r2_yxj / (1 - r2_yxj) \
            if r2_zxj < 1 else np.nan
        r2_yz = min(r2_yz, 1.0) if np.isfinite(r2_yz) else np.nan
        bias = ovb_bias(base["se"], base["dof"], r2_yz, r2_dz)
        rows.append(dict(k=k, r2_dz_x=r2_dz, r2_yz_dx=r2_yz, bias_bound=bias,
                         adjusted_estimate=base["estimate"] - bias, note=""))
    return pd.DataFrame(rows), dict(r2_dxj=r2_dxj, r2_yxj=r2_yxj, **base)


def evalue(rr, lo=None, hi=None):
    """E-value (VanderWeele & Ding 2017) for a risk ratio and for the CI limit closest to 1."""
    def _e(r):
        r = 1 / r if r < 1 else r
        return r + np.sqrt(r * (r - 1))
    out = {"rr": rr, "evalue_point": _e(rr)}
    if lo is not None:
        if lo <= 1 <= hi:
            out["evalue_ci"] = 1.0
        else:
            out["evalue_ci"] = _e(lo if rr > 1 else hi)
    return out


def risk_ratio_aipw(df, covs, seed=0):
    """Risk ratio E[Y(1)]/E[Y(0)] from cross-fitted AIPW potential-outcome means, with a
    delta-method CI on the log scale."""
    X, T, Y = arrays(df, covs)
    _, _, psi1, psi0 = aipw(X, T, Y, seed=seed, return_parts=True)
    m1, m0 = psi1.mean(), psi0.mean()
    g = psi1 / m1 - psi0 / m0               # influence function of log RR
    se = g.std(ddof=1) / np.sqrt(len(g))
    lrr = np.log(m1 / m0)
    return dict(mu1=m1, mu0=m0, rr=np.exp(lrr), rr_lo=np.exp(lrr - Z95 * se),
                rr_hi=np.exp(lrr + Z95 * se))


# ====================================================================== refutation diagnosis
def dowhy_stale_propensity_check(df, covs, seed=0, n_sim=20):
    """B's DoWhy IPW placebo test returned large non-zero placebo effects in S2/S3.
    DoWhy 0.14 PropensityScoreEstimator.fit() only refits the propensity model if the data has
    no 'propensity_score' column; the first estimate writes that column into the data, so the
    placebo refits reuse the propensity of the REAL treatment. This reproduces both versions:
    placebo IPW with the stale propensity vs with a propensity refit on the placebo."""
    from sklearn.linear_model import LogisticRegression
    X, T, Y = arrays(df, covs)
    e_real = LogisticRegression(max_iter=1000).fit(X, T).predict_proba(X)[:, 1]  # DoWhy default
    rng = np.random.default_rng(seed)
    stale, refit = [], []
    for _ in range(n_sim):
        Tp = T[rng.permutation(len(T))]
        stale.append(ipw(X, Tp, Y, e=e_real, clip=0.0)[0])
        e_p = LogisticRegression(max_iter=1000).fit(X, Tp).predict_proba(X)[:, 1]
        refit.append(ipw(X, Tp, Y, e=e_p, clip=0.0)[0])
    return dict(placebo_mean_stale_ps=np.mean(stale), placebo_sd_stale_ps=np.std(stale),
                placebo_mean_refit_ps=np.mean(refit), placebo_sd_refit_ps=np.std(refit))


# ====================================================================== master table
def load_team_results():
    res, ref = [], []
    for p in ["results_A.csv", "results_B.csv", "results_C.csv", "results_D.csv"]:
        f = RESULTS / p
        if f.exists():
            d = pd.read_csv(f)
            d["source"] = p.split("_")[1][0]
            res.append(d)
    for p in ["refutations_B.csv", "refutations_C.csv"]:
        f = RESULTS / p
        if f.exists():
            d = pd.read_csv(f)
            d["source"] = p.split("_")[1][0]
            ref.append(d)
    return pd.concat(res, ignore_index=True), pd.concat(ref, ignore_index=True)


def build_master(refs: dict, artifact_refuters=None) -> pd.DataFrame:
    """One row per (method, scenario) estimate in results_A..D with bias against each
    reference, coverage, CI width, same-method shifts, runtime and refutation counts."""
    res, ref = load_team_results()
    res = res[~res.method.str.startswith("benchmark")].copy()
    res["ci_width"] = res.ci_high - res.ci_low
    for k, v in refs.items():
        res[f"bias_vs_{k}"] = res.estimate - v
        res[f"rel_bias_vs_{k}_%"] = 100 * (res.estimate - v) / v
        res[f"covers_{k}"] = (res.ci_low <= v) & (v <= res.ci_high)
    piv = res.pivot_table(index=["source", "method"], columns="scenario", values="estimate")
    res = res.merge((piv["S2"] - piv["S1"]).rename("shift_S2_minus_S1").reset_index(),
                    on=["source", "method"], how="left")
    res = res.merge((piv["S3"] - piv["S2"]).rename("shift_S3_minus_S2").reset_index(),
                    on=["source", "method"], how="left")
    # refutations: map refutation method labels to results method labels
    alias = {"ipw_dowhy": "ipw", "ipw_own": "ipw", "regression_dowhy": "regression_adjustment"}
    ref = ref.copy()
    ref["method_key"] = ref.method.map(lambda m: alias.get(m, m))
    artifact_refuters = artifact_refuters or set()
    ref["artifact"] = ref.apply(lambda r: (r.method, r.refuter) in artifact_refuters, axis=1)
    agg = (ref[~ref.artifact].groupby(["source", "method_key", "scenario"])
           .agg(refutations_run=("passed", "size"), refutations_passed=("passed", "sum"))
           .reset_index().rename(columns={"method_key": "method"}))
    res = res.merge(agg, on=["source", "method", "scenario"], how="left")
    return res


# ====================================================================== CLI
def _cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["population", "mc", "boot", "mlmc"])
    ap.add_argument("--methods", default="LinearDML,TLearner,XLearner")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=None, help="rows per replicate (default: size of S1)")
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if a.task == "population":
        pop, smd = population_values()
        pop.to_csv(RESULTS / "D_population_values.csv", index=False)
        smd.to_csv(RESULTS / "D_full_data_balance.csv", index=False)
        print(pop.round(6).to_string(index=False))
        print(smd.round(4).to_string(index=False))
        return
    n = a.n or len(load("S1_PARQUET", columns=[C.TREATMENT]))
    reps = range(a.start, a.start + a.reps)
    t0 = time.time()
    if a.task == "mlmc":
        mc_ml(reps, a.methods.split(","), n, a.out or RESULTS / "D_mc_ml.csv")
        print(f"done in {time.time() - t0:.0f}s")
        return
    if a.task == "mc":
        df = run_parallel(_mc_one, [(r, n) for r in reps], a.workers)
        out = a.out or RESULTS / f"D_mc_analytic_{a.start}.csv"
    else:
        df = run_parallel(_boot_one, [(r, n, a.B) for r in reps], a.workers)
        out = a.out or RESULTS / f"D_mc_bootstrap_{a.start}.csv"
    df.to_csv(out, index=False)
    print(f"saved {out} ({len(df)} rows) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    _cli()
