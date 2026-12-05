"""
Person C: ML estimators, heterogeneity (CATE), policy value and validation.

Used by notebooks/dev/03_heterogeneous_policy.ipynb.
All public functions are pure: they take numpy arrays / DataFrames and return results.

Methods
-------
- LinearDML       (EconML, cross-fitted, LightGBM nuisances)  -> ATE + analytic CI
- CausalForestDML (EconML, cross-fitted, LightGBM nuisances)  -> ATE + doubly robust CI
- T-learner       (EconML metalearners, LightGBM)             -> ATE + bootstrap CI
- X-learner       (EconML metalearners, LightGBM)             -> ATE + bootstrap CI
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from lightgbm import LGBMClassifier, LGBMRegressor
from econml.dml import CausalForestDML, LinearDML
from econml.metalearners import TLearner, XLearner

warnings.filterwarnings("ignore")

_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy 2.x / 1.x

METHODS = ["LinearDML", "CausalForestDML", "TLearner", "XLearner"]


# --------------------------------------------------------------------------------------
# Model factories
# --------------------------------------------------------------------------------------
def _reg(nuis, seed):
    return LGBMRegressor(**nuis, random_state=seed)


def _clf(nuis, seed):
    return LGBMClassifier(**nuis, random_state=seed)


def build_estimator(method, nuis, seed, cv=3, forest_params=None):
    """Return an unfitted EconML estimator. Outcome is binary (visit) -> regression nuisance
    (a linear-probability style model of E[Y|X]); treatment is binary -> classifier."""
    forest_params = forest_params or {}
    if method == "LinearDML":
        return LinearDML(model_y=_reg(nuis, seed), model_t=_clf(nuis, seed),
                         discrete_treatment=True, cv=cv, random_state=seed)
    if method == "CausalForestDML":
        return CausalForestDML(model_y=_reg(nuis, seed), model_t=_clf(nuis, seed),
                               discrete_treatment=True, cv=cv, random_state=seed,
                               **forest_params)
    if method == "TLearner":
        return TLearner(models=_reg(nuis, seed))
    if method == "XLearner":
        return XLearner(models=_reg(nuis, seed), propensity_model=_clf(nuis, seed),
                        cate_models=_reg(nuis, seed))
    raise ValueError(method)


def fit_estimator(method, X, T, Y, nuis, seed, cv=3, forest_params=None):
    est = build_estimator(method, nuis, seed, cv, forest_params)
    est.fit(np.asarray(Y), np.asarray(T), X=np.asarray(X))
    return est


# --------------------------------------------------------------------------------------
# ATE with CI
# --------------------------------------------------------------------------------------
def ate_with_ci(method, est, X, T=None, Y=None, nuis=None, seed=0, n_boot=0, alpha=0.05):
    """Return (estimate, ci_low, ci_high, ci_method).

    - LinearDML: analytic CI of the average of the linear CATE over the sample.
    - CausalForestDML: doubly robust ATE and its standard error (est.ate_, est.ate_stderr_).
      We do NOT bootstrap forests (project compute rule).
    - T/X-learner: no built-in inference -> bootstrap SE (refit n_boot times), normal CI
      centred on the full-sample estimate (percentile CIs are skewed by LightGBM overfitting
      duplicated rows).
      If n_boot == 0, CI is NaN.
    """
    X = np.asarray(X)
    z = stats.norm.ppf(1 - alpha / 2)
    if method == "LinearDML":
        lo, hi = est.ate_interval(X, alpha=alpha)
        return float(est.ate(X)), float(lo), float(hi), "analytic (LinearDML)"
    if method == "CausalForestDML":
        a, se = float(np.ravel(est.ate_)[0]), float(np.ravel(est.ate_stderr_)[0])
        return a, a - z * se, a + z * se, "doubly robust normal (CausalForestDML)"
    point = float(est.effect(X).mean())
    if n_boot and n_boot > 0:
        rng = np.random.default_rng(seed)
        T, Y = np.asarray(T), np.asarray(Y)
        n = len(Y)
        boots = []
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            e_b = fit_estimator(method, X[idx], T[idx], Y[idx], nuis, seed + b + 1)
            boots.append(e_b.effect(X[idx]).mean())
        se = float(np.std(boots, ddof=1))
        return point, point - z * se, point + z * se, f"bootstrap SE, normal (B={n_boot})"
    return point, np.nan, np.nan, "none"


# --------------------------------------------------------------------------------------
# Honest CATE evaluation on the randomized hold-out
# --------------------------------------------------------------------------------------
def uplift_curves(tau_hat, T, Y, n_points=100):
    """Qini and uplift curves on a randomized sample, users sorted by predicted uplift (desc).

    Returns DataFrame with columns:
      frac          share of users targeted (top by tau_hat)
      qini          incremental visits among the targeted:  Y_t - Y_c * N_t / N_c
      uplift        (mean Y_t - mean Y_c in targeted group) * n_targeted
      random_qini   straight line from 0 to qini(1)  (random targeting)
    """
    tau_hat, T, Y = np.asarray(tau_hat), np.asarray(T).astype(float), np.asarray(Y).astype(float)
    order = np.argsort(-tau_hat, kind="mergesort")
    T, Y = T[order], Y[order]
    n = len(T)
    cum_t, cum_c = np.cumsum(T), np.cumsum(1 - T)
    cum_yt, cum_yc = np.cumsum(Y * T), np.cumsum(Y * (1 - T))
    fracs = np.linspace(0, 1, n_points + 1)[1:]
    k = np.maximum((fracs * n).round().astype(int) - 1, 0)
    nt, nc = cum_t[k], np.maximum(cum_c[k], 1)
    qini = cum_yt[k] - cum_yc[k] * nt / nc
    uplift = (cum_yt[k] / np.maximum(nt, 1) - cum_yc[k] / nc) * (k + 1)
    out = pd.DataFrame({"frac": np.r_[0, fracs], "qini": np.r_[0, qini], "uplift": np.r_[0, uplift]})
    out["random_qini"] = out["frac"] * out["qini"].iloc[-1]
    return out


def uplift_metrics(tau_hat, T, Y, n_points=100):
    """Scalar summaries (all divided by n so they are per-user and comparable across samples).

    qini_coef : average gap between Qini curve and random line (per user). > 0 means the
                model ranks better than random. 0 means no useful ranking.
    auuc      : area under the uplift curve (per user).
    auuc_random : AUUC of random targeting (= overall ATE / 2).
    """
    c = uplift_curves(tau_hat, T, Y, n_points)
    n = len(T)
    qini_coef = _trapz(c["qini"] - c["random_qini"], c["frac"]) / n
    auuc = _trapz(c["uplift"], c["frac"]) / n
    auuc_rand = _trapz(c["random_qini"], c["frac"]) / n
    return {"qini_coef": qini_coef, "auuc": auuc, "auuc_random": auuc_rand}


def qini_bootstrap_ci(tau_hat, T, Y, n_boot=50, seed=0, alpha=0.05, n_points=50):
    """Bootstrap CI for the Qini coefficient on the hold-out (resample users)."""
    rng = np.random.default_rng(seed)
    tau_hat, T, Y = np.asarray(tau_hat), np.asarray(T), np.asarray(Y)
    n = len(T)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(uplift_metrics(tau_hat[idx], T[idx], Y[idx], n_points)["qini_coef"])
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def decile_calibration(tau_hat, T, Y, q=10, alpha=0.05):
    """Predicted vs observed uplift per decile of predicted uplift (decile 1 = highest).
    Observed uplift = difference in means within the decile (valid: hold-out is randomized).
    CI uses the Welch (unequal variance) standard error."""
    tau_hat, T, Y = np.asarray(tau_hat), np.asarray(T), np.asarray(Y).astype(float)
    ranks = pd.Series(-tau_hat).rank(method="first")
    dec = pd.qcut(ranks, q, labels=np.arange(1, q + 1)).astype(int).values
    z = stats.norm.ppf(1 - alpha / 2)
    rows = []
    for d in range(1, q + 1):
        m = dec == d
        y1, y0 = Y[m & (T == 1)], Y[m & (T == 0)]
        obs = y1.mean() - y0.mean()
        se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
        rows.append({"decile": d, "n": int(m.sum()), "n_treated": len(y1), "n_control": len(y0),
                     "control_visits": int(y0.sum()),
                     "predicted": tau_hat[m].mean(), "observed": obs, "se": se,
                     "ci_low": obs - z * se, "ci_high": obs + z * se})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Policy value (IPW with the known randomization probability)
# --------------------------------------------------------------------------------------
def policy_value(tau_hat, T, Y, p, ks=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0), alpha=0.05):
    """Value of 'treat the top k% by predicted uplift' on the randomized hold-out.

    With known assignment probability p = P(T=1), the per-user IPW uplift score is
        s_i = Y_i T_i / p - Y_i (1 - T_i) / (1 - p),     E[s_i | X] = tau(X)
    Gain of policy pi over treat-none = mean(pi_i * s_i)            (analytic SE)
    Gain of policy pi over treat-all  = mean((pi_i - 1) * s_i)      (analytic SE)
    Reported per 1,000 users in the population.
    'per_ad' = incremental visits per ad actually shown (gain_vs_none / k) = break-even
    cost per ad, in units of the value of one visit.
    """
    tau_hat, T, Y = np.asarray(tau_hat), np.asarray(T).astype(float), np.asarray(Y).astype(float)
    n = len(Y)
    s = Y * T / p - Y * (1 - T) / (1 - p)
    ate = s.mean()
    z = stats.norm.ppf(1 - alpha / 2)
    order = np.argsort(-tau_hat, kind="mergesort")
    rows = []
    for k in ks:
        pi = np.zeros(n)
        pi[order[: int(round(k * n))]] = 1
        g_none, g_all = pi * s, (pi - 1) * s
        gn, sn = g_none.mean(), g_none.std(ddof=1) / np.sqrt(n)
        ga, sa = g_all.mean(), g_all.std(ddof=1) / np.sqrt(n)
        rows.append({
            "k": k,
            "gain_vs_none_per1000": 1000 * gn,
            "gain_vs_none_ci_low": 1000 * (gn - z * sn), "gain_vs_none_ci_high": 1000 * (gn + z * sn),
            "random_targeting_per1000": 1000 * k * ate,
            "gain_vs_all_per1000": 1000 * ga,
            "gain_vs_all_ci_low": 1000 * (ga - z * sa), "gain_vs_all_ci_high": 1000 * (ga + z * sa),
            "share_of_treat_all_gain": gn / ate if ate != 0 else np.nan,
            "visits_per_ad": gn / k,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Ranking agreement between models trained on S1 vs S2/S3
# --------------------------------------------------------------------------------------
def ranking_agreement(tau_ref, tau_other, top=0.2):
    tau_ref, tau_other = np.asarray(tau_ref), np.asarray(tau_other)
    rho = stats.spearmanr(tau_ref, tau_other).statistic
    n = len(tau_ref)
    kk = int(round(top * n))
    a = set(np.argsort(-tau_ref)[:kk]); b = set(np.argsort(-tau_other)[:kk])
    return {"spearman": float(rho), f"top{int(top*100)}_overlap": len(a & b) / kk}


# --------------------------------------------------------------------------------------
# Refutations
# --------------------------------------------------------------------------------------
def _pval(orig, sims):
    sims = np.asarray(sims, dtype=float)
    sd = sims.std(ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return np.nan
    return float(2 * (1 - stats.norm.cdf(abs(orig - sims.mean()) / sd)))


def _passed(refuter, p):
    """Placebo: good if original estimate is far from placebo distribution (p < 0.05).
    Random common cause / data subset: good if original is consistent with new ones (p >= 0.05)."""
    if not np.isfinite(p):
        return None
    return bool(p < 0.05) if refuter == "placebo_treatment" else bool(p >= 0.05)


def refute_dowhy(df, covs, treat, outcome, method, nuis, seed, n_sims=10, cv=3, forest_params=None):
    """Run DoWhy's placebo, random-common-cause and data-subset refuters with an EconML
    estimator. Raises if the DoWhy/EconML combination fails (caller falls back to manual)."""
    from dowhy import CausalModel
    d = df[covs + [treat, outcome]].copy()
    d[treat] = d[treat].astype(bool)
    model = CausalModel(data=d, treatment=treat, outcome=outcome,
                        common_causes=covs, effect_modifiers=covs)
    ident = model.identify_effect(proceed_when_unidentifiable=True)
    init = {"model_y": _reg(nuis, seed), "model_t": _clf(nuis, seed),
            "discrete_treatment": True, "cv": cv, "random_state": seed}
    if method == "CausalForestDML":
        init.update(forest_params or {})
    est = model.estimate_effect(ident, method_name=f"backdoor.econml.dml.{method}",
                                method_params={"init_params": init, "fit_params": {}})
    orig = float(est.value)
    rows = []
    specs = [("placebo_treatment", "placebo_treatment_refuter", {"placebo_type": "permute"}),
             ("random_common_cause", "random_common_cause", {}),
             ("data_subset", "data_subset_refuter", {"subset_fraction": 0.8})]
    for name, mname, kw in specs:
        r = model.refute_estimate(ident, est, method_name=mname, num_simulations=n_sims,
                                  random_seed=seed, **kw)
        p = r.refutation_result.get("p_value", np.nan) if r.refutation_result else np.nan
        p = float(p) if p is not None else np.nan
        rows.append({"method": method, "refuter": name, "original_estimate": orig,
                     "new_estimate": float(r.new_effect), "p_value": p,
                     "passed": _passed(name, p),
                     "notes": f"DoWhy {mname}, {n_sims} sims; rel_change={(float(r.new_effect)-orig)/orig:+.1%}"})
    return rows


def refute_manual(df, covs, treat, outcome, method, nuis, seed, n_sims=10, cv=3, forest_params=None):
    """Manual versions of the same three refuters (used if DoWhy + EconML fails)."""
    rng = np.random.default_rng(seed)
    X, T, Y = df[covs].to_numpy(), df[treat].to_numpy(), df[outcome].to_numpy()

    def ate(Xa, Ta, Ya, s):
        e = fit_estimator(method, Xa, Ta, Ya, nuis, s, cv, forest_params)
        return float(e.effect(Xa).mean())

    orig = ate(X, T, Y, seed)
    sims = {"placebo_treatment": [], "random_common_cause": [], "data_subset": []}
    n = len(Y)
    for b in range(n_sims):
        s = seed + 100 + b
        sims["placebo_treatment"].append(ate(X, rng.permutation(T), Y, s))
        Xr = np.column_stack([X, rng.normal(size=n)])
        sims["random_common_cause"].append(ate(Xr, T, Y, s))
        idx = rng.choice(n, int(0.8 * n), replace=False)
        sims["data_subset"].append(ate(X[idx], T[idx], Y[idx], s))
    rows = []
    for name, v in sims.items():
        p = _pval(orig, v)
        rows.append({"method": method, "refuter": name, "original_estimate": orig,
                     "new_estimate": float(np.mean(v)), "p_value": p, "passed": _passed(name, p),
                     "notes": f"manual {name}, {n_sims} sims (DoWhy+EconML fallback); rel_change={(np.mean(v)-orig)/orig:+.1%}"})
    return rows


def refute(df, covs, treat, outcome, method, nuis, seed, n_sims=10, cv=3, forest_params=None,
           use_dowhy=True):
    if use_dowhy:
        try:
            return refute_dowhy(df, covs, treat, outcome, method, nuis, seed, n_sims, cv, forest_params)
        except Exception as e:  # noqa: BLE001
            print(f"  DoWhy refuters failed for {method} ({type(e).__name__}: {e}); using manual.")
    return refute_manual(df, covs, treat, outcome, method, nuis, seed, n_sims, cv, forest_params)


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter(); return self

    def __exit__(self, *a):
        self.sec = time.perf_counter() - self.t0
