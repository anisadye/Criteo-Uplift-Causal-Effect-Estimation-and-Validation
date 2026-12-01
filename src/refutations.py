"""DoWhy refutation tests (default recipe; adjust when D posts the final recipe).
Rows match results/refutations_B.csv:
method, scenario, refuter, original_estimate, new_estimate, p_value, passed, notes"""
import numpy as np
import pandas as pd
from scipy import stats
from src.dowhy_check import build_model
from src.classical import ipw


def _pval(r):
    res = getattr(r, "refutation_result", None)
    if isinstance(res, dict) and res.get("p_value") is not None:
        return float(res["p_value"])
    return float("nan")


def run_refutations(df, covs, scenario, n_sim=20, subset_fraction=0.8,
                    estimator="backdoor.propensity_score_weighting", label="ipw_dowhy"):
    model, estimand = build_model(df, covs)
    mp = ({"weighting_scheme": "ips_normalized_weight"}
          if "propensity_score_weighting" in estimator else None)
    effect = model.estimate_effect(estimand, method_name=estimator,
                                   method_params=mp, target_units="ate")
    tests = [("placebo_treatment_refuter",
              dict(placebo_type="permute", num_simulations=n_sim)),
             ("random_common_cause", dict(num_simulations=n_sim)),
             ("data_subset_refuter",
              dict(subset_fraction=subset_fraction, num_simulations=n_sim))]
    rows = []
    for name, kw in tests:
        try:
            r = model.refute_estimate(estimand, effect, method_name=name, **kw)
            p = _pval(r)
            orig, new = float(effect.value), float(r.new_effect)
            if np.isnan(p) and name != "placebo_treatment_refuter":
                # DoWhy gave no p-value (no variation across reruns): fall back to
                # "estimate moved by less than 10 percent"
                passed = bool(abs(new - orig) <= 0.1 * abs(orig))
                note_extra = "; no p-value from DoWhy, passed = |change| <= 10% of original"
            else:
                passed = (bool(p > 0.05) if not np.isnan(p) else None)
                note_extra = "; passed = p>0.05 (no significant change)"
            rows.append({"method": label, "scenario": scenario, "refuter": name,
                         "original_estimate": orig, "new_estimate": new,
                         "p_value": p, "passed": passed,
                         "notes": f"n_sim={n_sim}" + note_extra})
        except Exception as ex:
            rows.append({"method": label, "scenario": scenario, "refuter": name,
                         "original_estimate": float(effect.value), "new_estimate": np.nan,
                         "p_value": np.nan, "passed": None, "notes": f"FAILED: {ex}"})
    return pd.DataFrame(rows)


def manual_placebo(df, covs, scenario, n_sim=20, seed=0):
    """Manual placebo: permute treatment, re-estimate with our own IPW, n_sim times.
    A good estimator gives placebo effects centered on 0. Use this if DoWhy's
    placebo refuter misbehaves on confounded data."""
    rng = np.random.default_rng(seed)
    est = []
    for _ in range(n_sim):
        d = df.copy()
        d["treatment"] = rng.permutation(d["treatment"].values)
        est.append(ipw(d, covs, scenario)["estimate"])
    est = np.array(est)
    p = float(stats.ttest_1samp(est, 0.0).pvalue)
    return pd.DataFrame([{"method": "ipw_own", "scenario": scenario,
                          "refuter": "manual_placebo_permute",
                          "original_estimate": float(ipw(df, covs, scenario)["estimate"]),
                          "new_estimate": float(est.mean()), "p_value": p,
                          "passed": bool(p > 0.05),
                          "notes": f"n_sim={n_sim}; mean of permuted-treatment estimates; passed = p>0.05"}])