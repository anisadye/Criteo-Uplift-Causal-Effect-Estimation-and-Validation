"""DoWhy identification + cross-check against the hand-written estimators."""
import pandas as pd
from dowhy import CausalModel

TREAT, OUTCOME = "treatment", "visit"


def build_model(df, covs, treat=TREAT, y=OUTCOME):
    data = df[covs + [treat, y]].copy()
    data[treat] = data[treat].astype(bool)      # DoWhy wants a boolean treatment
    model = CausalModel(data=data, treatment=treat, outcome=y, common_causes=covs)
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    return model, estimand


def dowhy_estimates(df, covs, scenario):
    """Linear regression and normalized IPW through DoWhy (sanity check only)."""
    model, estimand = build_model(df, covs)
    lin = model.estimate_effect(estimand, method_name="backdoor.linear_regression",
                                target_units="ate")
    ps = model.estimate_effect(estimand, method_name="backdoor.propensity_score_weighting",
                               method_params={"weighting_scheme": "ips_normalized_weight"},
                               target_units="ate")
    return pd.DataFrame([
        {"scenario": scenario, "method": "dowhy_linear_regression", "estimate": lin.value},
        {"scenario": scenario, "method": "dowhy_ipw_normalized", "estimate": ps.value},
    ])