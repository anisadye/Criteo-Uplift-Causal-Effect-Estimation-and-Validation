# Methods and decision rule (owner: D)

**Status:** final. Team decisions of Dec 6: the official benchmark is `R_design` = 0.0103 (section 2), and refutations are judged by the practical count (section 4, clarification (c)). The go-to rule does not depend on the reference, and the adjusted reference is still reported as a sensitivity check.

**Timing disclosure:** the plan asked for this document before any estimator ran. It was written after A's, B's and C's single-draw results were visible, and after D's Monte Carlo runs. To limit hindsight bias, the rule uses conventional thresholds. Three clarifications were added after the first run; each is marked below. The notebook (section 4.8) prints the outcome under the alternative choices too.

## 1. Target estimand

The target is the **ATE of assignment to targeting (ITT)** on `visit`, for the population of users in the Criteo Uplift v2.1 data. It is the same target in S1, S2 and S3. A's importance subsampling keeps every user's overall inclusion probability constant, so the covariate distribution and the CATE function are unchanged (checked: S2 vs S1 max |SMD| ≈ 0). Any gap between a method's S2/S3 estimate and its S1 estimate is therefore bias or noise, not a moved target.

`exposure` is post-treatment and is never a covariate.

## 2. Reference values (decided: `R_design` = 0.0103 is the official benchmark)

The plan used the full-data difference in means as "the" benchmark. B's balance checks, and D's full-data diagnostics, show the randomization is not perfect in the released data. All 12 covariates differ between arms (|SMD| ≤ 0.049, |z| up to 67, n = 13,979,592), and a propensity model reaches AUC 0.509 instead of 0.500. The imbalance is small, but the covariates predict visits very strongly (single-feature AUC up to 0.93), so adjustment moves the estimate a lot:

| Reference | Value | Assumes |
|---|---|---|
| `R_design`: full-data difference in means | 0.01034 (SE 0.00015) | randomization holds exactly |
| `R_adjusted`: full-data AIPW (logistic propensity and outcome models, all 12 covariates) | 0.00715 (SE 0.00013) | the observed covariates explain the imbalance |
| Other full-data adjusted values (Lin regression, IPW) | 0.00773, 0.00783 | same, with other model forms |

The two references differ by about 20 standard errors, and the adjusted reference itself varies by ±0.0004 across model forms. Neither can be verified from the data. **Team decision (Dec 6): `R_design` = 0.0103 is the official benchmark**, as in the plan and `results_A.csv`. Reasons: it needs no modelling choice (the adjusted value ranges from 0.0070 to 0.0078 across models), it is what A's, B's and C's results already use, and the go-to rule does not depend on it. `R_adjusted` is reported alongside as a sensitivity check. Slides should note that adjusted methods sit about 0.003 below 0.0103 *even in randomized S1*, so that gap reflects the benchmark question, not method failure.

## 3. Metrics

All metrics come from D's Monte Carlo (MC) study unless marked "single draw". In each replicate, a fresh S1-sized random sample (n = 139,882) is drawn from the full data, and S2/S3 are rebuilt with A's `importance_subsample` code and settings. There are 300 replicates for the classical estimators (D's numpy re-implementations of B's estimators: naive and regression reproduce `results_B.csv` exactly; IPW and AIPW match within 1e-4). C's EconML estimators, with C's exact settings, get 60 replicates (LinearDML, T, X) or 30 (CausalForestDML).

| Metric | Definition | Depends on reference? |
|---|---|---|
| **Confounding shift** | mean over replicates of (estimate in S2 − estimate in S1), same draw | No |
| **Hidden-confounder shift** | mean of (S3 − S1), same draw | No |
| **CI calibration** | mean analytic SE / MC standard deviation of the estimate (1 = calibrated, < 1 = over-confident) | No |
| Coverage of own estimand | share of 95% CIs covering the estimator's own full-data value (classical estimators only) | No |
| Bias, RMSE and coverage vs reference | against `R_design` and `R_adjusted` | Yes (reported both ways) |
| Refutations | placebo, random common cause, data subset (B and C files) | No |
| Runtime | seconds per fit at n ≈ 130k | No |

## 4. Decision rule (go-to method for an ATE)

Apply the steps in order.

1. **Removes designed confounding (required).** |confounding shift| ≤ 0.0005. That is 5% of `R_design` and 7% of `R_adjusted`, and about 5% of the naive shift of 0.0100.
2. **Honest uncertainty (required).** CI calibration ≥ 0.80 in every scenario, so a 95% CI covers at least about 88% when unbiased. With 60 replicates the ratio itself carries about ±9% error, so values near 0.80 are borderline. A ratio above 1.25 is flagged as *conservative* but not disqualifying. Methods with no analytic CI are "not verified".
3. **No genuine refutation failure (required).** This uses the *practical* count from section 5. A failure counts as genuine unless the estimate moved by 10% or less (random common cause, data subset), or there is documented evidence of a tool artifact. Only refutations of the *same* estimator count; B's `regression_dowhy` is additive OLS, so it does not count for Lin regression.
4. **Rank the methods that pass** by hidden-confounder shift |S3 − S1|. The *top group* is the best method plus every method that a **paired** test on the replicates both share (the same draws) cannot distinguish from it (z < 2). Inside the top group, one method is preferred to another on RMSE **only if it is better against both references** (paired comparison on shared replicates, |z| ≥ 2 under each). Otherwise the methods are tied.
5. **Tie-break** on runtime and on whether the method also gives usable CATEs (C's hold-out Qini and the S1-vs-S2 ranking agreement).

*Clarifications added after the first run (disclosed):*
- **(a)** The first draft said "then by RMSE against each reference" without saying what happens when the references disagree. Against `R_design`, the method with the highest average estimate wins, whatever its quality, so agreement across both references is now required.
- **(b)** The first version of step 4 compared methods as if their replicates were independent. They share the same draws, so the comparison is now paired. With the unpaired version, LinearDML and the causal forest looked tied.
- **(c)** Step 3 originally named the strict count as the default and the practical count as "reported alongside". The practical count is now operative. The reason: LinearDML's only strict failure is a +5% change (0.0004, about a quarter of its SE) on a 50k subsample, flagged because stochastic learners are refit many times. **Team decision (Dec 6): the practical count stands.** It is consequential: under the strict count LinearDML is ineligible, and the rule ends in a tie between CausalForestDML and Lin regression that step 5 cannot break.

The go-to recommendation is the top-ranked method, plus one fast, transparent cross-check method.

## 5. Refutation recipe and counting rule

The recipe is B's and C's: placebo treatment (permute T, expect the effect to vanish), random common cause (add a noise covariate, expect no change), and data subset (80% subsets, expect stability). Each runs on up to 50k rows per scenario. DoWhy's p-value tests whether the original value (for placebo: 0) is plausible under the simulated distribution, so **pass = p > 0.05**. DoWhy's normal test returns a one-tail probability, so this is roughly a 10% two-sided test.

Counting rules:
- **Strict count:** pass = p > 0.05. If DoWhy returns no p-value, pass = |change| ≤ 10% (B's fallback).
- **Practical count (reported alongside):** for random-common-cause and data-subset refuters, a change of ≤ 10% of the original estimate is not a failure even if p ≤ 0.05. With 50k rows and stochastic learners, tiny changes can be "significant".
- **Weak passes (noted, not changed):** B's DoWhy random-common-cause runs for IPW return exactly the original estimate (no p-value, so the 10% fallback applies). The ML data-subset tests pass with changes of +18% to +27% because their simulated spread is wide.
- **Documented artifact:** DoWhy 0.14's `PropensityScoreEstimator.fit` refits the propensity model only if the data has no `propensity_score` column. The first estimate writes that column, so placebo re-estimates reuse the propensity of the *real* treatment. D reproduced B's placebo values with the stale propensity: −0.0077 / −0.0196 / −0.0187 in S1 / S2 / S3, against B's −0.0061 / −0.0177 / −0.0178. With a refit propensity they are ≈ 0. B's own manual placebo, which refits, passes everywhere. These three rows are excluded from the counts and reported separately.

## 6. Results schemas (unchanged from the plan)

- **Results:** `scenario, method, estimand, estimate, ci_low, ci_high, ci_method, runtime_sec, notes`
- **Refutations:** `method, scenario, refuter, original_estimate, new_estimate, p_value, passed, notes`

Scenario is S1, S2 or S3. D merges everything into `results/master_table.csv`.

## 7. Deviations from the plan, and why

- **CI coverage study:** the plan said "repeat on ~100 subsamples of S1 and count coverage of the full-data benchmark". Subsamples of one S1 draw share that draw's luck, and coverage of `R_design` mixes CI quality with the reference problem. D instead draws independent samples from the full data and measures coverage of each estimator's own full-data value. Coverage of both references is reported as well.
- **Hold-out size:** A's hold-out is 60,118 rows (30% of the 200k main sample), not the planned ~1M. It contains only 365 control visits, so C's Qini and decile CIs are wide.
- **Analysis sample sizes:** S1 = 139,882 and S2/S3 = 127,563 rows, not 200k.
