"""Shared project configuration. Owner: Person A.

Locked after Checkpoint 1: nobody changes these values without telling the team.
Everyone imports paths and settings from here instead of hard-coding them.
"""

from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

FULL_PARQUET = DATA_DIR / "criteo_full.parquet"   # all 13,979,592 rows (v2.1)
DEV_PARQUET = DATA_DIR / "dev_sample.parquet"     # 20k rows for fast coding
S1_PARQUET = DATA_DIR / "s1_randomized.parquet"   # 70% train part, randomized
S2_PARQUET = DATA_DIR / "s2_confounded.parquet"   # confounded, all covariates
S3_PARQUET = DATA_DIR / "s3_hidden.parquet"       # same rows as S2, HIDDEN_COVARIATE dropped
HOLDOUT_PARQUET = DATA_DIR / "holdout.parquet"    # 30% randomized hold-out: evaluation ONLY
S2_TRUE_PS_PARQUET = DATA_DIR / "s2_true_propensity.parquet"  # diagnostics ONLY, never a model input

# ---------------------------------------------------------------- sampling
SEED = 42
DEV_SAMPLE_SIZE = 20_000
MAIN_SAMPLE_SIZE = 200_000        # drop to 100_000 if a method is too slow
HOLDOUT_FRAC = 0.30               # reserved BEFORE building S2/S3

# ---------------------------------------------------------------- variables
TREATMENT = "treatment"           # randomized assignment (1 = targeted)
OUTCOME = "visit"                 # primary outcome
SECONDARY_OUTCOME = "conversion"  # stretch only (very rare)
FEATURES = [f"f{i}" for i in range(12)]
POST_TREATMENT = ["exposure"]     # affected by treatment: NEVER use as a covariate
ID_COL = "uid"                    # row id, links S2/S3 rows to S2_TRUE_PS_PARQUET

DOCUMENTED_TREATMENT_RATIO = 0.85  # Criteo v2.1 design ratio (SRM check, policy weights)

# ---------------------------------------------------------------- confounding scheme (S2, S3)
# Treated users are kept with probability sigmoid(CONF_A + CONF_B * score(x)),
# where score is the average of rank-standardized confounders, signed so that a
# higher score means a higher baseline visit rate. All control users are kept.
# Effect: the remaining treated group over-represents likely visitors, so the
# naive difference in means is biased upward (like real-world targeting).
CONFOUNDERS = ["f8", "f9"]          # the two strongest predictors of visit (AUC 0.93, 0.89)
CONF_SIGNS = {"f8": -1, "f9": +1}   # direction of each feature's association with visit
CONF_A = 0.0
CONF_B = 0.3                        # TODO: set from the strength grid (target bias 50-150% of ATE)

HIDDEN_COVARIATE = "f8"             # withheld from estimators in S3

COVARIATES_S1 = FEATURES
COVARIATES_S2 = FEATURES
COVARIATES_S3 = [f for f in FEATURES if f != HIDDEN_COVARIATE]

# ---------------------------------------------------------------- shared schemas (set by D)
RESULTS_COLUMNS = ["scenario", "method", "estimand", "estimate", "ci_low", "ci_high",
                   "ci_method", "runtime_sec", "notes"]
REFUTATION_COLUMNS = ["method", "scenario", "refuter", "original_estimate", "new_estimate",
                      "p_value", "passed", "notes"]
