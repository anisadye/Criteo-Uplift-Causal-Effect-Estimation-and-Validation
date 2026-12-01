"""Build the main sample, randomized hold-out, and scenarios S1, S2, S3. Owner: Person A.

Steps (all settings come from config.py):
    1. S1 benchmark: difference in means on the FULL data, with a 95% CI.
    2. Draw the main sample (MAIN_SAMPLE_SIZE rows) and give each row a uid.
    3. Split off the randomized hold-out (HOLDOUT_FRAC) BEFORE any confounding.
    4. S1 = the remaining randomized part (the training data for every method).
    5. S2 = S1 after dropping treated users with a covariate-dependent probability.
    6. S3 = S2 without HIDDEN_COVARIATE.
    7. Save everything as Parquet and write results/results_A.csv
       (benchmark + naive estimates per scenario, in the shared schema).

Usage:  python src/build_scenarios.py        (from the repo root)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402

KEEP_COLS = C.FEATURES + [C.TREATMENT, C.OUTCOME, C.SECONDARY_OUTCOME] + C.POST_TREATMENT


# ---------------------------------------------------------------- helpers
def diff_in_means(t: np.ndarray, y: np.ndarray, z: float = 1.96) -> dict:
    """Difference in means with an analytic (Neyman) standard error."""
    y1, y0 = y[t == 1], y[t == 0]
    est = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    return {"estimate": est, "ci_low": est - z * se, "ci_high": est + z * se, "se": se,
            "n": len(y), "n_treated": len(y1), "n_control": len(y0)}


def confounding_score(d: pd.DataFrame) -> np.ndarray:
    """Average of rank-standardized confounders (mean 0, var ~1), signed toward visit."""
    parts = []
    for f in C.CONFOUNDERS:
        r = rankdata(d[f].to_numpy()) / len(d) - 0.5
        parts.append(C.CONF_SIGNS[f] * r * np.sqrt(12))
    return np.mean(parts, axis=0)


def result_row(scenario, method, r, t0, notes="") -> dict:
    return {"scenario": scenario, "method": method, "estimand": "ATE",
            "estimate": r["estimate"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
            "ci_method": "analytic (Neyman SE)", "runtime_sec": round(time.time() - t0, 2),
            "notes": notes}


# ---------------------------------------------------------------- main steps
def benchmark_full() -> dict:
    t0 = time.time()
    full = pd.read_parquet(C.FULL_PARQUET, columns=[C.TREATMENT, C.OUTCOME])
    r = diff_in_means(full[C.TREATMENT].to_numpy(), full[C.OUTCOME].to_numpy())
    r["t0"] = t0
    print(f"[S1 benchmark] full data n={r['n']:,}: ATE = {r['estimate']:.5f} "
          f"(95% CI {r['ci_low']:.5f} to {r['ci_high']:.5f})")
    return r


def draw_main_sample() -> pd.DataFrame:
    full = pd.read_parquet(C.FULL_PARQUET, columns=KEEP_COLS)
    main = full.sample(n=C.MAIN_SAMPLE_SIZE, random_state=C.SEED).reset_index(drop=True)
    main.insert(0, C.ID_COL, np.arange(len(main)))
    print(f"[main] {len(main):,} rows drawn (seed={C.SEED}), "
          f"treatment ratio {main[C.TREATMENT].mean():.4f}")
    return main


def split_holdout(main: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(C.SEED)
    is_hold = rng.random(len(main)) < C.HOLDOUT_FRAC
    holdout = main[is_hold].reset_index(drop=True)
    train = main[~is_hold].reset_index(drop=True)
    print(f"[split] hold-out {len(holdout):,} rows / train (S1) {len(train):,} rows")
    return train, holdout


def build_s2(s1: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(C.SEED + 1)
    t = s1[C.TREATMENT].to_numpy()
    p_keep_treated = expit(C.CONF_A + C.CONF_B * confounding_score(s1))
    keep_p = np.where(t == 1, p_keep_treated, 1.0)
    kept = rng.random(len(s1)) < keep_p
    s2 = s1[kept].reset_index(drop=True)

    # Exact propensity in S2: P(T=1 | x, kept) = pi*p(x) / (pi*p(x) + (1-pi)),
    # with pi = the randomized treatment ratio in S1.
    pi = t.mean()
    pk = p_keep_treated[kept]
    true_ps = pd.DataFrame({C.ID_COL: s2[C.ID_COL], "true_ps": pi * pk / (pi * pk + (1 - pi))})
    print(f"[S2] kept {len(s2):,} of {len(s1):,} rows, treatment share "
          f"{s2[C.TREATMENT].mean():.4f}, true propensity 1-99%: "
          f"{np.percentile(true_ps.true_ps, 1):.3f} to {np.percentile(true_ps.true_ps, 99):.3f}")
    return s2, true_ps


def main() -> None:
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    bench = benchmark_full()
    rows.append(result_row("S1", "benchmark: difference in means (full data)", bench, bench["t0"],
                           f"n={bench['n']:,}; the reference answer for all scenarios"))

    main_df = draw_main_sample()
    s1, holdout = split_holdout(main_df)
    s2, true_ps = build_s2(s1)
    s3 = s2.drop(columns=[C.HIDDEN_COVARIATE])

    for name, d, path in [("S1", s1, C.S1_PARQUET), ("S2", s2, C.S2_PARQUET),
                          ("S3", s3, C.S3_PARQUET), ("hold-out", holdout, C.HOLDOUT_PARQUET)]:
        d.to_parquet(path, index=False)
        print(f"[save] {name:8s} -> {path.name} ({len(d):,} rows, {d.shape[1]} cols)")
    true_ps.to_parquet(C.S2_TRUE_PS_PARQUET, index=False)

    print("\n[naive estimates vs benchmark]")
    for name, d in [("S1", s1), ("S2", s2), ("S3", s3)]:
        t0 = time.time()
        r = diff_in_means(d[C.TREATMENT].to_numpy(), d[C.OUTCOME].to_numpy())
        bias = r["estimate"] - bench["estimate"]
        covers = r["ci_low"] <= bench["estimate"] <= r["ci_high"]
        print(f"  {name}: naive ATE = {r['estimate']:.5f}  bias = {bias:+.5f} "
              f"({100 * bias / bench['estimate']:+.0f}% of benchmark)  CI covers benchmark: {covers}")
        rows.append(result_row(name, "naive difference in means", r, t0,
                               f"n={r['n']:,}; bias vs benchmark {bias:+.5f}"))

    out = pd.DataFrame(rows, columns=C.RESULTS_COLUMNS)
    out.to_csv(C.RESULTS_DIR / "results_A.csv", index=False)
    print(f"\n[save] results -> {C.RESULTS_DIR / 'results_A.csv'}")


if __name__ == "__main__":
    main()
