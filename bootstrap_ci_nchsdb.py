"""
Bootstrap confidence intervals for NCHSDB
=========================================
Mean and percentile 95% CI of the agreement metrics, F1 per stage and the
clinical differences (YASA - human), overall and per age group, sex, race and
ethnicity. The cohort has one row per patient, so resampling rows is
resampling patients. The group means are NOT adjusted for age; the adjusted
comparison is in gamlss_nchsdb.py.

Requires nchsdb_cohort_main.csv (from nchsdb_cohort.py). If the pilot's
bootstrap_ci.csv exists, the two datasets are also put side by side.

Outputs (in Nchsdb/results/):
  bootstrap_ci_nchsdb.csv     group, metric, n, mean, CI
  nchsdb_vs_sleepedf.csv      the overall means and CIs of both datasets
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd

RESULTS_DIR = "C:/Users/karic/Documents/Mara/Projekat/Nchsdb/results"
PILOT_CI_CSV = "C:/Users/karic/Documents/Mara/Projekat/Sleep Cassette/results/bootstrap_ci.csv"
N_BOOT = 10_000
CHUNK = 500      # replicates per step, keeps memory use low
SEED = 20261002  # same as the pilot

METRICS = ["accuracy", "kappa", "macro_f1",
           "f1_WAKE", "f1_N1", "f1_N2", "f1_N3", "f1_REM",
           "TST_diff_min", "SE_diff_pct", "REM_lat_diff_min", "WASO_diff_min",
           "accuracy_agesex", "agesex_minus_default"]
GROUPINGS = ["age_group", "sex", "race_group", "ethnicity_group"]


def bootstrap_means(values, rng):
    """Percentile 95% CI of the column means. Missing values (e.g. REM
    latency without any REM) are left out of the mean of their column."""
    valid = ~np.isnan(values)
    filled = np.where(valid, values, 0.0)
    n = len(values)
    means = []
    for _ in range(N_BOOT // CHUNK):
        w = rng.multinomial(n, np.full(n, 1 / n), size=CHUNK).astype(float)
        with np.errstate(invalid="ignore"):
            means.append((w @ filled) / (w @ valid.astype(float)))
    return np.nanpercentile(np.vstack(means), [2.5, 97.5], axis=0)


def main():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "nchsdb_cohort_main.csv"), dtype={"file_id": str})
    # A stage the human never scored has F1 = 0 by convention, which says
    # nothing about YASA, so it is treated as missing here.
    for stage in ("WAKE", "N1", "N2", "N3", "REM"):
        df.loc[df[f"n_true_{stage}"] == 0, f"f1_{stage}"] = np.nan
    df["agesex_minus_default"] = df["accuracy_agesex"] - df["accuracy"]

    groups = [("all", "all", df)]
    for col in GROUPINGS:
        groups += [(col, level, g) for level, g in df.groupby(col)]

    rng = np.random.default_rng(SEED)
    rows = []
    for grouping, level, g in groups:
        values = g[METRICS].to_numpy(dtype=float)
        lo, hi = bootstrap_means(values, rng)
        for i, m in enumerate(METRICS):
            rows.append({"grouping": grouping, "group": level, "metric": m, "n": int(g[m].notna().sum()),
                         "mean": g[m].mean(), "ci95_low": lo[i], "ci95_high": hi[i]})
    out = pd.DataFrame(rows)
    out_path = os.path.join(RESULTS_DIR, "bootstrap_ci_nchsdb.csv")
    out.to_csv(out_path, index=False)

    print(f"{len(df)} patients, {N_BOOT} resamples (seed {SEED})\n\n=== Overall ===")
    overall = out[out["grouping"] == "all"].drop(columns=["grouping", "group"])
    print(overall.round(3).to_string(index=False))
    print("\n=== Accuracy per group (not adjusted for age) ===")
    print(out[(out["metric"] == "accuracy") & (out["grouping"] != "all")]
          .drop(columns="metric").round(3).to_string(index=False))
    print(f"\nSaved {out_path}")

    if os.path.exists(PILOT_CI_CSV):
        pilot = pd.read_csv(PILOT_CI_CSV)[["metric", "mean", "ci95_low", "ci95_high"]]
        both = pilot.merge(overall.drop(columns="n"), on="metric", suffixes=("_sleepedf", "_nchsdb"))
        both_path = os.path.join(RESULTS_DIR, "nchsdb_vs_sleepedf.csv")
        both.to_csv(both_path, index=False)
        print("\n=== Sleep-EDF (healthy adults) vs NCHSDB (clinical, mostly children) ===")
        print(both.round(3).to_string(index=False))
        print("The datasets also differ in EEG channel, scorers and analysis window, "
              "so the difference is not an effect of age alone.")
        print(f"Saved {both_path}")


if __name__ == "__main__":
    main()
