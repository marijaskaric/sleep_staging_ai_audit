"""
Analysis cohort for the NCHSDB statistics
=========================================
Run after yasa_nchsdb.py and before gamlss_nchsdb.py / bootstrap_ci_nchsdb.py.
Turns the per-study results into one row per patient, so that every row is
an independent observation:

  1. main analysis only: drop studies of infants under 2 months (sleep is
     scored by different rules at that age) and studies with less than 2 h of
     human-scored sleep;
  2. drop studies without age or a M/F sex label (needed by the model);
  3. keep the earliest remaining study of each patient. Repeat studies are not
     averaged, because they can be years apart and age is the main predictor.

The "sensitivity" cohort skips step 1, to show whether the conclusions depend
on those exclusions.

Outputs (in Nchsdb/results/):
  nchsdb_cohort_main.csv          one row per patient
  nchsdb_cohort_sensitivity.csv   same, without the step 1 exclusions
  nchsdb_cohort_flow.csv          number of studies left after each step
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import pandas as pd

RESULTS_DIR = "C:/Users/karic/Documents/Mara/Projekat/Nchsdb/results"
MIN_AGE_YEARS = 2 / 12
MIN_HUMAN_TST_MIN = 120

# Groups too small to estimate separately are pooled with the unknown ones.
RACE_GROUPS = {
    "White": "White",
    "Black or African American": "Black",
    "Asian": "Asian",
    "Multiple race": "Multiple",
}
ETHNICITY_GROUPS = {
    "Not Hispanic or Latino": "NotHispanic",
    "Hispanic or Latino": "Hispanic",
}
AGE_BINS = [0, 1, 2, 3, 5, 8, 12, 18, 200]
AGE_LABELS = ["<1", "1-2", "2-3", "3-5", "5-8", "8-12", "12-18", "18+"]


def build_cohort(df, main_analysis):
    """Returns (cohort, flow), flow being a list of (step, studies left)."""
    flow = [("studies processed by YASA", len(df))]
    if main_analysis:
        df = df[~(df["age_years"] < MIN_AGE_YEARS)]
        flow.append(("age >= 2 months", len(df)))
        df = df[df["TST_true_min"] >= MIN_HUMAN_TST_MIN]
        flow.append(("human-scored sleep >= 2 h", len(df)))
    df = df[df["age_years"].notna() & df["sex"].isin(["M", "F"])]
    flow.append(("age and sex known", len(df)))
    df = df.sort_values(["study_pat_id", "age_years", "sleep_study_id"]).drop_duplicates("study_pat_id")
    flow.append(("first study per patient", len(df)))

    df = df.copy()
    df["race_group"] = df["race"].map(RACE_GROUPS).fillna("OtherUnknown")
    df["ethnicity_group"] = df["ethnicity"].map(ETHNICITY_GROUPS).fillna("OtherUnknown")
    df["age_group"] = pd.cut(df["age_years"], AGE_BINS, right=False, labels=AGE_LABELS)
    return df, flow


def main():
    results = pd.read_csv(os.path.join(RESULTS_DIR, "yasa_nchsdb_results.csv"), dtype={"file_id": str})
    flows = []
    for name in ("main", "sensitivity"):
        cohort, flow = build_cohort(results, main_analysis=(name == "main"))
        path = os.path.join(RESULTS_DIR, f"nchsdb_cohort_{name}.csv")
        cohort.to_csv(path, index=False)
        flows += [{"cohort": name, "step": s, "n_studies": n} for s, n in flow]
        print(f"\n=== {name} cohort: {len(cohort)} patients -> {path} ===")
        for col in ("age_group", "sex", "race_group", "ethnicity_group"):
            print(cohort[col].value_counts(sort=(col != "age_group")).to_string(), "\n")
    flow_df = pd.DataFrame(flows)
    flow_df.to_csv(os.path.join(RESULTS_DIR, "nchsdb_cohort_flow.csv"), index=False)
    print(flow_df.to_string(index=False))


if __name__ == "__main__":
    main()
