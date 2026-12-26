"""
GAMLSS on NCHSDB: age, sex, race and ethnicity vs YASA accuracy
===============================================================
NCHSDB counterpart of gamlss_real_analysis.py. One row per patient:

  accuracy ~ pb(sqrt(age)) + sex + race + ethnicity      (Beta family)
  sigma    ~ pb(sqrt(age))

Differences from the pilot model:
  - sqrt(age): accuracy changes fastest in the first years of life, and most
    patients are under 18 while a few are adults. The square root spreads
    out the early ages, where the spline needs its flexibility.
  - sigma also depends on age, because accuracy varies much more between
    young children. A constant sigma would distort the tests.
  - race and ethnicity are included (reference: White, not Hispanic).

Each term is tested with a likelihood-ratio test (drop1). The same model is
then fitted on the sensitivity cohort (no exclusions for age < 2 months or
little sleep). The two cohorts run in parallel processes (about 1-2 min).

In the drop1 table the df of the age term is smaller than the df of the age
spline: without age in mu, the sigma spline becomes more flexible, and the
table shows the net difference between the two models.

For comparison, the model is also fitted without age, as if all patients were
the same age. If a group difference changes when age is left out, part of it
comes from the groups having different ages. The model with age stays the main
analysis.

Requires the two cohort files from nchsdb_cohort.py, and R + gamlss + rpy2.

Outputs (in Nchsdb/results/):
  gamlss_nchsdb_tests.csv       LRT per term, both cohorts
  gamlss_nchsdb_effects.csv     each group vs its reference: odds ratio and
                                difference in accuracy; column "model" says
                                whether it is adjusted for age
  gamlss_nchsdb_fit.csv         GAIC and R2 of the models with/without age
  gamlss_nchsdb_age_curve.csv   fitted curve + 5th-95th centile band (White,
                                not Hispanic, per sex), for plotting
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import contextlib
import io
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

# R lives in the conda env; see gamlss_real_analysis.py for why PATH is set.
ENV_DIR = r"C:\Users\karic\anaconda3\envs\yasa_env"
os.environ["R_HOME"] = os.path.join(ENV_DIR, "lib", "R")
os.environ["PATH"] = os.pathsep.join([
    os.path.join(ENV_DIR, "lib", "R", "bin", "x64"),
    os.path.join(ENV_DIR, "Library", "mingw-w64", "bin"),
    os.path.join(ENV_DIR, "Library", "usr", "bin"),
    os.path.join(ENV_DIR, "Library", "bin"),
    ENV_DIR,
    os.environ.get("PATH", ""),
])
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.packages import importr

RESULTS_DIR = "C:/Users/karic/Documents/Mara/Projekat/Nchsdb/results"
EPSILON = 1e-4  # Beta needs values strictly inside (0, 1), as in the pilot

pandas2ri.activate()
importr("gamlss")

ro.r("""
fit_model <- function(d) {
  d$sex <- relevel(factor(d$sex), ref = "F")
  d$race <- relevel(factor(d$race_group), ref = "White")
  d$ethnicity <- relevel(factor(d$ethnicity_group), ref = "NotHispanic")
  d$age_sqrt <- sqrt(d$age_years)
  dat <<- d
  ctl <<- gamlss.control(trace = FALSE, n.cyc = 100)
  model <<- gamlss(accuracy_beta ~ pb(age_sqrt) + sex + race + ethnicity,
                   sigma.formula = ~ pb(age_sqrt), family = BE(), data = dat, control = ctl)
  model_const_sigma <<- gamlss(accuracy_beta ~ pb(age_sqrt) + sex + race + ethnicity,
                               family = BE(), data = dat, control = ctl)
}
# Natural spline instead of pb(): the fit is nearly the same, but the model is
# fully parametric, so the standard errors of the group terms are valid.
group_effects <- function(with_age) {
  if (with_age) {
    m <- gamlss(accuracy_beta ~ splines::ns(age_sqrt, df = 5) + sex + race + ethnicity,
                sigma.formula = ~ splines::ns(age_sqrt, df = 5), family = BE(), data = dat, control = ctl)
  } else {
    m <- gamlss(accuracy_beta ~ sex + race + ethnicity, family = BE(), data = dat, control = ctl)
    model_no_age <<- m
  }
  if (!m$converged) stop("effects model did not converge")
  invisible(capture.output(s <- summary(m, type = "vcov", save = TRUE)))
  tab <- s$coef.table[seq_along(coef(m)), ]
  keep <- grepl("^(sex|race|ethnicity)", names(coef(m)))
  data.frame(term = names(coef(m))[keep], estimate = tab[keep, 1], se = tab[keep, 2], p = tab[keep, 4])
}
""")


def group_table(df, with_age):
    """Each group vs its reference: odds ratio and difference in accuracy."""
    eff = ro.r(f"group_effects({'TRUE' if with_age else 'FALSE'})").reset_index(drop=True)
    eff["odds_ratio"] = np.exp(eff["estimate"])
    eff["or_ci95_low"] = np.exp(eff["estimate"] - 1.96 * eff["se"])
    eff["or_ci95_high"] = np.exp(eff["estimate"] + 1.96 * eff["se"])
    # The same effect in accuracy points: shift every patient's prediction by
    # the coefficient (logit scale), keeping everything else, and average.
    fitted = np.asarray(ro.r(f"fitted({'model' if with_age else 'model_no_age'}, 'mu')"))
    factors = {"sex": df["sex"], "race": df["race_group"], "ethnicity": df["ethnicity_group"]}
    parts = {}
    for name, values in factors.items():
        coefs = {t[len(name):]: e for t, e in zip(eff["term"], eff["estimate"]) if t.startswith(name)}
        parts[name] = values.map(coefs).fillna(0).to_numpy(dtype=float)
    logit = np.log(fitted / (1 - fitted))

    def shift(term, b):
        name = next(n for n in factors if term.startswith(n))
        base = logit - parts[name]   # everyone moved to the reference level
        return (1 / (1 + np.exp(-(base + b))) - 1 / (1 + np.exp(-base))).mean()

    eff["accuracy_diff"] = [shift(t, b) for t, b in zip(eff["term"], eff["estimate"])]
    eff["diff_ci95_low"] = [shift(t, b - 1.96 * s) for t, b, s in zip(eff["term"], eff["estimate"], eff["se"])]
    eff["diff_ci95_high"] = [shift(t, b + 1.96 * s) for t, b, s in zip(eff["term"], eff["estimate"], eff["se"])]
    eff.insert(0, "model", "with_age" if with_age else "without_age")
    return eff


def analyse(cohort_name):
    df = pd.read_csv(os.path.join(RESULTS_DIR, f"nchsdb_cohort_{cohort_name}.csv"))
    df["accuracy_beta"] = df["accuracy"].clip(EPSILON, 1 - EPSILON)
    cols = ["accuracy_beta", "age_years", "sex", "race_group", "ethnicity_group"]
    ro.globalenv["input"] = pandas2ri.py2rpy(df[cols])
    print(f"\n################ {cohort_name} cohort: {len(df)} patients ################")
    ro.r("fit_model(input)")
    if not ro.r("model$converged")[0]:
        raise RuntimeError(f"GAMLSS did not converge on the {cohort_name} cohort")

    gaic = ro.r("c(GAIC(model), GAIC(model_const_sigma))")
    print(f"GAIC: sigma ~ age {gaic[0]:.1f}, constant sigma {gaic[1]:.1f} (lower is better)")
    print(f"Effective df of the age spline: {ro.r('edfAll(model)$mu[[1]]')[0]:.1f} "
          "(2 = straight line, on the sqrt(age) and logit scale)")
    # Normalised quantile residuals should look like N(0, 1).
    r = np.asarray(ro.r("resid(model)"))
    z = (r - r.mean()) / r.std()
    print(f"Residuals: mean {r.mean():.2f}, sd {r.std():.2f}, skewness {(z**3).mean():.2f}, "
          f"kurtosis {(z**4).mean():.2f} (ideal 0, 1, 0, 3)")

    tests = ro.r("""{ invisible(capture.output(d1 <- drop1(model, what = "mu")))
        data.frame(term = rownames(d1), df = d1[["Df"]], LRT = d1[["LRT"]], p = d1[["Pr(Chi)"]]) }""")
    tests = tests[tests["term"] != "<none>"].reset_index(drop=True)
    tests.insert(0, "cohort", cohort_name)
    print("\n=== Likelihood-ratio test per term ===")
    print(tests.to_string(index=False))

    eff = group_table(df, with_age=True)
    print("\n=== Group effects vs reference (F, White, not Hispanic), adjusted for age ===")
    print(eff.round(4).to_string(index=False))

    # The same without age, as if all patients were the same age.
    eff_no_age = group_table(df, with_age=False)
    print("\n=== The same WITHOUT age in the model ===")
    print(eff_no_age.round(4).to_string(index=False))
    fit = pd.DataFrame({"cohort": cohort_name, "model": ["with_age", "without_age"],
                        "GAIC": [ro.r(f"GAIC({m})")[0] for m in ("model", "model_no_age")],
                        "R2": [ro.r(f"Rsq({m})")[0] for m in ("model", "model_no_age")]})
    print("\n=== Fit with and without age (lower GAIC, higher R2 are better) ===")
    print(fit.round(3).to_string(index=False))
    print("\n=== Age per group (years) ===")
    for col in ("sex", "race_group", "ethnicity_group"):
        print(df.groupby(col)["age_years"].describe()[["count", "mean", "25%", "50%", "75%"]].round(1).to_string())

    effects = pd.concat([eff, eff_no_age])
    effects.insert(0, "cohort", cohort_name)
    return tests, effects, fit


def age_curve():
    """Fitted curve of the model fitted last."""
    curve = ro.r("""{
    grid <- expand.grid(age_years = seq(min(dat$age_years), max(dat$age_years), length.out = 300), sex = levels(dat$sex))
    grid$race <- factor("White", levels = levels(dat$race))
    grid$ethnicity <- factor("NotHispanic", levels = levels(dat$ethnicity))
    grid$age_sqrt <- sqrt(grid$age_years)
    invisible(capture.output(pa <- predictAll(model, newdata = grid[, c("age_sqrt", "sex", "race", "ethnicity")],
                                              data = dat, type = "response")))
    data.frame(age_years = grid$age_years, sex = as.character(grid$sex), predicted_accuracy = pa$mu,
               centile_05 = qBE(0.05, mu = pa$mu, sigma = pa$sigma),
               centile_95 = qBE(0.95, mu = pa$mu, sigma = pa$sigma)) }""")
    curve.to_csv(os.path.join(RESULTS_DIR, "gamlss_nchsdb_age_curve.csv"), index=False)
    girls = curve[curve["sex"] == "F"]
    print("\n=== Predicted accuracy by age (F, White, not Hispanic) ===")
    for age in (0.5, 1, 2, 3, 5, 8, 12, 18, 30):
        print(f"  {age:>4} y: {np.interp(age, girls['age_years'], girls['predicted_accuracy']):.3f}")


def run_cohort(cohort_name):
    """Runs in its own process; returns the printed text so that the output
    of the two cohorts does not get mixed."""
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        tests, effects, fit = analyse(cohort_name)
        if cohort_name == "main":
            age_curve()
    return text.getvalue(), tests, effects, fit


def check_outputs_writable():
    """Stop right away if an output file is locked (e.g. open in Excel),
    instead of failing after the models have been fitted."""
    for name in ("tests", "effects", "fit", "age_curve"):
        path = os.path.join(RESULTS_DIR, f"gamlss_nchsdb_{name}.csv")
        if os.path.exists(path):
            try:
                open(path, "a").close()
            except PermissionError:
                raise SystemExit(f"Cannot write {path}. Close it (is it open in Excel?) and run again.")


def main():
    check_outputs_writable()
    print("Fitting both cohorts, this takes 1-2 minutes...", flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(run_cohort, ["main", "sensitivity"]))
    for text, *_ in outputs:
        print(text)
    for i, name in enumerate(("tests", "effects", "fit"), 1):
        path = os.path.join(RESULTS_DIR, f"gamlss_nchsdb_{name}.csv")
        pd.concat([o[i] for o in outputs]).to_csv(path, index=False)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
