# YASA Sleep Staging Audit - README

An audit of automatic sleep staging (YASA) against human scoring: accuracy, clinical markers (TST, SE, WASO, REM latency) and the effect of patient characteristics on accuracy (GAMLSS). It has two parts:

| | Pilot | Main analysis |
|---|---|---|
| Dataset | PhysioNet **Sleep-EDF Expanded (Sleep Cassette)** | NSRR **NCH Sleep DataBank (NCHSDB)** |
| Population | healthy Caucasian adults, aged 25-101 | patients referred for a clinical sleep study, mostly children |
| Analysed | 142 recordings, 78 subjects | 3538 patients, one study each |
| Factors tested | age, sex | age, sex, race, ethnicity |

Note on the samples: Sleep Cassette has no race/ethnicity data, so the pilot says nothing about bias across those groups. The two datasets also differ in EEG channel, scorers and analysis window, so a difference between their results is not an effect of age alone.

## Folder structure

```
Project/
├── Code/                              (git repository - scripts only)
│   ├── README.md                      (this file)
│   ├── .gitignore
│   ├── environment.yml                (complete yasa_env conda environment)
│   │
│   │   Pilot (Sleep-EDF)
│   ├── yasa_sleepedfx_pilot.py        (runs YASA - run it first)
│   ├── gamlss_real_analysis.py        (GAMLSS: effect of age/sex on accuracy)
│   ├── bootstrap_ci.py                (95% CI, subject-level bootstrap)
│   ├── rem_latency_check.py           (REM latency and worst-recording check)
│   ├── distribution_check.py          (which distribution fits accuracy)
│   ├── reproducibility_info.py        (software/hardware versions + environment.yml)
│   ├── generate_report_via_api.py     (optional - draft report via the Claude API)
│   │
│   │   Main analysis (NCHSDB)
│   ├── yasa_nchsdb.py                 (runs YASA - run it first)
│   ├── nchsdb_cohort.py               (selects the patients for the analysis)
│   ├── bootstrap_ci_nchsdb.py         (means and 95% CI, comparison with the pilot)
│   └── gamlss_nchsdb.py               (GAMLSS: effect of age/sex/race/ethnicity on accuracy)
├── Sleep Cassette/                    (pilot data, outside git)
│   ├── data/                          (EDF files from PhysioNet: *-PSG.edf, *-Hypnogram.edf)
│   ├── supplementary/
│   │   └── SC-subjects.xls            (age, sex, lights-off time per night)
│   └── results/                       (all output CSV/TXT files)
└── Nchsdb/                            (NCHSDB data, outside git)
    ├── data/                          (.edf and .tsv files from NSRR)
    ├── supplementary/datasets/
    │   └── nchsdb-dataset-0.3.0.csv   (age, sex, race, ethnicity per study)
    └── results/                       (all output CSV files; epochs/ has one file per study)
```

The data and results live outside the git repository, so no EDF or results files end up in git.

**Privacy:** NCHSDB is available from the [National Sleep Research Resource](https://sleepdata.org/datasets/nchsdb) under a data use agreement. The raw data, `yasa_nchsdb_results.csv`, `yasa_nchsdb_excluded.csv`, `nchsdb_cohort_*.csv` (except `nchsdb_cohort_flow.csv`) and `epochs/` contain study IDs or patient-level data and must not be committed or shared. As a safeguard, `.gitignore` excludes `.csv`, `.edf`, `.tsv` and `.annot` files.

## One-time installation

The easiest way is to create the environment directly from `environment.yml` (it includes R and `gamlss`). In the **Anaconda Prompt**, from the `Code` folder:

```
conda env create -f environment.yml
```

Manually, step by step:

```
conda create -n yasa_env python=3.11
conda activate yasa_env
pip install yasa mne scikit-learn pandas numpy matplotlib statsmodels xlrd scipy fitter
conda install -c conda-forge r-base r-gamlss rpy2
```

- Install R and `gamlss` DIRECTLY into `yasa_env` through conda-forge, not through a separate R installer from r-project.org.
- The "Solving environment" step for R can take 5-20 minutes; that is normal.
- `anthropic` is only needed for `generate_report_via_api.py` (`pip install anthropic`).

This is done **once**; you don't repeat it every time you sit down to work.

## Daily workflow (VS Code)

1. Open the `Code` folder in VS Code.
2. In the bottom right, check that the `yasa_env` interpreter is selected (if not: `Ctrl+Shift+P` → **Python: Select Interpreter** → `yasa_env`). The project already sets this through `.vscode/settings.json`.
3. Open a script and run it with the ▶ button (Run Python File).

The scripts use absolute paths to the `Sleep Cassette/` and `Nchsdb/` folders inside the project folder (data, supplementary and results), so they can be run from any folder. If you move those folders, update the paths at the top of each script.

From a terminal (Anaconda Prompt):

```
conda activate yasa_env
python yasa_sleepedfx_pilot.py
```

In the VS Code terminal (PowerShell), `conda` is not recognised until conda is linked to PowerShell. Either call the env's Python directly:

```
& "C:\Users\karic\anaconda3\envs\yasa_env\python.exe" yasa_sleepedfx_pilot.py
```

or run once `& "C:\Users\karic\anaconda3\Scripts\conda.exe" init powershell` and open a new terminal. If the new terminal then reports that running scripts is disabled, also run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Script run order

### Pilot (Sleep-EDF)

1. **`yasa_sleepedfx_pilot.py`** - always first. Runs YASA on all recordings (about 25 min for 142 recordings) and writes the CSV files to `Sleep Cassette/results/`.
2. After #1, in any order:
   - **`gamlss_real_analysis.py`** - the main statistical analysis (age/sex → accuracy).
   - **`bootstrap_ci.py`** - confidence intervals.
   - **`rem_latency_check.py`** - REM latency and the worst recordings.
   - **`distribution_check.py`** - auxiliary: compares Normal, Beta and Weibull fits to accuracy.
   - **`generate_report_via_api.py`** - optional; requires `ANTHROPIC_API_KEY` as an environment variable.
3. **`reproducibility_info.py`** - last, to record the versions the results were produced with.

### Main analysis (NCHSDB)

1. **`yasa_nchsdb.py`** - runs YASA on every study found in `Nchsdb/data/`. It skips studies already in the results, so it can be stopped and restarted, or re-run after more data is downloaded.
2. **`nchsdb_cohort.py`** (a few seconds) - applies the exclusion rules and keeps one study per patient.
3. After #2, in any order:
   - **`bootstrap_ci_nchsdb.py`** (about 20 s) - means and confidence intervals, overall and per group. If the pilot's `bootstrap_ci.csv` exists, it also compares the two datasets.
   - **`gamlss_nchsdb.py`** (about 2 min) - the main statistical analysis (age/sex/race/ethnicity → accuracy).

If `yasa_nchsdb_results.csv` or the exclusion rules change, run #2 and #3 again. Close the output CSV files in Excel first; an open file cannot be overwritten.

## Output files

### Pilot (`Sleep Cassette/results/`)

| File | Created by | Contents |
|---|---|---|
| `yasa_sleepedfx_pilot_results.csv` | pilot | accuracy, kappa, macro-F1 per recording |
| `yasa_sleepedfx_clinical_stats.csv` | pilot | TST, SE, REM latency, WASO - human vs YASA, per recording |
| `yasa_sleepedfx_epochs.csv` | pilot | per-epoch stage labels (human and YASA) |
| `excluded_recordings.csv` | pilot | excluded nights and the reason |
| `gamlss_per_subject.csv` | gamlss | age, sex, accuracy and model prediction per subject (for plotting) |
| `gamlss_age_curve.csv` | gamlss | model curve + 5th-95th centile band by age and sex (for plotting) |
| `bootstrap_ci.csv` | bootstrap_ci | means and 95% CIs |
| `rem_latency_check.txt` | rem_latency_check | REM latency and worst-recording analysis |
| `reproducibility_info.txt` | reproducibility_info | software versions, R/gamlss, OS, hardware |

### Main analysis (`Nchsdb/results/`)

| File | Created by | Contents |
|---|---|---|
| `yasa_nchsdb_results.csv` | yasa_nchsdb | one row per study: demographics, agreement metrics, clinical markers |
| `yasa_nchsdb_excluded.csv` | yasa_nchsdb | skipped studies and the reason |
| `epochs/` | yasa_nchsdb | per-epoch labels and stage probabilities, one file per study |
| `nchsdb_cohort_main.csv` | nchsdb_cohort | patients in the main analysis |
| `nchsdb_cohort_sensitivity.csv` | nchsdb_cohort | the same without the age and sleep-duration exclusions |
| `nchsdb_cohort_flow.csv` | nchsdb_cohort | number of studies left after each step |
| `bootstrap_ci_nchsdb.csv` | bootstrap_ci_nchsdb | means and 95% CIs, overall and per group |
| `nchsdb_vs_sleepedf.csv` | bootstrap_ci_nchsdb | overall results of the two datasets side by side |
| `gamlss_nchsdb_tests.csv` | gamlss_nchsdb | likelihood-ratio test per factor |
| `gamlss_nchsdb_effects.csv` | gamlss_nchsdb | difference of each group from its reference, with and without age in the model |
| `gamlss_nchsdb_fit.csv` | gamlss_nchsdb | fit of the models with and without age |
| `gamlss_nchsdb_age_curve.csv` | gamlss_nchsdb | model curve + 5th-95th centile band by age and sex (for plotting) |

## Methodology in brief

### Pilot (Sleep-EDF)

- **Analysis window:** Sleep Cassette recordings last about 23 h. Only the night is analysed: from lights off (`LightsOff` from `SC-subjects.xls`) to the end of the human-scored main sleep period + 30 min. The main sleep period ends at the first wake gap longer than 2 h.
- **Unscored epochs** (`Sleep stage ?`, `Movement time`) are dropped only from accuracy/kappa/F1, not from TST/WASO/SE.
- **Repeated measures:** the 142 recordings come from 78 subjects (64 with two nights). GAMLSS uses one row per subject (the night average), and the bootstrap CI resamples subjects, not recordings.

### Main analysis (NCHSDB)

- **Analysis window:** from the "Lights Off" to the "Lights On" annotation. If one is missing, the first or last human-scored epoch is used.
- **Channels:** EEG C4-M1 (C3-M2 if missing), EOG LOC-M2 (ROC-M1 if missing) and chin EMG. Studies without all three are skipped.
- **YASA with and without age/sex:** the main results use YASA without age and sex as input, as in the pilot. The version with them is a sensitivity analysis (`_agesex` columns).
- **Exclusions:** infants under 2 months (scored by different rules) and studies with less than 2 h of human-scored sleep. The sensitivity cohort keeps them.
- **Repeated measures:** only the first eligible study of each patient is used. Repeat studies are not averaged, because they can be years apart.
- **GAMLSS:** Beta family, `accuracy ~ pb(sqrt(age)) + sex + race + ethnicity`, with the dispersion also depending on age. Reference groups: female, White, not Hispanic. The model is also fitted without age, to show whether group differences come from different ages.

## Known pitfalls (so you don't lose time on the same problems again)

- **OpenMP crash/hang** - `os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"` must be the FIRST line of code, before any `import` statements. It is already built into all scripts.
- **`np.asarray(sls.predict())` is SLOW** - YASA 0.7.0+ returns a special `Hypnogram` object, not a plain array. Always use `.hypno.to_numpy()` - the difference was seconds versus HOURS.
- **Stage labels** - YASA 0.7.0+ uses `WAKE` and `REM`, not `W` and `R`.
- **Windows paths** - use `r"C:\path"` (raw string) or `"C:/path"`, never a plain `"C:\path"` (e.g. `\r` becomes a carriage-return character).
- **Wrong Python** - if you get `ModuleNotFoundError: No module named 'mne'`, the script was run by a different Python (e.g. Inkscape's), not the one in `yasa_env`. Select `yasa_env` as the interpreter.
- **R "LoadLibrary failure" / `grDevices.dll`** - happens when Python is started without `conda activate` (e.g. ▶ in VS Code). That is why `gamlss_real_analysis.py`, `gamlss_nchsdb.py` and `reproducibility_info.py` set up `PATH` themselves at the start. If you write a new script that uses rpy2, copy that block.
- **scikit-learn warning** (`InconsistentVersionWarning`) - YASA's model was trained with scikit-learn 0.24, and the environment has a newer version. The results are stable, but this is listed as a limitation.

## Removing the environment

```
conda env remove -n yasa_env
```

This removes the environment with all its packages. The scripts and results stay untouched in the `Code`, `Sleep Cassette` and `Nchsdb` folders - you only delete the "kitchen", not the "recipes and the food". Recreate the environment with `conda env create -f environment.yml`.
