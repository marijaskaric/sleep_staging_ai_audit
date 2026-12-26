"""
YASA vs human scoring on the NCH Sleep DataBank (NCHSDB)
=========================================================
Incremental version of yasa_sleepedfx_pilot.py for NCHSDB, which is too large
to download at once. Each run processes only the studies that are not yet in
the results CSV, so it can be re-run after every download batch (or after a
crash) and simply continues where it stopped.

For each study it loads the PSG and the human scoring, runs YASA twice
(without and with age/sex metadata), crops the hypnograms to lights off ->
lights on and compares them (accuracy, kappa, macro-F1, F1 per stage,
TST/SE/REM latency/WASO), then appends one row to the results CSV right away.

The EDFs are deleted after processing, so everything a later analysis could
need is saved: the epochs file covers the whole scored recording (not just
the window) and holds both YASA predictions with their stage probabilities.
Any metric, window or variant can be recomputed from it without the EDF.

Outputs (in RESULTS_DIR):
  yasa_nchsdb_results.csv     one row per study: demographics, metrics, clinical params
  yasa_nchsdb_excluded.csv    studies that failed or were skipped, with the reason
  epochs/<file_id>.csv        per epoch of the whole scored recording: in_window,
                              human, yasa + p_<stage>, yasa_agesex + pagesex_<stage>

------------------------------------------------------------------------
DATA
------------------------------------------------------------------------
NCHSDB (https://sleepdata.org/datasets/nchsdb): pediatric clinical PSG from
Nationwide Children's Hospital. Each study has two files, found anywhere
under DATA_DIR (subfolders included):
  <STUDY_PAT_ID>_<SLEEP_STUDY_ID>.edf   raw PSG signals
  <STUDY_PAT_ID>_<SLEEP_STUDY_ID>.tsv   annotations (onset, duration, description):
                                        30 s "Sleep stage ..." epochs, "Lights Off",
                                        "Lights On" and free-text technician notes
Age, sex, race and ethnicity come from nchsdb-dataset-0.3.0.csv (filename_id).

POPULATION NOTE: children referred for a clinical sleep study, not healthy
volunteers, and YASA was trained mostly on adults. Unlike Sleep Cassette,
race/ethnicity labels exist here.
------------------------------------------------------------------------
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # see yasa_sleepedfx_pilot.py

import datetime
import glob
import re
import time

import mne
import numpy as np
import pandas as pd
import yasa
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from yasa_sleepedfx_pilot import STAGES, compute_sleep_stats, log

# ---- 1. Configuration ---------------------------------------------------

DATA_DIR = "C:/Users/karic/Documents/Mara/Projekat/Nchsdb/data"          # searched recursively
RESULTS_DIR = "C:/Users/karic/Documents/Mara/Projekat/Nchsdb/results"
DATASET_CSV = "C:/Users/karic/Documents/Mara/Projekat/Nchsdb/supplementary/datasets/nchsdb-dataset-0.3.0.csv"
EPOCH_SEC = 30

# Channel candidates in order of preference, matched case-insensitively.
# YASA recommends a central EEG referenced to the contralateral mastoid.
EEG_CANDIDATES = ["EEG C4-M1", "EEG C3-M2"]
EOG_CANDIDATES = ["EOG LOC-M2", "EOG ROC-M1"]
# Chin1-Chin2, Chin2-Chin1, CHIN1-CHIN2, ...; some studies label the chin
# EMG as "EEG Chin1-Chin2".
EMG_PATTERN = r"^(EMG|EEG)\s*chin"

# The main metrics ("yasa") use YASA's classifier without age/sex, as in the
# pilot, so both datasets are scored the same way. The "_agesex" columns come
# from the classifier with age/sex (a sensitivity analysis).

# Free disk space after a study has been processed successfully. The EDF is
# the only large file (~0.5 GB); the .tsv and .annot are kept. Failed studies
# keep their EDF.
DELETE_EDF_AFTER = False

# A file changed less than this many seconds ago is probably still being
# downloaded (nsrr writes the .tsv after the .edf), so the study is skipped
# and picked up on the next run.
MIN_FILE_AGE_SEC = 120

STAGE_MAP = {
    "Sleep stage W": "WAKE",
    "Sleep stage N1": "N1",
    "Sleep stage N2": "N2",
    "Sleep stage N3": "N3",
    "Sleep stage R": "REM",
    "Sleep stage ?": None,   # unscored -> excluded from agreement metrics
    # Older studies use R&K-style numbers; 3 and 4 merge into N3 as in the pilot.
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",
}

RESULTS_CSV = os.path.join(RESULTS_DIR, "yasa_nchsdb_results.csv")
EXCLUDED_CSV = os.path.join(RESULTS_DIR, "yasa_nchsdb_excluded.csv")
EPOCHS_DIR = os.path.join(RESULTS_DIR, "epochs")


def edf_is_complete(path: str) -> bool:
    """False if the EDF is shorter than its header says, i.e. the download
    is still running or was interrupted. MNE would otherwise read the
    truncated file with only a warning."""
    try:
        with open(path, "rb") as f:
            head = f.read(256)
            header_bytes = int(head[184:192])
            n_records = int(head[236:244])
            n_signals = int(head[252:256])
            f.seek(256 + n_signals * 216)
            samples = [int(f.read(8)) for _ in range(n_signals)]
    except ValueError:   # empty or cut inside the header
        return False
    return os.path.getsize(path) >= header_bytes + n_records * sum(samples) * 2


def pick_channel(ch_names, candidates=None, pattern=None):
    lower = {c.lower(): c for c in ch_names}
    for cand in candidates or []:
        if cand.lower() in lower:
            return lower[cand.lower()]
    if pattern:
        for c in ch_names:
            if re.search(pattern, c, flags=re.IGNORECASE):
                return c
    return None


def read_scoring(tsv_path: str):
    """Human hypnogram from the .tsv: one label per 30 s epoch, plus the
    onset (s) of the first epoch and the lights off/on times (s, or None)."""
    ann = pd.read_csv(tsv_path, sep="\t")
    ann["description"] = ann["description"].astype(str).str.strip()

    stages = ann[ann["description"].str.startswith("Sleep stage")].sort_values("onset")
    if stages.empty:
        raise ValueError("no sleep stage annotations")
    unknown = set(stages["description"]) - set(STAGE_MAP)
    if unknown:
        raise ValueError(f"unknown stage labels {sorted(unknown)}")
    if stages["description"].map(STAGE_MAP).isna().all():
        raise ValueError("not scored by a human (all epochs are 'Sleep stage ?')")

    t0 = stages["onset"].iloc[0]
    n_epochs = int(round((stages["onset"].iloc[-1] - t0) / EPOCH_SEC)) + 1
    labels = np.array([None] * n_epochs, dtype=object)
    for onset, desc in zip(stages["onset"], stages["description"]):
        labels[int(round((onset - t0) / EPOCH_SEC))] = STAGE_MAP[desc]

    lights_off = ann.loc[ann["description"].str.lower() == "lights off", "onset"]
    lights_on = ann.loc[ann["description"].str.lower() == "lights on", "onset"]
    lo = lights_off.min() if len(lights_off) else None
    if lo is not None:
        lights_on = lights_on[lights_on > lo]
    ln = lights_on.max() if len(lights_on) else None
    return labels, t0, lo, ln


def analysis_window(y_true, t0, lights_off, lights_on):
    """(start, end) epoch indices from lights off to lights on. Without a
    marker, fall back to the first/last human-scored epoch."""
    scored = np.where([s is not None for s in y_true])[0]
    start = int((lights_off - t0) // EPOCH_SEC) if lights_off is not None else scored[0]
    end = int(np.ceil((lights_on - t0) / EPOCH_SEC)) if lights_on is not None else scored[-1] + 1
    start, end = max(start, 0), min(end, len(y_true))
    if end - start < 2 * 60 * 60 // EPOCH_SEC:
        raise ValueError(f"window lights off -> on is only {(end - start) * EPOCH_SEC / 60:.0f} min")
    return start, end


def evaluate_one(edf_path: str, tsv_path: str, file_id: str, meta: dict):
    y_true, t0, lights_off, lights_on = read_scoring(tsv_path)

    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
    eeg = pick_channel(raw.ch_names, EEG_CANDIDATES)
    eog = pick_channel(raw.ch_names, EOG_CANDIDATES)
    emg = pick_channel(raw.ch_names, pattern=EMG_PATTERN)
    # All three are required: without one, YASA silently switches to a
    # different classifier and the study is no longer comparable.
    if eeg is None or eog is None or emg is None:
        raise ValueError(f"missing EEG/EOG/EMG channel (got {eeg}, {eog}, {emg}), have {raw.ch_names}")

    # Crop the signal to the scored part, so that YASA's epoch 0 is the
    # first human epoch (scoring starts after calibration, not at 0 s).
    tmax = min(t0 + len(y_true) * EPOCH_SEC, raw.times[-1])
    raw.pick([eeg, eog, emg]).crop(tmin=t0, tmax=tmax).load_data()
    log(f"  [{file_id}] Loaded {eeg}, {eog}, {emg} - {raw.times[-1] / 3600:.1f} h, {raw.info['sfreq']:.0f} Hz")

    def stage(metadata):
        t = time.time()
        hyp = yasa.SleepStaging(raw, eeg_name=eeg, eog_name=eog, emg_name=emg, metadata=metadata).predict()
        log(f"  [{file_id}] predict({'with' if metadata else 'without'} age/sex) done in {time.time() - t:.1f}s")
        # never np.asarray(hyp), see the pilot
        return hyp.hypno.to_numpy(), hyp.proba[STAGES].to_numpy()

    y_pred, proba = stage(None)
    if pd.notna(meta.get("age_years")) and meta.get("sex") in ("M", "F"):
        y_agesex, proba_agesex = stage({"age": meta["age_years"], "male": meta["sex"] == "M"})
    else:
        y_agesex, proba_agesex = np.array([None] * len(y_pred), dtype=object), np.full(proba.shape, np.nan)

    n = min(len(y_true), len(y_pred))
    start, end = analysis_window(y_true[:n], t0, lights_off, lights_on)
    log(f"  [{file_id}] Window lights off -> on: epochs {start}-{end} ({(end - start) * EPOCH_SEC / 3600:.1f} h)")

    epochs = pd.DataFrame({"file_id": file_id, "epoch": np.arange(n),
                           "in_window": (np.arange(n) >= start) & (np.arange(n) < end),
                           "human": y_true[:n], "yasa": y_pred[:n], "yasa_agesex": y_agesex[:n]})
    for i, s in enumerate(STAGES):
        epochs[f"p_{s}"] = proba[:n, i].round(4)
        epochs[f"pagesex_{s}"] = proba_agesex[:n, i].round(4)
    info = {"eeg": eeg, "eog": eog, "emg": emg, "first_epoch_onset_s": t0,
            "lights_off_s": lights_off, "lights_on_s": lights_on,
            "window_start_epoch": start, "window_end_epoch": end}
    return epochs, info


def load_metadata():
    ds = pd.read_csv(DATASET_CSV, dtype={"filename_id": str})
    ds["age_years"] = ds["age_at_sleep_study_days"] / 365.25
    ds = ds.rename(columns={"pcori_gender_cd": "sex", "race_descr": "race", "ethnicity_descr": "ethnicity"})
    cols = ["study_pat_id", "sleep_study_id", "age_years", "sex", "race", "ethnicity"]
    return ds.set_index("filename_id")[cols].to_dict("index")


def append_row(path, row):
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def main():
    os.makedirs(EPOCHS_DIR, exist_ok=True)

    # Several copies of the same study (e.g. in data/ and data/nchsdb/sleep_data/)
    # are processed once.
    edf_by_id = {}
    for p in sorted(glob.glob(os.path.join(DATA_DIR, "**", "*.edf"), recursive=True)):
        edf_by_id.setdefault(os.path.splitext(os.path.basename(p))[0], p)

    done = set(pd.read_csv(RESULTS_CSV, dtype={"file_id": str})["file_id"]) if os.path.exists(RESULTS_CSV) else set()
    todo = [fid for fid in sorted(edf_by_id) if fid not in done]
    log(f"{len(edf_by_id)} studies found in {DATA_DIR}, {len(done)} already in results, {len(todo)} to process.")

    meta_by_id = load_metadata()
    n_ok = 0

    for i, file_id in enumerate(todo, 1):
        edf_path = edf_by_id[file_id]
        tsv_path = os.path.splitext(edf_path)[0] + ".tsv"
        log(f"=== {i}/{len(todo)}: {file_id} ===")

        def exclude(reason):
            log(f"  [{file_id}] SKIPPED: {reason}")
            append_row(EXCLUDED_CSV, {"file_id": file_id, "reason": reason,
                                      "logged_at": datetime.datetime.now().isoformat(timespec="seconds")})

        if not os.path.exists(tsv_path):
            exclude("no .tsv annotation file")
            continue
        if time.time() - max(os.path.getmtime(edf_path), os.path.getmtime(tsv_path)) < MIN_FILE_AGE_SEC:
            exclude("files changed in the last minutes (download still running?)")
            continue
        if not edf_is_complete(edf_path):
            exclude("EDF incomplete (download not finished?)")
            continue

        meta = meta_by_id.get(file_id, {})
        # Any error only skips this study, so an overnight run does not stop.
        try:
            epochs, info = evaluate_one(edf_path, tsv_path, file_id, meta)
            row = summarize(epochs, info, file_id, meta)
        except Exception as e:
            exclude(f"pipeline error: {e}")
            continue

        # Epochs first, then the results row: a study counts as done only
        # once its row exists, so a crash in between just redoes it.
        epochs.to_csv(os.path.join(EPOCHS_DIR, f"{file_id}.csv"), index=False)
        append_row(RESULTS_CSV, row)
        n_ok += 1
        log(f"  [{file_id}] RESULT: accuracy={row['accuracy']:.3f}  kappa={row['kappa']:.3f}  "
            f"macro-F1={row['macro_f1']:.3f}  (n={row['n_epochs']})")

        if DELETE_EDF_AFTER:
            os.remove(edf_path)
            log(f"  [{file_id}] Deleted {edf_path}")

    log(f"Done: {n_ok} new studies added to {RESULTS_CSV}.")
    if os.path.exists(RESULTS_CSV):
        df = pd.read_csv(RESULTS_CSV)
        print(f"\n=== All {len(df)} studies so far ===")
        print(df[["accuracy", "kappa", "macro_f1", "accuracy_agesex"]].describe().loc[["mean", "std", "min", "max"]])


def summarize(epochs, info, file_id, meta):
    """One results row: agreement metrics and clinical parameters on the
    lights off -> lights on window."""
    win = epochs[epochs["in_window"]]
    y_true = win["human"].to_numpy()
    mask = win["human"].notna().to_numpy()   # pandas turns None into NaN
    yt, yp = y_true[mask], win["yasa"].to_numpy()[mask]
    f1_stage = f1_score(yt, yp, labels=STAGES, average=None, zero_division=0)
    st, sp = compute_sleep_stats(y_true), compute_sleep_stats(win["yasa"].to_numpy())

    row = {
        "file_id": file_id,
        "study_pat_id": meta.get("study_pat_id", int(file_id.split("_")[0])),
        "sleep_study_id": meta.get("sleep_study_id", int(file_id.split("_")[1])),
        "age_years": meta.get("age_years"), "sex": meta.get("sex"),
        "race": meta.get("race"), "ethnicity": meta.get("ethnicity"),
        **info,
        "n_epochs": int(mask.sum()), "window_min": len(win) * EPOCH_SEC / 60,
        "accuracy": accuracy_score(yt, yp),
        "kappa": cohen_kappa_score(yt, yp),
        "macro_f1": f1_score(yt, yp, average="macro", zero_division=0),
        **{f"f1_{s}": f for s, f in zip(STAGES, f1_stage)},
        **{f"n_true_{s}": int((yt == s).sum()) for s in STAGES},
        "TST_true_min": st["TST_min"], "TST_yasa_min": sp["TST_min"],
        "SE_true_pct": st["SE_pct"], "SE_yasa_pct": sp["SE_pct"],
        "REM_lat_true_min": st["REM_latency_min"], "REM_lat_yasa_min": sp["REM_latency_min"],
        "WASO_true_min": st["WASO_min"], "WASO_yasa_min": sp["WASO_min"],
    }
    for k in ("TST", "REM_lat", "WASO"):
        row[f"{k}_diff_min"] = row[f"{k}_yasa_min"] - row[f"{k}_true_min"]
    row["SE_diff_pct"] = row["SE_yasa_pct"] - row["SE_true_pct"]

    # Sensitivity analysis: the classifier with age/sex (empty without metadata).
    yd = win["yasa_agesex"].to_numpy()[mask]
    has_agesex = win["yasa_agesex"].notna().all()
    row["accuracy_agesex"] = accuracy_score(yt, yd) if has_agesex else np.nan
    row["kappa_agesex"] = cohen_kappa_score(yt, yd) if has_agesex else np.nan
    row["macro_f1_agesex"] = f1_score(yt, yd, average="macro", zero_division=0) if has_agesex else np.nan

    row["yasa_version"] = yasa.__version__
    row["processed_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    return row


if __name__ == "__main__":
    main()
