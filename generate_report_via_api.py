"""
Generate a draft report via the Claude API from the YASA pilot results
======================================================================
Follow-up to yasa_sleepedfx_pilot.py - expects
Sleep Cassette/results/yasa_sleepedfx_pilot_results.csv to exist.

What this script does:
1) Loads the computed metrics (accuracy, kappa, macro-F1 - numbers only,
   never raw PSG data; see the privacy note below).
2) Builds a prompt from AGGREGATE statistics of those numbers.
3) Sends it to the Anthropic API and asks for a short findings section.
4) Saves the answer as pilot_report.md.

------------------------------------------------------------------------
SETUP
------------------------------------------------------------------------
1) pip install anthropic pandas

2) Create an API key at https://console.anthropic.com (Settings -> API Keys)

3) NEVER write the key into the code. Set it as an environment variable
   before running:

   Linux/Mac (in the terminal, before running the script):
       export ANTHROPIC_API_KEY="your-key-here"

   Windows (PowerShell):
       $env:ANTHROPIC_API_KEY="your-key-here"

------------------------------------------------------------------------
PRIVACY NOTE
------------------------------------------------------------------------
This script sends ONLY aggregate numbers (mean accuracy, quartiles, a
count of outliers) - never raw EEG signals, per-recording rows, recording
or subject IDs, or anything from the PSG files themselves. This follows
the data-minimisation principle: send only what is actually needed.
Keep it that way if the script is reused on other datasets - aggregates
per subgroup (e.g. "age group 25-40, N=30, mean accuracy 0.74") are fine,
individual identifiers are not.
------------------------------------------------------------------------
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # avoids the OpenMP duplicate-library crash

import anthropic
import pandas as pd

# ---- 1. Load the results from the previous step -------------------------

df = pd.read_csv("C:/Users/karic/Documents/Mara/Projekat/Sleep Cassette/results/yasa_sleepedfx_pilot_results.csv")

summary_stats = df[["accuracy", "kappa", "macro_f1"]].describe()

# ---- 2. Build the text summary of the numbers (this goes into the prompt)

# A plain format string, no fancy library - easy to check exactly what is
# sent before it is sent. AGGREGATES ONLY: no per-recording rows and no
# recording IDs. Outliers are sent only as a count of recordings below a
# threshold.
low_threshold = df["accuracy"].mean() - 2 * df["accuracy"].std()
n_low = int((df["accuracy"] < low_threshold).sum())
metrics_text = f"""
Number of recordings analysed: {len(df)}

Summary of the metrics across all recordings:
{summary_stats.to_string()}

Number of recordings with accuracy below (mean - 2 SD = {low_threshold:.3f}): {n_low}
"""

print("=== THIS IS WHAT WILL BE SENT TO THE API (check before sending) ===")
print(metrics_text)
print("===================================================================")

# ---- 3. Create the client and send the request --------------------------

client = anthropic.Anthropic(
    api_key=os.environ["ANTHROPIC_API_KEY"]  # read from the environment variable
)

prompt = f"""You are an assistant helping to write a technical report on the
validation of an automatic sleep staging algorithm (YASA), tested on the
Sleep-EDF Expanded (Sleep Cassette) dataset.

Here are the computed metrics:
{metrics_text}

Write a short findings section (at most 300 words) that:
1. Summarises overall performance (accuracy, kappa, macro-F1) relative to
   the known reference values from the literature (YASA eLife paper 2021:
   median accuracy ~87.5% on NSRR data, ~86.6% on healthy adults from the
   Dreem Open Dataset).
2. Notes whether there are recordings with results far below the average
   (only their number is given), and that this needs further investigation
   (do not speculate about the cause without data).
3. Concludes in one sentence whether the pilot is ready for the next step
   of the analysis.

Write in English, factually and with restraint - this is a draft for a
technical report, not marketing text."""

response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1000,
    messages=[{"role": "user", "content": prompt}],
)

report_text = response.content[0].text

# ---- 4. Save the report -------------------------------------------------

with open("pilot_report.md", "w", encoding="utf-8") as f:
    f.write("# Findings - YASA pilot on Sleep-EDF Expanded\n\n")
    f.write(report_text)

print("\nReport saved to pilot_report.md")
print("\n--- Report content ---\n")
print(report_text)
