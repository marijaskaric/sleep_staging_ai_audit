# Audit Report: YASA on the NCH Sleep DataBank

**Performance and bias analysis in a pediatric clinical population** (practice exercise in applying the methodology)

## Document Control

| Field | Value |
| --- | --- |
| Document version | 1.0 (draft) |
| Date | 26 December 2026 |
| Author | MSK |
| Status | Practice exercise in applying the methodology; non-commercial, for educational purposes only; not a regulatory submission |
| Repository | https://github.com/marijaskaric/sleep_staging_ai_audit |
| Related document | Audit Report: YASA on Sleep-EDF Expanded, v1.0 (the pilot) |
| Review and approval | Not performed |

### Document Revision History

| Version | Date | Description |
| --- | --- | --- |
| 1.0 | 26 Dec 2026 | First issue (draft) |

## 1. Summary

This report examines how well YASA, an open-source model for automatic sleep staging (Vallat & Walker, 2021), agrees with human scoring in a pediatric clinical population, and whether its accuracy differs by age, sex, race and ethnicity. It uses the NCH Sleep DataBank (NCHSDB; Lee et al., 2022), obtained through the National Sleep Research Resource (Zhang et al., 2018). The main analysis covers 3,538 patients with one study each. It extends a pilot on healthy adults, whose dataset had no race or ethnicity labels.

YASA is a pre-trained model. It was trained by its authors and was not trained, tuned or changed for this audit. NCHSDB is not among its published training datasets, so this is an independent, external evaluation.

- **Overall agreement:** mean accuracy 74.1% (95% CI 73.7-74.4%), kappa 0.643 (0.638-0.648), macro-F1 0.639 (0.635-0.643). N1 was the weakest stage and N3 the strongest.
- **Age is the dominant factor.** The youngest participants in YASA's training data were 5 years old, while 31% of the patients here were younger. Mean accuracy was 56.9% in infants under 1 year and 79.3% at 12-18 years. The overall mean hides this difference.
- **Race:** accuracy was 2.4 percentage points lower in Black than in White patients after adjustment for age, sex and ethnicity (95% CI 1.6-3.2). The difference is small compared with the effect of age, but it was stable in every check performed. By sleep stage, the gap was largest for REM. Its cause was not established.
- **Sex and ethnicity:** no reliable difference was found.
- **Clinical markers:** mean errors were small, but individual errors were large. For REM latency, the mean error of +1.7 min conceals a standard deviation of 89 min and errors in opposite directions in young children and adolescents.
- **Giving YASA the patient's age and sex** lowered accuracy by 2.2 points on average, mostly in the youngest children.

No acceptance criteria were set in advance, so the report describes how the model behaves and does not declare a pass or fail.

## 2. Purpose, Scope and Regulatory Framework

### 2.1 Purpose and scope

This is a **practice exercise** in applying the conformity-assessment approach that the EU AI Act (European Parliament & Council, 2024) and the MDR (European Parliament & Council, 2017) expect for AI components in medical devices. **The work is non-commercial and was done for educational purposes only.** It was not prepared for, or sent to, any regulator or notified body. YASA is a public open-source model, not a CE-marked product, and NCHSDB is a research dataset, not a validation dossier.

### 2.2 Regulatory framework

| Source | What it asks for | Where it is addressed |
| --- | --- | --- |
| EU AI Act, Article 10 | Data governance, representativeness, examination of possible bias | Sections 2.4, 3.2, 3.3, 4.1 and 4.5 |
| EU AI Act, Article 15 | Appropriate and declared accuracy, robustness | Sections 3.5, 4.2-4.4 and 4.9 |
| EU AI Act, Annex IV, point 2(g) | Description of validation and test data; metrics for accuracy, robustness and potentially discriminatory impacts | Sections 3 and 4 |
| MDR | Clinical evaluation and post-market surveillance | Section 7 |
| Johner Institute AI Guideline (n.d.) | Practical checklist, not law | Structure of the report |

**Why the MDR and the AI Act are considered together.** Medical device software that uses AI can fall under both. The joint guidance of the Medical Device Coordination Group and the Artificial Intelligence Board (2025) explains how the two frameworks interact. The legal applicability to a product like YASA is discussed in the pilot report.

**Timing.** Regulation (EU) 2026/1744 (European Parliament & Council, 2026) postponed the application of the AI Act's high-risk requirements to AI in medical devices to 2 August 2028.

**What this audit does not cover.** Articles 9 and 11-14 (risk management system, technical documentation, record-keeping, transparency and human oversight) are obligations of the provider of a high-risk system. An independent audit of one model cannot fulfil them. This report therefore does not state that YASA complies with the AI Act, and it does not claim that these obligations are legally binding for this exercise.

### 2.3 Data source and privacy

NCHSDB is a de-identified dataset, available to researchers under a data use agreement. This document contains aggregate results only: no study or patient identifiers, no dates and no individual values. Distributions are described by percentiles instead of minimum and maximum, and race categories with very few patients are pooled. Raw data and per-patient results are kept outside the code repository.

### 2.4 Why race and ethnicity are examined

Race and ethnicity are special categories of personal data, so their use needs a reason. Here they are used only to examine whether the model performs differently between groups:

- **It is the purpose of the audit.** Article 10 asks for an examination of possible biases that could affect health, safety or fundamental rights. This cannot be done for race without data on race. As originally adopted, Article 10(5) allowed the processing of such data for bias detection under strict conditions; the 2026 amendment changed these rules, and the final wording should be checked before any real use.
- **There is a gap.** The closest earlier audit of YASA modelled age, gender, apnea severity and limb movements, but not race or ethnicity (Bechny et al., 2025).
- **There is a technical reason to look.** Standard EEG electrodes are harder to apply on some hair types, which can affect signal quality and has led to the exclusion of Black participants from EEG research (Choy et al., 2021).
- **Use was minimised.** The labels were already part of the de-identified dataset, were analysed only in broad groups and are reported only as aggregates.

## 3. Methodology

### 3.1 Model under audit

YASA v0.7.0 is a free, open-source Python tool that assigns one of five stages (wake, N1, N2, N3, REM) to every 30 s of a sleep recording from EEG, EOG and EMG. It was developed for research use and to support sleep scoring (Vallat & Walker, 2021). It uses LightGBM (Ke et al., 2017) and MNE-Python (Gramfort et al., 2013).

**The model was used as published.** Its authors trained it on 3,163 nights from seven NSRR datasets (Vallat & Walker, 2021):

| Training dataset | Nights | Age range of the source study (years) |
| --- | --- | --- |
| CCSHS | 414 | 16-19 |
| CFS | 586 | 6-88 |
| CHAT | 351 | 5-9.9 |
| HomePAP | 82 | 20-80 |
| MESA | 575 | 54-95 |
| MrOS | 565 | 65-89 |
| SHHS | 590 | 40-89 |

**Is NCHSDB really new to the model?** Partly:

- **New data:** NCHSDB is not one of the training datasets, so this is an external validation.
- **Children were not absent from training.** CHAT, CCSHS and part of CFS include children and adolescents. It would be wrong to describe YASA as trained only on adults.
- **Children under 5 were absent.** No training dataset includes anyone younger than 5 years. For the 1,093 patients (31%) under 5, YASA is used outside its training range.

**Race in the training data:** 58.5% White, 29.2% Black, 6.8% Hispanic and 5.5% Asian or Pacific Islander (Vallat & Walker, 2021). Black participants made up a larger share there than in NCHSDB (20.4%), although the share among the children in training is not known.

YASA was run twice on each study:

- **without** age and sex as input: the main analysis, the same configuration as in the pilot;
- **with** age and sex as input: a sensitivity analysis.

### 3.2 Dataset

NCHSDB contains 3,984 polysomnography studies of 3,673 patients, recorded during standard care at Nationwide Children's Hospital between 2017 and 2019 (Lee et al., 2022). Sleep stages were scored manually by a technician and then verified or changed by a physician board certified in sleep medicine (Lee et al., 2022). The patients were referred for a clinical sleep study. They do not represent healthy children.

### 3.3 Data flow

| Step | Studies left | Removed |
| --- | --- | --- |
| Studies in the dataset (v0.3.0) | 3,984 | |
| Downloaded | 3,956 | 28 not downloaded |
| Processed by YASA | 3,906 | 50 (29 not scored by a human, 13 missing a required channel, 8 other technical reasons) |
| Age at least 2 months | 3,829 | 77 |
| At least 2 h of human-scored sleep | 3,785 | 44 |
| Age and sex known | 3,784 | 1 |
| First eligible study per patient | **3,538** | 246 repeat studies |

- **Infants under 2 months** were excluded because separate scoring rules apply at that age (Grigg-Damberger, 2016).
- **Studies with under 2 h of sleep** were excluded because agreement and sleep markers are hard to interpret when there is almost no sleep.
- **One study per patient** keeps the observations independent. Repeat studies were not averaged, because they can be years apart and age is the main predictor.

A **sensitivity cohort** of 3,614 patients omits the first two exclusions.

### 3.4 Channels, epochs and analysis window

- **Channels:** EEG C4-M1, EOG LOC-M2 and chin EMG. When C4-M1 or LOC-M2 was missing, C3-M2 or ROC-M1 was used (about 1% of patients). Studies without all three signals were skipped.
- **Epochs:** 30 s. Older stage 3 and stage 4 labels were merged into N3.
- **Window:** from the "Lights Off" to the "Lights On" annotation. In the few studies without one of them, the first or last scored epoch was used.
- **Unscored epochs** were left out of accuracy, kappa and F1, but kept in the duration of the window.

### 3.5 Metrics and statistical methods

- **Agreement:** accuracy, Cohen's kappa (Cohen, 1960) and macro-F1 per patient, then averaged. F1 per stage was averaged over the patients in whom the human scored that stage.
- **Why three metrics:** accuracy is easy to interpret and allows comparison with earlier studies, but it is dominated by the most common stages. Kappa corrects for agreement expected by chance. Macro-F1 gives every stage the same weight, so weak performance on a rare stage such as N1 is not hidden.
- **Clinical markers:** total sleep time (TST), sleep efficiency (SE), REM latency and wake after sleep onset (WASO), as YASA minus human.
- **Confidence intervals:** percentile bootstrap (Efron, 1979) over patients, 10,000 resamples.
- **Group effects:** GAMLSS (Rigby & Stasinopoulos, 2005) with a Beta distribution: `accuracy ~ pb(sqrt(age)) + sex + race + ethnicity`. The dispersion also depends on age. Modelling the whole distribution and not only the mean follows the approach of Bechny et al. (2025). Each factor was tested with a likelihood-ratio test.
- **Differences in percentage points** are averages over all patients, adjusted for the other factors. The reference groups are female, White and not Hispanic. White was chosen as the reference because it is the largest group, not because it is a norm.
- **Model without age:** fitted for comparison, as if all patients were the same age. If a group difference changes when age is removed, part of it comes from the groups having different ages.

Race and ethnicity are recorded as separate variables in the dataset and were analysed separately. The "Other/unknown" race category pools patients without a recorded race with two categories too small to analyse.

### 3.6 Acceptance criteria and analysis plan

No acceptance criteria were defined in advance and the analysis plan was not registered. The exclusion rules were chosen after a first look at the results, and the sensitivity cohort was added to show their influence. P-values were not corrected for multiple comparisons.

## 4. Results

### 4.1 Demographics

Median age was 8.0 years (interquartile range 4.1-13.0; 5th-95th percentile 1.2-18.1). Of the 3,538 patients, 1,093 (31%) were under 5 years.

| Variable | Group | Patients | Share |
| --- | --- | --- | --- |
| Sex | Female | 1,544 | 43.6% |
| | Male | 1,994 | 56.4% |
| Race | White | 2,335 | 66.0% |
| | Black | 720 | 20.4% |
| | Multiple | 263 | 7.4% |
| | Asian | 91 | 2.6% |
| | Other/unknown | 129 | 3.6% |
| Ethnicity | Not Hispanic | 3,318 | 93.8% |
| | Hispanic | 179 | 5.1% |
| | Other/unknown | 41 | 1.2% |

### 4.2 Overall performance

| Metric | Mean | 95% CI | SD | 5th percentile | Median | 95th percentile |
| --- | --- | --- | --- | --- | --- | --- |
| Accuracy | 0.741 | 0.737-0.744 | 0.119 | 0.503 | 0.767 | 0.881 |
| Cohen's kappa | 0.643 | 0.638-0.648 | 0.148 | 0.354 | 0.672 | 0.828 |
| Macro-F1 | 0.639 | 0.635-0.643 | 0.119 | 0.418 | 0.662 | 0.794 |

The narrow confidence intervals describe the precision of the mean, not the reliability for one patient. In 5% of patients, accuracy was about 50% or lower.

### 4.3 Performance by sleep stage

| Stage | Mean F1 per patient | 95% CI |
| --- | --- | --- |
| Wake | 0.744 | 0.739-0.749 |
| N1 | 0.246 | 0.241-0.251 |
| N2 | 0.746 | 0.740-0.751 |
| N3 | 0.844 | 0.839-0.848 |
| REM | 0.639 | 0.630-0.647 |

Pooled over 3.3 million epochs, YASA assigned the human-scored stages as follows (percent of each row):

| Human \ YASA | Wake | N1 | N2 | N3 | REM |
| --- | --- | --- | --- | --- | --- |
| Wake | **80.2** | 11.6 | 5.0 | 0.6 | 2.7 |
| N1 | 18.9 | **47.8** | 25.1 | 0.9 | 7.3 |
| N2 | 4.8 | 10.5 | **76.2** | 5.6 | 3.0 |
| N3 | 4.4 | 0.9 | 12.9 | **81.5** | 0.3 |
| REM | 4.2 | 13.4 | 24.4 | 1.0 | **57.0** |

Two weaknesses stand out:

- **N1** is often confused with N2 and wake. A low agreement for N1 (40.3%) was also reported for YASA in adults by Chen et al. (2026).
- **REM** is missed in 43% of epochs, most often scored as N2. The problem is largest in the youngest: mean REM F1 was 0.38 under 2 years and 0.68 at 12-18 years.

### 4.4 Effect of age

| Age (years) | Patients | Accuracy (95% CI) | Kappa | Change in accuracy when YASA is given age and sex (points, 95% CI) |
| --- | --- | --- | --- | --- |
| <1 | 147 | 0.569 (0.549-0.589) | 0.451 | -5.4 (-6.2 to -4.6) |
| 1-2 | 171 | 0.586 (0.569-0.604) | 0.471 | -5.2 (-5.9 to -4.5) |
| 2-3 | 274 | 0.652 (0.638-0.666) | 0.544 | -5.2 (-5.8 to -4.7) |
| 3-5 | 501 | 0.696 (0.687-0.706) | 0.593 | -4.3 (-4.7 to -3.9) |
| 5-8 | 674 | 0.763 (0.756-0.769) | 0.672 | -2.3 (-2.6 to -2.0) |
| 8-12 | 723 | 0.786 (0.779-0.792) | 0.697 | -0.9 (-1.1 to -0.6) |
| 12-18 | 862 | 0.793 (0.787-0.799) | 0.699 | -0.6 (-0.8 to -0.5) |
| 18+ | 186 | 0.772 (0.759-0.785) | 0.658 | +0.2 (-0.2 to +0.6) |

Each age group includes its lower limit and excludes its upper limit. The "<1" group starts at 2 months.

The effect of age was strong and non-linear (Table in section 4.5). For a White, non-Hispanic girl, the model predicts an accuracy of 0.574 at 6 months, 0.674 at 3 years, 0.738 at 5 years and 0.801 at 12 years.

The lowest accuracy was found in the age range that is missing from YASA's training data (section 3.1). This agrees with Bechny et al. (2025), who found a significant non-linear effect of age on YASA's performance in a different clinical cohort, with the largest difficulties in pediatric patients. They name two likely reasons: children are under-represented in training data, and scoring rules differ between children and adults. The EEG features used for scoring also change substantially with age during infancy and childhood (Grigg-Damberger et al., 2007).

Giving YASA the patient's age and sex did not solve the problem. It reduced accuracy in every group under 18 years, most in the youngest, and made no clear difference in adults.

### 4.5 Effect of sex, race and ethnicity

Likelihood-ratio tests (main cohort):

| Factor | LRT | df | p-value |
| --- | --- | --- | --- |
| Age | 1,074.0 | 4.1 | <0.001 |
| Race | 38.2 | 4.0 | <0.001 |
| Ethnicity | 4.3 | 2.0 | 0.12 |
| Sex | 2.8 | 1.0 | 0.09 |

Difference in accuracy from the reference group, in percentage points:

| Group (reference) | Unadjusted mean accuracy | Adjusted for age (95% CI) | Model without age (95% CI) | Sensitivity cohort, adjusted for age (95% CI) |
| --- | --- | --- | --- | --- |
| Black (White) | 0.722 | **-2.4 (-3.2 to -1.6)** | -2.3 (-3.3 to -1.4) | -2.3 (-3.2 to -1.5) |
| Multiple races (White) | 0.738 | -0.8 (-2.0 to +0.4) | -0.8 (-2.3 to +0.6) | -0.7 (-2.0 to +0.5) |
| Asian (White) | 0.750 | +0.5 (-1.4 to +2.4) | +0.5 (-1.8 to +2.7) | +0.4 (-1.6 to +2.3) |
| Other/unknown race (White) | 0.765 | -0.5 (-2.8 to +1.7) | +0.1 (-2.7 to +2.7) | +0.8 (-1.5 to +3.0) |
| Hispanic (not Hispanic) | 0.767 | +2.0 (+0.2 to +3.8) | +2.3 (+0.1 to +4.4) | +0.5 (-1.4 to +2.3) |
| Male (female) | 0.736 | -0.6 (-1.2 to +0.0) | -0.9 (-1.6 to -0.1) | -0.5 (-1.2 to +0.1) |

Mean accuracy was 0.745 in White, 0.739 in non-Hispanic and 0.746 in female patients.

Agreement by race, not adjusted for age (mean, 95% CI):

| Race | Patients | Kappa | Macro-F1 | F1 REM |
| --- | --- | --- | --- | --- |
| White | 2,335 | 0.649 (0.643-0.655) | 0.643 (0.638-0.648) | 0.661 (0.651-0.670) |
| Black | 720 | 0.617 (0.607-0.627) | 0.618 (0.610-0.626) | 0.572 (0.554-0.590) |
| Multiple | 263 | 0.641 (0.623-0.659) | 0.639 (0.625-0.653) | 0.621 (0.588-0.654) |
| Asian | 91 | 0.657 (0.627-0.686) | 0.645 (0.620-0.669) | 0.614 (0.565-0.662) |
| Other/unknown | 129 | 0.676 (0.652-0.699) | 0.667 (0.647-0.687) | 0.667 (0.624-0.708) |

| Race | F1 Wake | F1 N1 | F1 N2 | F1 N3 |
| --- | --- | --- | --- | --- |
| White | 0.744 | 0.247 | 0.749 | 0.844 |
| Black | 0.725 | 0.235 | 0.734 | 0.838 |
| Multiple | 0.757 | 0.244 | 0.744 | 0.844 |
| Asian | 0.791 | 0.265 | 0.744 | 0.855 |
| Other/unknown | 0.785 | 0.280 | 0.758 | 0.860 |

The confidence intervals of Black and White patients do not overlap for accuracy, kappa, macro-F1 or REM. **The largest gap is in REM** (F1 0.572 versus 0.661), while N3 is almost the same. This stage-level result was seen after the analysis and is not adjusted for age, so it should be treated as a lead for further work.

**Race.** The lower accuracy in Black patients was the only group difference that held in every model. Two additional checks that do not assume a Beta distribution gave similar estimates: linear regression with robust standard errors (-2.3 points) and median regression (-2.5 points). For the other groups no difference was demonstrated, which is not evidence that there is none. The Asian group in particular is small and its interval is wide. For patients of multiple races, median regression suggested a difference of -1.7 points that the main model did not confirm.

**The difference is not explained by age.** It is almost the same with and without age in the model, and mean age was similar (9.0 years in Black and 8.9 in White patients).

**This finding does not by itself show that YASA is biased against Black patients.** The model does not include sleep apnea severity, BMI or other diagnoses. This matters because YASA's performance declines as the apnea-hypopnea index (AHI) rises (Bechny et al., 2025), and both the prevalence and the severity of sleep-disordered breathing have been reported to be higher in Black or minority children (Redline et al., 1999; McQuillan et al., 2023). Clinical differences could therefore explain part or all of the gap. Signal quality related to hair type (Choy et al., 2021) and differences in human scoring are other possible causes, and neither was measured here. A simple lack of Black participants in training is a less likely explanation, because they made up 29% of the training set. Whatever the cause, the lower agreement itself is a measured fact in this sample.

**Comparison with the original validation.** Vallat and Walker (2021) also reported race as a significant predictor of YASA's accuracy, but with a different pattern: accuracy was lower in Hispanic than in non-Hispanic White participants, in a small Hispanic sample (n = 40), and no other pair of groups differed. Neither pattern was reproduced in the other dataset, which is one more reason not to generalise from a single sample.

**Ethnicity.** The higher accuracy in Hispanic patients is not reliable: the overall test for ethnicity was not significant, and the difference largely disappeared in the sensitivity cohort.

**Sex.** The difference was small and not statistically significant once age was included, in line with the absence of a gender effect for YASA in Bechny et al. (2025). Without age in the model it would have been reported as significant.

### 4.6 What ignoring age would have shown

| Model | GAIC (lower is better) | R² |
| --- | --- | --- |
| With age | -7,029 | 0.33 |
| Without age | -5,656 | 0.01 |

The model with age explains about a third of the variation in accuracy, whereas sex, race and ethnicity together explain about 1%. Treating all patients as if they were the same age would give one average accuracy of 74%, which overstates performance in infants by about 17 points and understates it in adolescents by about 5 points. R² here is the generalised R² of the whole model, including the effect of age on dispersion.

### 4.7 Clinical markers

| Marker | Mean difference (YASA - human) | 95% CI of the mean | SD | 5th to 95th percentile |
| --- | --- | --- | --- | --- |
| TST (min) | -4.6 | -5.8 to -3.3 | 37.7 | -67.1 to +43.5 |
| SE (percentage points) | -1.0 | -1.3 to -0.7 | 8.0 | -14.6 to +9.2 |
| WASO (min) | +10.8 | +9.6 to +12.0 | 36.3 | -33.5 to +80.5 |
| REM latency (min) | +1.7 | -1.3 to +4.6 | 89.3 | -147.0 to +151.0 |

Human median values were: TST 397.5 min, SE 86.4%, WASO 33.0 min and REM latency 119.0 min.

**The mean error for REM latency is misleading.** It is close to zero because errors in opposite directions cancel out. YASA found REM later than the human in the youngest (+57 min under 1 year, +46 min at 1-2 years) and earlier in adolescents and adults (-18 min at 12-18 years, -23 min at 18+). For an individual patient the error often exceeds an hour. REM latency from YASA should not be used clinically without human review. This applies to the other markers as well, although their errors are smaller.

### 4.8 Comparison with the pilot

| Metric | Sleep-EDF, healthy adults (95% CI) | NCHSDB, clinical and mostly pediatric (95% CI) |
| --- | --- | --- |
| Accuracy | 0.692 (0.674-0.711) | 0.741 (0.737-0.744) |
| Kappa | 0.569 (0.545-0.594) | 0.643 (0.638-0.648) |
| Macro-F1 | 0.584 (0.563-0.606) | 0.639 (0.635-0.643) |
| TST difference (min) | -7.8 (-15.5 to -0.2) | -4.6 (-5.8 to -3.3) |
| WASO difference (min) | +30.9 (+24.0 to +37.7) | +10.8 (+9.6 to +12.0) |
| REM latency difference (min) | -68.8 (-80.1 to -57.6) | +1.7 (-1.3 to +4.6) |

The higher overall accuracy on NCHSDB does **not** mean that YASA works better in children. The two datasets differ in several ways at once: EEG derivation (Fpz-Cz versus C4-M1), EMG signal, scoring rules, analysis window and population. Within NCHSDB, accuracy is clearly lowest in young children.

The large REM-latency error in the pilot was not reproduced. In NCHSDB, YASA's first sleep epoch was REM in 81 of 3,538 patients (2%), compared with 56 of 142 recordings (39%) in the pilot. This suggests that the pilot problem was related to its recordings or channels, but it was not tested directly.

### 4.9 Where performance is lowest

Individual recordings and hypnograms are not shown, because only aggregate results may be published. Instead, the 5% of patients with the lowest accuracy (50.3% or lower, n = 177) are compared with the rest:

| Characteristic | Lowest 5% | Other patients |
| --- | --- | --- |
| Median age (years) | 2.2 | 8.3 |
| Under 5 years | 83.6% | 28.1% |
| Black patients | 16.9% | 20.5% |
| Median human sleep efficiency | 87.4% | 86.4% |
| Mean F1: Wake / N1 / N2 / N3 / REM | 0.53 / 0.08 / 0.37 / 0.58 / 0.25 | 0.76 / 0.25 / 0.76 / 0.85 / 0.65 |

- **Very low accuracy is mainly a problem of early childhood.** It occurred in 28.6% of patients under 1 year, 22.8% at 1-2 years and about 1% from 5 years on.
- **All stages are affected**, most of all N2 and REM.
- **Black patients are not over-represented** in this group. The race difference is therefore a small shift across many patients, not a few very poor results.
- **Sleep efficiency was similar**, so poor sleep does not explain these cases.

**Robustness.** Applying YASA to patients under 5 is itself a test outside the training range, and performance dropped clearly. Robustness to noise, missing channels and poor electrode contact was not tested.

## 5. Limitations and Known Gaps

- **Clinical confounders:** AHI, BMI and diagnoses were not included in the model. This is the most important gap for interpreting the race difference. BMI and diagnosis data are available in NCHSDB and should be the next step.
- **One hospital:** all data come from a single center. Differences between groups may not generalise to other hospitals or countries.
- **Signal quality** was not measured, so its role in the race difference is unknown.
- **Reference standard:** human scoring is itself imperfect. Bechny et al. (2025) cite agreement between human scorers of approximately 75-80%, so part of the disagreement is not an error of YASA. Agreement between scorers was not measured here.
- **Race and ethnicity labels** come from hospital records. How they were collected was not verified, and 129 patients are in the "Other/unknown" race group.
- **Small groups:** estimates for Asian and Hispanic patients are imprecise. Two race categories were too small to analyse at all.
- **Model fit:** residuals of the GAMLSS had heavier tails than expected (skewness -1.0, kurtosis 6.2), so the model describes studies with very low accuracy less well. The main race finding was therefore checked with two other methods (section 4.5). These two checks are not part of the scripts in the repository.
- **Incomplete data:** 28 studies (0.7%) were not downloaded.
- **Exclusions chosen after seeing the data** (section 3.6). The conclusions on age, race and sex were the same in the sensitivity cohort.
- **Robustness** to noise or poor signal quality was not tested.
- **Version mismatch:** YASA's model was trained with an older version of scikit-learn than the one used here, as described in the pilot report.

## 6. Coverage of Requirements by This Exercise

| Requirement | What was done | Status |
| --- | --- | --- |
| Article 15: accuracy | Accuracy, kappa and F1 with bootstrap CIs in 3,538 patients | Addressed |
| Article 15: robustness | Tested outside the training age range (section 4.9); noise and poor signal not tested | Partially addressed |
| Article 10: bias by age and sex | GAMLSS, with a sensitivity cohort | Addressed |
| Article 10: bias by race and ethnicity | GAMLSS adjusted for age and sex; small groups imprecise; clinical confounders not included | Partially addressed |
| Annex IV 2(g): potentially discriminatory impacts | Accuracy difference quantified for each group; cause and clinical consequence not examined | Partially addressed |
| Post-market monitoring | Written as a plan (section 7) | Addressed (as a plan only) |
| Documented data flow | 3,984 studies to 3,538 patients, with reasons | Addressed |
| Data minimisation | Aggregates only | Addressed |
| Reproducibility | Scripts, versions and seed recorded; data available only from NSRR | Partially addressed |

The race and ethnicity gap identified in the pilot is now partly closed. The table makes no statement on whether YASA complies with the EU AI Act.

## 7. What Clinical Evaluation and Post-Market Monitoring Would Need to Cover

YASA is not a medical device. If it, or a similar model, became part of one, two MDR processes would apply: **clinical evaluation**, the systematic assessment of clinical data on the device, and **post-market surveillance**, the monitoring of its performance after launch.

### 7.1 Risks identified in this audit

In risk management for medical devices (ISO 14971; International Organization for Standardization, 2019), risk combines the probability of harm and its severity. Lower performance in a subgroup is therefore a risk to be managed, not only a statistical result. Severity was not assessed here, because it depends on the intended use.

| Finding | Possible consequence | Possible control |
| --- | --- | --- |
| Accuracy below 70% under 5 years | Wrong sleep structure in the report of a young child | Exclude this age group or validate it separately |
| REM often missed; REM latency unreliable | Misleading REM-based markers | Mandatory human review of REM |
| Lower accuracy in Black patients | Unequal quality of care | Investigate the cause; monitor by group |
| Lower accuracy when age and sex are supplied | Worse results from a seemingly helpful option | Do not use the option under 18 without validation |

### 7.2 Before use

1. Set acceptance criteria in advance, including the largest acceptable difference between groups.
2. Report performance by age group, never only as one average.
3. Repeat the race analysis with AHI, BMI and diagnoses, and test whether the difference affects clinical decisions.

### 7.3 Monitoring after launch

- **Manual corrections** by stage, age group, race and ethnicity, as a practical signal of falling accuracy
- **Patient mix:** a rising share of children under 5 should trigger a review
- **REM latency and REM share** by age group
- **Signal quality** and the share of recordings that cannot be scored, by group
- **Re-validation** after every change of the model, software versions or recording equipment

## 8. Reproducibility

| Component | Version |
| --- | --- |
| Python | 3.11.16 |
| YASA | 0.7.0 |
| MNE | 1.13.2 |
| scikit-learn | 1.9.1 |
| LightGBM | 4.7.0 |
| NumPy / pandas | 2.4.6 / 3.0.5 |
| rpy2 | 3.5.11 |
| R | 4.1.3 |
| gamlss / gamlss.dist | 5.4.22 / 6.1.1 |

The versions, except that of YASA, are from the environment record made for the pilot on 5 October 2026. The YASA version is stored with every NCHSDB result. The bootstrap seed is 20261002. The order in which the scripts are run is described in README.md. The data can be requested from https://sleepdata.org/datasets/nchsdb.

## 9. Conclusion

In 3,538 mostly pediatric patients, YASA agreed with human scoring in 74.1% of epochs on average. Age mattered most: accuracy was about 57% in infants and 79% in adolescents, so one overall figure is not an adequate description of performance in children.

Accuracy was also 2.4 percentage points lower in Black than in White patients. Differences in age do not explain this, but clinical factors were not examined, so the cause remains open. No reliable difference was found by sex or ethnicity.

**This was a non-commercial practice exercise for educational purposes, not a regulatory submission.** Before any real use in children, the staging would need validation by age group, a check of the race difference against clinical factors, and acceptance criteria set in advance.

## 10. Acknowledgement

NCH Sleep DataBank was supported by the National Institute of Biomedical Imaging and Bioengineering of the National Institutes of Health under Award Number R01EB025018. The National Sleep Research Resource was supported by the U.S. National Institutes of Health, National Heart Lung and Blood Institute (R24 HL114473, 75N92019R002, 75N92025R00007).

The data were obtained through the National Sleep Research Resource. NSRR R24 HL114473: NHLBI National Sleep Research Resource.

## 11. References

Bechny, M., Fiorillo, L., van der Meer, J., Schmidt, M., Bassetti, C., Tzovara, A., & Faraci, F. (2025). Beyond accuracy: A framework for evaluating algorithmic bias and performance, applied to automated sleep scoring. *Scientific Reports, 15*, Article 21421. https://doi.org/10.1038/s41598-025-06019-4

Chen, Z., Pruett, N., & Scullin, M. K. (2026). YASA automated sleep staging performance across seven nights of normal sleep and sleep restriction. *Journal of Clinical Sleep Medicine, 22*, Article 51. https://doi.org/10.1007/s44470-026-00059-x

Choy, T., Baker, E., & Stavropoulos, K. (2021). Systemic racism in EEG research: Considerations and potential solutions. *Affective Science, 3*(1), 14-20. https://doi.org/10.1007/s42761-021-00050-0

Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement, 20*(1), 37-46.

Efron, B. (1979). Bootstrap methods: Another look at the jackknife. *The Annals of Statistics, 7*(1), 1-26.

European Parliament & Council of the European Union. (2017). *Regulation (EU) 2017/745 on medical devices (MDR)*. https://eur-lex.europa.eu/eli/reg/2017/745/oj

European Parliament & Council of the European Union. (2024). *Regulation (EU) 2024/1689 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act)*. https://eur-lex.europa.eu/eli/reg/2024/1689/oj

European Parliament & Council of the European Union. (2026). *Regulation (EU) 2026/1744* \[Digital Omnibus on AI\]. https://eur-lex.europa.eu/eli/reg/2026/1744/oj/eng

Gramfort, A., Luessi, M., Larson, E., Engemann, D. A., Strohmeier, D., Brodbeck, C., Goj, R., Jas, M., Brooks, T., Parkkonen, L., & Hämäläinen, M. (2013). MEG and EEG data analysis with MNE-Python. *Frontiers in Neuroscience, 7*, Article 267.

Grigg-Damberger, M., Gozal, D., Marcus, C. L., Quan, S. F., Rosen, C. L., Chervin, R. D., Wise, M., Picchietti, D. L., Sheldon, S. H., & Iber, C. (2007). The visual scoring of sleep and arousal in infants and children. *Journal of Clinical Sleep Medicine, 3*(2), 201-240. https://doi.org/10.5664/jcsm.26819

Grigg-Damberger, M. M. (2016). The visual scoring of sleep in infants 0 to 2 months of age. *Journal of Clinical Sleep Medicine, 12*(3), 429-445. https://doi.org/10.5664/jcsm.5600

International Organization for Standardization. (2019). *Medical devices: Application of risk management to medical devices* (ISO 14971:2019).

Johner Institute. (n.d.). *AI guideline for medical device manufacturers* \[Source code repository\]. GitHub. https://github.com/johner-institut/ai-guideline

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems, 30*.

Lee, H., Li, B., DeForte, S., Splaingard, M. L., Huang, Y., Chi, Y., & Linwood, S. L. (2022). A large collection of real-world pediatric sleep studies. *Scientific Data, 9*, Article 421. https://doi.org/10.1038/s41597-022-01545-6

McQuillan, M. E., Jones, I. C., Abu Mayyaleh, H. F., Khan, S., & Honaker, S. M. (2023). Health disparities in the detection and prevalence of pediatric obstructive sleep apnea. *Frontiers in Sleep, 2*, Article 1225808. https://doi.org/10.3389/frsle.2023.1225808

Medical Device Coordination Group & Artificial Intelligence Board. (2025). *FAQ on interplay between the Medical Devices Regulation & In vitro Diagnostic Medical Devices Regulation and the Artificial Intelligence Act* (MDCG 2025-6 / AIB 2025-1). https://health.ec.europa.eu/latest-updates/mdcg-2025-6-faq-interplay-between-medical-devices-regulation-vitro-diagnostic-medical-devices-2025-06-19_en

Redline, S., Tishler, P. V., Schluchter, M., Aylor, J., Clark, K., & Graham, G. (1999). Risk factors for sleep-disordered breathing in children: Associations with obesity, race, and respiratory problems. *American Journal of Respiratory and Critical Care Medicine, 159*(5), 1527-1532. https://doi.org/10.1164/ajrccm.159.5.9809079

Rigby, R. A., & Stasinopoulos, D. M. (2005). Generalized additive models for location, scale and shape. *Journal of the Royal Statistical Society: Series C (Applied Statistics), 54*(3), 507-554.

Vallat, R., & Walker, M. P. (2021). An open-source, high-performance tool for automated sleep staging. *eLife, 10*, Article e70092. https://doi.org/10.7554/eLife.70092

Zhang, G.-Q., Cui, L., Mueller, R., Tao, S., Kim, M., Rueschman, M., Mariani, S., Mobley, D., & Redline, S. (2018). The National Sleep Research Resource: Towards a sleep data commons. *Journal of the American Medical Informatics Association, 25*(10), 1351-1358. https://doi.org/10.1093/jamia/ocy064

## Appendix A: Scripts and Output Files

| File | Role |
| --- | --- |
| yasa_nchsdb.py | YASA predictions, analysis window, metrics and clinical markers per study |
| nchsdb_cohort.py | Exclusion rules and selection of one study per patient |
| bootstrap_ci_nchsdb.py | Means and 95% CIs, overall and per group; comparison with the pilot |
| gamlss_nchsdb.py | GAMLSS: age, sex, race and ethnicity, with and without age |
| nchsdb_cohort_flow.csv | Number of studies after each step |
| bootstrap_ci_nchsdb.csv, nchsdb_vs_sleepedf.csv | Sources of the tables in sections 4.2-4.5, 4.7 and 4.8 |
| gamlss_nchsdb_tests.csv, gamlss_nchsdb_effects.csv, gamlss_nchsdb_fit.csv | Sources of the tables in sections 4.5 and 4.6 |

The confusion matrix, percentiles, age-specific marker errors and the lowest-accuracy group (sections 4.2, 4.3, 4.7 and 4.9) were computed separately from the saved per-epoch and per-patient results; that code is not in the repository.
