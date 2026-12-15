# Data missingness in the study cohort

These tables summarize data availability in the frozen 444-patient cohort
used to estimate follow-up thoracic-aorta TBR. The tables contain counts and
fractions by variable and predefined group. Each `missing_fraction` is on
a 0–1 scale. Multiply by 100 to obtain a percentage.

| File | Contents |
| --- | --- |
| [Baseline imaging covariates](baseline_imaging_covariate_missingness.csv) | Observed and missing patient counts for the 10 retained additional baseline imaging covariates. |
| [Longitudinal variables overall](longitudinal_missingness_by_variable.csv) | Patient-level availability across the 444-patient cohort. |
| [Recorded follow-up strata](longitudinal_missingness_by_followup_stratum.csv) | Patient-level availability in the original 6-, 12-, 18- and 24-month strata. |
| [Actual PET intervals](longitudinal_missingness_by_actual_interval.csv) | Patient-level availability within four elapsed-time bins calculated from baseline PET. |
| [Active visits](visit_level_missingness.csv) | Visit-level rates overall and within each recorded follow-up stratum. |

## Baseline imaging

The denominator for each covariate is 444. A patient is observed when
the prepared baseline field contains a finite value. The 10 covariates
comprise LAD SUVmax, five plaque indicators, and four calcification
indicators from the baseline imaging assessment. An unavailable structured
annotation leaves the presence of plaque or calcification unknown.

Baseline thoracic-aorta TBR is a separate imaging input and is available
for all 444 patients. Two additional calcification fields were entirely
unobserved and excluded from the final input schema. They were the carotid
artery field and the grouped field for the brachiocephalic trunk, subclavian
artery, aortic arch and ascending aorta. The published static indices
match the [final input dictionary](../final_model/kg_latentnet/assets/input_feature_dictionary.csv).

## Longitudinal patient and visit denominators

A patient is missing a channel when its observation mask contains no valid
record in the dated longitudinal history through that patient's assessment
date, inclusive. Separately stored static baseline measurements do not
fill a longitudinal channel. The overall denominator is 444 patients.
The recorded 6-, 12-, 18- and 24-month strata contain 199, 120, 74 and 51
patients, respectively.

An active visit is a retained dated record with an observed longitudinal
channel or a recorded treatment event. The visit-level denominator is
3,449 active records overall and 1,347, 897, 685 and 520 in the recorded
strata, respectively. A channel is missing at a visit if its observation
mask is empty for that record. Patients may contribute multiple records.
For chart-record channels such as events, examination items and the flag
for new cardiovascular or cerebrovascular disease, a missing entry
indicates an unavailable record. The patient's underlying clinical status
remains unknown.

## Actual PET intervals

Elapsed months equal the difference in dates from baseline PET divided
by 30.4375 days. Each bin is open on the left and closed on the right.
The denominator includes patients with a known baseline date whose
assessment falls after the bin's lower bound, including partial coverage.
Each patient is observed for a channel if it was recorded at least once
within that bin and through assessment. A patient may contribute to more
than one bin. All 444 patients have verified paired dates. These bins describe
opportunities to observe a channel during follow-up. Table X assigns each
patient to at most one group by the final PET interval. Its four subgroup
counts therefore have different denominators.

| Elapsed months from baseline PET | Eligible patients |
| --- | ---: |
| (3, 9] | 441 |
| (9, 15] | 266 |
| (15, 21] | 140 |
| (21, 27] | 66 |

## NLR combined

The 31 `model_channel` rows retain the original channel labels and
zero-based indices. The supplementary `derived_summary` row called
`NLR combined` takes the union of source channels 5 and 6. For patient
counts, either source channel qualifies a patient as observed. For visit
counts, either source channel qualifies a visit as observed. This row is
provided for reporting. The model receives the two original channels.

## Complete variable-level summaries

[Static and longitudinal missingness](all_static_and_longitudinal_missingness.csv) contains the original 49 static fields and 31 longitudinal channels for the whole cohort and each recorded follow-up group (400 rows). The 49 static fields include two completely unobserved imaging fields that were excluded from the final model. A separate baseline TBR input is not included in these 49 fields; it is observed for all 444 patients. Static BMI and the longitudinal BMI channel have different sources and denominators and must not be conflated.

[Longitudinal calendar intervals](all_longitudinal_calendar_missingness.csv) gives channel-level summaries by actual interval, including the pre-or-baseline interval. The table itself records the eligibility definition. Counts and fractions summarize patients or active records, not imputed observations. Percentages are 100 times the fractions.

The seven treatment inputs are event indicators, and the available summary has no separate treatment-observation mask or verified missingness denominator. An absent recorded event cannot be assumed to be a missing value or an observed negative. Consequently no numerical treatment-channel missingness rate is reported. Baseline TBR is a separate completely observed input as noted above.
