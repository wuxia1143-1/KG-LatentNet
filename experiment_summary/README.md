# Results for the 13-page JBHI revision

The primary analysis uses one locked out-of-fold prediction per patient
and model. All 444 participants contributed an endpoint. After verification
of two baseline dates, the date-dependent analyses used all 444 PET/CT
date pairs. [Calendar versions and replay](../reproducibility/RUN.md#which-calendar-to-use)
records which analyses involved refitting. Clinical records and individual
predictions remain private.

## Manuscript tables and figures

| Item | Aggregate data | How to read the result |
| --- | --- | --- |
| V | [Prediction performance](table_v_performance.csv) | Fifteen configurations in manuscript order, with one row per metric. `full` is KG-LatentNet and `clinical_selected24` is the Clinical Selector. |
| VI | [Primary paired comparisons](primary_paired.csv) | KG minus comparator. Use `p_holm_6` for MAE and RMSE against RF, XGBoost and the Clinical Selector. All six adjusted P values are below 0.05. |
| VII | [Component ablations](table_vii_ablation.csv) and [paired contrasts](table_vii_ablation_paired.csv) | Variant minus full. The five component contrasts use `p_holm_all5` separately for each error metric. Removing the delayed pathway increased RMSE by 0.00664 (adjusted P = 0.0224). The matched clinical anchor is separate. |
| VIII | [Score stability](representation_stability.csv) | Select `ICC_absolute` and `fold=median`. Combined, short-term and delayed ICCs were 0.949, 0.950 and 0.840 across seeds and 0.554, 0.552 and 0.335 across training compositions. |
| IX | [Exploratory associations](latent_associations_exploratory.csv) | In 15 Holm-adjusted tests, CRP correlated with combined and delayed scores. The model also receives CRP as input, limiting independent interpretation. |
| X | [Subgroup performance](subgroup_performance_20261215.csv) | Actual PET intervals include 440 patients. Age was available for 441. Treatment groups overlap. The 427 records without a positive CVD flag include 120 nonpositive and 307 unrecorded cases. These flags cannot establish incident events. |
| XI | [Chronological test](temporal_validation.csv) and [paired contrasts](temporal_validation_paired.csv) | All four models were refitted in the development cohort. The 89 test patients contributed one prediction each per model. |
| XII | [Deployment size and timing](table_xii_complexity.csv) and [hardware protocol](gpu_complexity_protocol_20261201.md) | The first four rows are from the single-thread CPU study. The A100 rows come from the supplementary benchmark. Its separately timed CPU controls may differ. |
| Fig. 4 | [Population counts](population_score_tertiles.csv) and [thresholds](population_score_thresholds.json) | Apply the pooled one-third and two-thirds quantiles of 444 combined scores to every recorded stratum. Panel B uses the completed dates and the original [selection rule](../reproducibility/README.md). |
| Fig. 5 | [Occlusion sensitivity](input_group_sensitivity.csv) | Within-group percentages sum to 100 before rounding. Longitudinal clinical inputs ranked first at 6–18 months and other baseline imaging at 24 months. These are model sensitivities, with no causal interpretation. |
| Fig. 6 | [Curves](learning_curve.csv), [change](learning_growth.csv) and [paired margins](learning_paired_margins.csv) | The Clinical Selector had lower errors at 89 training patients. KG-LatentNet had the lowest MAE and RMSE at 266 and 355. Bands use 20,000 within-fold patient bootstrap draws. Full-size estimates agree with Table V, with independently generated intervals. |
| XV | [Training settings](../reproducibility/configs/reproduction.json) and [architecture and comparators](../reproducibility/README.md) | Use the fixed 40-epoch auxiliary and 24-epoch alignment budgets for the primary encoder. |

### Actual follow-up and chronological validation

[Recorded strata](followup_time_distribution.csv) contain 199, 120, 74 and
51 patients. Median elapsed time was 11.30 months (IQR 6.63–17.81).
Table X divides elapsed days by 30.4375 and uses the following nonoverlapping
intervals. Three patients were below 3 months and one was at or above 28.
Positive differences indicate higher KG-LatentNet error.

| PET interval in months | n | KG MAE | ΔMAE vs RF (95% CI) | ΔMAE vs Clinical Selector (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| [3, 10) | 197 | 0.1829 | −0.0143 [−0.0254, −0.0034] | −0.0123 [−0.0216, −0.0036] |
| [10, 16) | 119 | 0.1974 | −0.0271 [−0.0451, −0.0101] | −0.0139 [−0.0219, −0.0062] |
| [16, 22) | 73 | 0.3073 | 0.0003 [−0.0148, 0.0154] | 0.0073 [−0.0052, 0.0228] |
| [22, 28) | 51 | 0.2243 | −0.0001 [−0.0168, 0.0163] | 0.0024 [−0.0110, 0.0185] |

The first two intervals favored KG-LatentNet over both comparators.
The longer intervals were inconclusive. These exploratory pointwise
intervals use 20,000 paired patient bootstrap draws stratified by fold.
The [calendar missingness tables](../data_statistics/README.md#actual-pet-intervals)
count patients at risk during each observation window and have different denominators.

For Table XI, 282 patients had both PET examinations before 11 July 2023,
89 had baseline PET on or after that date and 73 crossed the cutoff.
KG-LatentNet achieved MAE 0.2191, RMSE 0.3060 and R² 0.1962.
The adjusted MAE P values were 0.0419 against RF, 0.0616 against XGBoost
and 1.0000 against the Clinical Selector. No RMSE contrast passed correction.
The internal holdout provides limited evidence of an advantage over the
Clinical Selector.

## Supplementary analyses

- **Exact time.** [Performance](followup_time_sensitivity.csv), [paired contrasts](followup_time_paired.csv) and [continuous diagnostics](followup_time_continuous.csv) reuse frozen predictions. The inclusive 3–27 month subset contains 433 patients. Relative to the Clinical Selector, the adjusted P values were 0.02154 for MAE and 0.05882 for RMSE. The linear trend in the paired absolute-error difference did not pass correction (P = 0.05366). [Protocol and seeds](../reproducibility/protocols/exact_followup.json).
- **Day-90 lipid prediction.** [Eligibility](metabolic_sample_flow.csv) and [fold counts](metabolic_fold_counts.csv) show 442 valid landmarks. Two follow-up scans occurred on or before day 90. Paired LDL-C, TG and TC measurements numbered 186, 186 and 177. After 45 target-withheld encoder fits, the [performance](metabolic_prediction_performance.csv) and [paired tests](metabolic_prediction_paired.csv) showed no clear incremental gain from adding KG scores to the clinical model (all 12 adjusted P = 1). The ≥20% increase labels (36, 62 and 17) describe laboratory changes. See [binary results](metabolic_binary_performance.csv), [binary contrasts](metabolic_binary_paired.csv) and [adjusted score effects](metabolic_adjusted_effects.csv).
- **Trajectory reliability.** The frozen model was queried at 25%, 50%, 75% and 100% of elapsed follow-up in 390 patients with at least two active days. None of the 24 [scalar solutions](trajectory_scalar_stability.csv) passed the longitudinal criteria. For K = 4, [omitting the endpoint](trajectory_sensitivity.csv) yielded an adjusted Rand index of 0.217. The [two-group node solution](trajectory_node_stability.csv) had 297 and 93 patients and a median out-of-bag index of 0.937, falling to 0.270 agreement under fixed baseline-day alignment. [Group associations](trajectory_node_associations.csv) varied with follow-up length and recording frequency. Clinical phenotypes remain unvalidated.
- **Fig. 4(B) selection.** Reapplying the three-day minimum, unique dominant modality, median day-count rule and predeclared hash tie-break changed the chemotherapy example. The other three examples, cohort tertile counts and Fig. 5 sensitivities were unchanged. Individual traces remain private.
- **Marker timing.** [Target-withheld analyses](biomarker_time_associations.csv) used 30 encoder fits. Near, late and overlapping counts were 31, 28 and 10 for CRP and 207, 126 and 95 for NLR. Both adjusted interaction P values were 1. IL-6 remained descriptive. [Window rules](../reproducibility/protocols/biomarker_landmark.json).
- **Baseline-conditioned analyses.** The [matched analysis](baseline_conditioned_associations.csv) included 215 and 192 pairs at 0.5 and 0.25 IQR calipers. Adjusted associations with TBR change remained inconclusive. [Performance](baseline_conditioned_performance.csv) and [paired prediction contrasts](baseline_conditioned_paired.csv) address a different question.

## Version and statistical notes

Two confidence limits differ by 0.0001 between the manuscript display
and direct rounding of the archived estimates. The CSVs preserve the
source precision. Neither difference changes whether the interval includes zero.

| Confidence limit | Manuscript | Directly rounded |
| --- | ---: | ---: |
| Table V, RF-All Clinical MAE, lower | 0.2036 | 0.2035 |
| Table VI, KG minus RF MAE, upper | −0.0066 | −0.0065 |

The primary comparison uses 1,000,000 paired swaps. The separate exact-time
analysis uses 200,000 swaps and a different bootstrap seed. Its `Full cohort`
and `All dated` rows now refer to the same 444 participants. Use
`p_holm_6` for the three comparators and two error metrics within each subset.
The additional column `p_holm_30_including_pooled` preserves the source
values. The source field was labeled `p_holm_24_bins`, but the calculation
included the pooled [3, 28) subset along with four bins (5 × 6 tests).
This column does not enter Tables VI, X or XI.

The [original comparison](primary_performance.csv), [extended comparison](prediction_performance_extended_20261202.csv),
[clinical configurations](clinical_performance.csv), [expanded ablations](ablation_results_20261127.csv)
and [fixed-support prior tests](weight_shuffle_paired.csv) retain their own
analysis families. The December 1 subgroup file predates date verification.
Use the December 15 file for Table X. [Provenance](source_manifest.csv)
lists aggregate sources in the study workspace. A plus sign separates
sources combined for one table. No participant identifiers, dated records,
prediction vectors or checkpoints are distributed here.
