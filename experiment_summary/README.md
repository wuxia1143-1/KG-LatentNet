# Aggregate experiment results

These are existing aggregate outputs from the locked delayed-duration KG-LatentNet study, using the 444-patient cohort unless a file specifies a different sample. Source files were copied without recomputing estimates. `source_manifest.csv` identifies the source location in the research workspace; those source directories and patient-level predictions are not part of this release. CSV files retain their original precision and multiple-testing columns.

- `prediction_performance_extended_20261202` adds three comparator models to the original main performance table. The Markdown file describes adaptations and the comparator-specific statistical family. `primary_performance.csv` preserves the original 11-model table and its original intervals.
- `ablation_results_20261127.csv`, `imaging_ablation_paired_20261127.csv` and the clinical comparison files describe component, imaging and clinical comparisons; consult the recorded Holm family rather than combining unrelated P values.
- `subgroup_performance_20261201.csv` and the follow-up and temporal-validation files use different subgroup or split definitions and should not be interpreted as interchangeable.
- `learning_curve.csv` contains the point estimates and original fold-stratified patient-bootstrap bands at four training sizes. The full-size point estimates match the primary table; their bootstrap intervals were separately generated and may differ.
- The population and sensitivity tables summarize model-derived representations, not validated direct measurements of vascular inflammation or causal contributions.
- `gpu_complexity_protocol_20261201.md` describes the timing hardware and workload; timings are not hardware-independent.
- The metabolic prediction files are exploratory target-blind landmark analyses, not adjudicated cardiovascular events.

The final model implementation and its frozen input dictionaries are in `../final_model/`. Full cohort-level missingness summaries are in `../data_statistics/`. No raw patient records, patient-level predictions or trained patient-derived checkpoints are included.
