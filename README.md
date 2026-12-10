# KG-LatentNet

Knowledge-guided latent state modeling of post-treatment vascular responses in
lung cancer patients.

This repository contains the public source code for KG-LatentNet, including
model definitions, data preprocessing utilities, training/evaluation scripts,
baseline adapters, and paper-result generation scripts.

## Final Model

The final delayed-duration KG-LatentNet implementation is in
[`final_model/`](final_model/). It accepts 47 static variables, 31 longitudinal
channels, seven treatment channels, and a 468-column tabular feature matrix.
The imaging inputs are baseline TBR and 10 additional baseline imaging
covariates. The release includes input dictionaries, the frozen knowledge
prior matrices and a synthetic training and inference example.

```bash
python -m pip install -r final_model/requirements.txt
python final_model/demo.py
```

The [final model README](final_model/README.md) describes prepared input
arrays and the training and prediction APIs. The repository's original
scripts below describe the historical experimental workflow.

## Data Missingness

[`data_statistics/`](data_statistics/) provides aggregate missingness for
the 10 retained baseline imaging covariates and 31 longitudinal channels
in the 444-patient study cohort. It includes patient-level rates overall,
by recorded follow-up stratum, and by actual PET interval, plus
visit-level rates across 3,449 active visits. The
[data statistics README](data_statistics/README.md) defines each denominator
and explains the supplementary combined NLR row.

## Experiment summaries

[`experiment_summary/`](experiment_summary/) contains aggregate study results,
including the extended prediction comparison, ablation, subgroup, temporal
validation, sensitivity and learning-curve tables. The folder README records
versions and interpretation boundaries.

## Reproducibility

Start with the [clean-checkout and study replay instructions](reproducibility/RUN.md)
and the corresponding [configuration record](reproducibility/configs/reproduction.json).

The [reproducibility guide](reproducibility/README.md) gives the final model's
hyperparameters, seeds, fixed training budgets, comparator early stopping,
exact selected epochs, statistical protocols and archived implementation
references. It distinguishes the final study settings from the historical
example configurations under `configs/`.

## Data Availability

The patient-level cohort used in the study is not included in this public
repository because it contains non-public clinical data. The repository is
configured to keep raw data, processed folds, checkpoints, patient-level
prediction files, logs, and local experiment outputs out of version control.

To run the pipeline, place an authorized local copy of a de-identified dataset
under `data/raw/` and update:

- `configs/data.yaml`
- `configs/columns.yaml`

By default, the Excel loader looks for generic private-local filenames under
`data/raw/`: `patient_workbook.xlsx`, `medical_prior_knowledge.xlsx`, and
`medical_prior_knowledge_expert.xlsx`. Alternatively, keep your local filenames
and set `KG_LATENTNET_PATIENT_WORKBOOK`, `KG_LATENTNET_KNOWLEDGE_WORKBOOK`, and
`KG_LATENTNET_EXPERT_KNOWLEDGE_WORKBOOK` before running preprocessing.

The current public config files are examples/placeholders and must be adapted
to the local data dictionary before preprocessing.

## Repository Structure

```text
configs/   Example configuration files
data_statistics/  Aggregate patient- and visit-level missingness
final_model/      Final training and prediction implementation
reproducibility/  Final study settings, protocols and archived scripts
scripts/   End-to-end training, evaluation, and paper-result scripts
src/       KG-LatentNet model, preprocessing, baselines, and training modules
```

Patient-level and other non-public generated artifacts are excluded; aggregate summaries in `experiment_summary/` and `data_statistics/` are explicitly tracked:

```text
data/
results/
baseline_results/
logs/
checkpoints/
*.pkl
*.pt
*.pth
*.csv prediction/result outputs
```

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Typical Workflow

After preparing an authorized local dataset and updating the config files:

```bash
python scripts/00_check_data.py
python scripts/01_prepare_data.py
bash scripts/09_run_all_full_5fold.sh
python scripts/honest_real_final_outputs_validation_top.py
python scripts/regenerate_component_ablation_table.py
python scripts/regenerate_paper_style_figures.py
python scripts/supplement_best_model_missingness.py
```

The paper-ready scripts read model outputs from local `results/` directories.
Those outputs are not tracked in git.

## 444-Patient Stratified Five-Fold Workflow

For the current patient-level protocol, endpoint follow-up windows are assigned
from treatment-to-endpoint intervals as follows:

- 6-month window: 3-9 months
- 12-month window: 10-15 months
- 18-month window: 16-21 months
- 24-month window: 22-27 months

If the private cohort requires patient-specific endpoint-month corrections,
create a local file that is intentionally ignored by Git:

```text
configs/local_endpoint_month_overrides.csv
```

Expected columns:

```text
patient_SN,endpoint_month
```

Then run:

```bash
python scripts/01_prepare_data.py
python scripts/run_444_patient_stratified_full_results.py
```

The 444-patient paper-ready workflow includes:

- overall endpoint TBR prediction comparison;
- KG-LatentNet component ablation;
- RF clinical baseline incremental value analysis;
- follow-up window and clinical subgroup stability analysis;
- latent-state clinical association analysis;
- population-, individual-, and stage-level latent-state visualizations.

The generated tables, figures, predictions, checkpoints, logs, and processed
fold files remain local and are not tracked.

## Privacy Guardrails

- Do not commit raw patient workbooks.
- Do not commit processed fold files or split files.
- Do not commit patient-level prediction CSVs.
- Do not commit checkpoints, logs, or intermediate experiment outputs.
- Before pushing, run `git status --short` and verify only source/config/docs
  files, public knowledge priors, model schemas and aggregate missingness
  tables are staged.

## License

No open-source license has been selected yet. Please contact the authors before
redistributing or reusing this code beyond review/reproducibility purposes.
