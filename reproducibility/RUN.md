# Running and reproducing KG-LatentNet

The public CPU example exercises the final model's training and prediction code on synthetic arrays. The 444-patient study can be replayed in the authorized research environment with the frozen data, folds and fitted artifacts. The [configuration record](configs/reproduction.json) describes both runs. The [study guide](README.md) gives the architecture, preprocessing, tuning and analysis settings.

## Run the public example from a clean checkout

Use Python 3.10–3.12 and a CPU-compatible PyTorch installation for your platform.

```sh
git clone https://github.com/wuxia1143-1/KG-LatentNet.git
cd KG-LatentNet
python -m venv .venv
```

On Linux or macOS, run the following commands from the repository root.

```sh
.venv/bin/python -m pip install -r final_model/requirements.txt
.venv/bin/python final_model/demo.py
```

On Windows PowerShell, run the following commands instead.

```powershell
.\.venv\Scripts\python.exe -m pip install -r final_model/requirements.txt
.\.venv\Scripts\python.exe final_model/demo.py
```

The expected output starts with `Synthetic run passed. 48 training patients, 12 predictions, 3 seeds`. The example runs one outer partition and checks finite predictions, clipping to the training target quantiles, and agreement between batch and individual predictions within an absolute difference of 0.00005 TBR. It prints a verification message. The example's inputs and outputs describe a synthetic cohort, while the published aggregate tables describe the study cohort. [Example source](../final_model/demo.py).

The example passed from an independent export of the tracked files on Windows with Python 3.12.3 and PyTorch 2.7.1+cpu. Its maximum absolute difference between batch and individual predictions was 4.23e-09 TBR. The verification used the installed environment recorded under `public_example.verified_run`. [Configuration record](configs/reproduction.json).

## Fit and evaluate with an authorized cohort

1. Prepare one row per patient with the date alignment, masks and column order in the [input contract](../final_model/README.md). Keep the pre-imputation tabular matrix aligned with the longitudinal tensors. For the study, use the original eligible records, endpoint selection, preprocessing and tabular summaries from the controlled data adapter.
2. For a study replay, map the frozen outer development and test patient IDs to the corresponding rows. Preserve the archived ordering within each fold. Check that development and test sets are disjoint, and that the union of the five test sets contains each eligible patient exactly once. Use the original zero-based fold ID for seeds and selected settings.
3. For each fold, call `fit_model(ds, raw, names, train_indices=train, fold=fold_id)`, using the interface documented in [the final model package](../final_model/README.md). Supply the original three checkpoints in seed order through `checkpoints` to replay the published encoder fits. The from-scratch call refits the encoder. Both paths fit the fold-specific anchors and readouts on the development patients. Call `predict_tbr` with inputs for the held-out patients, omitting their endpoint TBR and endpoint-window labels.
4. Use the same development and test patients for the comparators. The [classical configurations](configs/classical_baselines.json) and the [original](configs/original_neural_selected_epochs.csv) and [added](configs/expanded_neural_selected_epochs.csv) neural epoch records identify the locked choices by fold. The [archived runners](archive/README.md) describe the adapters, upstream dependencies and required controlled inputs. For newly collected data, use patient-level splits and perform selection only within the development data.

The archived environment was Linux x86_64 with Python 3.10.13, PyTorch 2.9.1+cu128 and CUDA 12.8. For a historical replay, record the package versions, device, controlled input and checkpoint versions, and the comparator source revisions available to the authorized team. Hardware, math libraries and retraining can affect numerical agreement. [Archived package versions](configs/analysis_package_versions.txt) and [data availability](../DATA_AVAILABILITY.md).

## Check the published outputs

- Match outcomes, fold IDs and predictions by patient. Use one final composite prediction for KG-LatentNet and the mean of the repeated predictions for each comparator, then compute MAE, RMSE and pooled R² on the combined held-out patients. For the published main tables, the count is 444 per model. Retain aligned row order and the archived resampling settings when checking confidence intervals and paired tests. [Evaluation configuration](configs/reproduction.json) and [paired analysis source](archive/final_jbhi_robust_readout/code/analyse_prediction_statistics.py).
- Compare pre-rounding values against the [aggregate results index](../experiment_summary/README.md), which identifies the original and extended main tables, learning curves, ablations, and sensitivity results. Use the protocol associated with each table or figure. In particular, the full-size learning-curve point estimates match the main table, and the intervals use a separate bootstrap run.
- Keep patient-level inputs, fold IDs, predictions and checkpoints in the controlled environment. The publicly tracked outputs are aggregate results and configuration files. [Data availability](../DATA_AVAILABILITY.md).
