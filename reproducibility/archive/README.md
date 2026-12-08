# Archived research scripts

Paths under this directory mirror their locations in the study workspace. The [manifest](../archive_manifest.tsv) records SHA-256 digests after line endings are normalized to LF. The scripts document how the locked experiments were run. Several entry points depend on the original workspace, private cohort loaders or checkpoint outputs, and upstream model checkouts. Run the public [synthetic example](../../final_model/demo.py) to verify the packaged final model.

- `paper_revision/` and `final_jbhi_robust_readout/code/` record the original neural and classical comparator implementations and paired statistics. The filenames correspond to the frozen reference recipes in [configs](../configs/).
- `outputs/new_imts_baselines_20261202/` records the three later author-model adapters, fold training/epoch selection and aggregation. The adapters expect the pinned sources and compatible MAE-Base visual initialization under their documented relative paths. The research runner reuses the original patient folds and requires CUDA. Upstream code and downloaded weights are obtained separately from their respective sources.
- `reviewer1_2_final_cost_learning/` records nested training subsets, bootstrap intervals and the matched CPU workload.
- `final_jbhi_delayed_readout_revision/` records the frozen evaluation, latent-score, temporal, prior, trajectory and secondary analyses.
- The remaining experiment folders under `outputs/` show the specific imaging ablation, clinical contrast and GPU timing procedures.

The archive includes scripts only. Study data, per-patient return values, fold assignments, trained patient checkpoints and local logs require access to the controlled study environment.
