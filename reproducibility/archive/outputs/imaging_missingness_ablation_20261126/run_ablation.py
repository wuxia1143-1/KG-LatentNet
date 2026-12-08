"""Run under results/<experiment> on the original training server."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RESTRICTED = ROOT / "results/tbr_only_fair_comparison_20261125_v1"
os.umask(0o077)
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "reviewer1_2_final_cost_learning"))

VARIANTS = ("all_missing", "missing_gt70")
PEER = "clinical_selected24"


def inputs():
    import experiment as ex
    import numpy as np

    ds, raw, names, prior, therapy = ex.source()
    with (ROOT / "final_jbhi_robust_readout/supplement/input_feature_dictionary.csv").open(
        encoding="utf-8-sig"
    ) as f:
        imaging = [r["source_name"] for r in csv.DictReader(f) if r["baseline_imaging_only"] == "True"]
    static_cols = [ds["feature_names"]["static_features"].index(name) for name in imaging]
    tab_cols = [names.index("static::" + name) for name in imaging]
    assert len(ds["patient_id"]) == 444 and static_cols == list(range(37, 49))
    np.testing.assert_array_equal(ds["static_features"][:, static_cols], raw[:, tab_cols])
    return ex, ds, raw, names, prior, therapy, imaging, static_cols, tab_cols


def selections(data):
    import numpy as np

    ex, ds, raw, names, _, _, fields, static_cols, tab_cols = data
    missing = ~np.isfinite(ds["static_features"][:, static_cols])
    rates = missing.mean(axis=0)
    chosen = {"all_missing": rates == 1., "missing_gt70": rates > .70}
    assert [int(chosen[key].sum()) for key in VARIANTS] == [2, 8]
    by_fold = np.stack([missing[ex.partitions(ds, fold)[0]].mean(axis=0) for fold in range(5)])
    return fields, missing, by_fold, chosen


def clinical_prediction(ex, ds, raw, names, fold, train, test, tab_cols):
    import numpy as np
    from run_mae_primary_oof import NEW_CLINICAL, extended_baseline, legacy

    library = legacy.LIBRARIES["clinical_selected20"] + NEW_CLINICAL
    assert len(library) == 24
    selector = legacy.selector()
    # Every candidate using tabular features is explicitly restricted to clinical features.
    for cfg in library:
        if cfg["kind"] in ("forest", "xgboost", "ridge"):
            assert set(tab_cols).isdisjoint(selector(names, cfg["feature_mode"]))
    archived = ex.read_json(ex.CONFIG)[fold]["settings"][PEER]
    prior_selection = ex.read_json(RESTRICTED / f"selection_{fold}.json")["new"][PEER]
    assert archived["id"] == prior_selection
    y = ds["endpoint_tbr_y"].reshape(-1)
    bounds = np.quantile(y[train], [.005, .995])
    p = np.clip(extended_baseline(archived, ds, raw, names, train, test, ex.SEEDS[0]+fold)[0], *bounds)
    with np.load(RESTRICTED / f"pred_classical_{fold}.npz") as previous:
        np.testing.assert_array_equal(previous["test"], test)
        np.testing.assert_array_equal(previous["truth"], y[test])
        np.testing.assert_allclose(previous[PEER], p, rtol=0, atol=1e-12)
    return p, archived["id"]


def worker(variant, fold):
    from filelock import FileLock
    import numpy as np
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output = OUT / f"{variant}_{fold}.npz"
    with FileLock(str(output.with_suffix(".lock"))):
        if output.exists():
            return
        data = inputs()
        ex, ds, raw, names, prior, treatment, _, static_cols, tab_cols = data
        _, _, _, chosen = selections(data)
        train, test = ex.partitions(ds, fold)
        assert set(train).isdisjoint(test) and len(train)+len(test) == 444
        control, config = clinical_prediction(ex, ds, raw, names, fold, train, test, tab_cols)
        # Match the prior 12-field ablation. Constant inputs remove values and
        # missingness information while preserving architecture and seed pairing.
        applied = chosen[variant]
        ds["static_features"][:, np.asarray(static_cols)[applied]] = 0.
        raw[:, np.asarray(tab_cols)[applied]] = 0.
        env, episodes = ex.make_env(ds, raw, names, train, test, prior, treatment, fold)
        choice, readers = ex.final_settings()
        forecasts = []
        for repeat in range(3):
            checkpoint, alpha, _ = ex.trained_member(ds, prior, treatment, env, episodes, fold, repeat)
            forecasts.append(ex.long_rmse.seed_forecasts(ds, prior, treatment, env, checkpoint, alpha, readers))
            print("SEED_DONE", variant, fold, repeat, flush=True)
        prediction = ex.ensemble(forecasts, env, choice, readers)
        y = ds["endpoint_tbr_y"].reshape(-1)[test]
        for a in (prediction, control):
            assert a.shape == y.shape and np.isfinite(a).all()
        pending = output.with_suffix(".pending")
        with pending.open("wb") as handle:
            np.savez(handle, test=test, truth=y, kg=prediction, clinical=control, config=config)
        pending.replace(output)
        print("DONE", variant, fold, flush=True)


def coordinate():
    from concurrent.futures import ThreadPoolExecutor

    def queue(gpu, jobs):
        for variant, fold in jobs:
            with (OUT / f"{variant}_{fold}.log").open("a") as log:
                subprocess.run([sys.executable, "-u", __file__, variant, str(fold)],
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=log,
                               stderr=subprocess.STDOUT, check=True)
    schedule = [(variant, fold) for fold in range(5) for variant in VARIANTS]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(queue, i % 2, schedule[i::4]) for i in range(4)]
        for job in futures:
            job.result()
    print("TRAINING_COMPLETE", len(schedule), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=(*VARIANTS, "coordinate"))
    parser.add_argument("fold", nargs="?", type=int, choices=range(5))
    args = parser.parse_args()
    if args.mode == "coordinate":
        coordinate()
    else:
        worker(args.mode, args.fold)


if __name__ == "__main__":
    main()
