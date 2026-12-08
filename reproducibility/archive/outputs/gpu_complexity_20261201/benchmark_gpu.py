"""Run on the original training server with one NVIDIA A100 visible.

Only aggregate timings, sizes, and replay checks are printed or written.
"""

import argparse
import json
import os
from pathlib import Path
import pickle
import platform
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "reviewer1_2_final_cost_learning"))
import benchmark as reference
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
import sklearn
import torch
import xgboost as xgb
from run_dual_clock_nested import tree


CPU_BATCH = reference.batch
CUDA_BASELINE = "xgboost_cuda"
METHODS = (*reference.MODELS, CUDA_BASELINE)
GPU_METHODS = ("full", CUDA_BASELINE)
BATCH_COUNTS = (1, 8, "whole_fold")


def cuda_batch(ds, prep, indices, retain_terminal_clock=False):
    host = CPU_BATCH(ds, prep, indices, retain_terminal_clock)
    return {key: value.to("cuda:0") for key, value in host.items()}


def kg_inputs(ds, raw, names):
    indices = [44, 45]
    fields = ds["feature_names"]["static_features"]
    assert [names[i] for i in indices] == ["static::" + fields[i] for i in indices]
    assert not np.isfinite(ds["static_features"][:, indices]).any()
    assert not np.isfinite(raw[:, indices]).any()
    static = ds["static_features"].copy()
    tabular = raw.copy()
    static[:, indices] = 0.0
    tabular[:, indices] = 0.0
    return dict(ds, static_features=static), tabular


def kg_fit(ds, raw, names, train, p, tx, fold, readers):
    torch.cuda.synchronize()
    start = time.perf_counter()
    env, episodes, common = reference.fit_common(ds, raw, names, train, p.cpu(), tx, fold)
    assert env["train"]["static_features"].is_cuda
    members = []
    for repeat in range(3):
        ck, alpha, _ = reference.trained_member(ds, p, tx, env, episodes, fold, repeat)
        model, state = reference.fit_readout(ds, p, tx, env, ck, alpha, readers)
        assert next(model.parameters()).is_cuda
        members.append((model, state))
    torch.cuda.synchronize()
    return env, common, members, time.perf_counter() - start


def xgboost_cuda_infer(group, raw, indices, bounds):
    preds = []
    for artifact in group:
        model = artifact["model"]
        values = model[:-1].transform(raw[indices][:, artifact["columns"]])
        # The booster dispatches to its CUDA predictor. This interface includes
        # DMatrix preparation and the host-to-device copy in the timed request.
        matrix = xgb.DMatrix(values, nthread=1)
        preds.append(np.clip(model[-1].get_booster().predict(matrix), *bounds))
    return np.mean(preds, axis=0)


def xgboost_cuda_fit(ds, raw, train, cpu_artifacts, settings, fold, bounds):
    y = ds["endpoint_tbr_y"].reshape(-1)
    columns = cpu_artifacts[0]["columns"]
    assert all(m["columns"] == columns for m in cpu_artifacts)
    torch.cuda.synchronize()
    start = time.perf_counter()
    group = []
    for seed in (20261030, 20261130, 20261230):
        estimator = tree("xgboost", settings, seed + fold).set_params(device="cuda", tree_method="hist")
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), estimator)
        model.fit(raw[train][:, columns], y[train])
        artifact = dict(kind="xgboost", model=model, columns=columns)
        xgboost_cuda_infer([artifact], raw, train[:1], bounds)
        group.append(artifact)
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    for a in group:
        config = json.loads(a["model"][-1].get_booster().save_config())["learner"]
        assert config["generic_param"]["device"] == "cuda:0"
        assert config["gradient_booster"]["gbtree_train_param"]["updater"] == "grow_gpu_hist"
    return group, duration


def locked_predictions(ds, val, fold):
    ids = np.asarray(ds["patient_id"]).astype(str)[val]
    y = ds["endpoint_tbr_y"].reshape(-1)[val]
    kg = pd.read_csv(reference.FINAL / f"fold_{fold}/private_predictions.csv", dtype={"patient_id": str})
    kg = kg[kg.model.eq("full")].set_index("patient_id").loc[ids]
    np.testing.assert_allclose(kg.y_true, y, atol=5e-7, rtol=0)
    archived = pd.read_csv(reference.OLD / "private_all_oof.csv", dtype={"patient_id": str})
    archive = {"full": kg.y_pred.to_numpy()}
    for name in reference.MODELS[1:]:
        rows = archived[archived.fold.eq(fold) & archived.model.eq(name)]
        assert set(rows["repeat"]) == {0, 1, 2}
        for _, g in rows.groupby("repeat"):
            np.testing.assert_allclose(g.set_index("patient_id").loc[ids].y_true, y, atol=5e-7, rtol=0)
        archive[name] = rows.groupby("patient_id").y_pred.mean().loc[ids].to_numpy()
    return archive


def time_requests(calls, val, fold):
    rng = np.random.default_rng(20261109 + fold)
    records = []
    for batch in BATCH_COUNTS:
        indices = [val if batch == "whole_fold" else rng.choice(val, batch, replace=False)
                   for _ in range(36)]
        for name, predict in calls.items():
            for idx in indices[:5]:
                predict(idx)
            if name in GPU_METHODS:
                torch.cuda.synchronize()
            for idx in indices[5:]:
                start = time.perf_counter()
                predict(idx)
                if name in GPU_METHODS:
                    torch.cuda.synchronize()
                records.append(dict(model=name, fold=fold, batch=batch, n=len(idx),
                                    ms=1000 * (time.perf_counter() - start)))
    return records


def run_fold(ds, raw, names, kg_ds, kg_raw, p, tx, choice, readers, fold):
    train, val = reference.partitions(ds, fold)
    expected = locked_predictions(ds, val, fold)
    print("FOLD_STARTED", fold, flush=True)
    env, common, members, kg_seconds = kg_fit(kg_ds, kg_raw, names, train, p, tx, fold, readers)
    print("KG_TRAINED", fold, round(kg_seconds, 3), flush=True)
    forecast, classical, seconds = reference.classical_fit(ds, raw, names, train, val, fold)
    seconds["full"] = kg_seconds
    cfg = json.loads((ROOT / "final_jbhi_robust_readout/protocol/classical_frozen_settings.json").read_text())
    cuda_group, seconds[CUDA_BASELINE] = xgboost_cuda_fit(
        ds, raw, train, classical["xgboost"], cfg[fold]["settings"]["xgboost"], fold, env["bounds"])
    calls = {"full": lambda idx: reference.deploy(kg_ds, kg_raw, idx, env, common, members, choice, readers)}
    calls.update({name: lambda idx, group=group: reference.classical_infer(group, ds, raw, idx, env["bounds"])
                  for name, group in classical.items()})
    calls[CUDA_BASELINE] = lambda idx: xgboost_cuda_infer(cuda_group, raw, idx, env["bounds"])
    actual = {name: calls[name](val) for name in METHODS}
    errors = {}
    for name in reference.MODELS:
        limit = 5e-5 if name == "full" else 2e-7
        errors[name] = float(np.max(np.abs(actual[name] - expected[name])))
        np.testing.assert_allclose(actual[name], expected[name], rtol=0, atol=limit)
        if name in forecast:
            np.testing.assert_array_equal(actual[name], forecast[name])
    errors[CUDA_BASELINE] = float(np.max(np.abs(actual[CUDA_BASELINE] - expected["xgboost"])))
    for name in METHODS:
        singles = np.concatenate([calls[name](np.array([i])) for i in val[:5]])
        np.testing.assert_allclose(singles, actual[name][:5], rtol=0, atol=5e-5)
    timings = time_requests(calls, val, fold)
    sizes = reference.describe_model([(m.cpu(), s) for m, s in members], env, common, classical)
    sizes[CUDA_BASELINE] = dict(
        members=len(cuda_group),
        trees=sum(a["model"][-1].get_booster().num_boosted_rounds() for a in cuda_group),
        serialized_bytes=len(pickle.dumps((cuda_group, env["bounds"]), protocol=5)),
    )
    return dict(fold=fold, n_train=len(train), n_test=len(val), training_s=seconds,
                model_sizes=sizes, max_replay_error=errors, timing=timings)


def write_json(path, value):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(5)), choices=range(5))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.cuda.device_count() == 1
    assert "A100" in torch.cuda.get_device_name(0)
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    ds, raw, names, p, tx = reference.source()
    assert len(raw) == 444 and p.is_cuda
    kg_ds, kg_raw = kg_inputs(ds, raw, names)
    reference.batch = cuda_batch
    choice, readers = reference.final_settings()
    write_json(args.output / "hardware.json", dict(
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
        xgboost=xgb.__version__, sklearn=sklearn.__version__, host_platform=platform.platform(),
        cpu_affinity=cpu, threads=1, visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        inference_warmups=5, inference_timed_reps=31, training_runs_per_fold=1,
    ))
    for fold in args.folds:
        path = args.output / f"fold_{fold}.json"
        if path.exists():
            print("FOLD_ALREADY_COMPLETE", fold, flush=True)
            continue
        result = run_fold(ds, raw, names, kg_ds, kg_raw, p, tx, choice, readers, fold)
        write_json(path, result)
        print("FOLD_COMPLETE", fold, result["training_s"], result["max_replay_error"], flush=True)


if __name__ == "__main__":
    main()
