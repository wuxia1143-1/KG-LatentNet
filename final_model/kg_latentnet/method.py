"""Train the locked three-member model or apply it to a new prepared cohort."""
import csv
from pathlib import Path

import numpy as np
import torch

from .anchors import fit_common
from .training import trained_member, train_only_alpha, SEEDS
from .readout import READERS, fit_readout, deploy

ASSETS = Path(__file__).parent / "assets"
METHOD = "delayed_duration_mse_1.2__0.4"

# These fields were unobserved in the entire training cohort. Both the
# static tensor and the tabular matrix originally placed them at 44–45.
_REMOVED_IMAGING = ("颈动脉.2", "头臂干、锁骨下动脉、主动脉弓，升主动脉.2")
_ZERO_SLOTS = slice(44, 46)


def feature_order():
    """Return the current input columns in their required order."""
    with (ASSETS / "input_feature_dictionary.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    names = {group: [r["source_name"] for r in rows if r["input_group"] == group]
             for group in ("static_features", "dynamic_features", "treatment_features")}
    with (ASSETS / "classical_tabular_dictionary.csv").open(encoding="utf-8-sig", newline="") as f:
        tabular = [r["feature"] for r in csv.DictReader(f)]
    return names, tabular


def _with_frozen_slots(columns, reserved):
    start = _ZERO_SLOTS.start
    return columns[:start] + list(reserved) + columns[start:]


def check_inputs(ds, raw, names):
    expected, columns = feature_order()
    static_names = list(ds["feature_names"]["static_features"])
    tabular_names = list(names)
    frozen_static = _with_frozen_slots(expected["static_features"], _REMOVED_IMAGING)
    frozen_tabular = _with_frozen_slots(columns, ("static::" + name for name in _REMOVED_IMAGING))
    if (tabular_names not in (columns, frozen_tabular) or raw.ndim != 2
            or raw.shape[1] != len(tabular_names)):
        raise ValueError("Tabular columns must match classical_tabular_dictionary.csv in order.")
    if static_names not in (expected["static_features"], frozen_static):
        raise ValueError("static_features must match the published channel order.")
    n = len(raw)
    for key, channels in expected.items():
        if key != "static_features" and list(ds["feature_names"][key]) != channels:
            raise ValueError(f"{key} must match the published channel order.")
    dyn = ds["dynamic_features"]
    if dyn.ndim != 3 or not dyn.shape[1]:
        raise ValueError("Provide at least one time slot per patient, using a masked slot for empty histories.")
    steps = dyn.shape[1]
    shapes = {"static_features": (n,len(static_names)),
              "dynamic_features": (n,steps,len(expected["dynamic_features"])),
              "dynamic_mask": (n,steps,len(expected["dynamic_features"])),
              "treatment_features": (n,steps,len(expected["treatment_features"])),
              "forecast_allowed": (n,steps), "delta_time": (n,steps)}
    for key, shape in shapes.items():
        if ds[key].shape != shape:
            raise ValueError(f"{key} must have shape {shape}")
    for key in ("baseline_tbr_b","time_to_endpoint"):
        if ds[key].shape not in ((n,), (n,1)) or not np.isfinite(ds[key]).all():
            raise ValueError(f"{key} must have one finite value per patient.")
    for key in ("forecast_allowed","dynamic_mask"):
        if not np.isin(ds[key], [0,1]).all():
            raise ValueError(f"{key} must contain binary flags.")
    if not np.isfinite(dyn[ds["dynamic_mask"] > 0]).all():
        raise ValueError("All observed measurements must be finite.")
    for key in ("delta_time","time_to_endpoint","treatment_features"):
        if not np.isfinite(ds[key]).all() or (ds[key] < 0).any():
            raise ValueError(f"Invalid values for {key}")
    return frozen_static, frozen_tabular


def _zero_frozen_slots(values, width):
    if values.shape[1] == width:
        normalized = values.copy()
        normalized[:, _ZERO_SLOTS] = 0
        return normalized
    start = _ZERO_SLOTS.start
    pad = np.zeros((len(values), _ZERO_SLOTS.stop - start), dtype=values.dtype)
    return np.concatenate((values[:, :start], pad, values[:, start:]), axis=1)


def _model_inputs(ds, raw, names):
    frozen_static, frozen_tabular = check_inputs(ds, raw, names)
    # Preserve archived encoder initialization and forest feature sampling.
    static = _zero_frozen_slots(ds["static_features"], len(frozen_static))
    channels = dict(ds["feature_names"], static_features=frozen_static)
    prepared = dict(ds, static_features=static, feature_names=channels)
    return prepared, _zero_frozen_slots(raw, len(frozen_tabular)), frozen_tabular


def fit_model(ds, raw, names, train_indices=None, fold=0, checkpoints=None):
    """Fit on the selected patient rows. Optional original checkpoints replay the encoder fit."""
    ds, raw, names = _model_inputs(ds, raw, names)
    train = np.arange(len(raw)) if train_indices is None else np.asarray(train_indices)
    if train.ndim != 1 or train.dtype.kind not in "iu" or len(set(train.tolist())) != len(train) or (train < 0).any() or (train >= len(raw)).any():
        raise ValueError("Invalid training indices.")
    if ds["endpoint_window"].shape != (len(raw),):
        raise ValueError("endpoint_window must contain one stratum per patient.")
    if ds["endpoint_tbr_y"].shape not in ((len(raw),), (len(raw), 1)):
        raise ValueError("endpoint_tbr_y must contain one measurement per patient.")
    if not np.isfinite(ds["endpoint_tbr_y"].reshape(-1)[train]).all():
        raise ValueError("Training patients need observed follow-up TBR.")
    if checkpoints is not None and len(checkpoints) != len(SEEDS):
        raise ValueError("Exactly three encoder checkpoints are required.")
    with np.load(ASSETS / "deployed_prior_matrices.npz") as matrices:
        prior = torch.as_tensor(matrices["physiology"], dtype=torch.float32)
        therapy = matrices["treatment"].copy()
    env, episodes, common = fit_common(ds, raw, names, train, prior, therapy, fold)
    members = []
    for repeat in range(len(SEEDS)):
        if checkpoints is None:
            ck, alpha, _ = trained_member(ds, prior, therapy, env, episodes, fold, repeat)
        else:
            ck = checkpoints[repeat]
            np.testing.assert_array_equal(ck["train_indices"], train)
            np.testing.assert_array_equal(ck["state"]["prior"].cpu().numpy(), prior.numpy())
            np.testing.assert_array_equal(ck["state"]["tx_prior"].cpu().numpy(), therapy)
            if ck["mode"] != "full" or ck["info"]["seed"] != SEEDS[repeat] + fold:
                raise ValueError("Checkpoint mode or seed differs from the locked configuration.")
            alpha = train_only_alpha(ck, env, ds, prior, therapy, episodes)
        members.append(fit_readout(ds, prior, therapy, env, ck, alpha, READERS))
    settings = {key: env[key] for key in ("bounds", "graph", "tx")}
    return dict(method=METHOD, env=settings, common=common, members=members)


def predict_tbr(model, ds, raw, names, indices=None):
    """Predict follow-up TBR in input order. Query data do not require endpoint labels."""
    if model["method"] != METHOD:
        raise ValueError("The model artifact has a different method identifier.")
    ds, raw, _ = _model_inputs(ds, raw, names)
    indices = np.arange(len(raw)) if indices is None else np.asarray(indices)
    if indices.ndim != 1 or indices.dtype.kind not in "iu" or (indices < 0).any() or (indices >= len(raw)).any():
        raise ValueError("Invalid prediction indices.")
    if not len(indices):
        return np.empty(0, dtype=float)
    return deploy(ds, raw, indices, model["env"], model["common"], model["members"], READERS)
