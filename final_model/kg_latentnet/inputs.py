from typing import Any
import numpy as np
import torch

STANDARDIZED_FEATURE_CLIP = 10.0


def nanmean_std(values: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(values, axis=axis)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.nanstd(values, axis=axis)
    std = np.where((np.isfinite(std)) & (std > 1e-6), std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def fit_preprocess(dataset: dict[str, Any], train_indices: np.ndarray) -> dict[str, Any]:
    static_train = dataset["static_features"][train_indices]
    baseline_train = dataset["baseline_tbr_b"][train_indices]
    dynamic_train = dataset["dynamic_features"][train_indices]
    dynamic_mask_train = dataset["dynamic_mask"][train_indices]

    static_mean, static_std = nanmean_std(static_train, axis=0)
    baseline_mean, baseline_std = nanmean_std(baseline_train, axis=0)

    dynamic_dim = dynamic_train.shape[-1]
    dynamic_mean = np.zeros(dynamic_dim, dtype=np.float32)
    dynamic_std = np.ones(dynamic_dim, dtype=np.float32)
    for feature_idx in range(dynamic_dim):
        observed = dynamic_mask_train[:, :, feature_idx] > 0
        values = dynamic_train[:, :, feature_idx][observed]
        if len(values):
            dynamic_mean[feature_idx] = float(np.nanmean(values))
            std = float(np.nanstd(values))
            dynamic_std[feature_idx] = std if std > 1e-6 and np.isfinite(std) else 1.0

    return {
        "static_mean": static_mean,
        "static_std": static_std,
        "baseline_mean": baseline_mean,
        "baseline_std": baseline_std,
        "dynamic_mean": dynamic_mean,
        "dynamic_std": dynamic_std,
        "fit_on": "train_only",
        "endpoint_tbr_y_used_for_fit": False,
    }


def apply_preprocess(dataset: dict[str, Any], params: dict[str, Any], indices: np.ndarray) -> dict[str, np.ndarray]:
    static = dataset["static_features"][indices].astype(np.float32)
    static = np.where(np.isfinite(static), static, params["static_mean"])
    static = (static - params["static_mean"]) / params["static_std"]
    static = np.clip(static, -STANDARDIZED_FEATURE_CLIP, STANDARDIZED_FEATURE_CLIP)

    baseline = dataset["baseline_tbr_b"][indices].astype(np.float32)
    baseline = np.where(np.isfinite(baseline), baseline, params["baseline_mean"])

    dynamic = dataset["dynamic_features"][indices].astype(np.float32)
    dynamic_mask = dataset["dynamic_mask"][indices].astype(np.float32)
    dynamic = np.where(dynamic_mask > 0, dynamic, params["dynamic_mean"].reshape(1, 1, -1))
    dynamic = (dynamic - params["dynamic_mean"].reshape(1, 1, -1)) / params["dynamic_std"].reshape(1, 1, -1)
    dynamic = np.clip(dynamic, -STANDARDIZED_FEATURE_CLIP, STANDARDIZED_FEATURE_CLIP)
    dynamic = dynamic * dynamic_mask

    return {
        "static_features": static.astype(np.float32),
        "dynamic_features": dynamic.astype(np.float32),
        "dynamic_mask": dynamic_mask.astype(np.float32),
        "delta_time": dataset["delta_time"][indices].astype(np.float32),
        "treatment_features": dataset["treatment_features"][indices].astype(np.float32),
        "baseline_tbr_b": baseline.astype(np.float32),
    }


def batches(ds, prep, indices, device):
    values = apply_preprocess(ds, prep, indices)
    for key in ("forecast_allowed", "time_to_endpoint"):
        values[key] = ds[key][indices].astype(np.float32)
    return {key: torch.as_tensor(value, device=device) for key, value in values.items()}


def compact(batch):
    active=(batch['dynamic_mask'].sum(-1)>0)|(batch['treatment_features'].abs().sum(-1)>0)
    positions=active.any(0).nonzero().reshape(-1)
    if not positions.numel():positions=torch.zeros(1,dtype=torch.long,device=active.device)
    cumulative=batch['delta_time'].clamp_min(0.).cumsum(1).index_select(1,positions)
    delta=torch.cat([cumulative[:,:1],cumulative[:,1:]-cumulative[:,:-1]],1)
    result={k:(v.index_select(1,positions) if k in ['dynamic_features','dynamic_mask','treatment_features','forecast_allowed'] else v)
            for k,v in batch.items()}
    result['delta_time']=delta
    return result


def batch(ds, prep, indices, retain_terminal_clock=False):
    data = batches(ds, prep, indices, 'cpu')
    data['clinical_offset'] = torch.zeros(len(indices))
    if not retain_terminal_clock:
        return compact(data)
    active = data['dynamic_mask'].gt(0).any(2) | data['treatment_features'].ne(0).any(2)
    dt = data['delta_time'].clamp_min(0.)
    # Retain a terminal clock step when a dated but empty record followed the
    # last active event. Otherwise requesting one patient can drop the step.
    axis = torch.arange(dt.shape[1]).expand_as(dt)
    last_dt = torch.where(dt > 0., axis, -1).amax(1, keepdim=True)
    keep = active.any(0) | ((axis == last_dt) & (dt > 0.)).any(0)
    slots = keep.nonzero().reshape(-1)
    if not slots.numel():
        slots = torch.zeros(1, dtype=torch.long)
    cumulative = dt.cumsum(1).index_select(1, slots)
    data['delta_time'] = torch.cat([cumulative[:,:1], cumulative[:,1:]-cumulative[:,:-1]], 1)
    for key in ('dynamic_features','dynamic_mask','treatment_features','forecast_allowed'):
        data[key] = data[key].index_select(1, slots)
    return data
