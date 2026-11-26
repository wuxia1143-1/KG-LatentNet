"""Exercise the full locked training and label-free prediction path on synthetic arrays."""
import numpy as np
import torch
from kg_latentnet import feature_order, fit_model, predict_tbr


def synthetic_inputs(n=60):
    rng = np.random.default_rng(835)
    channels, names = feature_order()
    t = 5
    baseline = rng.uniform(1.1, 2.4, size=(n,1)).astype("float32")
    mask = (rng.random((n,t,31)) > .73).astype("float32")
    tx = (rng.random((n,t,7)) > .90).astype("float32")
    mask[0] = 0
    tx[0] = 0
    gaps = rng.uniform(.1, 2., (n,t)).astype("float32")
    gaps[:,0] = 0
    ds = dict(static_features=rng.normal(size=(n,len(channels["static_features"]))).astype("float32"),
              baseline_tbr_b=baseline, dynamic_features=rng.normal(size=mask.shape).astype("float32"),
              dynamic_mask=mask, treatment_features=tx, delta_time=gaps,
              forecast_allowed=np.ones((n,t), dtype="float32"),
              time_to_endpoint=rng.uniform(0.,3.,size=(n,1)).astype("float32"),
              endpoint_window=np.tile(np.arange(4), (n+3)//4)[:n],
              endpoint_tbr_y=(.6*baseline+.7+rng.normal(0,.18,(n,1))).astype("float32"),
              feature_names=channels)
    raw = rng.normal(size=(n,len(names))).astype("float32")
    for j,name in enumerate(names):
        if "baseline_tbr_b" in name:
            raw[:,j] = baseline.ravel()
    return ds,raw,names


if __name__ == "__main__":
    torch.set_num_threads(1)
    ds, raw, names = synthetic_inputs()
    training = np.arange(12,60)
    model = fit_model(ds, raw, names, training)
    query = {k:v for k,v in ds.items() if k not in ("endpoint_tbr_y","endpoint_window")}
    # Three seeds, fixed epoch budgets, no labels in either query.
    idx = np.arange(12)
    predicted = predict_tbr(model,query,raw,names,idx)
    separately = np.concatenate([predict_tbr(model,query,raw,names,np.array([i])) for i in idx])
    np.testing.assert_allclose(separately,predicted,atol=5e-5,rtol=0.)
    lower, upper = np.quantile(ds["endpoint_tbr_y"][training], [.005,.995])
    assert np.isfinite(predicted).all() and np.all((predicted>=lower)&(predicted<=upper))
    print(f"Synthetic run passed. {len(training)} training patients, {len(idx)} predictions, "
          f"{len(model['members'])} seeds, maximum singleton difference {abs(separately-predicted).max():.3g}.")
