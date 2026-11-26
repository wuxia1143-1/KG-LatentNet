import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from .kernel import fit_kernel_head, predict_kernel_head
from .clinical_calibration import fit as calibrate, predict as calibrated_prediction
from .inputs import batch, fit_preprocess


def selected_feature_indices(feature_names: list[str], mode: str) -> list[int]:
    names = [str(name) for name in feature_names]
    baseline = [idx for idx, name in enumerate(names) if name == "baseline_tbr_b" or "baseline_tbr_b" in name]
    static_clinical_positions = {0, 1, 2, 3, 4, 5, 6, 7, 33, 34, 35, 36, 51}
    static = [
        idx
        for idx, name in enumerate(names)
        if name.startswith("static::") and idx in static_clinical_positions
    ]
    if not static:
        static = [idx for idx, name in enumerate(names) if name.startswith("static::")][:13]
    treatment_history = [
        idx
        for idx, name in enumerate(names)
        if name.startswith("treatment::") or name.startswith("history::")
    ]
    lab_suffixes = ("::last", "::mean", "::max", "::slope", "::missing_indicator")
    lab_dynamic = [
        idx
        for idx, name in enumerate(names)
        if name.startswith("dynamic::") and name.endswith(lab_suffixes)
    ]
    if mode == "baseline_tbr_only":
        selected = baseline
    elif mode == "static_clinical_only":
        selected = static
    elif mode == "clinical_treatment_history":
        selected = static + treatment_history
    elif mode == "clinical_imaging_baseline":
        selected = baseline + static + treatment_history
    elif mode == "strong_clinical_laboratory_baseline":
        selected = baseline + static + treatment_history + lab_dynamic
    elif mode == "all":
        selected = list(range(len(names)))
    else:
        raise KeyError(mode)
    selected = sorted(set(selected))
    if not selected:
        raise RuntimeError(f"No features selected for mode={mode}.")
    return selected


def anchor_columns(names):
    return [list(range(len(names))), selected_feature_indices(names, "strong_clinical_laboratory_baseline")]

def fit_clinical(ds, support, query):
    baseline = ds["baseline_tbr_b"].reshape(-1)
    b = baseline[support]
    y = ds["endpoint_tbr_y"].reshape(-1)[support]
    population, _ = fit_kernel_head(b[:, None], b, y)
    offset = predict_kernel_head(population, b[:, None], b)
    head = calibrate(b, y, offset, .1)
    artifact = dict(population=population, head=head)
    return clinical_predict(artifact, ds, query), artifact

def clinical_predict(artifact, ds, indices):
    b = ds["baseline_tbr_b"].reshape(-1)[indices]
    offset = predict_kernel_head(artifact["population"], b[:, None], b)
    return calibrated_prediction(artifact["head"], b, offset)


def fit_forests(raw,y,train,seed,columns):
    models=[]; low,high=np.quantile(y[train],[.005,.995])
    for j,cols in enumerate(columns):
        imp=SimpleImputer(strategy='median',keep_empty_features=True); x=imp.fit_transform(raw[train][:,cols])
        m=RandomForestRegressor(n_estimators=300,min_samples_leaf=8,max_features=.7,n_jobs=1,random_state=seed+j)
        m.fit(x,y[train]); models.append(dict(imputer=imp,model=m,columns=cols,low=low,high=high))
    return models


def forest_predictions(models, raw):
    return np.column_stack([
        np.clip(item['model'].predict(item['imputer'].transform(raw[:,item['columns']])),item['low'],item['high'])
        for item in models])


def offsets(ds,raw,names,indices,seed):
    result=np.empty(len(indices))
    for support,query in KFold(3,shuffle=True,random_state=seed).split(indices):
        p,_=fit_clinical(ds,indices[support],indices[query])
        result[query]=p
    return result


def fit_common(ds, raw, names, train, p, tx, fold):
    """Mirror make_env's train-only portions and keep the fitted anchor artifacts."""
    y, b, gap = [ds[k].reshape(-1) for k in ('endpoint_tbr_y', 'baseline_tbr_b', 'time_to_endpoint')]
    gap = gap.clip(min=0.)
    seed = 20261030 + fold
    cols = anchor_columns(names)
    c, f = np.empty(len(train)), np.empty((len(train), 2))
    splitter = StratifiedKFold(3, shuffle=True, random_state=seed+70000)
    for j, (a, q) in enumerate(splitter.split(train, ds['endpoint_window'][train])):
        c[q] = fit_clinical(ds, train[a], train[q])[0]
        trees = fit_forests(raw, y, train[a], seed+100*(j+1), cols)
        f[q] = forest_predictions(trees, raw[train[q]])
    anchor = fit_clinical(ds, train, train[:1])[1]
    forests = fit_forests(raw, y, train, seed, cols)
    prep = fit_preprocess(ds, train)
    env = dict(y=y[train], b=b[train], gap=gap[train], c=c, f=f, st=.875*c+.125*f.mean(1),
               bounds=np.quantile(y[train], [.005,.995]), graph=p.numpy(), tx=tx,
               train=batch(ds, prep, train))
    episodes = []
    for j, (a, q) in enumerate(KFold(3, shuffle=True, random_state=20261103+fold).split(train)):
        cs = offsets(ds, raw, names, train[a], 20261104+10*fold+j)
        cq = fit_clinical(ds, train[a], train[q])[0]
        episodes.append((a,q,cs,cq))
    return env, episodes, (anchor, forests, prep)
