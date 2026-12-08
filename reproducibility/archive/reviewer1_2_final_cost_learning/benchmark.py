"""CPU benchmark of the complete delayed-readout deployment, with exact replay checks."""

import argparse
import json
import os
import pickle
import time

from experiment import (OUT, FINAL, OLD, MODELS, classical_fit, classical_infer, final_settings,
                        partitions, source, trained_member, long_rmse, readout48)

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold, StratifiedKFold

from endpoint_reliability_policy_20261105.make_teachers import (
    CLINICAL, anchor_columns, extended_baseline, fit_forests, forest_predictions, offsets,
    fit_preprocess, compact, batches,
)
from endpoint_signal_stability_20261105.validate_width import train_only_alpha
from benchmark_costs_and_learning import classical_predict
from residual_head import fit, predict


def batch(ds, prep, indices, retain_terminal_clock=False):
    data = batches(ds, prep, indices, 'cpu')
    data.pop('endpoint_tbr_y')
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


def fit_common(ds, raw, names, train, p, tx, fold):
    """Mirror make_env's train-only portions and keep the fitted anchor artifacts."""
    y, b, gap = [ds[k].reshape(-1) for k in ('endpoint_tbr_y', 'baseline_tbr_b', 'time_to_endpoint')]
    gap = gap.clip(min=0.)
    seed = 20261030 + fold
    cols = anchor_columns(names)
    c, f = np.empty(len(train)), np.empty((len(train), 2))
    splitter = StratifiedKFold(3, shuffle=True, random_state=seed+70000)
    for j, (a, q) in enumerate(splitter.split(train, ds['endpoint_window'][train])):
        c[q] = extended_baseline(CLINICAL, ds, raw, names, train[a], train[q], seed)[0]
        trees = fit_forests(raw, y, train[a], seed+100*(j+1), cols)
        f[q] = forest_predictions(trees, raw[train[q]])
    anchor = extended_baseline(CLINICAL, ds, raw, names, train, train[:1], seed)[1]
    forests = fit_forests(raw, y, train, seed, cols)
    prep = fit_preprocess(ds, train)
    env = dict(y=y[train], b=b[train], gap=gap[train], c=c, f=f, st=.875*c+.125*f.mean(1),
               bounds=np.quantile(y[train], [.005,.995]), graph=p.numpy(), tx=tx,
               train=batch(ds, prep, train))
    episodes = []
    for j, (a, q) in enumerate(KFold(3, shuffle=True, random_state=20261103+fold).split(train)):
        cs = offsets(ds, raw, names, train[a], 20261104+10*fold+j)
        cq = extended_baseline(CLINICAL, ds, raw, names, train[a], train[q], 20261030)[0]
        episodes.append((a,q,cs,cq))
    return env, episodes, (anchor, forests, prep)


def basis(b, center, spread):
    z = (b-center)/spread
    return np.column_stack([np.ones(len(b)), z, z*z])


def fit_overlap(ft, env):
    b, gap, c, f = (env[k] for k in ('b','gap','c','f'))
    center, spread = float(b.mean()), max(float(b.std()), .05)
    q = basis(b, center, spread)
    h = np.log1p(gap)
    hm, hs = float(h.mean()), max(float(h.std()), .05)
    d = (f-c[:, None]).mean(1, keepdims=True)
    d = np.column_stack([d, d*np.tanh((h-hm)/hs)[:, None]])
    projection = np.linalg.lstsq(q, d, rcond=None)[0]
    d -= q @ projection
    ds = np.maximum(np.sqrt(np.mean(d*d, axis=0)), .02)
    d /= ds
    gram = d.T @ d + .1*len(d)*np.eye(d.shape[1])
    slopes = {k: np.linalg.solve(gram, d.T @ ft[k]) for k in ('base','lab_repeats')}
    return center, spread, hm, hs, projection, ds, slopes


def overlap(ft, b, gap, c, f, transform):
    center, spread, hm, hs, projection, ds, slopes = transform
    d = (f-c[:, None]).mean(1, keepdims=True)
    h = np.tanh((np.log1p(gap)-hm)/hs)
    d = (np.column_stack([d, d*h[:, None]])-basis(b, center, spread) @ projection) / ds
    return {k: ft[k]-d @ beta for k,beta in slopes.items()}


def fit_normalizer(x, q):
    projection = np.linalg.lstsq(q, x, rcond=None)[0]
    centered = x - q @ projection
    return projection, np.maximum(np.sqrt(np.mean(centered**2, axis=0)), 1e-5)


def norm(x, q, spec):
    return (x - q @ spec[0])/spec[1]


def fit_scale(b, gap, residual):
    z = np.column_stack([b, np.log1p(gap)])
    center, spread = z.mean(0), np.maximum(z.std(0), .05)
    z = np.clip((z-center)/spread, -2.5, 2.5)
    target = np.log(np.abs(residual)+.05)
    coef = np.linalg.solve(z.T @ z + len(z)*np.eye(z.shape[1]), z.T @ (target-target.mean()))
    return center, spread, coef


def scale_at(b, gap, spec):
    center, spread, coef = spec
    z = np.clip((np.column_stack([b, np.log1p(gap)])-center)/spread, -2.5, 2.5)
    return np.exp(z @ coef).clip(.7, 1.4)


def clip_revision(z, has):
    z = z * has[:, None]
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True)/(2.*np.sqrt(z.shape[1])), 1.)


def fit_readout(ds, p, tx, env, ck, alpha, readers):
    model = readout48.model_for(ds, p, tx, env, ck, ('lab', 0.))
    ft, view = readout48.trajectories(model, env['train'], env['graph'], tx)
    detrend = fit_overlap(ft, env)
    b, gap, c, f, st, y = (env[k] for k in ('b','gap','c','f','st','y'))
    states = overlap(ft, b, gap, c, f, detrend)
    base = dict(states, lab_repeats=np.column_stack([states['lab_repeats'], readout48.feature(view, .5, 'sum')]))
    args = (b, b, y, st, env['graph'])
    x, _, r, sigma, w, penalty, pair = readout48.prepare('repeats_with_degree', base, base, *args)
    scaling = fit_scale(b, gap, r)
    s = scale_at(b, gap, scaling)
    original = fit(states['base'], b, st+(y-st)/s, st, ck['head']['alpha'])
    coef = readout48.estimate('repeats_with_degree', (x, x, r/s, sigma, w*s, penalty, pair),
                              alpha, np.zeros(len(x)))[1]
    residual = (r-s*(x @ coef))/sigma
    ce = (c-y)/sigma
    b64 = b.astype(float)
    center, spread = b64.mean(), max(b64.std(), .05)
    q = basis(b64, center, spread)
    norm_base, norm_path = [fit_normalizer(base[k], q) for k in ('base','lab_repeats')]
    np.testing.assert_allclose(x, np.column_stack([norm(base['base'], q, norm_base),
                                                   norm(base['lab_repeats'], q, norm_path)]), atol=1e-9, rtol=1e-8)
    extras = long_rmse.features(view, env['train'], env['graph'])
    updates = {}
    for name, (key, loss, ridge) in readers.items():
        feature, available = extras[key]
        transform = fit_normalizer(feature, q)
        z = clip_revision(norm(feature, q, transform), available)
        updates[name] = (key, transform, readout48.fit_revision(z, residual, ce, loss, ridge))
    return model, dict(detrend=detrend, scaling=scaling, original=original, coef=coef,
                       center=center, spread=spread, norm_base=norm_base, norm_path=norm_path,
                       sigma=sigma, updates=updates)


def predict_readout(model, state, data, env, c, f, b, gap, anchor):
    ft, view = readout48.trajectories(model, data, env['graph'], env['tx'])
    ft = overlap(ft, b, gap, c, f, state['detrend'])
    f_path = np.column_stack([ft['lab_repeats'], readout48.feature(view, .5, 'sum')])
    q = basis(b.astype(float), state['center'], state['spread'])
    x = np.column_stack([norm(ft['base'], q, state['norm_base']), norm(f_path, q, state['norm_path'])])
    s = scale_at(b, gap, state['scaling'])
    first = np.clip(anchor+s*(predict(state['original'], ft['base'], b, anchor)-anchor), *env['bounds'])
    drift = anchor+s*(x @ state['coef'])
    pairs = {'drift': np.clip([first, drift], *env['bounds'])}
    extra = long_rmse.features(view, data, env['graph'])
    for name, (key, transform, coef) in state['updates'].items():
        z, has = extra[key]
        z = clip_revision(norm(z, q, transform), has)
        change = np.clip(state['sigma']*(z @ coef), -readout48.MAX_EXTRA, readout48.MAX_EXTRA)
        pairs[name] = np.clip([first, drift+change], *env['bounds'])
    return pairs


def deploy(ds, raw, indices, env, common, members, choice, readers):
    anchor_model, forests, prep = common
    c = classical_predict(anchor_model, ds, raw, indices)
    f = forest_predictions(forests, raw[indices])
    anchor = .875*c + .125*f.mean(1)
    b = ds['baseline_tbr_b'].reshape(-1)[indices]
    gap = ds['time_to_endpoint'].reshape(-1)[indices].clip(min=0.)
    data = batch(ds, prep, indices, retain_terminal_clock=True)
    forecasts = [predict_readout(model, state, data, env, c, f, b, gap, anchor) for model,state in members]
    aggregated = {k: readout48.aggregate([x[k] for x in forecasts], anchor, env['bounds']) for k in ('drift', *readers)}
    return long_rmse.forecast(aggregated, choice, *env['bounds'])


def describe_model(members, env, common, classical):
    counts = [sum(p.numel() for p in model.parameters()) for model, _ in members]
    readout = sum(s['original']['coefficient'].size + s['coef'].size +
                  sum(coef.size for _,_,coef in s['updates'].values()) for _,s in members)
    clinical, forests, prep = common
    bundle = (clinical, forests, prep, [(m.state_dict(), s) for m,s in members],
              {k:env[k] for k in ('bounds','graph','tx')})
    n_bytes = lambda value: len(pickle.dumps(value, protocol=5))
    models = dict(full=dict(members=len(members), neural_each=counts[0], neural_total=sum(counts),
                            readout_coefficients=int(readout), trees=sum(len(v['model'].estimators_) for v in forests),
                            serialized_bytes=n_bytes(bundle)))
    for name, group in classical.items():
        trees = 0
        if name == 'random_forest':
            trees = sum(len(x['model'][-1].estimators_) for x in group)
        elif name == 'xgboost':
            trees = sum(x['model'][-1].get_booster().num_boosted_rounds() for x in group)
        models[name] = dict(members=len(group), neural_each=None, neural_total=None,
                            readout_coefficients=None, trees=trees, serialized_bytes=n_bytes((group, env['bounds'])))
    return models


def fit_worker(fold):
    torch.set_num_threads(1)
    torch.cuda.synchronize()  # Initialize CUDA outside timing; the model tensors are on CPU.
    ds, raw, names, p, tx = source()
    p = p.cpu()
    train, val = partitions(ds, fold)
    choice, readers = final_settings()
    start = time.perf_counter()
    env, episodes, common = fit_common(ds, raw, names, train, p, tx, fold)
    shared = time.perf_counter()-start
    members, times = [], []
    for repeat in range(3):
        tick = time.perf_counter()
        ck, alpha, timing = trained_member(ds, p, tx, env, episodes, fold, repeat)
        members.append(fit_readout(ds, p, tx, env, ck, alpha, readers))
        times.append(dict(timing, total_s=time.perf_counter()-tick))
    _, classical, training = classical_fit(ds, raw, names, train, val, fold)
    training['full'] = shared+sum(t['total_s'] for t in times)
    record = dict(fold=fold, cpu_affinity=sorted(os.sched_getaffinity(0)), n_train=len(train),
                  shared_s=shared, members=times, training_s=training,
                  model_sizes=describe_model(members, env, common, classical))
    (OUT / f'cpu_fit_fold{fold}.json').write_text(json.dumps(record, indent=2))
    print('CPU_TRAIN_COMPLETE', fold, training, flush=True)


def inference_worker():
    torch.set_num_threads(1)
    ds, raw, names, p, tx = source()
    p = p.cpu()
    choice, readers = final_settings()
    rows = []
    for fold in range(5):
        train, val = partitions(ds, fold)
        env, episodes, common = fit_common(ds, raw, names, train, p, tx, fold)
        ids = np.asarray(ds['patient_id']).astype(str)[val]
        members = []
        for repeat in range(3):
            ck = torch.load(OLD / f'outer_{fold}/full_repeat{repeat}.pt', map_location='cpu', weights_only=False)
            np.testing.assert_array_equal(ck['train_indices'], train)
            np.testing.assert_array_equal(ck['test_indices'], val)
            alpha = train_only_alpha(ck, env, ds, p, tx, episodes)
            members.append(fit_readout(ds, p, tx, env, ck, alpha, readers))
        kg = lambda idx: deploy(ds, raw, idx, env, common, members, choice, readers)
        archive = pd.read_csv(FINAL / f'fold_{fold}/private_predictions.csv', dtype={'patient_id': str})
        expected = archive[archive.model == 'full'].set_index('patient_id').loc[ids].y_pred.to_numpy()
        replay = kg(val)
        np.testing.assert_allclose(replay, expected, atol=5e-5, rtol=0.)
        classical_dir = OLD.parent.parent / 'final_jbhi_robust_readout/jobs' / f'classical_outer{fold}'
        classical = {name: [joblib.load(classical_dir / f'{name}_{i}.joblib')
                            for i in range(1 if name == 'clinical_selected24' else 3)]
                     for name in MODELS[1:]}
        old = pd.read_csv(OLD / 'private_all_oof.csv', dtype={'patient_id': str})
        calls = {'full': kg}
        singleton = np.concatenate([kg(np.array([i])) for i in val])
        np.testing.assert_allclose(singleton, expected, atol=5e-5, rtol=0.)
        replay_err = {'full': float(np.max(np.abs(np.r_[replay-expected, singleton-expected])))}
        for name, group in classical.items():
            call = lambda idx, g=group: classical_infer(g, ds, raw, idx, env['bounds'])
            v = old[(old.fold == fold) & (old.model == name)].groupby('patient_id').y_pred.mean().loc[ids].to_numpy()
            np.testing.assert_allclose(call(val), v, atol=2e-7, rtol=1e-7)
            calls[name] = call
            replay_err[name] = float(np.max(np.abs(call(val)-v)))
        rng = np.random.default_rng(20261109+fold)
        for size in (1, 8, len(val)):
            requests = [rng.choice(val, size, replace=False) if size < len(val) else val for _ in range(36)]
            for name in MODELS:
                fn = calls[name]
                for idx in requests[:5]:
                    fn(idx)
                for idx in requests[5:]:
                    tick = time.perf_counter()
                    fn(idx)
                    rows.append(dict(fold=fold, model=name, batch=size, ms=1000.*(time.perf_counter()-tick),
                                     max_replay_error=replay_err[name]))
        print('CPU_INFERENCE_COMPLETE', fold, replay_err, flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'cpu_inference_repetitions.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('fit','infer'))
    parser.add_argument('--fold', type=int, choices=range(5))
    args = parser.parse_args()
    if args.task == 'fit':
        fit_worker(args.fold)
    else:
        inference_worker()
