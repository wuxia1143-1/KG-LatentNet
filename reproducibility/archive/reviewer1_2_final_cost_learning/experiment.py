"""Train fixed-recipe sample-size curves for the retained KG-LatentNet."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'endpoint_alignment_20261103'))
import context  # Set training import paths and single-thread limits before numeric imports.

import numpy as np
import pandas as pd
import torch

from benchmark_costs_and_learning import classical_predict
from current_inputs import load_shared_data
from strict_aux_availability import restrict_auxiliary
from run_confirmed6_oof import partitions, priors
from train_dense_future import lab_schema
from train_aligned import fit_aligned
from prior_response_causal_aux import PriorResponseKG
from residual_head import fit, predict
from endpoint_signal_stability_20261105.validate_width import OLD, train_only_alpha
from endpoint_reliability_policy_20261105.make_teachers import make_env, extended_baseline
from endpoint_drift_loss_calibration_20261106 import long_rmse, readout48
from endpoint_drift_loss_calibration_20261106.validate_long_rmse import OUT as FINAL

OUT = ROOT / 'results/reviewer1_2_delayed_readout_cost_learning_20261109'
CONFIG = ROOT / 'final_jbhi_robust_readout/protocol/classical_frozen_settings.json'
MODELS = ('full', 'random_forest', 'xgboost', 'clinical_selected24')
SEEDS = (20261030, 20261130, 20261230)
PERCENT = (25, 50, 75, 100)
ALPHAS = (None, .01, .1, 1., 10., 100.)


def source():
    ds, raw, names, _ = load_shared_data(ROOT)
    ds, _ = restrict_auxiliary(ds, ROOT)
    p, tx, _ = priors(ds)
    return ds, raw, names, p, tx


def subset(ds, full, fold, percent):
    if percent == 100:
        return full.copy()
    rng = np.random.default_rng(20261109 + fold)
    windows = ds['endpoint_window'][full]
    chosen = []
    for label in np.unique(windows):
        group = rng.permutation(full[windows == label])
        chosen.extend(group[:max(1, int(np.round(len(group)*percent/100)))])
    return np.sort(chosen)


def read_json(path):
    return json.loads(path.read_text())


def lock():
    final = read_json(FINAL / 'locked_plan.json')
    aligned = read_json(OLD / 'locked_plan.json')
    assert final['configuration'] == ['delayed_duration_mse_1.2', .4]
    assert aligned['training_family'] == 'original_episode10' and aligned['seeds'] == list(SEEDS)
    OUT.mkdir(mode=0o700)
    plan = dict(configuration=final['method'], original_folds=5, patients=444, seed_bases=SEEDS,
                percent=PERCENT, subset_seed='20261109+fold; one nested permutation per stratum',
                stratification='original follow-up window; same subset for all models and seeds',
                reference='Frozen final OOF at 100%; original baseline OOF at 100%; refit every stage below 100%.',
                baseline='Frozen outer-fold configurations. Tree ensembles with original seeds; deterministic clinical model fitted once.',
                training='40 auxiliary epochs and 24 endpoint epochs, no reuse of larger-size weights or fitted transforms.',
                selection='Original KG inner penalty rules computed from each subset; fixed architecture and final readout recipe.',
                statistics='Paired 20000 patient bootstrap draws stratified by held-out fold. Compare improvements from 25% to 100%.',
                sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), CONFIG)})
    (OUT / 'locked_plan.json').write_text(json.dumps(plan, indent=2))


def pretrain(ds, batch, p, tx, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = PriorResponseKG(batch['static_features'].shape[1], p.cpu(), tx, lab_schema(ds), 'full').to(p.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.01)
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        out = model(batch)
        (out['aux_loss']+out['prior_penalty']).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    if p.is_cuda:
        torch.cuda.synchronize(p.device)
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def trained_member(ds, p, tx, env, episodes, fold, repeat):
    seed = SEEDS[repeat]+fold
    tick = time.perf_counter()
    initial = pretrain(ds, env['train'], p, tx, seed)
    pretrain_seconds = time.perf_counter()-tick
    y = env['y']
    model, info = fit_aligned(ds, env['train'], torch.tensor(y, device=p.device), p, tx, seed,
                              'full', dict(confidence=True, reliability=True), initial, episodes)
    with torch.no_grad():
        features = model.endpoint_features(model(env['train']), env['train']).cpu().numpy()
    trials = []
    for alpha in ALPHAS:
        errors = []
        for s, q, cs, cq in episodes:
            h = fit(features[s], env['b'][s], y[s], cs, alpha)
            bounds = np.quantile(y[s], [.005, .995])
            errors.extend(np.clip(predict(h, features[q], env['b'][q], cq), *bounds)-y[q])
        trials.append((np.abs(errors).mean(), np.square(errors).mean(), ALPHAS.index(alpha)))
    ck = dict(state=model.state_dict(), mode='full', head={'alpha': ALPHAS[min(trials)[-1]]})
    extra_alpha = train_only_alpha(ck, env, ds, p, tx, episodes)
    return ck, extra_alpha, dict(pretrain_s=pretrain_seconds, aligned_s=info['fit_seconds'])


def classical_fit(ds, raw, names, train, val, fold):
    entries = read_json(CONFIG)
    assert entries[fold]['outer'] == fold
    config = entries[fold]['settings']
    times, artifacts = {}, {}
    for model in MODELS[1:]:
        tick = time.perf_counter()
        repeats = SEEDS if model != 'clinical_selected24' else SEEDS[:1]
        # Use a training-only request for fitting timing. Held-out prediction is separate.
        artifacts[model] = [extended_baseline(config[model], ds, raw, names, train, train[:1], seed+fold)[1]
                            for seed in repeats]
        times[model] = time.perf_counter()-tick
    bounds = np.quantile(ds['endpoint_tbr_y'][train], [.005, .995])
    forecasts = {name: classical_infer(group, ds, raw, val, bounds) for name, group in artifacts.items()}
    return forecasts, artifacts, times


def classical_infer(group, ds, raw, indices, bounds):
    return np.mean([np.clip(classical_predict(model, ds, raw, indices), *bounds) for model in group], axis=0)


def final_settings():
    spec = read_json(OUT / 'locked_plan.json')
    choice = long_rmse.SETTINGS[spec['configuration']]
    return choice, long_rmse.configurations([choice[0]])


def ensemble(forecasts, env, choice, readers):
    aggregate = {name: readout48.aggregate([v[name] for v in forecasts], env['sq'], env['bounds'])
                 for name in ('drift', *readers)}
    return long_rmse.forecast(aggregate, choice, *env['bounds'])


def worker(fold, percent):
    assert read_json(OUT / 'locked_plan.json')['sha256'][Path(__file__).name] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    torch.set_num_threads(1)
    directory = OUT / f'f{percent}_outer{fold}'
    directory.mkdir(mode=0o700, exist_ok=True)
    if (directory / 'complete.json').exists():
        return
    ds, raw, names, p, tx = source()
    full, val = partitions(ds, fold)
    subsets = [subset(ds, full, fold, fraction) for fraction in PERCENT]
    assert all(set(a) < set(b) for a, b in zip(subsets, subsets[1:]))
    tr = subsets[PERCENT.index(percent)]
    assert not np.intersect1d(tr, val).size
    ids = np.asarray(ds['patient_id']).astype(str)[val]
    truth = ds['endpoint_tbr_y'].reshape(-1)[val]
    if percent == 100:
        archive = pd.read_csv(FINAL / f'fold_{fold}/private_predictions.csv', dtype={'patient_id': str})
        target = archive[archive.model == 'full'].set_index('patient_id').loc[ids]
        baseline = pd.read_csv(OLD / 'private_all_oof.csv', dtype={'patient_id': str})
        baseline = baseline[(baseline.fold == fold) & baseline.model.isin(MODELS[1:])]
        np.testing.assert_allclose(truth, target.y_true, atol=5e-7, rtol=0.)
        pred = {'full': target.y_pred.to_numpy()}
        for model, group in baseline.groupby('model'):
            pivot = group.pivot(index='patient_id', columns='repeat', values='y_pred').loc[ids]
            assert pivot.shape == (len(val), 3) and not pivot.isna().any().any()
            pred[model] = pivot.mean(axis=1).to_numpy()
    else:
        env, episodes = make_env(ds, raw, names, tr, val, p, tx, fold)
        choice, readers = final_settings()
        forecasts = []
        for repeat in range(3):
            ck, alpha, times = trained_member(ds, p, tx, env, episodes, fold, repeat)
            forecasts.append(long_rmse.seed_forecasts(ds, p, tx, env, ck, alpha, readers))
            print('MEMBER_COMPLETE', percent, fold, repeat, times, flush=True)
        pred, _, _ = classical_fit(ds, raw, names, tr, val, fold)
        pred['full'] = ensemble(forecasts, env, choice, readers)
    assert set(pred) == set(MODELS)
    frame = pd.DataFrame(dict(patient_index=val, fold=fold, truth=truth, **pred))
    assert np.isfinite(frame.to_numpy()).all()
    frame.to_csv(directory / 'private_oof.csv', index=False)
    np.savez_compressed(directory / 'private_split.npz', train=tr, test=val)
    (directory / 'complete.json').write_text(json.dumps(dict(fold=fold, percent=percent, n_train=len(tr), n_test=len(val))))
    print('CURVE_FOLD_COMPLETE', percent, fold, len(tr), len(val), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('lock', 'fit'))
    parser.add_argument('--fold', type=int, choices=range(5))
    parser.add_argument('--percent', type=int, choices=PERCENT)
    args = parser.parse_args()
    if args.task == 'lock':
        lock()
    else:
        worker(args.fold, args.percent)
