"""Locked secondary controls and OOF representation stability for the final model."""

import argparse
from datetime import datetime
import hashlib
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'reviewer1_2_final_cost_learning'))
import experiment as ex

import numpy as np
import pandas as pd
import torch

from jbhi_data import context as source_records
from endpoint_reliability_policy_20261105.make_teachers import make_env, extended_baseline
from endpoint_signal_stability_20261105.validate_width import train_only_alpha
from endpoint_temporal_increment_20261105.relay import model_for

OUT = ROOT / 'results/final_jbhi_delayed_readout_revision_20261109'
PAIRS = tuple(itertools.combinations(range(5), 2))


def settings():
    plan = ex.read_json(ex.FINAL / 'locked_plan.json')
    choice = ex.long_rmse.SETTINGS[plan['method']]
    return choice, ex.long_rmse.configurations([choice[0]])


def lock():
    OUT.mkdir(mode=0o700)
    plan = dict(model=ex.read_json(ex.FINAL / 'locked_plan.json')['method'], patients=444, original_folds=5,
        score='Shared train-only ridge projection (alpha .1) of the sum of tanh branch states against TBR minus hybrid anchor. Separate branch projections add to the total. No biomarker labels are used.',
        seed_stability='Same held-out patient across three original seeds in each original fold.',
        composition_stability='Train on three original folds and exclude each pair of original folds (ten fits × three seeds). Each patient has four strictly held-out training compositions; seed-average within each before comparing.',
        chronology='80th percentile of recorded baseline PET dates fixed by coverage. Training endpoints strictly before cutoff; test baselines at or after cutoff. No cases selected by errors.',
        random_prior='Three already trained degree/size and signed-weight-preserving graph relabelings, each replayed with its own graph in the final readout.',
        trajectories='Actual record days and endpoint for Fig. 4; four prespecified relative-time queries for exploratory clustering. Each prefix uses only dated inputs available by its query.',
        sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT / 'locked_plan.json').write_text(json.dumps(plan, indent=2))


def arrays(model, batch):
    with torch.inference_mode():
        out = model(batch, traces=True)
        x = np.stack([torch.tanh(out[k]).cpu().numpy().astype(float) for k in ('short_state','delayed_state')], axis=1)
        valid = (batch['dynamic_mask'].gt(0).any(2) | batch['treatment_features'].ne(0).any(2)).cpu().numpy()
        gate = out['branch_weights'][:,:,0].cpu().numpy()
    average = np.divide(gate.sum(1), valid.sum(1), out=np.full(len(valid), np.nan), where=valid.any(1))
    return x, average, valid.sum(1)


def projection(model, env):
    h = arrays(model, env['train'])[0].sum(axis=1)
    sd = h.std(axis=0).clip(min=1e-5)
    x = (h-h.mean(axis=0))/sd
    r = env['y']-env['st']
    beta = np.linalg.solve(x.T @ x + .1*len(x)*np.eye(x.shape[1]), x.T @ (r-r.mean()))/sd
    return beta


def scores(model, batch, beta):
    states, gate, visits = arrays(model, batch)
    x = states @ beta
    return dict(short=x[:,0], delayed=x[:,1], combined=x.sum(1), gate=gate, active_visits=visits)


def composition(pair_index):
    torch.set_num_threads(1)
    ds, raw, names, p, tx = ex.source()
    a,b = PAIRS[pair_index]
    val = np.sort(np.r_[ex.partitions(ds,a)[1],ex.partitions(ds,b)[1]])
    train = np.setdiff1d(np.arange(444), val)
    assert not np.intersect1d(train,val).size
    env, episodes = make_env(ds,raw,names,train,val,p,tx,0)
    frames = []
    for repeat in range(3):
        ck, _, _ = ex.trained_member(ds,p,tx,env,episodes,0,repeat)
        model = model_for(ds,p,tx,env,ck,('lab',0.))
        frames.append(pd.DataFrame(dict(patient_index=val, repeat=repeat, omit_a=a, omit_b=b,
                                        **scores(model, env['val'], projection(model,env)))))
    pd.concat(frames).to_csv(OUT/f'private_composition_{pair_index}.csv',index=False)
    print('COMPOSITION_COMPLETE',a,b,len(train),len(val),flush=True)


def temporal():
    torch.set_num_threads(1)
    ds, raw, names, p, tx = ex.source()
    _, dates = source_records()
    parse = lambda s: datetime.fromisoformat(s).date()
    known = sorted((parse(dates[pid]['baseline_pet_date']),i) for i,pid in enumerate(ds['patient_id'])
                   if dates[pid].get('baseline_pet_date'))
    cutoff = known[int(.8*len(known))][0]
    train = np.sort([i for base,i in known if base<cutoff and parse(ds['endpoint_time'][i])<cutoff])
    val = np.sort([i for base,i in known if base>=cutoff])
    assert not np.intersect1d(train,val).size
    env, episodes = make_env(ds,raw,names,train,val,p,tx,0)
    choice, readers = settings()
    outputs = []
    for repeat in range(3):
        ck, alpha, _ = ex.trained_member(ds,p,tx,env,episodes,0,repeat)
        outputs.append(ex.long_rmse.seed_forecasts(ds,p,tx,env,ck,alpha,readers))
    forecasts, _, _ = ex.classical_fit(ds,raw,names,train,val,0)
    forecasts['full'] = ex.ensemble(outputs,env,choice,readers)
    pd.DataFrame(dict(patient_index=val, truth=ds['endpoint_tbr_y'].reshape(-1)[val], **forecasts)).to_csv(OUT/'private_temporal.csv',index=False)
    (OUT/'temporal_design.json').write_text(json.dumps(dict(cutoff=str(cutoff), known_baselines=len(known), n_train=len(train),
      n_test=len(val), overlapping_intervals_excluded=len(known)-len(train)-len(val), settings='Frozen fold-0 comparator recipes'),indent=2))
    print('TEMPORAL_COMPLETE',len(train),len(val),flush=True)


def locked_fold(fold):
    torch.set_num_threads(1)
    ds, raw, names, p, tx = ex.source()
    train,val = ex.partitions(ds,fold)
    env,episodes = make_env(ds,raw,names,train,val,p,tx,fold)
    ids = np.asarray(ds['patient_id']).astype(str)[val]
    choice,readers = settings()
    forecasts, frames, projections = [], [], []
    for repeat in range(3):
        ck = torch.load(ex.OLD/f'outer_{fold}/full_repeat{repeat}.pt',map_location='cpu',weights_only=False)
        np.testing.assert_array_equal(ck['train_indices'],train)
        np.testing.assert_array_equal(ck['test_indices'],val)
        model = model_for(ds,p,tx,env,ck,('lab',0.))
        beta = projection(model,env)
        alpha = train_only_alpha(ck,env,ds,p,tx,episodes)
        member = ex.long_rmse.seed_forecasts(ds,p,tx,env,ck,alpha,readers)
        forecasts.append(member)
        frames.append(pd.DataFrame(dict(patient_index=val,fold=fold,repeat=repeat,
          prediction=ex.ensemble([member],env,choice,readers),**scores(model,env['val'],beta))))
        projections.append(beta)
    main = ex.ensemble(forecasts,env,choice,readers)
    archive = pd.read_csv(ex.FINAL/f'fold_{fold}/private_predictions.csv',dtype={'patient_id':str})
    np.testing.assert_allclose(main,archive[archive.model=='full'].set_index('patient_id').loc[ids].y_pred,atol=1e-8,rtol=1e-7)
    pd.concat(frames).to_csv(OUT/f'private_scores_{fold}.csv',index=False)
    np.save(OUT/f'private_projection_{fold}.npy',np.stack(projections))
    # Replay each shuffled graph on the same final predictors, with both the
    # encoder and graph-weighted readout penalty using that shuffled graph.
    controls = {}
    for draw in range(3):
        shuffled = []
        for repeat in range(3):
            ck = torch.load(ex.OLD/f'random_prior_controls/outer_{fold}/random_prior_{draw}_repeat{repeat}.pt',map_location='cpu',weights_only=False)
            assert ck['info']['seed']==ex.SEEDS[repeat]+fold
            pp = ck['state']['prior'].to(p.device)
            tt = ck['state']['tx_prior'].numpy()
            np.testing.assert_array_equal(np.sort(pp.cpu().numpy().flatten()),np.sort(p.cpu().numpy().flatten()))
            np.testing.assert_array_equal(np.sort(tt.flatten()),np.sort(np.asarray(tx).flatten()))
            if repeat == 0:
                assert (pp!=p).any() or np.any(tt!=tx)
            cfg = dict(env,graph=pp.cpu().numpy(),tx=tt)
            ck = dict(ck,mode='full')
            alpha = train_only_alpha(ck,cfg,ds,pp,tt,episodes)
            shuffled.append(ex.long_rmse.seed_forecasts(ds,pp,tt,cfg,ck,alpha,readers))
        controls[f'shuffled_{draw}'] = ex.ensemble(shuffled,env,choice,readers)
    pd.DataFrame(dict(patient_index=val,fold=fold,truth=ds['endpoint_tbr_y'].reshape(-1)[val],**controls)).to_csv(OUT/f'private_shuffled_{fold}.csv',index=False)
    print('LOCKED_COMPLETE',fold,len(val),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task',choices=('lock','composition','temporal','locked'))
    p.add_argument('--index',type=int)
    a = p.parse_args()
    if a.task=='lock': lock()
    elif a.task=='composition': composition(a.index)
    elif a.task=='temporal': temporal()
    else: locked_fold(a.index)
