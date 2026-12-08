"""Fixed-budget exact paper KG vs all Table V methods and genuine ablations."""
import os
for _name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_name] = '1'
import argparse
import copy
import hashlib
import json
import pickle
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kg_paper_exact_ablation import PaperExactAblationKG, MODES
from run_experiment import aligned_treatment_prior, tensor_data, take, metric
from src.data.preprocessing import fit_preprocess
from src.data.build_tabular_features import raw_tabular_matrix
from src.data.prior_alignment import build_aligned_prior_matrix

DEEP = ['hyperimts', 'dhgas', 'trans', 'tgnn4i', 'kedgn', 'graphcare', 'grud']
TREES = ['random_forest', 'xgboost', 'clinical_reference']
METHODS = MODES+TREES+DEEP
DATASET = ROOT/'data/processed/dataset_latest444.pkl'
DEFAULT_OUT = ROOT/'results/latest444_paper_exact_20261030'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clinical_columns(names):
    import ast
    file = ROOT/'run_444_patient_stratified_full_results.py'
    tree = ast.parse(file.read_text(encoding='utf-8'))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'selected_feature_indices')
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(file), 'exec'), namespace)
    return namespace['selected_feature_indices'](names, 'strong_clinical_laboratory_baseline')


def load_dataset(path):
    with path.open('rb') as f:
        ds = pickle.load(f)
    assert len(ds['patient_id']) == len(set(ds['patient_id'])) == 444
    with (ROOT/'data/processed/dataset.pkl').open('rb') as f:
        old = pickle.load(f)
    assert ds['feature_names'] == old['feature_names'], 'Input feature schema differs from the requested original model'
    assert set(ds['patient_id']) == set(old['patient_id'])
    assert np.isfinite(ds['endpoint_tbr_y']).all()
    return ds


def indices(ds, outer):
    lookup = {str(p): i for i, p in enumerate(ds['patient_id'])}
    split = json.loads((ROOT/f'data/splits/fold_{outer}.json').read_text())
    arrays = [np.array([lookup[str(p)] for p in split[key]])
              for key in ['train_patient_ids', 'val_patient_ids', 'test_patient_ids']]
    a, b, c = map(set, arrays)
    assert not (a&b or a&c or b&c) and len(a|b|c) == 444
    return arrays


def prepare(ds, raw, train, val, test, device):
    prep = fit_preprocess(ds, train)
    batches = [tensor_data(ds, prep, ix, device) for ix in [train, val, test]]
    imputer = SimpleImputer(strategy='median', keep_empty_features=True)
    scaler = StandardScaler()
    scaler.fit(imputer.fit_transform(raw[train]))
    for batch, ix in zip(batches, [train, val, test]):
        tab = np.clip(scaler.transform(imputer.transform(raw[ix])), -10, 10)
        assert np.isfinite(tab).all()
        batch['tabular_features'] = torch.tensor(tab, dtype=torch.float32, device=device)
    return batches, dict(preprocessing=prep, tabular_imputer=imputer, tabular_scaler=scaler)


def initialize(name, ds, train, prior, tx, compiled=True):
    dims = (ds['static_features'].shape[1], ds['dynamic_features'].shape[-1], ds['treatment_features'].shape[-1])
    if name in MODES:
        m = PaperExactAblationKG(*dims, prior.cpu(), tx, mode=name).to(prior.device)
        with torch.no_grad():
            m.endpoint_head[-1].bias.fill_(train['endpoint_tbr_y'].mean())
        return torch.jit.script(m) if compiled else m
    from run_table_baseline import build
    m = build(name, {'hidden':32}, ds, train['tabular_features'].shape[-1], prior.device)
    m.eval()
    with torch.no_grad():
        m(take(train, slice(0, min(4, len(train['endpoint_tbr_y'])))), prior_matrix=prior)
    if any(torch.nn.parameter.is_lazy(p) for p in m.parameters()):
        raise RuntimeError('Uninitialized author parameters')
    return m


def predict(m, name, batch, prior):
    m.eval(); values = []
    # TorchScript's autodiff-plan cache must not receive inference tensors between
    # training epochs. no_grad retains normal tensors without changing equations.
    with torch.no_grad():
        for k in range(0, len(batch['endpoint_tbr_y']), 32):
            part = take(batch, slice(k, k+32))
            output = m(part)['y_pred'] if name in MODES else m(part, prior_matrix=prior)
            values.append(output.detach().cpu().numpy().reshape(-1))
    return np.concatenate(values)


def snapshot(model):
    return {k:v.detach().cpu().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
            for k, v in model.state_dict().items()}


def fit_neural(name, ds, batches, prior, tx, seed, epochs=45, smoke=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    train, val, _ = batches
    if prior.device.type == 'cuda': torch.cuda.synchronize()
    start = time.perf_counter()
    model = initialize(name, ds, train, prior, tx)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.0007, weight_decay=.00001)
    y = train['endpoint_tbr_y'].reshape(-1)
    vy = val['endpoint_tbr_y'].cpu().numpy().reshape(-1)
    best, bad, state, best_epoch = np.inf, 0, None, 0
    for epoch in range(1, epochs+1):
        model.train()
        for ix in torch.randperm(len(y), device=prior.device).split(32):
            part = take(train, ix)
            optimizer.zero_grad(set_to_none=True)
            output = model(part)['y_pred'] if name in MODES else model(part, prior_matrix=prior)
            loss = (output-part['endpoint_tbr_y'].reshape(-1)).abs().mean()
            if not torch.isfinite(loss): raise ValueError(f'Nonfinite loss: {name}')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
        score = np.abs(predict(model, name, val, prior)-vy).mean()
        if not np.isfinite(score): raise ValueError(f'Nonfinite validation score: {name}')
        if score < best:
            best, bad, best_epoch, state = float(score), 0, epoch, snapshot(model)
        else:
            bad += 1
        if bad >= 8: break
    model.load_state_dict(state)
    if prior.device.type == 'cuda': torch.cuda.synchronize()
    info = dict(fit_sec=time.perf_counter()-start, best_epoch=best_epoch, epochs_run=epoch,
                validation_mae=best, parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                device=str(prior.device))
    return model.eval(), info


def run_job(args):
    torch.set_num_threads(1)
    ds = load_dataset(args.dataset)
    config = json.loads((args.output/'locked_protocol.json').read_text())
    assert config['dataset_sha256'] == sha(args.dataset)
    d = args.output/'jobs'/f'{args.model}_{args.outer}'
    if (d/'complete.json').exists():
        print('ALREADY_COMPLETE', args.model, args.outer, flush=True)
        return
    d.mkdir(parents=True, exist_ok=True)
    tr, va, te = indices(ds, args.outer)
    y = ds['endpoint_tbr_y'].reshape(-1)
    low, high = np.quantile(y[tr], [.005, .995])
    raw, names, _ = raw_tabular_matrix(ds)
    records, predictions = [], []
    if args.model in TREES:
        columns = clinical_columns(names) if args.model == 'clinical_reference' else list(range(raw.shape[1]))
        imputer = SimpleImputer(strategy='median', keep_empty_features=True)
        xt = imputer.fit_transform(raw[tr][:,columns]).astype(np.float64)
        xe = imputer.transform(raw[te][:,columns]).astype(np.float64)
        for repeat in range(3):
            seed = 20261030+100*repeat+args.outer
            estimator = (XGBRegressor(n_estimators=300,max_depth=2,learning_rate=.03,subsample=.9,
                         colsample_bytree=.9,reg_lambda=3.,reg_alpha=.1,random_state=seed,n_jobs=1)
                         if args.model == 'xgboost' else RandomForestRegressor(n_estimators=500,min_samples_leaf=4,
                         max_features='sqrt',random_state=seed,n_jobs=1))
            start=time.perf_counter(); estimator.fit(xt,y[tr]); elapsed=time.perf_counter()-start
            pp=estimator.predict(xe)
            import joblib
            joblib.dump(dict(estimator=estimator,imputer=imputer,columns=columns),d/f'checkpoint_{repeat}.joblib')
            info=dict(fit_sec=elapsed,parameters=np.nan,trainable_parameters=np.nan,best_epoch=np.nan,
                      epochs_run=np.nan,validation_mae=np.nan,device='cpu',
                      tree_nodes=sum(t.tree_.node_count for t in estimator.estimators_) if args.model!='xgboost' else np.nan)
            save_repeat(ds,args,d,repeat,te,y,pp,low,high,info,records,predictions)
    else:
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        batches,prep=prepare(ds,raw,tr,va,te,device)
        prior,_,checks=build_aligned_prior_matrix(ROOT,ds['feature_names']['dynamic_features'])
        assert all(c['passed'] for c in checks)
        prior=torch.tensor(prior,device=device)
        with (ROOT/'data/processed/knowledge_prior.pkl').open('rb') as f: knowledge=pickle.load(f)
        tx,mapping=aligned_treatment_prior(ds,knowledge)
        if args.smoke:
            batches=[take(b,slice(0,8)) for b in batches]
            model,info=fit_neural(args.model,ds,batches,prior,tx,20261030,epochs=1,smoke=True)
            pp=predict(model,args.model,batches[2],prior)
            assert np.isfinite(pp).all()
            print('SMOKE_OK',args.model,info,flush=True)
            return
        with (d/'preprocessing.pkl').open('wb') as f: pickle.dump(prep,f)
        for repeat in range(3):
            seed=20261030+100*repeat+args.outer
            model,info=fit_neural(args.model,ds,batches,prior,tx,seed,epochs=args.epochs)
            pp=predict(model,args.model,batches[2],prior)
            assert np.isfinite(pp).all()
            torch.save(dict(state_dict=snapshot(model),seed=seed,model=args.model,**info),d/f'checkpoint_{repeat}.pt')
            save_repeat(ds,args,d,repeat,te,y,pp,low,high,info,records,predictions)
            del model
    (d/'complete.json').write_text(json.dumps(dict(model=args.model,outer=args.outer,completed_fits=3)),encoding='utf-8')


def save_repeat(ds,args,d,repeat,te,y,pp,low,high,info,records,predictions):
    clipped=np.clip(pp,low,high)
    records.append(dict(model=args.model,fold=args.outer,repeat=repeat,n_train=len(indices(ds,args.outer)[0]),
                        n_val=len(indices(ds,args.outer)[1]),n_test=len(te),clip_low=low,clip_high=high,**info))
    predictions.extend(dict(model=args.model,fold=args.outer,repeat=repeat,patient_id=str(ds['patient_id'][i]),
                            endpoint_window=int(ds['endpoint_window'][i]),y_true=float(y[i]),
                            y_pred=float(p),raw_y_pred=float(q)) for i,p,q in zip(te,clipped,pp))
    pd.DataFrame(records).to_csv(d/'training_records.csv',index=False)
    pd.DataFrame(predictions).to_csv(d/'patient_oof_predictions.csv',index=False)
    print('FIT_COMPLETE',args.model,args.outer,repeat,'test scores sealed',flush=True)


def initialize_suite(args):
    ds=load_dataset(args.dataset)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'jobs').mkdir(); (args.output/'logs').mkdir()
    historical=json.loads((ROOT/'results/paper_method_revision_20261030/locked_protocol.json').read_text())
    paper=Path(__file__).with_name('kg_latentnet_paper.py')
    assert historical['source_sha256']['kg_latentnet_paper.py']==sha(paper),'The requested historical paper model was altered'
    all_tests=[]
    for outer in range(5): all_tests.extend(indices(ds,outer)[2].tolist())
    assert len(all_tests)==len(set(all_tests))==444
    files=[Path(__file__),paper,Path(__file__).with_name('kg_paper_exact_ablation.py'),
           Path(__file__).with_name('LATEST444_PAPER_EXACT_PROTOCOL.md'),Path(__file__).with_name('endpoint_baselines.py'),
           Path(__file__).with_name('run_table_baseline.py'),ROOT/'src/data/preprocessing.py',ROOT/'src/data/build_tabular_features.py']
    config=dict(status='initialized',dataset=str(args.dataset),dataset_sha256=sha(args.dataset),methods=METHODS,
                expected_jobs=90,expected_fits=270,seeds=3,epochs=45,patience=8,loss='MAE',learning_rate=.0007,
                source_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},
                split_sha256={str(i):sha(ROOT/f'data/splits/fold_{i}.json') for i in range(5)},
                historical_paper_model_sha256=sha(paper),source_data_updated=True,old_predictions_reused=False)
    (args.output/'locked_protocol.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print('INITIALIZED',config,flush=True)


def queue(args):
    running=[]; completed=[]; pending=[(name,fold) for name in METHODS for fold in range(5)]
    while pending or running:
        while pending and len(running)<args.workers:
            name,fold=pending.pop(0)
            if (args.output/'jobs'/f'{name}_{fold}'/'complete.json').exists():
                completed.append((name,fold)); continue
            handle=(args.output/'logs'/f'{name}_{fold}.log').open('w')
            command=[sys.executable,'-u',str(Path(__file__)), '--dataset',str(args.dataset),'--output',str(args.output),
                     '--model',name,'--outer',str(fold),'--epochs',str(args.epochs)]
            process=subprocess.Popen(command,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT)
            running.append((name,fold,process,handle)); print('STARTED',name,fold,process.pid,flush=True)
        time.sleep(1)
        for item in running[:]:
            name,fold,process,handle=item
            if process.poll() is None: continue
            handle.close(); running.remove(item)
            if process.returncode:
                (args.output/'queue_failure.json').write_text(json.dumps(dict(model=name,fold=fold,exit_code=process.returncode)),encoding='utf-8')
                for _,_,other,_ in running: other.terminate()
                raise RuntimeError(f'Job failed: {name} fold{fold}; see preserved log')
            completed.append((name,fold)); print('JOB_COMPLETE',len(completed),90,name,fold,flush=True)
        (args.output/'queue_status.json').write_text(json.dumps(dict(completed=len(completed),total=90,
             running=[dict(model=n,fold=f,pid=p.pid) for n,f,p,h in running],pending=len(pending))),encoding='utf-8')
    config=json.loads((args.output/'locked_protocol.json').read_text()); config['status']='training_complete'
    (args.output/'locked_protocol.json').write_text(json.dumps(config,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--dataset',type=Path,default=DATASET)
    p.add_argument('--output',type=Path,default=DEFAULT_OUT); p.add_argument('--initialize',action='store_true')
    p.add_argument('--queue',action='store_true'); p.add_argument('--workers',type=int,default=4)
    p.add_argument('--model',choices=METHODS); p.add_argument('--outer',type=int,default=0)
    p.add_argument('--epochs',type=int,default=45); p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.initialize: initialize_suite(a)
    elif a.queue: queue(a)
    else: run_job(a)
