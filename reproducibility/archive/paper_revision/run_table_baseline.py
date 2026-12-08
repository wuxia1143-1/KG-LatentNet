"""Nested endpoint-adapted author baselines; one author repository per process."""
import os
for _k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[_k]='1'
import argparse
import copy
import hashlib
import importlib
import json
import pickle
import random
import sys
import time
import types
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'.table_baseline_deps'))
from endpoint_baselines import DecayGRUD,CommonEndpointReadout
from run_crossfit_anchor import clean_static
from run_experiment import tensor_data,take,metric
from run_performance_priority import rate
from src.data.preprocessing import fit_preprocess
from src.data.build_tabular_features import raw_tabular_matrix
from src.data.prior_alignment import build_aligned_prior_matrix
from src.models.baselines.official_adapters import OFFICIAL_BASELINE_REGISTRY

MODELS=['hyperimts','dhgas','trans','tgnn4i','kedgn','graphcare','grud']
CANDIDATES=[dict(id=f'h{h}_{loss}',hidden=h,loss=loss,lr=.001,wd=.02,ema=.95) for h in [32,64] for loss in ['mse','mae','mixed']]


def author_import_compatibility(name):
    if name=='dhgas':
        # Load the actual HTGNN/HLinear modules without importing every other
        # model and the original external datasets in models/__init__.py.
        if 'dhgas.models' not in sys.modules:
            package=types.ModuleType('dhgas.models')
            package.__path__=[str(ROOT/'remote_baselines/DHGAS/dhgas/models')]
            sys.modules['dhgas.models']=package
        # NumPy2 moved the canonical array-set implementation. No math change.
        try: importlib.import_module('numpy.lib.arraysetops')
        except ModuleNotFoundError:
            sys.modules['numpy.lib.arraysetops']=importlib.import_module('numpy.lib._arraysetops_impl')
    if name=='trans' and 'TSEncoder' not in sys.modules:
        # The fixed adapter has pe=False. Its TimeEncode only needs torch/NumPy,
        # but the author file eagerly imports optional sparse PE dependencies.
        # Keep all class bodies identical; postpone annotations and tolerate an
        # unavailable OPTIONAL import. Calling sparse PE will still fail loudly.
        file=ROOT/'remote_baselines/TRANS/layers/TSEncoder.py'; source=file.read_text()
        assert source.count('import torch_sparse\n')==1
        replacement='try:\n    import torch_sparse\nexcept (ImportError, OSError):\n    torch_sparse = None\n'
        source='from __future__ import annotations\n'+source.replace('import torch_sparse\n',replacement)
        module=types.ModuleType('TSEncoder'); module.__file__=str(file); sys.modules['TSEncoder']=module
        sys.modules['layers.TSEncoder']=module
        exec(compile(source,str(file),'exec'),module.__dict__)


def build(name,cfg,ds,tab_dim,device):
    author_import_compatibility(name)
    dims=(ds['static_features'].shape[1],ds['dynamic_features'].shape[2],ds['treatment_features'].shape[2])
    body=DecayGRUD(*dims,cfg['hidden']) if name=='grud' else OFFICIAL_BASELINE_REGISTRY[name](ROOT,*dims,hidden_dim=cfg['hidden'])
    return CommonEndpointReadout(body,tab_dim,cfg['hidden']).to(device)


def initialize(name,cfg,ds,train,prior):
    m=build(name,cfg,ds,train['tabular_features'].shape[1],prior.device)
    m.eval()
    with torch.no_grad(): m(take(train,slice(0,min(4,len(train['endpoint_tbr_y'])))),prior_matrix=prior)
    lazy=[n for n,p in m.named_parameters() if torch.nn.parameter.is_lazy(p)]
    if lazy: raise RuntimeError(f'Uninitialized author parameters after warmup: {lazy}')
    return m


def snapshot(m):
    return {k:v.detach().cpu().clone() if isinstance(v,torch.Tensor) else copy.deepcopy(v) for k,v in m.state_dict().items()}


def predict(m,b,prior):
    m.eval(); rows=[]
    with torch.no_grad():
        for i in range(0,len(b['endpoint_tbr_y']),32): rows.append(m(take(b,slice(i,i+32)),prior_matrix=prior).detach().cpu().numpy())
    return np.concatenate(rows).reshape(-1)


def fit(name,cfg,ds,train,val,prior,seed,goals=None,epochs=None):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed); np.random.seed(seed)
    start=time.perf_counter(); m=initialize(name,cfg,ds,train,prior); ema=initialize(name,cfg,ds,train,prior)
    ema.load_state_dict(m.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'])
    y=train['endpoint_tbr_y'].reshape(-1); scale=max(float(y.std(unbiased=False)),1e-6)
    low,high=np.quantile(y.cpu().numpy(),[.005,.995]); best,bad,best_epoch,state=np.inf,0,0,None
    if val is not None: vy=val['endpoint_tbr_y'].cpu().numpy().reshape(-1)
    for epoch in range(1,(epochs or 80)+1):
        for group in opt.param_groups: group['lr']=cfg['lr']*rate(epoch)
        m.train()
        for ix in torch.randperm(len(y),device=prior.device).split(32):
            b=take(train,ix); opt.zero_grad(set_to_none=True); error=m(b,prior_matrix=prior)-b['endpoint_tbr_y'].reshape(-1)
            if cfg['loss']=='mse': loss=error.square().mean()/scale
            elif cfg['loss']=='mae': loss=error.abs().mean()
            else: loss=error.abs().mean()+.35*error.square().mean()/scale
            if not torch.isfinite(loss): raise ValueError(f'Nonfinite {name} {cfg["id"]} loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step()
            with torch.no_grad():
                for averaged,current in zip(ema.parameters(),m.parameters()): averaged.lerp_(current,1-cfg['ema'])
                ebuf=dict(ema.named_buffers())
                for key,current in m.named_buffers():
                    if key in ebuf:
                        if ebuf[key].shape!=current.shape: raise RuntimeError(f'Dynamic registered EMA buffer:{key}')
                        ebuf[key].copy_(current)
        if val is not None:
            p=predict(ema,val,prior)
            if not np.isfinite(p).all(): raise ValueError('Nonfinite validation predictions')
            scores=metric(vy,np.clip(p,low,high)); score=max(scores['mae']/goals[0],scores['rmse']/goals[1])
            if score<best:
                best,bad,best_epoch=score,0,epoch; state=snapshot(ema)
            else: bad+=1
            if bad>=12: break
    if val is not None: ema.load_state_dict(state)
    else: best_epoch=epoch
    torch.cuda.synchronize()
    return ema.eval(),dict(fit_sec=time.perf_counter()-start,best_epoch=best_epoch,epochs_run=epoch,
        selection_score=best if val is not None else np.nan,parameters=sum(p.numel() for p in m.parameters()))


def prepare(ds,raw,train_indices,other_indices,device):
    prep=fit_preprocess(ds,train_indices); train,other=[tensor_data(ds,prep,ix,device) for ix in [train_indices,other_indices]]
    imp=SimpleImputer(strategy='median',keep_empty_features=True); scaler=StandardScaler()
    x=scaler.fit_transform(imp.fit_transform(raw[train_indices])); z=scaler.transform(imp.transform(raw[other_indices]))
    assert np.isfinite(x).all() and np.isfinite(z).all()
    train['tabular_features']=torch.tensor(np.clip(x,-10,10),dtype=torch.float32,device=device)
    other['tabular_features']=torch.tensor(np.clip(z,-10,10),dtype=torch.float32,device=device)
    return train,other,dict(preprocessing=prep,tabular_imputer=imp,tabular_scaler=scaler)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',choices=MODELS,required=True); p.add_argument('--outer',type=int,default=0)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    torch.set_num_threads(1); name=a.model; outer=a.outer; device=torch.device('cuda')
    with (ROOT/'data/processed/dataset.pkl').open('rb') as f: original=pickle.load(f)
    raw,names,_=raw_tabular_matrix(original); ds,_=clean_static(original)
    prior,_,checks=build_aligned_prior_matrix(ROOT,ds['feature_names']['dynamic_features']); assert all(c['passed'] for c in checks)
    prior=torch.tensor(prior,device=device); ids={str(v):i for i,v in enumerate(ds['patient_id'])}
    split=json.loads((ROOT/f'data/splits/fold_{outer}.json').read_text()); test=np.array([ids[str(v)] for v in split['test_patient_ids']])
    dev=np.array([i for i in range(444) if i not in set(test)]); y=ds['endpoint_tbr_y'].reshape(-1)
    base=ROOT/'results/lite_nested_20261030'; refs=pd.read_csv(base/'inner_validation_results.csv'); selected=pd.read_csv(base/'selected_configurations.csv')
    cv=StratifiedKFold(3,shuffle=True,random_state=20261101+outer)
    if a.smoke:
        trp,vap=next(cv.split(dev,ds['endpoint_window'][dev])); tr,va=dev[trp],dev[vap]
        train,_,_=prepare(ds,raw,tr,va,device); smoke=[]
        for hidden in [32,64]:
            cfg=dict(CANDIDATES[0],hidden=hidden); torch.manual_seed(20261030)
            model=initialize(name,cfg,ds,train,prior)
            with torch.no_grad(): model.endpoint[-1].weight.fill_(.01)
            b=take(train,slice(0,4)); out=model(b,prior_matrix=prior); assert out.shape==(4,) and torch.isfinite(out).all()
            loss=(out-b['endpoint_tbr_y'].reshape(-1)).square().mean(); loss.backward()
            core=[p for n,p in model.named_parameters() if n.startswith('body.official_model.') or (name=='grud' and n.startswith('body.cell.'))]
            gradient=sum(float(p.grad.abs().sum()) for p in core if p.grad is not None)
            assert gradient>0, f'No author-core gradient:{name}'
            smoke.append(dict(model=name,hidden=hidden,parameters=sum(p.numel() for p in model.parameters()),core_gradient_sum=gradient))
            del model
            checked,fit_info=fit(name,cfg,ds,take(train,slice(0,16)),None,prior,20261030,epochs=1)
            assert np.isfinite(predict(checked,take(train,slice(0,4)),prior)).all()
            smoke[-1]['smoke_fit_sec']=fit_info['fit_sec']; del checked
        d=a.output/'smoke'; d.mkdir(exist_ok=True); (d/f'{name}.json').write_text(json.dumps(smoke,indent=2),encoding='utf-8')
        print('SMOKE_OK',smoke,flush=True); return
    d=a.output/'jobs'/f'baseline_{name}_{outer}'; d.mkdir(exist_ok=False); (d/'checkpoints').mkdir()
    rows=[]
    for inner,(trp,vap) in enumerate(cv.split(dev,ds['endpoint_window'][dev])):
        tr,va=dev[trp],dev[vap]; assert not(set(tr)&set(test) or set(va)&set(test))
        train,val,_=prepare(ds,raw,tr,va,device); low,high=np.quantile(y[tr],[.005,.995]); targets=[]
        for group in ['random_forest','xgboost','clinical_selected']:
            candidate=selected[(selected.outer==outer)&(selected.group==group)].iloc[0].candidate
            target=refs[(refs.outer==outer)&(refs.inner==inner)&(refs.group==group)&(refs.candidate==candidate)]
            assert len(target)==1; targets.append(target.iloc[0])
        goals=(min(t.mae for t in targets),min(t.rmse for t in targets))
        for cfg in CANDIDATES:
            model,info=fit(name,cfg,ds,train,val,prior,20261101+1000*outer+inner,goals)
            scores=metric(y[va],np.clip(predict(model,val,prior),low,high))
            rows.append(dict(model=name,outer=outer,inner=inner,candidate=cfg['id'],**info,**scores))
            pd.DataFrame(rows).to_csv(d/'inner_validation_results.csv',index=False)
            print(f'INNER model={name} outer={outer} inner={inner} cfg={cfg["id"]} epoch={info["best_epoch"]}; scores sealed',flush=True)
            del model
    f=pd.DataFrame(rows); ranks=f.groupby('candidate').selection_score.mean().sort_values(kind='stable'); winner=ranks.index[0]
    cfg=next(c for c in CANDIDATES if c['id']==winner); epochs=max(1,int(np.median(f[f.candidate==winner].best_epoch)))
    chosen=dict(model=name,outer=outer,candidate=winner,refit_epochs=epochs,selection_score=ranks.iloc[0],**cfg)
    (d/'selected_configuration.json').write_text(json.dumps(chosen,indent=2),encoding='utf-8')
    train,test_b,prep=prepare(ds,raw,dev,test,device); low,high=np.quantile(y[dev],[.005,.995]); preds=[]; records=[]
    for repeat in range(3):
        model,info=fit(name,cfg,ds,train,None,prior,20261030+100*repeat+outer,epochs=epochs)
        pp=predict(model,test_b,prior); assert np.isfinite(pp).all(); clipped=np.clip(pp,low,high)
        torch.save(dict(state_dict=snapshot(model),cfg=cfg,model=name,outer=outer,repeat=repeat,epochs=epochs,low=low,high=high,feature_names=names,**prep),d/f'checkpoints/{repeat}.pt')
        preds.extend(dict(repeat=repeat,fold=outer,model=name,patient_id=str(ds['patient_id'][i]),endpoint_window=int(ds['endpoint_window'][i]),
            y_true=float(y[i]),y_pred=float(v),raw_y_pred=float(w)) for i,v,w in zip(test,clipped,pp))
        records.append(dict(model=name,outer=outer,repeat=repeat,**info))
        pd.DataFrame(preds).to_csv(d/'patient_oof_predictions.csv',index=False); pd.DataFrame(records).to_csv(d/'training_records.csv',index=False)
        print(f'OUTER_COMPLETE model={name} outer={outer} repeat={repeat}; scores sealed',flush=True); del model
    (d/'complete.json').write_text(json.dumps(dict(status='complete',model=name,outer=outer)),encoding='utf-8')


if __name__=='__main__': main()
