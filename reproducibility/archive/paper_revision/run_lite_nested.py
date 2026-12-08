"""Finite inner-CV selection with sealed outer predictions; data stay on server."""
import argparse
import copy
import hashlib
import json
import pickle
import random
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from kg_latentnet_lite import LitePaperKGLatentNet
from run_experiment import aligned_treatment_prior,metric,tensor_data,take
from src.data.preprocessing import fit_preprocess
from src.data.build_tabular_features import raw_tabular_matrix
from src.data.prior_alignment import build_aligned_prior_matrix
from src.models.kg_latentnet_residual_v2 import KGLatentNetResidualV2

LITE=[dict(id='lite_a',hidden=8,latent=4,rank=1,lr=.001,wd=.001,batch=64),
      dict(id='lite_b',hidden=8,latent=4,rank=1,lr=.003,wd=.01,batch=64),
      dict(id='lite_c',hidden=12,latent=4,rank=2,lr=.001,wd=.001,batch=64)]
RF=[dict(id='rf_leaf2',leaf=2,features='sqrt'),dict(id='rf_leaf4',leaf=4,features='sqrt'),dict(id='rf_leaf8',leaf=8,features=.7)]
XGB=[dict(id='xgb_original',n=300,depth=2,lr=.03,reg=3.,child=1),
     dict(id='xgb_depth1',n=300,depth=1,lr=.03,reg=10.,child=1),
     dict(id='xgb_depth3',n=400,depth=3,lr=.02,reg=10.,child=5)]
CLINICAL=['baseline_tbr_only','static_clinical_only','clinical_treatment_history','clinical_imaging_baseline','strong_clinical_laboratory_baseline']
LEGACY=[dict(id='legacy_original',lr=.0007,wd=.00001,batch=32)]
GROUPS={'lite_selected':LITE,'random_forest':RF,'xgboost':XGB,
        'clinical_selected':[dict(id=m,leaf=4,features='sqrt',feature_mode=m) for m in CLINICAL], 'legacy_original':LEGACY}


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)


def compact(b):
    active=(b['dynamic_mask'].sum(-1)>0)|(b['treatment_features'].abs().sum(-1)>0)
    indices=active.any(0).nonzero().reshape(-1)
    if indices.numel()==0: indices=torch.zeros(1,dtype=torch.long,device=active.device)
    return {k:(v.index_select(1,indices) if k in ['dynamic_features','dynamic_mask','treatment_features','delta_time'] else v) for k,v in b.items()}


def neural_model(group,cfg,dataset,prior,tx,device):
    dims=(dataset['static_features'].shape[1],dataset['dynamic_features'].shape[2],dataset['treatment_features'].shape[2])
    if group=='lite_selected':
        m=LitePaperKGLatentNet(*dims,prior.cpu(),tx,hidden_dim=cfg['hidden'],latent_dim=cfg['latent'],rank=cfg['rank'],dropout=.1).to(device)
        return torch.jit.script(m)
    return KGLatentNetResidualV2(*dims,hidden_dim=32,latent_dim=16,dropout=.25,
        target_mode='residual_anchor',variant_mode='residual_anchor_strong',huber_delta=.1,correction_scale=.5).to(device)


def predict_neural(m,group,b,prior):
    m.eval()
    with torch.no_grad():
        o=m(compact(b)) if group=='lite_selected' else m(b,prior_matrix=prior)
    return o['y_pred'].detach().cpu().numpy()


def fit_neural(group,cfg,dataset,train,val,prior,tx,seed,device,fixed_epochs=None):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type=='cuda': torch.cuda.manual_seed_all(seed)
    sync(device); start=time.perf_counter()
    m=neural_model(group,cfg,dataset,prior,tx,device)
    optimizer=torch.optim.Adam(m.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'])
    yt=train['endpoint_tbr_y'].reshape(-1); yr=(float(yt.min()),float(yt.max()))
    best,bad,state,best_epoch=np.inf,0,None,0
    for epoch in range(1,(fixed_epochs or 45)+1):
        m.train()
        for indices in torch.randperm(len(yt),device=device).split(cfg['batch']):
            b=take(train,indices); optimizer.zero_grad(set_to_none=True)
            if group=='lite_selected':
                o=m(compact(b)); loss=(o['y_pred']-b['endpoint_tbr_y'].reshape(-1)).abs().mean()
            else:
                o=m(b,prior_matrix=prior)
                loss=m.compute_loss(o,b,torch.nn.HuberLoss(delta=.1),'residual_anchor',variant_mode='residual_anchor_strong',
                    lambda_residual=.002,lambda_anchor=.002,lambda_range=.01,y_range=yr,prior_matrix=prior)['total']
            if not torch.isfinite(loss): raise ValueError('Nonfinite neural loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); optimizer.step()
        if val is not None:
            pred=predict_neural(m,group,val,prior)
            score=np.abs(pred-val['endpoint_tbr_y'].cpu().numpy().reshape(-1)).mean()
            if score<best:
                best,bad,best_epoch=float(score),0,epoch
                state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
            else: bad+=1
            if bad>=8: break
    if val is not None: m.load_state_dict(state)
    else: best_epoch=epoch
    sync(device)
    return m,dict(fit_sec=time.perf_counter()-start,best_epoch=best_epoch,epochs_run=epoch,
                  parameters=sum(p.numel() for p in m.parameters()))


def tree_model(group,cfg,seed):
    if group=='xgboost':
        return XGBRegressor(n_estimators=cfg['n'],max_depth=cfg['depth'],learning_rate=cfg['lr'],
            reg_lambda=cfg['reg'],min_child_weight=cfg['child'],subsample=.9,colsample_bytree=.9,
            reg_alpha=.1,n_jobs=1,random_state=seed)
    return RandomForestRegressor(n_estimators=500,min_samples_leaf=cfg['leaf'],max_features=cfg['features'],n_jobs=1,random_state=seed)


def latency(call,repeats=15,warmup=3):
    for _ in range(warmup): call()
    values=[]
    for _ in range(repeats):
        start=time.perf_counter(); call(); values.append((time.perf_counter()-start)*1000)
    return float(np.median(values)),float(np.quantile(values,.95))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/lite_nested_20261030')
    args=parser.parse_args(); out=args.output; out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with (ROOT/'data/processed/dataset.pkl').open('rb') as f: dataset=pickle.load(f)
    with (ROOT/'data/processed/knowledge_prior.pkl').open('rb') as f: knowledge=pickle.load(f)
    tx,mapping=aligned_treatment_prior(dataset,knowledge)
    prior_np,_,checks=build_aligned_prior_matrix(ROOT,dataset['feature_names']['dynamic_features'])
    assert all(c['passed'] for c in checks)
    prior=torch.tensor(prior_np,device=device)
    x,names,_=raw_tabular_matrix(dataset)
    # The existing selector defines the same five clinical input groups.
    import ast
    tree=ast.parse((ROOT/'run_444_patient_stratified_full_results.py').read_text(encoding='utf-8'))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='selected_feature_indices')
    space={}; exec(compile(ast.Module(body=[fn],type_ignores=[]),'selector','exec'),space)
    features={m:space['selected_feature_indices'](names,m) for m in CLINICAL}
    files=[Path(__file__),Path(__file__).with_name('kg_latentnet_lite.py'),Path(__file__).with_name('LITE_PROTOCOL.md')]
    config=dict(status='running',protocol='exploratory nested selection; no guaranteed superiority',device=str(device),
        outer_folds=5,inner_folds=3,repeats=3,groups=GROUPS,source_sha256={p.name:sha(p) for p in files},
        dataset_sha256=sha(ROOT/'data/processed/dataset.pkl'),torch_version=torch.__version__,
        seeds='inner 20261101+1000*outer+inner; refit 20261030+100*repeat+outer')
    (out/'locked_protocol.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    pd.DataFrame(mapping).to_csv(out/'treatment_prior_alignment.csv',index=False)
    lookup={str(pid):i for i,pid in enumerate(dataset['patient_id'])}
    ref=pd.read_csv(ROOT/'results/paper_ready_444_patient_stratified_5fold/predictions/kg_latentnet_predictions.csv',dtype={'patient_id':str}).set_index('patient_id')
    assert len(lookup)==len(ref)==444 and set(lookup)==set(ref.index)
    np.testing.assert_allclose(dataset['endpoint_tbr_y'].reshape(-1),ref.loc[list(lookup)].y_true,atol=1e-7,rtol=0)
    selection,chosen,fold_results,predictions=[],[],[],[]
    all_test=[]
    for outer in range(5):
        payload=json.loads((ROOT/f'data/splits/fold_{outer}.json').read_text())
        test=np.array([lookup[str(pid)] for pid in payload['test_patient_ids']])
        dev=np.array([i for i in range(444) if i not in set(test)])
        assert {str(dataset['patient_id'][i]) for i in test}==set(ref[ref.fold==outer].index)
        all_test.extend(test.tolist())
        cv=StratifiedKFold(3,shuffle=True,random_state=20261101+outer)
        search_start=time.perf_counter()
        for inner,(tr_pos,va_pos) in enumerate(cv.split(dev,dataset['endpoint_window'][dev])):
            tr,va=dev[tr_pos],dev[va_pos]
            assert not(set(tr)&set(va) or set(tr)&set(test) or set(va)&set(test))
            prep=fit_preprocess(dataset,tr)
            train_b,val_b=[tensor_data(dataset,prep,idx,device) for idx in [tr,va]]
            y=dataset['endpoint_tbr_y'][tr].reshape(-1); vy=dataset['endpoint_tbr_y'][va].reshape(-1)
            low,high=np.quantile(y,[.005,.995]); seed=20261101+1000*outer+inner
            for group,candidates in GROUPS.items():
                for cfg in candidates:
                    if group in ['lite_selected','legacy_original']:
                        model,info=fit_neural(group,cfg,dataset,train_b,val_b,prior,tx,seed,device)
                        pred=predict_neural(model,group,val_b,prior)
                    else:
                        cols=features[cfg['feature_mode']] if group=='clinical_selected' else list(range(x.shape[1]))
                        imp=SimpleImputer(strategy='median',keep_empty_features=True)
                        xt=imp.fit_transform(x[tr][:,cols]).astype(np.float64); xv=imp.transform(x[va][:,cols]).astype(np.float64)
                        model=tree_model(group,cfg,seed); start=time.perf_counter(); model.fit(xt,y)
                        info=dict(fit_sec=time.perf_counter()-start,best_epoch=np.nan,parameters=np.nan)
                        pred=model.predict(xv)
                    scores=metric(vy,np.clip(pred,low,high))
                    selection.append(dict(outer=outer,inner=inner,group=group,candidate=cfg['id'],**scores,**info))
                    pd.DataFrame(selection).to_csv(out/'inner_validation_results.csv',index=False)
                    print(f"INNER outer={outer} inner={inner} group={group} candidate={cfg['id']} val_mae={scores['mae']:.5f} fit_sec={info['fit_sec']:.2f}",flush=True)
                    del model
        outer_search_sec=time.perf_counter()-search_start
        d=pd.DataFrame(selection); d=d[d.outer==outer]
        selected={}
        for group,candidates in GROUPS.items():
            ranks=d[d.group==group].groupby('candidate').mae.mean().sort_values(kind='stable')
            winner=ranks.index[0]; cfg=next(c for c in candidates if c['id']==winner)
            best_epochs=d[(d.group==group)&(d.candidate==winner)].best_epoch
            epochs=int(np.median(best_epochs)) if group in ['lite_selected','legacy_original'] else 0
            selected[group]=(cfg,max(1,epochs))
            chosen.append(dict(outer=outer,group=group,candidate=winner,mean_inner_mae=ranks.iloc[0],refit_epochs=epochs,
                outer_search_total_sec=outer_search_sec,**{k:v for k,v in cfg.items() if k!='id'}))
        pd.DataFrame(chosen).to_csv(out/'selected_configurations.csv',index=False)
        # All selections are now frozen before any outer-test prediction is computed.
        prep=fit_preprocess(dataset,dev)
        train_b,test_b=[tensor_data(dataset,prep,idx,device) for idx in [dev,test]]
        visit_counts=((dataset['dynamic_mask'][test].sum(-1)>0)|(np.abs(dataset['treatment_features'][test]).sum(-1)>0)).sum(-1)
        timing_patients=np.argsort(visit_counts,kind='stable')[np.linspace(0,len(test)-1,min(12,len(test))).round().astype(int)]
        y=dataset['endpoint_tbr_y'][dev].reshape(-1); ty=dataset['endpoint_tbr_y'][test].reshape(-1)
        low,high=np.quantile(y,[.005,.995])
        for repeat in range(3):
            seed=20261030+100*repeat+outer
            for group,(cfg,epochs) in selected.items():
                if group in ['lite_selected','legacy_original']:
                    model,info=fit_neural(group,cfg,dataset,train_b,None,prior,tx,seed,device,fixed_epochs=epochs)
                    pred=predict_neural(model,group,test_b,prior)
                    path=out/'checkpoints'; path.mkdir(exist_ok=True)
                    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},cfg=cfg,group=group,
                        repeat=repeat,outer=outer,epochs=epochs),path/f'{group}_{repeat}_{outer}.pt')
                    model=model.cpu().eval(); cpu={k:v.cpu() for k,v in test_b.items()}; cpu_prior=prior.cpu()
                    # Common-CPU deployment latency: each patient's own sequence, not a synthetic full-length patient.
                    singles=[]
                    for patient in timing_patients:
                        single=take(cpu,slice(patient,patient+1))
                        med,_=latency(lambda:predict_neural(model,group,single,cpu_prior),repeats=3,warmup=1)
                        singles.append(med)
                    b64=take(cpu,slice(0,64)); bmed,bp95=latency(lambda:predict_neural(model,group,b64,cpu_prior))
                    info.update(single_median_ms=float(np.median(singles)),single_patient_p95_ms=float(np.quantile(singles,.95)),batch64_median_ms=bmed,batch64_p95_ms=bp95)
                else:
                    cols=features[cfg['feature_mode']] if group=='clinical_selected' else list(range(x.shape[1]))
                    imp=SimpleImputer(strategy='median',keep_empty_features=True)
                    xt=imp.fit_transform(x[dev][:,cols]).astype(np.float64); xe=imp.transform(x[test][:,cols]).astype(np.float64)
                    model=tree_model(group,cfg,seed); start=time.perf_counter(); model.fit(xt,y)
                    info=dict(fit_sec=time.perf_counter()-start,best_epoch=0,parameters=np.nan)
                    pred=model.predict(xe)
                    singles=[latency(lambda:model.predict(xe[i:i+1]),repeats=3,warmup=1)[0] for i in timing_patients]
                    bmed,bp95=latency(lambda:model.predict(xe[:64]))
                    info.update(single_median_ms=float(np.median(singles)),single_patient_p95_ms=float(np.quantile(singles,.95)),batch64_median_ms=bmed,batch64_p95_ms=bp95)
                clipped=np.clip(pred,low,high)
                fold_results.append(dict(repeat=repeat,fold=outer,model=group,candidate=cfg['id'],n_train=len(dev),n_test=len(test),
                    **info,**metric(ty,clipped),**{'raw_'+k:v for k,v in metric(ty,pred).items()}))
                predictions.extend(dict(repeat=repeat,fold=outer,model=group,patient_id=str(dataset['patient_id'][i]),
                    endpoint_window=int(dataset['endpoint_window'][i]),y_true=float(v),y_pred=float(p),raw_y_pred=float(raw)) for i,v,p,raw in zip(test,ty,clipped,pred))
                pd.DataFrame(fold_results).to_csv(out/'fold_results.csv',index=False)
                pd.DataFrame(predictions).to_csv(out/'patient_oof_predictions.csv',index=False)
                print(f'OUTER_COMPLETE outer={outer} repeat={repeat} group={group}; metrics sealed until experiment completes',flush=True)
                del model
        if device.type=='cuda': torch.cuda.empty_cache()
    assert len(all_test)==len(set(all_test))==444
    config['status']='complete'
    (out/'locked_protocol.json').write_text(json.dumps(config,indent=2),encoding='utf-8')


if __name__=='__main__': main()
