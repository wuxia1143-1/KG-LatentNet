"""Registered patient-unit repeated-fit OOF inference. No model selection."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import itertools,json,time
import numpy as np
import pandas as pd
import frozen_runtime as runtime
from jbhi_data import context
from datetime import datetime

OUT=runtime.OUT
MAIN=['full','random_forest','xgboost','clinical_selected24','hyperimts','dhgas','trans','tgnn4i','kedgn','graphcare','grud']
ABL=['no_short','no_delayed','single_path','no_gate','no_knowledge']
EXTRA=['anchor_only','static_context_only','original_readout','shared_history','random_prior_0','random_prior_1','random_prior_2']
METRICS=['MAE','RMSE','R2']

def load():
    ds,_,_,_=runtime.load_shared_data(runtime.ROOT);ids=list(map(str,ds['patient_id']));frames=[]
    paths=[OUT/'jobs'/f'{v}_outer{o}' for v in ['full']+ABL+['static_context_only','shared_history','random_prior_0','random_prior_1','random_prior_2'] for o in range(5)]
    paths += [OUT/'jobs'/f'classical_outer{o}' for o in range(5)]
    paths += [OUT/'jobs'/f'baseline_{v}_outer{o}' for v in MAIN[4:] for o in range(5)]
    for p in paths:
        assert (p/'complete.json').exists(),f'Incomplete {p}'
        frames.append(pd.read_csv(p/'patient_oof_predictions.csv',dtype={'patient_id':str}))
    frame=pd.concat(frames,ignore_index=True);assert not frame.duplicated(['model','repeat','patient_id']).any()
    truth=ds['endpoint_tbr_y'].reshape(-1);pred={};fold=None
    for name,g in frame.groupby('model'):
        pp=[]
        for r in range(3):
            t=g[g.repeat==r].set_index('patient_id').loc[ids];assert len(t)==444
            np.testing.assert_allclose(t.y_true,truth,rtol=1e-6,atol=1e-7);pp.append(t.y_pred.to_numpy())
            if fold is None:fold=t.fold.to_numpy()
            else:np.testing.assert_array_equal(fold,t.fold)
        pred[name]=np.stack(pp,axis=1)
    pred['random_prior_mean']=np.concatenate([pred['random_prior_'+str(d)] for d in range(3)],axis=1)
    directory=OUT/'reproducibility/private_oof';directory.mkdir(exist_ok=True)
    frame.to_csv(directory/'all_main_and_control_predictions.csv',index=False)
    return ds,ids,truth,fold,pred

def metric(y,p,weight=None):
    err=p-y[:,None]
    if weight is None:weight=np.ones((1,len(y)))
    w=weight/weight.sum(1,keepdims=True)
    mae=(w@np.abs(err)).mean(1);mse=w@(err*err);rmse=np.sqrt(mse).mean(1)
    var=w@(y*y)-(w@y)**2;r2=(1.-mse/var[:,None]).mean(1)
    return np.stack([mae,rmse,r2],1)

def bootstrap(y,preds,fold,draws=20000,seed=202611021):
    rng=np.random.default_rng(seed);names=list(preds);outputs={n:[] for n in names};groups=[np.flatnonzero(fold==f) for f in np.unique(fold)]
    for start in range(0,draws,500):
        size=min(500,draws-start);w=np.zeros((size,len(y)))
        for ii in groups:w[:,ii]=rng.multinomial(len(ii),np.full(len(ii),1./len(ii)),size)
        for n in names:outputs[n].append(metric(y,preds[n],w))
    return {n:np.concatenate(v) for n,v in outputs.items()}

def paired_permutation(y,preds,pairs,draws=100000,seed=202611022):
    """Swap both full seed vectors of each patient; use exact metric statistic."""
    rng=np.random.default_rng(seed);observed=[];absdiff=[];sqdiff=[];total=[]
    maxreps=max(max(preds[a].shape[1],preds[b].shape[1]) for a,b in pairs)
    for a,b in pairs:
        pa,pb=preds[a],preds[b];reps=np.lcm(pa.shape[1],pb.shape[1]);assert maxreps%reps==0
        pa=np.tile(pa,(1,maxreps//pa.shape[1]));pb=np.tile(pb,(1,maxreps//pb.shape[1]));ea=pa-y[:,None];eb=pb-y[:,None]
        observed.append(metric(y,pa)[0]-metric(y,pb)[0]);absdiff.append((np.abs(ea)-np.abs(eb)).mean(1));sqdiff.append(ea*ea-eb*eb);total.append((ea*ea+eb*eb).mean(0))
    ad=np.stack(absdiff,1);sd=np.concatenate(sqdiff,1);ss=np.stack(total);observed=np.asarray(observed);exceed=np.zeros_like(observed,dtype=np.int64);n=len(y);variance=np.var(y)
    for start in range(0,draws,1000):
        count=min(1000,draws-start);sign=(rng.integers(0,2,size=(count,n),dtype=np.int8)*2-1).astype(float)
        md=(sign@sd/n).reshape(count,len(pairs),maxreps);d_mae=sign@ad/n
        d_rmse=(np.sqrt(np.maximum(0,(ss[None]+md)/2))-np.sqrt(np.maximum(0,(ss[None]-md)/2))).mean(2)
        d_r2=-md.mean(2)/variance
        for j,sample in enumerate([d_mae,d_rmse,d_r2]):exceed[:,j]+=(np.abs(sample)>=np.abs(observed[:,j])[None]-1e-14).sum(0)
    return (exceed+1.)/(draws+1.)

def contrasts(y,pred,boot,pairs,draws=100000,seed=202611022):
    pv=paired_permutation(y,pred,pairs,draws,seed);rows=[]
    for k,(a,b) in enumerate(pairs):
        point=metric(y,pred[a])[0]-metric(y,pred[b])[0];samples=boot[a]-boot[b]
        for j,m in enumerate(METRICS):
            lo,hi=np.quantile(samples[:,j],[.025,.975]);rows.append(dict(model_a=a,model_b=b,metric=m,delta=point[j],ci_low=lo,ci_high=hi,p_raw=pv[k,j],permutations=draws,n_patients=len(y),estimand='A minus B; mean per-seed metrics',ci_method='20000 within-fold patient bootstrap'))
    return pd.DataFrame(rows)

def holm(frame,column,mask):
    values=frame.loc[mask,'p_raw'].to_numpy();order=np.argsort(values);adjusted=np.empty(len(values));adjusted[order]=np.minimum(1.,np.maximum.accumulate(values[order]*np.arange(len(values),0,-1)))
    frame.loc[mask,column]=adjusted

def main():
    runtime.frozen()
    while not (OUT/'protocol/paper_baselines_complete.json').exists():time.sleep(10)
    ds,ids,y,fold,pred=load();tick=time.perf_counter();print('Validated OOF',len(y),len(pred),flush=True)
    boot=bootstrap(y,pred,fold);rows=[];seedrows=[]
    for n,p in pred.items():
        value=metric(y,p)[0];ci=np.quantile(boot[n],[.025,.975],axis=0)
        for j,m in enumerate(METRICS):rows.append(dict(model=n,metric=m,estimate=value[j],ci_low=ci[0,j],ci_high=ci[1,j],n_patients=len(y),repeated_fits=p.shape[1]))
        for r in range(p.shape[1]):
            for j,m in enumerate(METRICS):seedrows.append(dict(model=n,repeat=r,metric=m,estimate=metric(y,p[:,r:r+1])[0,j]))
    perf=pd.DataFrame(rows);perf[perf.model.isin(MAIN)].to_csv(OUT/'tables/main_performance.csv',index=False);perf.to_csv(OUT/'supplement/all_control_performance.csv',index=False);pd.DataFrame(seedrows).to_csv(OUT/'supplement/per_seed_performance.csv',index=False)
    pairs=list(itertools.combinations(MAIN,2));allpairs=contrasts(y,pred,boot,pairs)
    for m in METRICS:holm(allpairs,'p_holm_55',allpairs.metric==m)
    kgmask=allpairs.model_a=='full'
    for m in METRICS:holm(allpairs,'p_holm_10',kgmask&(allpairs.metric==m))
    primarypairs=[('full',n) for n in MAIN[1:4]];primary=contrasts(y,pred,boot,primarypairs,draws=1000000,seed=202611023)
    for m in ['MAE','RMSE']:holm(primary,'p_holm_3',primary.metric==m)
    holm(primary,'p_holm_6',primary.metric.isin(['MAE','RMSE']))
    # Replace matching raw Monte Carlo estimates in exhaustive table with
    # more precise registered primary runs, then recompute Holm families.
    for _,r in primary.iterrows():
        mask=(allpairs.model_a==r.model_a)&(allpairs.model_b==r.model_b)&(allpairs.metric==r.metric);allpairs.loc[mask,['p_raw','permutations']]=[r.p_raw,r.permutations]
    for m in METRICS:
        holm(allpairs,'p_holm_55',allpairs.metric==m);holm(allpairs,'p_holm_10',kgmask&(allpairs.metric==m))
    primary.to_csv(OUT/'tables/primary_paired_statistics.csv',index=False);allpairs.to_csv(OUT/'supplement/all_55_pairwise_statistics.csv',index=False)
    cpairs=[(v,'full') for v in ABL+EXTRA+['random_prior_mean']];control=contrasts(y,pred,boot,cpairs,seed=202611024)
    for m in ['MAE','RMSE']:
        for family,names in [('core5',ABL),('progression3',['anchor_only','static_context_only','original_readout']),('prior4',['random_prior_0','random_prior_1','random_prior_2','random_prior_mean'])]:
            holm(control,'p_holm_'+family,(control.metric==m)&control.model_a.isin(names))
    control.to_csv(OUT/'tables/ablation_and_increment_statistics.csv',index=False)
    perf[perf.model.isin(['full']+ABL)].to_csv(OUT/'tables/core_ablation_performance.csv',index=False)
    from original_subgroup_definitions import masks
    groups=masks(ds)
    strata=[]
    for label,mask in groups.items():
        if mask.sum()<5:continue
        draws=bootstrap(y[mask],{n:pred[n][mask] for n in MAIN[:4]},fold[mask],draws=20000,seed=202611030)
        for n in MAIN[:4]:
            v=metric(y[mask],pred[n][mask])[0];ci=np.quantile(draws[n],[.025,.975],axis=0)
            for j,m in enumerate(METRICS):strata.append(dict(subgroup=label,model=n,n_patients=int(mask.sum()),metric=m,estimate=v[j],ci_low=ci[0,j],ci_high=ci[1,j],exploratory=True))
    pd.DataFrame(strata).to_csv(OUT/'supplement/window_and_patient_subgroup_performance.csv',index=False)
    (OUT/'protocol/prediction_analysis_complete.json').write_text(json.dumps(dict(status='complete',seconds=time.perf_counter()-tick,n_patients=444,source_sha256=runtime.sha(__file__),negative_findings_retained=True),indent=2))
    print(perf[perf.model.isin(MAIN[:4])].to_string(index=False));print(primary.to_string(index=False));print('PREDICTION_STATISTICS_COMPLETE',flush=True)

if __name__=='__main__':main()
