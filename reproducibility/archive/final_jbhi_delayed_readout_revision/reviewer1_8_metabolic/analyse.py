"""Conditional paired patient-bootstrap inference for locked OOF lipid forecasts."""
from pathlib import Path
import json,sys,hashlib,os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
import numpy as np
import pandas as pd
from scipy.linalg import qr
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/reviewer1_8_metabolic_20261116'
B=20000
METRICS=('MAE','RMSE','R2')
MODELS=('persistence','clinical','clinical_KG')

def holm(frame,column,mask):
    p=frame.loc[mask,'p_raw'].to_numpy();order=np.argsort(p);a=np.empty_like(p)
    a[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    frame.loc[mask,column]=a

def bootstrap_weights(fold,seed):
    rng=np.random.default_rng(seed);w=np.zeros((B,len(fold)))
    for f in np.unique(fold):
        i=np.flatnonzero(fold==f);w[:,i]=rng.multinomial(len(i),np.full(len(i),1/len(i)),B)
    return w

def metrics(y,p,w):
    weights=w/w.sum(1,keepdims=True);error=p-y
    variance=weights@(y*y)-(weights@y)**2
    return np.column_stack([weights@np.abs(error),np.sqrt(weights@(error*error)),1-(weights@(error*error))/variance])

def centered_p(sample,point):return (1+np.sum(np.abs(sample-point)>=abs(point)))/(len(sample)+1)

def auc(y,p,w):
    order=np.argsort(p,kind='stable');groups=np.r_[0,np.flatnonzero(np.diff(p[order])!=0)+1]
    neg=np.add.reduceat(w[:,order]*(1-y[order]),groups,axis=1)
    pos=np.add.reduceat(w[:,order]*y[order],groups,axis=1)
    denom=neg.sum(1)*pos.sum(1)
    return np.divide((pos*(np.cumsum(neg,axis=1)-.5*neg)).sum(1),denom,out=np.full(len(w),np.nan),where=denom>0)

def effects(frame,w,marker):
    cols=[c for c in frame if c.startswith('clinical_') and c not in ['clinical_KG']]
    raw=frame[cols].to_numpy();x=np.empty((len(frame),raw.shape[1]*2))
    # Fixed training-fold medians for descriptive covariates, no outcome input.
    blocks=[]
    for f in sorted(frame.fold.unique()):
        tr=frame.fold.to_numpy()!=f;te=~tr
        imp=SimpleImputer(strategy='median',keep_empty_features=True)
        imp.fit(raw[tr]);fill=imp.transform(raw[te])
        x[te]=np.column_stack([fill,np.isnan(raw[te]).astype(float)])
    cov=np.column_stack([x,frame.actual_sampling_interval_days.to_numpy(),*[(frame.fold.to_numpy()==f).astype(float) for f in sorted(frame.fold.unique())[1:]]])
    cov=StandardScaler().fit_transform(cov)
    nuisance=np.column_stack([np.ones(len(frame)),cov])
    _,r,piv=qr(nuisance,mode='economic',pivoting=True);rank=np.linalg.matrix_rank(nuisance)
    nuisance=nuisance[:,piv[:rank]]
    design=np.column_stack([nuisance,frame[['short','delayed']].to_numpy()])
    assert np.linalg.matrix_rank(design)==design.shape[1]
    y=100*frame.relative_change.to_numpy()
    point=np.linalg.lstsq(design,y,rcond=None)[0][-2:]
    samples=[]
    for start in range(0,B,250):
        ww=w[start:start+250];gram=np.einsum('ni,bn,nj->bij',design,ww,design,optimize=True)
        rhs=(ww*y)@design
        coef=(np.linalg.pinv(gram)@rhs[:,:,None])[:,-2:,0];samples.append(coef)
    samples=np.concatenate(samples);ci=np.quantile(samples,[.025,.975],axis=0)
    return [dict(marker=marker,score=score,n=len(frame),estimate=point[k],ci_low=ci[0,k],ci_high=ci[1,k],p_raw=centered_p(samples[:,k],point[k]),unit='percentage points of relative change per member-standardized seed-average score unit',nuisance_rank=rank,bootstrap_draws=B) for k,score in enumerate(['short','delayed'])]

def main():
    performance=[];paired=[];binary=[];binarypaired=[];association=[];coverage=[];calibration=[]
    for j,marker in enumerate(['LDL','TG','TC']):
        paths=[OUT/f'{marker}_fold{f}' for f in range(5)]
        info=[json.loads((p/'complete.json').read_text()) for p in paths]
        assert all(x['all_inputs_before_landmark'] and x['secondary_parameters_fixed'] for x in info)
        frame=pd.concat([pd.read_csv(p/'private_predictions.csv') for p in paths],ignore_index=True).sort_values('patient_index').reset_index(drop=True)
        pairs=pd.read_csv(OUT/f'private_pairs_{marker}.csv').sort_values('patient_index')
        assert frame.patient_index.is_unique and set(frame.patient_index)==set(pairs.patient_index)
        np.testing.assert_allclose(frame.truth,pairs.truth,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(frame.fold,pairs.fold)
        w=bootstrap_weights(frame.fold.to_numpy(),202611160+j);ones=np.ones((1,len(frame)))
        coverage.extend(dict(marker=marker,fold=x['fold'],kg_train=x['n_kg_train'],kg_test=x['n_kg_test'],secondary_train=x['n_secondary_train'],secondary_test=x['n_secondary_test'],training_members=len(x['encoder_training']),target_removed=True,strict_prefix=True) for x in info)
        for outcome,truthcol in [('level','truth'),('relative','relative_change')]:
            y=frame[truthcol].to_numpy();draws={};points={}
            for model in MODELS:
                p=frame[f'{outcome}_{model}'].to_numpy();sample=metrics(y,p,w);point=metrics(y,p,ones)[0]
                draws[model]=sample;points[model]=point;ci=np.quantile(sample,[.025,.975],axis=0)
                performance.extend(dict(marker=marker,outcome=outcome,model=model,n=len(y),metric=m,estimate=point[k],ci_low=ci[0,k],ci_high=ci[1,k],negative_level_predictions=int((p<0).sum()) if outcome=='level' else None) for k,m in enumerate(METRICS))
            for a,b in [('clinical_KG','clinical'),('clinical','persistence'),('clinical_KG','persistence')]:
                sample=draws[a]-draws[b];point=points[a]-points[b];ci=np.quantile(sample,[.025,.975],axis=0)
                paired.extend(dict(marker=marker,outcome=outcome,model_a=a,model_b=b,n=len(y),metric=m,delta=point[k],ci_low=ci[0,k],ci_high=ci[1,k],p_raw=centered_p(sample[:,k],point[k]) if m!='R2' else np.nan,bootstrap_draws=B) for k,m in enumerate(METRICS))
        y=frame.event20.to_numpy();bpoints={};bdraws={}
        for model in ['clinical','clinical_KG']:
            p=frame[f'binary_{model}'].to_numpy();point=np.array([auc(y,p,ones)[0],np.mean((p-y)**2)])
            sample=np.column_stack([auc(y,p,w),(w@((p-y)**2))/w.sum(1)])
            bpoints[model]=point;bdraws[model]=sample;ci=np.nanquantile(sample,[.025,.975],axis=0)
            binary.extend(dict(marker=marker,model=model,n=len(y),events=int(y.sum()),metric=m,estimate=point[k],ci_low=ci[0,k],ci_high=ci[1,k]) for k,m in enumerate(['AUC','Brier']))
            for low,high in zip(np.arange(0,1,.2),np.arange(.2,1.01,.2)):
                mask=(p>=low)&((p<=high) if high> .99 else (p<high));n=int(mask.sum())
                calibration.append(dict(marker=marker,model=model,low=low,high=high,n=n,predicted_mean=float(p[mask].mean()) if n>=10 else np.nan,observed_fraction=float(y[mask].mean()) if n>=10 else np.nan))
        sample=bdraws['clinical_KG']-bdraws['clinical'];point=bpoints['clinical_KG']-bpoints['clinical'];ci=np.nanquantile(sample,[.025,.975],axis=0)
        binarypaired.extend(dict(marker=marker,metric=m,delta=point[k],ci_low=ci[0,k],ci_high=ci[1,k],p_raw=centered_p(sample[:,k][np.isfinite(sample[:,k])],point[k])) for k,m in enumerate(['AUC','Brier']))
        association.extend(effects(frame,w,marker))
        print('METABOLIC_MARKER_STATISTICS_COMPLETE',marker,len(frame),flush=True)
    paired=pd.DataFrame(paired);estimated=paired.metric.isin(['MAE','RMSE'])
    incremental=(paired.model_a=='clinical_KG')&(paired.model_b=='clinical')&estimated
    holm(paired,'p_holm_12_increment',incremental)
    holm(paired,'p_holm_4_LDL',incremental&(paired.marker=='LDL'))
    for a,b in [('clinical','persistence'),('clinical_KG','persistence')]:holm(paired,'p_holm_12_other',(paired.model_a==a)&(paired.model_b==b)&estimated)
    association=pd.DataFrame(association);holm(association,'p_holm_6',np.ones(len(association),bool))
    binarypaired=pd.DataFrame(binarypaired);holm(binarypaired,'p_holm_6',np.ones(len(binarypaired),bool))
    for name,rows in [('performance',performance),('paired_comparisons',paired),('binary_performance',binary),('binary_paired',binarypaired),('adjusted_effects',association),('training_coverage',coverage),('binary_calibration',calibration)]:pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
    meta=dict(status='complete',markers=3,outer_folds=5,seeds=3,encoder_refits=45,secondary_patients={'LDL':184,'TG':184,'TC':175},
        comparisons='Clinical+target-blind KG minus clinical; negative MAE/RMSE favors KG; no test-selected windows or thresholds.',
        intervals='Conditional on fitted OOF models; patient bootstrap does not propagate encoder refitting, historical model selection or source-unit uncertainty.',
        effects='Pooled descriptive adjusted OOF-score associations, not causal; actual sampling interval in effects only, absent prediction inputs.',analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'complete.json').write_text(json.dumps(meta,indent=2))
    print('METABOLIC_EXPERIMENT_COMPLETE',flush=True)

if __name__=='__main__':main()
