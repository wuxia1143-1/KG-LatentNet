"""Produce aggregate, version-consistent manuscript tables and figure inputs."""

import json

import refit as run
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.cluster import KMeans

from analyse_prediction_statistics import METRICS, bootstrap, contrasts, holm, metric
from jbhi_data import observed_measurements
from interpret import MODALITIES, PHASES, calendar
from data_dictionary_and_sensitivity import data_audit
import data_dictionary_and_sensitivity as dictionaries

OUT=run.OUT
TABLES=OUT/'tables'
NAMES=('full','random_forest','xgboost','clinical_selected24','hyperimts','dhgas','trans','tgnn4i','kedgn','graphcare','grud')
CLINICAL=('RF_TBR','RF_Clinical','RF_Clinical_Treatment','RF_TBR_Clinical_Treatment','RF_All_Clinical')
ABLS=('no_short','no_delayed','no_knowledge','no_gate','shared_response','matched_no_kg')
SCORES=('combined','short','delayed','gate')


def write(name, frame):
    frame.to_csv(TABLES/f'{name}.csv',index=False)


def locked_predictions(ds):
    ids=np.asarray(ds['patient_id']).astype(str)
    y=ds['endpoint_tbr_y'].reshape(-1).astype(float)
    frame=pd.concat([pd.read_csv(run.ex.FINAL/f'fold_{j}/private_predictions.csv',dtype={'patient_id':str}) for j in range(5)])
    folds=frame[frame.model=='full'].set_index('patient_id').loc[ids].fold.to_numpy()
    out={}
    for n,g in frame.groupby('model'):
        f=g.set_index('patient_id').loc[ids]
        np.testing.assert_allclose(f.y_true,y,atol=5e-7,rtol=0.)
        np.testing.assert_array_equal(f.fold,folds)
        out[n]=f.y_pred.to_numpy()[:,None]
    old=pd.read_csv(run.ex.OLD/'private_all_oof.csv',dtype={'patient_id':str})
    extra=[]
    for j in range(5):
        f=run.ROOT/f'final_jbhi_robust_readout/jobs/classical_outer{j}/patient_oof_predictions.csv'
        extra.append(pd.read_csv(f,dtype={'patient_id':str}))
    baselines=pd.concat([old[old.model.isin(NAMES[1:])],pd.concat(extra).loc[lambda a:a.model.isin(CLINICAL)]])
    seed={}
    for n,g in baselines.groupby('model'):
        for _,h in g.groupby('repeat'):
            x=h.set_index('patient_id').loc[ids]
            np.testing.assert_allclose(x.y_true,y,atol=5e-7,rtol=0.)
            np.testing.assert_array_equal(x.fold,folds)
        pred=g.pivot(index='patient_id',columns='repeat',values='y_pred').loc[ids].to_numpy()
        assert pred.shape==(444,3)
        out[n]=pred.mean(1,keepdims=True)
        seed[n]=pred
    assert set(NAMES+CLINICAL+ABLS).issubset(out)
    return y,folds,out,seed


def performance(y,fold,pred):
    with np.errstate(divide='ignore',invalid='ignore'):
        draws=bootstrap(y,pred,fold,draws=20000,seed=202611031)
    data=[]
    for name,v in pred.items():
        e=metric(y,v)[0]
        if len(y)<10:
            draws[name][:,2]=np.nan
            e[2]=np.nan
        lo,hi=np.quantile(draws[name],[.025,.975],axis=0)
        data.extend(dict(model=name,metric=m,n=len(y),estimate=e[j],ci_low=lo[j],ci_high=hi[j]) for j,m in enumerate(METRICS))
    return pd.DataFrame(data),draws


def windows_and_events(ds,y,fold,pred):
    dates=calendar(ds)
    length=np.array([(end-base).days/30.4375 if base else np.nan for base,_,end,_ in dates])
    after=sum(t>end for _,_,end,visits in dates for t in visits)
    same=np.array([any(t==end for t in visits) for _,_,end,visits in dates])
    assert after==0
    periods=ds['endpoint_window']
    rows=[]
    for w in (6,12,18,24):
        a=length[(periods==w)&np.isfinite(length)]
        v=np.quantile(a,[0.,.25,.5,.75,1.])
        rows.append(dict(window=w,assigned=int((periods==w).sum()),n_dated=len(a),minimum=v[0],q1=v[1],median=v[2],q3=v[3],maximum=v[4]))
    write('exact_followup',pd.DataFrame(rows))
    edges=np.r_[np.arange(0.,31.,2.),np.inf]
    hist,_=np.histogram(length[np.isfinite(length)],bins=edges)
    write('followup_histogram',pd.DataFrame(dict(left=edges[:-1],right=edges[1:],count=hist)))
    age=ds['static_features'][:,ds['feature_names']['static_features'].index('年龄')]
    tx=(ds['treatment_features']!=0).any(1)
    ti=[ds['feature_names']['treatment_features'].index(k) for k in MODALITIES.values()]
    dnames=ds['feature_names']['dynamic_features']
    ci=dnames.index('是否新发心脑血管疾病')
    ob=ds['dynamic_mask'][:,:,ci]>0
    positive=((ds['dynamic_features'][:,:,ci]>0)&ob).any(1)
    obs=ob.any(1)
    groups={'Overall':np.ones(444,dtype=bool),**{f'Recorded window {w}':periods==w for w in (6,12,18,24)},
            'Age <60':age<60,'Age >=60':age>=60,'Age unrecorded':~np.isfinite(age),
            **{k:tx[:,j] for k,j in zip(MODALITIES,ti)},'Combined cancer therapies':tx[:,ti].sum(1)>=2,
            'Recorded CVD flag positive':positive,'Recorded CVD flag observed nonpositive':obs&~positive,
            'Recorded CVD flag unrecorded':~obs,'Exact PET interval 3–27 months':(length>=3)&(length<=27),
            'No dated record on endpoint day':~same}
    sub=[]
    for label,mask in groups.items():
        r={name:pred[name][mask] for name in NAMES[:4]}
        stat, boot=performance(y[mask],fold[mask],r)
        stat['group']=label
        for name in NAMES[1:4]:
            a=boot['full']-boot[name]
            e=metric(y[mask],r['full'])[0]-metric(y[mask],r[name])[0]
            for j,m in enumerate(METRICS):
                l,h=np.quantile(a[:,j],[.025,.975])
                sub.append(dict(group=label,model=f'KG minus {name}',metric=m,n=int(mask.sum()),
                                estimate=e[j] if j<2 or mask.sum()>=10 else np.nan,ci_low=l,ci_high=h))
        sub.extend(stat.to_dict('records'))
    sub=pd.DataFrame(sub)
    sub.loc[sub.n<10,['estimate','ci_low','ci_high']]=np.nan
    write('TableVIII_subgroups',sub)
    counts=dict(patients=444,screened_denominator=None,recruitment_exclusions=None,known_pet_dates=int(np.isfinite(length).sum()),
      same_day_record_patients=int(same.sum()),after_endpoint_records=after,
      static_labs_after_baseline=sum(lab is not None and base is not None and lab>base for base,lab,_,_ in dates),
      static_labs_after_endpoint=sum(lab is not None and lab>end for _,lab,end,_ in dates),
      with_dated_history=sum(bool(v) for _,_,_,v in dates),flag_positive=int(positive.sum()),flag_unrecorded=int((~obs).sum()),
      flag_observed_nonpositive=int((obs&~positive).sum()),exact_3to27=int(groups['Exact PET interval 3–27 months'].sum()),
      baseline_age_unknown=int((~np.isfinite(age)).sum()))
    (TABLES/'cohort_audit.json').write_text(json.dumps(counts,indent=2))
    return counts


def icc(data):
    n,k=data.shape[-2:]
    row=data.mean(axis=-1,keepdims=True); col=data.mean(axis=-2,keepdims=True); mu=row.mean(axis=-2,keepdims=True)
    a=(k*np.square(row-mu).sum(axis=(-2,-1)))/(n-1)
    b=(n*np.square(col-mu).sum(axis=(-2,-1)))/(k-1)
    e=np.square(data-row-col+mu).sum(axis=(-2,-1))/((n-1)*(k-1))
    return (a-e)/(a+(k-1)*e+(k/n)*(b-e))


def rho(x):
    ranks=rankdata(x,axis=-2)
    ranks-=ranks.mean(axis=-2,keepdims=True)
    ranks/=np.sqrt(np.square(ranks).sum(axis=-2,keepdims=True)).clip(min=1e-20)
    pairs=[(i,j) for i in range(x.shape[-1]) for j in range(i)]
    return np.mean([(ranks[...,i]*ranks[...,j]).sum(axis=-1) for i,j in pairs],axis=0)


def stability(original,folds):
    alt=pd.concat([pd.read_csv(OUT/f'private_composition_{j}.csv') for j in range(10)])
    alt['heldout_fold']=folds[alt.patient_index.to_numpy()]
    assert ((alt.heldout_fold==alt.omit_a)|(alt.heldout_fold==alt.omit_b)).all()
    alt['other_fold']=np.where(alt.heldout_fold==alt.omit_a,alt.omit_b,alt.omit_a)
    assert len(alt)==444*4*3 and not alt.duplicated(['patient_index','other_fold','repeat']).any()
    alternative=alt.groupby(['heldout_fold','patient_index','other_fold'],as_index=False)[list(SCORES)].mean()
    rng=np.random.default_rng(20261109)
    rows=[]
    for design, frame, col, fcol in [('seed',original,'repeat','fold'),('training_composition',alternative,'other_fold','heldout_fold')]:
        for name in SCORES:
            vals=[]
            for j,g in frame.groupby(fcol):
                matrix=g.pivot(index='patient_index',columns=col,values=name).dropna().to_numpy()
                assert matrix.shape[1]==(3 if design=='seed' else 4)
                res=matrix[rng.integers(len(matrix),size=(5000,len(matrix)))]
                vals.append((j,len(matrix),matrix,res))
            for key,fun in [('ICC_absolute',icc),('mean_pairwise_Spearman',rho)]:
                effects=[];sampled=[]
                for j,n,matrix,res in vals:
                    v=fun(matrix);s=fun(res);l,h=np.quantile(s,[.025,.975]);effects.append(v);sampled.append(s)
                    rows.append(dict(design=design,score=name,measure=key,fold=str(j),n=n,estimate=v,ci_low=l,ci_high=h))
                l,h=np.quantile(np.median(np.stack(sampled),axis=0),[.025,.975])
                rows.append(dict(design=design,score=name,measure=key,fold='median',n=sum(n for _,n,_,_ in vals),
                                 estimate=np.median(effects),ci_low=l,ci_high=h))
    write('representation_stability',pd.DataFrame(rows))


def associations(ds,original,y):
    mean=original.groupby('patient_index')[list(SCORES)].mean().reindex(range(444))
    obs,_=observed_measurements()
    columns={'Endpoint TBR':y,'Delta TBR':y-ds['baseline_tbr_b'].reshape(-1)}
    ids=pd.Index(np.asarray(ds['patient_id']).astype(str))
    for name in ('CRP','NLR','IL6'):
        last=obs[obs.marker==name].sort_values('time').groupby('patient_id').value.last()
        columns[name]=last.reindex(ids).to_numpy()
    rows=[]
    rng=np.random.default_rng(20261110)
    for s in SCORES[:3]:
        for marker,yv in columns.items():
            mask=np.isfinite(yv);x=mean[s].to_numpy()[mask];z=yv[mask]
            ix=rng.integers(len(x),size=(5000,len(x)))
            data=np.stack([x[ix],z[ix]],axis=-1)
            lo,hi=np.quantile(rho(data),[.025,.975]);r,p=spearmanr(x,z)
            rows.append(dict(score=s,indicator=marker,n=len(x),estimate=r,ci_low=lo,ci_high=hi,p_raw=p))
    assoc=pd.DataFrame(rows);holm(assoc,'p_holm_15',np.ones(len(assoc),bool));write('TableIX_exploratory',assoc)


def plots_data(ds,original,y):
    x=original.groupby('patient_index')[list(SCORES)].mean().reindex(range(444))
    window=ds['endpoint_window']
    z=x.combined.to_numpy();q=np.quantile(z,[1/3,2/3]);tier=np.searchsorted(q,z,side='right')
    summary=[]
    for w in (6,12,18,24):
        idx=window==w
        stats={'window':w,'n':int(idx.sum()),'low':int((idx&(tier==0)).sum()),'middle':int((idx&(tier==1)).sum()),
               'high':int((idx&(tier==2)).sum()),'short_mean':x.short[idx].mean(),'delayed_mean':x.delayed[idx].mean()}
        for k,v in zip(('tbr_p05','tbr_q1','tbr_median','tbr_q3','tbr_p95'),np.quantile(y[idx],[.05,.25,.5,.75,.95])):
            stats[k]=v
        summary.append(stats)
    write('Figure3_population',pd.DataFrame(summary));(TABLES/'figure3_thresholds.json').write_text(json.dumps(q.tolist()))
    paths=pd.concat([pd.read_csv(OUT/f'private_paths_{j}.csv') for j in range(5)])
    cases=paths[paths.type=='case'].groupby(['modality','elapsed_months','endpoint'],as_index=False)[list(SCORES[:3])].mean()
    cases.to_csv(OUT/'private_anonymous_figure4_points.csv',index=False)
    phased=paths[paths.type=='phase'].groupby(['patient_index','phase']).combined.mean().unstack().reindex(columns=PHASES)
    assert not phased.isna().any().any()
    cm=KMeans(n_clusters=4,n_init=50,random_state=20261109).fit(phased.to_numpy())
    renumber=np.argsort(np.argsort(cm.cluster_centers_[:,-1]));assigned=renumber[cm.labels_]+1
    records=[];clusters=[]
    tr=(ds['treatment_features']!=0).any(1)
    ids=np.asarray(ds['patient_id']).astype(str)
    obs,_=observed_measurements(); crp=obs[obs.marker=='CRP'].sort_values('time').groupby('patient_id').value.last().reindex(ids).to_numpy()
    for j in range(1,5):
        sub=phased.iloc[assigned==j];idx=sub.index.to_numpy()
        if len(idx)>=10:
            for t,a in sub.items():
                lo,med,hi=np.quantile(a,[.25,.5,.75]);records.append(dict(cluster=j,phase=t,n=len(a),median=med,q1=lo,q3=hi))
        clusters.append(dict(cluster=j,n=len(idx),mean_delta_tbr=float(np.mean(y[idx]-ds['baseline_tbr_b'].reshape(-1)[idx])) if len(idx)>=10 else np.nan,
            crp_n=int(np.isfinite(crp[idx]).sum()),crp_median=np.nanmedian(crp[idx]) if np.isfinite(crp[idx]).sum()>=10 else np.nan,
            **{name:float(tr[idx,ds['feature_names']['treatment_features'].index(tx)].mean()) if len(idx)>=10 else np.nan for name,tx in MODALITIES.items()}))
    write('trajectory_cluster_curves',pd.DataFrame(records));write('trajectory_cluster_summary',pd.DataFrame(clusters))
    sens=pd.concat([pd.read_csv(OUT/f'private_sensitivity_{j}.csv') for j in range(5)])
    effects=sens.drop(columns=['patient_index','repeat']).groupby('window').mean()
    normalized=effects.div(effects.sum(1),axis=0)*100.
    write('Figure5_numeric_group_sensitivity',normalized.reset_index().melt(id_vars='window',var_name='group',value_name='percent'))


def main():
    TABLES.mkdir(exist_ok=True)
    ds,raw,names,_,_=run.ex.source()
    y,fold,pred,seeds=locked_predictions(ds)
    basic,_=performance(y,fold,{k:pred[k] for k in (*NAMES,*CLINICAL,*ABLS)})
    for name,model_set in [('TableV_main',NAMES),('TableVI_ablation',('full',*ABLS)),('TableVII_clinical',('full',*CLINICAL,'clinical_selected24'))]:
        write(name,basic[basic.model.isin(model_set)])
    write('primary_paired',pd.read_csv(run.ex.FINAL/'primary.csv'))
    write('ablation_paired',pd.read_csv(run.ex.FINAL/'auxiliary.csv'))
    controls=pd.concat([pd.read_csv(OUT/f'private_shuffled_{j}.csv') for j in range(5)]).sort_values('patient_index')
    assert controls.patient_index.tolist()==list(range(444));np.testing.assert_array_equal(controls.fold,fold)
    compared={'full':pred['full'],**{f'shuffled_{j}':controls[[f'shuffled_{j}']].to_numpy() for j in range(3)}}
    perf,boot=performance(y,fold,compared);write('shuffled_prior_performance',perf)
    pairs=contrasts(y,compared,boot,[(f'shuffled_{j}','full') for j in range(3)],draws=200000,seed=202611091)
    for m in METRICS:holm(pairs,'p_holm_3',pairs.metric.eq(m))
    write('shuffled_prior_paired',pairs)
    tmp=pd.read_csv(OUT/'private_temporal.csv')
    temp_pred={k:tmp[[k]].to_numpy() for k in NAMES[:4]}
    performance_temp,bt=performance(tmp.truth.to_numpy(),np.zeros(len(tmp),int),temp_pred)
    write('temporal_holdout',performance_temp)
    ct=contrasts(tmp.truth.to_numpy(),temp_pred,bt,[('full',k) for k in NAMES[1:4]],draws=200000,seed=202611092)
    holm(ct,'p_holm_6',ct.metric.isin(['MAE','RMSE']));write('temporal_holdout_paired',ct)
    windows_and_events(ds,y,fold,pred)
    original=pd.concat([pd.read_csv(OUT/f'private_scores_{j}.csv') for j in range(5)])
    assert len(original)==444*3 and not original.duplicated(['patient_index','repeat']).any()
    seeds['full']=original.pivot(index='patient_index',columns='repeat',values='prediction').to_numpy()
    write('per_seed_performance',pd.DataFrame([dict(model=k,repeat=r,**dict(zip(METRICS,metric(y,v[:,r:r+1])[0])))
          for k,v in seeds.items() for r in range(3)]))
    stability(original,fold)
    associations(ds,original,y)
    plots_data(ds,original,y)
    obs,_=observed_measurements()
    write('cardiovascular_outcome_feasibility',pd.DataFrame([
        dict(marker=marker,dated_patients=int(g.patient_id.nunique()),patients_with_repeat_dates=int((g.groupby('patient_id').time.nunique()>=2).sum()),
             measurements=len(g),status='No verified assay threshold or adjudicated event')
        for marker,g in obs[obs.marker.isin(['BNP','troponin'])].groupby('marker')]))
    # The data audit has no model-dependent scores. Write in this run directory.
    dictionaries.OUT=OUT
    (OUT/'supplement').mkdir(exist_ok=True);(OUT/'protocol').mkdir(exist_ok=True)
    data_audit(ds,raw,names)
    print('AGGREGATE_COMPLETE',len(list(TABLES.glob('*.csv'))),flush=True)


if __name__=='__main__': main()
