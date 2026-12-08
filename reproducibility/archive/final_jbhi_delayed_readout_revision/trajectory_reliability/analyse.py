"""Outcome-blind trajectory partition checks and conditional clinical associations."""

from itertools import combinations
import hashlib
import json
from pathlib import Path

import extract as ex
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

OUT=ex.OUT
SEED=ex.SEED
ALGORITHMS=('kmeans','ward','kmedoids')
KVALUES=(2,3,4,5)
BOOT=200
CLIN_BOOT=10000
MARKERS=('CRP','NLR','IL6')
CONTINUOUS=('baseline_TBR','delta_TBR','age','BMI','followup_months','active_days',*MARKERS)
THERAPY=('chemotherapy','radiotherapy','immunotherapy','targeted_therapy','surgery','combined_therapy')


def save(name,rows):
    pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)


def kmedoids(x,k,seed,restarts):
    d=cdist(x,x)
    rng=np.random.default_rng(seed)
    best=None
    for _ in range(restarts):
        med=[rng.integers(len(x))]
        while len(med)<k:
            w=d[:,med].min(1)**2
            if not w.sum()>0.:
                raise ValueError('Insufficient distinct vectors for medoids')
            med.append(rng.choice(len(x),p=w/w.sum()))
        med=np.asarray(med)
        for _ in range(100):
            label=d[:,med].argmin(1)
            new=med.copy()
            for j in range(k):
                ids=np.flatnonzero(label==j)
                new[j]=ids[np.argmin(d[np.ix_(ids,ids)].sum(0))]
            if np.array_equal(new,med):break
            med=new
        label=d[:,med].argmin(1)
        loss=float(d[np.arange(len(x)),med[label]].sum())
        if best is None or loss<best[0]:best=(loss,label,x[med])
    return best[1:]


def partition(x,algorithm,k,seed=SEED,boot=False):
    if algorithm=='kmeans':
        m=KMeans(n_clusters=k,n_init=10 if boot else 50,random_state=seed).fit(x)
        y,c=m.labels_,m.cluster_centers_
    elif algorithm=='ward':
        y=AgglomerativeClustering(n_clusters=k,linkage='ward').fit_predict(x)
        c=np.stack([x[y==j].mean(0) for j in range(k)])
    else:
        y,c=kmedoids(x,k,seed,3 if boot else 12)
    assert len(np.unique(y))==k
    order=np.argsort(c[:,-1],kind='stable')
    mapping=np.argsort(order)
    return mapping[y],c[order]


def percentiles(x):
    return np.quantile(x,[.025,.5,.975]).tolist() if len(x) else [np.nan]*3


def bootstrap_stability(x,ref,algorithm,k,draws):
    aris=[];jaccards=[[] for _ in range(k)]
    for b,i in enumerate(draws):
        oob=np.setdiff1d(np.arange(len(x)),np.unique(i))
        try:
            _,c=partition(x[i],algorithm,k,SEED+500+b,boot=True)
        except (AssertionError,ValueError):
            continue
        pred=cdist(x[oob],c).argmin(1)
        truth=ref[oob]
        if len(np.unique(truth))>1:aris.append(adjusted_rand_score(truth,pred))
        for j in range(k):
            a=truth==j
            if a.sum()<2:continue
            best=max(np.count_nonzero(a & (pred==l))/np.count_nonzero(a | (pred==l)) for l in range(k))
            jaccards[j].append(best)
    lo,med,hi=percentiles(aris)
    rows=[dict(cluster=j+1,n=int((ref==j).sum()),valid_oob=len(a),
               **dict(zip(('jaccard_low','jaccard_median','jaccard_high'),percentiles(a))))
          for j,a in enumerate(jaccards)]
    weakest=min(r['jaccard_median'] for r in rows) if all(r['valid_oob']>=BOOT//2 for r in rows) else np.nan
    return dict(bootstrap_valid_ari=len(aris),oob_ari_low=lo,oob_ari_median=med,oob_ari_high=hi,
                min_cluster_jaccard=weakest),rows


def label_agreement(labels):
    values=[adjusted_rand_score(a,b) for a,b in combinations(labels,2)]
    return float(np.min(values)),float(np.median(values)),float(np.max(values))


def get_tensor(table,view,col='combined'):
    f=table[table.view==view]
    p=f.pivot(index='patient_index',columns=['repeat','point'],values=col).sort_index(axis=1)
    assert not p.isna().any().any() and len(p.columns.levels[0])==3
    return p.index.to_numpy(),p.to_numpy().reshape(len(p),3,-1)


def archived_reference():
    p=pd.concat([ex.archived(f) for f in range(5)],ignore_index=True)
    p=p.rename(columns={'phase':'point'}).assign(view='relative')
    return get_tensor(p,'relative')


def read_inputs():
    p=pd.concat([pd.read_csv(OUT/f'private_replay_{f}.csv') for f in range(5)],ignore_index=True)
    ids,x=get_tensor(p,'relative')
    ai,old=archived_reference()
    np.testing.assert_array_equal(ids,ai)
    np.testing.assert_allclose(x,old,atol=2e-6,rtol=0.)
    assert len(ids)==388
    audit=pd.concat([pd.read_csv(OUT/f'private_opportunity_{f}.csv').assign(fold=f) for f in range(5)]).set_index('patient_index').loc[ids]
    assert audit.index.is_unique
    # Preserve exact historical floating-point inputs when reproducing the old partition.
    relative=old.mean(1)
    rs,sc=get_tensor(p,'strict_endpoint')
    np.testing.assert_array_equal(rs,ids)
    av,after=get_tensor(p,'fixed_after_baseline')
    ev,before=get_tensor(p,'fixed_before_endpoint')
    lookup=pd.Index(ids)
    qc={view:get_tensor(p,view,'active_records')[1][:,0,:] for view in ('relative','fixed_after_baseline','fixed_before_endpoint')}
    views=dict(relative=(ids,relative),preterminal=(ids,relative[:,:3]),
               strict_end=(ids,np.column_stack([relative[:,:3],sc.mean(1)[:,0]])),
               fixed_after=(av,after.mean(1)),fixed_before=(ev,before.mean(1)))
    assert np.min(lookup.get_indexer(av))>=0 and np.min(lookup.get_indexer(ev))>=0
    return ids,old,audit,views,qc


def sensitivities(x,ids,audit,views,baseline_view,algorithm,k,label):
    rel=views['relative'][1]
    limit=np.quantile(x,[.01,.99],axis=0)
    n=np.arange(len(ids))
    datasets={
        'end_only':(n,rel[:,-1:]),
        'without_endpoint':(n,rel[:,:3]),
        'strict_endpoint_day':(n,views['strict_end'][1]),
        'fixed_after_baseline':(pd.Index(ids).get_indexer(views['fixed_after'][0]),views['fixed_after'][1]),
        'fixed_before_endpoint':(pd.Index(ids).get_indexer(views['fixed_before'][0]),views['fixed_before'][1]),
        'fixed_before_without_endpoint':(pd.Index(ids).get_indexer(views['fixed_before'][0]),views['fixed_before'][1][:,:3]),
        'winsorized_01_99':(n,np.clip(x,*limit)),
        'patient_mean_centered':(n,x-x.mean(1,keepdims=True)),
    }
    for key,mask in [('at_least_four_active_days',audit.active_days>=4),
                     ('at_least_two_active_days_by_75pct',audit.active_days-audit.new_active_days_after75>=2),
                     ('followup_at_most_12_months',audit.followup_days<=12*30.4375),
                     ('followup_over_12_months',audit.followup_days>12*30.4375)]:
        ix=np.flatnonzero(mask.to_numpy())
        datasets[key]=(ix,x[ix])
    rows=[]
    for name,(ix,f) in datasets.items():
        if name=='without_endpoint' and baseline_view=='preterminal':continue
        ref=label[ix]
        fit,_=partition(f,algorithm,k)
        original_sub,_=partition(x[ix],algorithm,k)
        same_n_ari=adjusted_rand_score(ref,fit)
        rows.append(dict(view=baseline_view,algorithm=algorithm,k=k,sensitivity=name,n=len(ix),
            ari_vs_reference=same_n_ari,ari_vs_refit_on_same_patients=adjusted_rand_score(original_sub,fit),
            retained_reference_clusters=len(np.unique(ref)),new_cluster_sizes='/'.join(map(str,np.bincount(fit,minlength=k))),
            silhouette=silhouette_score(f,fit)))
    return rows


def grid(ids,seeds,audit,views):
    rng=np.random.default_rng(SEED+5)
    draws=rng.integers(len(ids),size=(BOOT,len(ids)))
    summaries=[]; per_cluster=[]; perturbations=[]; partitions={}
    for view in ('relative','preterminal'):
        x=views[view][1]
        seed_x=seeds[:,:,:x.shape[1]]
        for alg in ALGORITHMS:
            for k in KVALUES:
                y,_=partition(x,alg,k,20261109 if view=='relative' and alg=='kmeans' and k==4 else SEED)
                partitions[(view,alg,k)]=y
                count=np.bincount(y,minlength=k)
                rep=[partition(seed_x[:,s,:],alg,k)[0] for s in range(3)]
                minseed,medseed,maxseed=label_agreement(rep)
                if alg=='ward':starts=[np.nan]*3
                else:starts=label_agreement([partition(x,alg,k,SEED+r)[0] for r in range(6)])
                bs,details=bootstrap_stability(x,y,alg,k,draws)
                sens=sensitivities(x,ids,audit,views,view,alg,k,y)
                v={r['sensitivity']:r['ari_vs_reference'] for r in sens}
                internal=bool(count.min()>=10 and bs['bootstrap_valid_ari']>=BOOT//2 and bs['oob_ari_median']>=.70 and
                              bs['min_cluster_jaccard']>=.60 and medseed>=.65)
                terminal_free=bool(view=='preterminal' or v['without_endpoint']>=.50)
                actual_clock=max(v['fixed_after_baseline'],v['fixed_before_without_endpoint'])>=.50
                summary=dict(view=view,algorithm=alg,k=k,n=len(x),sizes='/'.join(map(str,count)),min_size=int(count.min()),
                     silhouette=silhouette_score(x,y),model_seed_ari_min=minseed,model_seed_ari_median=medseed,model_seed_ari_max=maxseed,
                     cluster_init_ari_min=starts[0],cluster_init_ari_median=starts[1],cluster_init_ari_max=starts[2],**bs,
                     internal_stable=internal,terminal_free_replication=terminal_free,absolute_time_replication=actual_clock,
                     longitudinal_gate=internal and terminal_free and actual_clock)
                summaries.append(summary)
                per_cluster.extend(dict(view=view,algorithm=alg,k=k,**r) for r in details)
                perturbations.extend(sens)
                print('GRID',view,alg,k,summary['sizes'],round(summary['silhouette'],4),internal,flush=True)
    return pd.DataFrame(summaries),per_cluster,perturbations,partitions


def trajectory_audit(x,strict,audit,y,qc):
    increments=np.diff(x,axis=1)
    last=increments[:,-1]; last_abs=np.abs(last)
    center=np.median(last); mad=np.median(np.abs(last-center)); threshold=6*1.4826*mad
    outlier=np.abs(last-center)>threshold
    same=audit[['has_endpoint_day_dynamic','has_endpoint_day_treatment','has_endpoint_day_static']].any(axis=1).to_numpy()
    change=np.abs(x[:,-1]-strict[:,-1])
    assert np.max(change[~same])<2e-6
    meta=dict(n=len(x),archival_replay_max_abs=max(json.loads((OUT/f'replay_fold_{j}.json').read_text())['max_abs_archival_difference'] for j in range(5)),
        n_calendar120=len(qc['fixed_after_baseline']),n_calendar90_pre_end=len(qc['fixed_before_endpoint']),
        no_active_records_at_relative_queries=(qc['relative']==0).sum(0).tolist(),
        endpoint_day_any_inputs=int(same.sum()),end_change_after_censoring_gt_1e_6=int((change>1e-6).sum()),
        median_terminal_abs_change=float(np.median(last_abs)),p90_terminal_abs_change=float(np.quantile(last_abs,.9)),
        median_strict_end_abs_difference_among_same_day=float(np.median(change[same])),
        endpoint_share_of_between_patient_variance=float(x[:,-1].var()/x.var(0).sum()),
        endpoint_share_of_absolute_step_changes=float(last_abs.sum()/np.abs(increments).sum()),
        terminal_jump_outlier_mad_threshold=float(threshold),terminal_jump_outlier_n=int(outlier.sum()))
    rows=[]
    for j in range(4):
        m=y==j;n=int(m.sum())
        row=dict(cluster=j+1,n=n)
        if n>=10:
            row.update(median_active_days=float(audit.active_days[m].median()),median_followup_days=float(audit.followup_days[m].median()),
                 endpoint_day_input_n=int(same[m].sum()),new_active_after75_n=int((audit.new_active_days_after75[m]>0).sum()),
                 median_new_active_after75=float(audit.new_active_days_after75[m].median()),terminal_jump_outlier_n=int(outlier[m].sum()),
                 median_terminal_score_change=float(np.median(last[m])),median_terminal_score_change_after_censoring=float(np.median((strict[:,-1]-x[:,2])[m])))
        rows.append(row)
    return meta,rows


def holm(p):
    p=np.asarray(p,dtype=float);o=p.argsort(kind='stable');a=np.empty_like(p)
    a[o]=np.minimum(1.,np.maximum.accumulate(p[o]*np.arange(len(p),0,-1)))
    return a


def clustered_bootstrap(x,y,blocks,seed):
    assert np.linalg.matrix_rank(x)==x.shape[1]
    point=np.linalg.lstsq(x,y,rcond=None)[0][1]
    rng=np.random.default_rng(seed)
    out=[]
    for _ in range(CLIN_BOOT//250):
        i=np.concatenate([rng.choice(g,size=(250,len(g)),replace=True) for g in blocks],axis=1)
        design=x[i]
        full=np.linalg.matrix_rank(design)==x.shape[1]
        if full.any():
            coef=(np.linalg.pinv(design[full])@y[i][full,:,None])[:,1,0]
            out.extend(coef.tolist())
    if len(out)<.95*CLIN_BOOT:return None
    d=np.asarray(out);lo,hi=np.quantile(d,[.025,.975]);p=(1+np.count_nonzero(np.abs(d-point)>=np.abs(point)))/(1+len(d))
    return dict(estimate=point,ci_low=lo,ci_high=hi,p_raw=p,valid_bootstrap=len(d))


def cluster_profiles(clin, labels, partition_name, adjust_observation=False):
    clin=clin.assign(cluster=labels+1)
    rows=[]; tests=[]
    outcomes={k:'continuous' for k in CONTINUOUS}
    outcomes.update({k:'proportion' for k in THERAPY})
    for k in ('sex_code','stage_code'):
        if k not in clin:continue
        observed=clin[k].dropna()
        if k=='sex_code' and len(observed.unique())==2:
            high=float(observed.max());name=f'sex_code_{high:g}'
            clin[name]=np.where(clin[k].notna(),(clin[k]==high).astype(float),np.nan)
            outcomes[name]='proportion'
        elif k=='stage_code' and set(observed.unique())<=set(range(1,5)) and observed.nunique()>=2:
            clin['stage_III_or_IV']=np.where(clin[k].notna(),(clin[k]>=3).astype(float),np.nan)
            outcomes['stage_III_or_IV']='proportion'
        else:outcomes[k]='coverage_only'
    largest=int(clin.cluster.value_counts().idxmax())
    for j,g in clin.groupby('cluster'):
        for outcome,kind in outcomes.items():
            a=g[outcome].dropna();n=len(g)
            row=dict(partition=partition_name,cluster=j,variable=outcome,n_cluster=n,n_observed=len(a) if n>=10 else np.nan,
                     coverage=len(a)/n if n>=10 else np.nan,summary_type=kind)
            descriptive_minimum=10 if outcome in MARKERS else 5
            if n>=10 and len(a)>=descriptive_minimum and len(a)>=.50*n:
                if kind=='continuous':
                    q1,med,q3=a.quantile([.25,.5,.75]);row.update(median=med,q1=q1,q3=q3,mean=a.mean())
                if kind=='proportion':row.update(proportion=a.mean())
            rows.append(row)
        if j==largest:continue
        pair=clin[clin.cluster.isin([j,largest])]
        for outcome,kind in outcomes.items():
            y=pair[outcome]; ok=y.notna() & pair.baseline_TBR.notna() & pair.followup_months.notna()
            g2=pair.loc[ok]
            labels2=g2.cluster.to_numpy()==j
            a,b=int(labels2.sum()),int((~labels2).sum())
            nref=int((pair.cluster==largest).sum())
            r=dict(partition=partition_name,cluster=j,reference=largest,variable=outcome,n_cluster=n,n_reference=nref,
                   n_observed_cluster=a if n>=10 else np.nan,n_observed_reference=b,status='estimated')
            status=None
            if n<10:status='cluster_under_10'
            elif kind=='coverage_only':status='unverified_categorical_codes'
            elif min(a,b)<10 or a/n<.50 or b/nref<.50:status='insufficient_coverage'
            elif kind=='proportion' and min(y[ok].sum(),len(g2)-y[ok].sum())<5:status='sparse_binary_outcome'
            if status:
                tests.append(dict(r,status=status));continue
            values=g2[outcome].to_numpy(dtype=float)
            effect='adjusted_difference'
            if outcome in MARKERS:
                assert np.min(values)>=0.
                values=np.log1p(values);effect='adjusted_log1p_difference'
            elif kind=='proportion':values=100*values;effect='adjusted_percentage_point_difference'
            cov=[]
            if outcome!='baseline_TBR':cov.append(g2.baseline_TBR.to_numpy())
            if outcome!='followup_months':cov.append(np.log1p(g2.followup_months.to_numpy()))
            if adjust_observation and outcome!='active_days':cov.append(np.log1p(g2.active_days.to_numpy()))
            fold=g2.fold.to_numpy()
            fixed=[(fold==f).astype(float) for f in np.unique(fold)[1:]]
            x=np.column_stack([np.ones(len(g2)),labels2,*cov,*fixed])
            blocks=[np.flatnonzero((fold==f)&(labels2==v)) for f in np.unique(fold) for v in (0,1)]
            blocks=[block for block in blocks if len(block)]
            est=clustered_bootstrap(x,values,blocks,SEED+len(tests)) if np.linalg.matrix_rank(x)==x.shape[1] else None
            if est is None:tests.append(dict(r,status='rank_deficient_design'));continue
            tests.append(dict(r,effect=effect,**est))
    a=pd.DataFrame(tests)
    if 'p_raw' in a:
        eligible=a.status=='estimated';a.loc[eligible,'p_holm']=holm(a.loc[eligible,'p_raw'])
    return rows,a


def curves(partitions):
    result=[]
    for name,(x,y,phase) in partitions.items():
        for j in np.unique(y):
            vals=x[y==j];n=len(vals)
            for c,p in enumerate(phase):
                q=np.quantile(vals[:,c],[.25,.5,.75]) if n>=10 else [np.nan]*3
                result.append(dict(partition=name,cluster=int(j+1),n=n,phase=p,q1=q[0],median=q[1],q3=q[2]))
    return result


def main():
    (OUT/'analysis_source_sha256.txt').write_text(hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    ids,seeds,audit,views,qc=read_inputs()
    grid_stats,per_cluster,sens,parts=grid(ids,seeds,audit,views)
    grid_stats.to_csv(OUT/'cluster_stability_grid.csv',index=False)
    save('clusterwise_bootstrap',per_cluster)
    save('trajectory_sensitivity',sens)
    original=parts[('relative','kmeans',4)]
    np.testing.assert_array_equal(np.bincount(original),[1,368,9,10])
    meta,jumps=trajectory_audit(views['relative'][1],views['strict_end'][1],audit,original,qc)
    ranking=grid_stats[(grid_stats.view=='preterminal')&grid_stats.internal_stable].sort_values(
          ['longitudinal_gate','oob_ari_median','min_cluster_jaccard','silhouette'],ascending=False)
    candidate=None
    if len(ranking):
        r=ranking.iloc[0]
        candidate=(r['view'],r['algorithm'],int(r.k))
    selected={'historical_kmeans4':(views['relative'][1],original,ex.PHASES)}
    if candidate is not None:
        selected['preterminal_stable_candidate']=(views['preterminal'][1],parts[candidate],ex.PHASES[:3])
    clin=ex.clinical_inputs(ids).join(audit[['fold','active_days','followup_days']])
    clin['followup_months']=clin.followup_days/30.4375
    clinical=[];assoc=[]
    for name,(_,y,_) in selected.items():
        a,b=cluster_profiles(clin,y,name);clinical.extend(a);assoc.append(b)
    save('endpoint_audit_by_cluster',jumps)
    save('cluster_clinical_profiles',clinical);save('trajectory_plot_aggregates',curves(selected))
    pd.concat(assoc,ignore_index=True).to_csv(OUT/'clinical_associations.csv',index=False)
    enc={}
    for v in ('sex_code','stage_code'):
        if v in clin:enc[v]={str(k):int(n) for k,n in clin[v].value_counts().items()}
    meta.update(preterminal_candidate=candidate,internal_gate_passing=int(grid_stats.internal_stable.sum()),
                longitudinal_gate_passing=int(grid_stats.longitudinal_gate.sum()),clinical_codes=enc)
    (OUT/'audit.json').write_text(json.dumps(meta,indent=2))
    print('COMPLETE',meta,flush=True)


if __name__=='__main__':main()
