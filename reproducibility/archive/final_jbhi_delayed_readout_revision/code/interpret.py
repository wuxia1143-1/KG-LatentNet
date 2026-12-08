"""Strictly held-out scalar states, dated prefixes and input-group sensitivity."""

import argparse
from datetime import datetime, timedelta
import hashlib

import refit as run
import numpy as np
import pandas as pd
import torch

from jbhi_data import laboratory_columns
from data_dictionary_and_sensitivity import category
from src.data.preprocessing import fit_preprocess
from dual_clock_data import batches, compact

MODALITIES = {'Chemotherapy':'化疗','Radiotherapy':'放疗','Immunotherapy':'免疫治疗','Targeted therapy':'靶向治疗'}
PHASES = (.25,.5,.75,1.)


def day(s):
    return datetime.fromisoformat(s).date()


def calendar(ds):
    records,dates = run.source_records()
    return [(day(dates[p]['baseline_pet_date']) if dates[p].get('baseline_pet_date') else None,
             day(dates[p]['baseline_lab_date']) if dates[p].get('baseline_lab_date') else None,
             day(ds['endpoint_time'][i]), [day(t) for t in records[p]['eligible_visit_times']])
            for i,p in enumerate(ds['patient_id'])]


def representative(ds, dates):
    treatment = ds['feature_names']['treatment_features']
    cols = [treatment.index(label) for label in MODALITIES.values()]
    counts = (ds['treatment_features'][:,:,cols] != 0).sum(1)
    active = (ds['dynamic_mask'] > 0).any(2) | (ds['treatment_features'] != 0).any(2)
    number = np.array([len(set(t for k,t in enumerate(visits) if b and b <= t <= end and active[i,k]))
                       for i,(b,_,end,visits) in enumerate(dates)])
    cases = {}
    for j, label in enumerate(MODALITIES):
        eligible = np.flatnonzero((counts.argmax(1)==j)&(counts[:,j]>0)&
                   ((counts==counts.max(1,keepdims=True)).sum(1)==1)&(number>=3))
        target = np.median(number[eligible])
        order = sorted(eligible, key=lambda i:(abs(number[i]-target),hashlib.sha256(f'figure4:{i}'.encode()).digest()))
        if order:
            cases[order[0]] = label
    return cases, number


def queries(ds, date_rows, val, cases, number):
    out = []
    for i in val:
        base,_,end,visits = date_rows[i]
        if not base or not end>base:
            continue
        if number[i] >= 2:
            for phase in PHASES:
                t=base+timedelta(days=round((end-base).days*phase))
                out.append((i,t,'phase',phase,''))
        if i in cases:
            for t in sorted({end,*[t for t in visits if base<=t<=end]}):
                out.append((i,t,'case',np.nan,cases[i]))
    return out


def prefix_batches(ds, dates, requests, prep, device):
    fields=('static_features','dynamic_features','dynamic_mask','treatment_features','forecast_allowed','delta_time','time_to_endpoint',
            'baseline_tbr_b','endpoint_tbr_y','endpoint_window')
    idx=np.asarray([r[0] for r in requests])
    q = {k:ds[k][idx].copy() for k in fields}
    q['patient_id']=[ds['patient_id'][i] for i in idx]
    q['endpoint_time']=[r[1].isoformat() for r in requests]
    labs = laboratory_columns(ds)
    for k,(i,cutoff,_,_,_) in enumerate(requests):
        base,lab,end,visits=dates[i]
        assert base <= cutoff <= end and visits==sorted(visits)
        # Dated visit queries are after the records dated that day; no later day is used.
        n = sum(v<=cutoff for v in visits)
        for key in ('dynamic_features','dynamic_mask','treatment_features','forecast_allowed'):
            q[key][k,n:]=0.
        if lab is None or lab>cutoff:
            q['static_features'][k,labs]=np.nan
        valid=np.flatnonzero((q['dynamic_mask'][k]>0).any(1)|(q['treatment_features'][k]!=0).any(1))
        q['delta_time'][k]=0.
        q['time_to_endpoint'][k]=0.
        if len(valid):
            assert all(visits[v]<=cutoff for v in valid)
            for a,b in zip(valid,valid[1:]):
                q['delta_time'][k,b]=(visits[b]-visits[a]).days/30.4375
            q['time_to_endpoint'][k]=(cutoff-visits[valid[-1]]).days/30.4375
    data = compact(batches(q,prep,np.arange(len(idx)),device))
    data.pop('endpoint_tbr_y')
    data['clinical_offset']=torch.zeros(len(idx),device=device)
    return data


def sensitivity(model, original, beta, groups):
    reference = run.scores(model,original,beta)['combined']
    result = {}
    for label, indices in groups.items():
        b = dict(original)
        if label == 'Baseline TBR':
            b['baseline_tbr_b']=torch.full_like(b['baseline_tbr_b'],indices)
        elif label == 'Longitudinal clinical':
            for name in ('dynamic_features','dynamic_mask'):
                b[name]=torch.zeros_like(b[name])
        elif label == 'Treatment events':
            b['treatment_features']=torch.zeros_like(b['treatment_features'])
        else:
            b['static_features']=b['static_features'].clone()
            b['static_features'][:,indices]=0.
        result[label]=np.abs(run.scores(model,b,beta)['combined']-reference)
    return result


def worker(fold):
    torch.set_num_threads(1)
    ds,_,_,p,tx=run.ex.source()
    train,val=run.ex.partitions(ds,fold)
    prep=fit_preprocess(ds,train)
    endpoint=compact(batches(ds,prep,val,p.device))
    endpoint.pop('endpoint_tbr_y')
    endpoint['clinical_offset']=torch.zeros(len(val),device=p.device)
    dates=calendar(ds)
    cases,n=representative(ds,dates)
    request=queries(ds,dates,val,cases,n)
    pack=prefix_batches(ds,dates,request,prep,p.device)
    imaging=[i for i,v in enumerate(ds['feature_names']['static_features']) if category(v)=='Baseline imaging']
    labs=laboratory_columns(ds)
    groups={'Baseline TBR':float(np.nanmean(ds['baseline_tbr_b'][train])), 'Other baseline imaging':imaging,
            'Static clinical context':[j for j in range(ds['static_features'].shape[1]) if j not in labs+imaging],
            'Static lab panel':labs,'Longitudinal clinical':None,'Treatment events':None}
    assert not set(labs)&set(imaging)
    paths, outcomes = [], []
    for repeat,beta in enumerate(np.load(run.OUT/f'private_projection_{fold}.npy')):
        ck=torch.load(run.ex.OLD/f'outer_{fold}/full_repeat{repeat}.pt',map_location='cpu',weights_only=False)
        model=run.model_for(ds,p,tx,{'train':endpoint},ck,('lab',0.))
        state=run.scores(model,pack,beta)
        r=pd.DataFrame(request,columns=['patient_index','query_day','type','phase','modality'])
        r['elapsed_months']=[(t-dates[i][0]).days/30.4375 for i,t,*_ in request]
        r['endpoint']=[t==dates[i][2] for i,t,*_ in request]
        for key in ('short','delayed','combined'):
            r[key]=state[key]
        paths.append(r.assign(repeat=repeat))
        values=sensitivity(model,endpoint,beta,groups)
        outcomes.append(pd.DataFrame(dict(patient_index=val, repeat=repeat, window=ds['endpoint_window'][val], **values)))
    pd.concat(paths).to_csv(run.OUT/f'private_paths_{fold}.csv',index=False)
    pd.concat(outcomes).to_csv(run.OUT/f'private_sensitivity_{fold}.csv',index=False)
    print('INTERPRET_COMPLETE',fold,len(request),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fold',type=int,choices=range(5));worker(p.parse_args().fold)
