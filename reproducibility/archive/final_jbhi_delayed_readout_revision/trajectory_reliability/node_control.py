"""Clustering sensitivity without the endpoint-trained scalar projection."""

import hashlib
import json
from pathlib import Path

import analyse as a
import extract as ex
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score,silhouette_score
import torch


def states():
    torch.set_num_threads(1)
    ds,_,_,p,tx=ex.frozen.ex.source()
    dates=ex.calendar(ds)
    values={}
    for f in range(5):
        tr,va=ex.frozen.ex.partitions(ds,f)
        ids=np.sort(ex.archived(f).patient_index.unique())
        assert set(ids)<=set(va) and not np.intersect1d(ids,tr).size
        req,_,_=ex.build_requests(ds,dates,ids)
        b=ex.prefix_batches(ds,dates,req,ex.fit_preprocess(ds,tr),p.device)
        assert 'endpoint_tbr_y' not in b
        for s in range(3):
            ck=torch.load(ex.frozen.ex.OLD/f'outer_{f}/full_repeat{s}.pt',map_location='cpu',weights_only=False)
            np.testing.assert_array_equal(tr,ck['train_indices'])
            model=ex.frozen.model_for(ds,p,tx,{'train':b},ck,('lab',0.))
            # The node order is fixed by the input schema. The sum retains the
            # signed node coordinates and omits all target-fitted scalar weights.
            h=ex.frozen.arrays(model,b)[0].sum(1)
            for (i,_,view,point,_),v in zip(req,h):
                by_id=values.setdefault(view,{}).setdefault(i,{})
                assert (s,point) not in by_id
                by_id[s,point]=v
        print('NODE_REPLAY_COMPLETE',f,len(ids),flush=True)
    out={}
    for name,by_id in values.items():
        ids=np.array(sorted(by_id))
        points=sorted({p for _,p in by_id[ids[0]]})
        out[name]=(ids,np.stack([np.stack([np.stack([by_id[i][r,p] for p in points]) for r in range(3)]) for i in ids]))
    return out


def main():
    plan=dict(model='delayed_duration_mse_1.2__0.4',status='locked_before_node_control',
              inputs='Signed tanh(short) + tanh(delayed) vectors in the fixed 31-node basis, no fitted scalar projection.',
              scale='Use raw common tanh units and flatten across query times and nodes. Average the three frozen model seeds before clustering.',
              analysis='K-means K=2–5 on relative and preterminal queries, OOB Bootstrap and model-seed ARI as in the primary analysis. Compare fixed-time queries and same-K projected labels.',
              selection='Separate representation sensitivity. Apply the same internal and longitudinal thresholds. If a preterminal candidate passes both, compare its eligible clinical groups as exploratory.',
              sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (ex.OUT/'node_control_protocol.json').write_text(json.dumps(plan,indent=2))
    x=states()
    ids,nodes=x['relative']
    ai,old=a.archived_reference()
    np.testing.assert_array_equal(ai,ids)
    rng=np.random.default_rng(ex.SEED+5);draws=rng.integers(len(ids),size=(a.BOOT,len(ids)))
    rows=[];details=[];saved={}
    for view,phase in [('relative',4),('preterminal',3)]:
        raw=nodes[:,:,:phase]
        seed_vectors=raw.reshape(len(ids),3,-1)
        v=seed_vectors.mean(1)
        for k in a.KVALUES:
            y,_=a.partition(v,'kmeans',k)
            saved[view,k]=y
            sz=np.bincount(y,minlength=k)
            bs,per=a.bootstrap_stability(v,y,'kmeans',k,draws)
            _,seeds,_=a.label_agreement([a.partition(seed_vectors[:,r], 'kmeans',k)[0] for r in range(3)])
            projected_seed=20261109 if view=='relative' and k==4 else ex.SEED
            scalar,_=a.partition(old.mean(1)[:,:phase],'kmeans',k,projected_seed)
            pre,_=a.partition(nodes[:,:,:3].mean(1).reshape(len(ids),-1),'kmeans',k)
            fixed=[]
            for name in ('fixed_after_baseline','fixed_before_endpoint'):
                ix,z=x[name]
                if name=='fixed_before_endpoint':z=z[:,:,:3]
                w=z.mean(1).reshape(len(ix),-1)
                u,_=a.partition(w,'kmeans',k)
                fixed.append(adjusted_rand_score(y[pd.Index(ids).get_indexer(ix)],u))
            stable=bool(sz.min()>=10 and bs['bootstrap_valid_ari']>=a.BOOT//2 and bs['oob_ari_median']>=.70 and
                        bs['min_cluster_jaccard']>=.60 and seeds>=.65)
            ari_pre=adjusted_rand_score(y,pre)
            rows.append(dict(view=view,k=k,n=len(ids),sizes='/'.join(map(str,sz)),min_size=int(sz.min()),silhouette=silhouette_score(v,y),
                ari_to_scalar_projection=adjusted_rand_score(y,scalar),model_seed_ari_median=seeds,ari_without_endpoint=ari_pre,
                ari_fixed_days_after_baseline=fixed[0],ari_fixed_pre_endpoint=fixed[1],internal_stable=stable,
                longitudinal_gate=stable and ari_pre>=.5 and max(fixed)>=.5,**bs))
            details.extend(dict(view=view,k=k,**item) for item in per)
    f=pd.DataFrame(rows)
    a.save('node_control_stability',f);a.save('node_control_clusterwise',details)
    candidate=f[(f.view=='preterminal')&f.longitudinal_gate].sort_values('oob_ari_median',ascending=False)
    if len(candidate):
        k=int(candidate.iloc[0].k)
        audit=pd.concat([pd.read_csv(ex.OUT/f'private_opportunity_{i}.csv').assign(fold=i) for i in range(5)]).set_index('patient_index')
        clin=ex.clinical_inputs(ids).join(audit[['fold','active_days','followup_days']])
        clin['followup_months']=clin.followup_days/30.4375
        profiles,tests=a.cluster_profiles(clin,saved['preterminal',k],f'node_preterminal_K{k}')
        a.save('node_control_clinical_profiles',profiles);a.save('node_control_clinical_associations',tests)
    print('NODE_CONTROL_COMPLETE',int(f.internal_stable.sum()),int(f.longitudinal_gate.sum()),flush=True)


if __name__=='__main__':main()
