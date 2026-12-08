"""Characterize the internally reproducible node-vector split as a separate sensitivity."""

import hashlib
import json
from pathlib import Path

import analyse as a
import extract as ex
from node_control import states
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score


def main():
    summary=pd.read_csv(ex.OUT/'node_control_stability.csv')
    candidate=summary[(summary.view=='relative')&summary.longitudinal_gate]
    assert len(candidate)==1
    k=int(candidate.iloc[0].k)
    (ex.OUT/'node_characterization_protocol.json').write_text(json.dumps(dict(
        selection='All relative node-vector solutions passing the outcome-blind reliability rule; one eligible solution.',k=k,
        description='RMS magnitude of signed fused node state per phase, median and IQR within groups. The RMS is display-only.',
        observations='Refit on >=4 active days, >=2 active days by 75%, and shorter/longer actual follow-up. Compare with K-means of phase-level active record counts alone.',
        clinical='Same adjusted comparisons as the scalar partition. As a separate sensitivity, also adjust log1p(active observation days) except when active days is the outcome.',
        sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
    series=states()
    ids,nodes=series['relative']
    vectors=nodes.mean(1)
    x=vectors.reshape(len(ids),-1)
    y,_=a.partition(x,'kmeans',k)
    np.testing.assert_array_equal(np.bincount(y),[int(v) for v in candidate.iloc[0].sizes.split('/')])
    audit=pd.concat([pd.read_csv(ex.OUT/f'private_opportunity_{i}.csv').assign(fold=i) for i in range(5)]).set_index('patient_index').loc[ids]
    clin=ex.clinical_inputs(ids).join(audit[['fold','active_days','followup_days']])
    clin['followup_months']=clin.followup_days/30.4375
    profiles,assoc=a.cluster_profiles(clin,y,f'node_relative_K{k}')
    _,adjusted=a.cluster_profiles(clin,y,f'node_relative_K{k}_observation_adjusted',adjust_observation=True)
    a.save('node_control_clinical_profiles',profiles)
    a.save('node_control_clinical_associations',pd.concat([assoc,adjusted],ignore_index=True))
    q=[]
    magnitude=np.sqrt((vectors**2).mean(-1))
    for i in range(k):
        n=int((y==i).sum())
        for j,phase in enumerate(ex.PHASES):
            l,m,h=np.quantile(magnitude[y==i,j],[.25,.5,.75])
            q.append(dict(cluster=i+1,n=n,phase=phase,q1=l,median=m,q3=h))
    a.save('node_magnitude_curves',q)
    p=pd.concat([pd.read_csv(ex.OUT/f'private_replay_{i}.csv') for i in range(5)])
    idx,counts=a.get_tensor(p,'relative','active_records')
    np.testing.assert_array_equal(ids,idx)
    counts=np.log1p(counts[:,0,:]);counts=(counts-counts.mean(0))/counts.std(0).clip(min=.001)
    counter,_=a.partition(counts,'kmeans',k)
    r=[dict(sensitivity='record_count_vectors_only',n=len(y),ari_vs_node_partition=adjusted_rand_score(y,counter),
            sizes='/'.join(map(str,np.bincount(counter,minlength=k))))]
    masks={'at_least_four_active_days':audit.active_days>=4,
           'at_least_two_active_days_by_75pct':audit.active_days-audit.new_active_days_after75>=2,
           'followup_at_most_12_months':clin.followup_months<=12,'followup_over_12_months':clin.followup_months>12}
    for name,mask in masks.items():
        keep=mask.to_numpy()
        z,_=a.partition(x[keep],'kmeans',k)
        r.append(dict(sensitivity=name,n=int(keep.sum()),ari_vs_node_partition=adjusted_rand_score(y[keep],z),
                      sizes='/'.join(map(str,np.bincount(z,minlength=k)))))
    a.save('node_observation_sensitivity',r)
    print('NODE_CHARACTERIZATION_COMPLETE',k,len(assoc),len(adjusted),flush=True)


if __name__=='__main__':main()
