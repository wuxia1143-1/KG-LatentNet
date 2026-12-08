"""Paired OOF inference for all predeclared fixed-support weight draws."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'final_jbhi_delayed_readout_revision/code'))
import summarize as summary
import numpy as np
import pandas as pd
from analyse_prediction_statistics import metric,bootstrap,contrasts,holm,METRICS
OUT=ROOT/'results/reviewer_prior_weight_shuffle_20261111'

def main():
    for fold in range(5):assert (OUT/f'fold_{fold}/complete.json').exists()
    ds,_,_,_,_=summary.run.ex.source()
    y,fold,pred,_=summary.locked_predictions(ds)
    values={'clinical_prior':pred['full']}
    raw=pd.concat([pd.read_csv(OUT/f'fold_{f}/private_predictions.csv') for f in range(5)])
    assert len(raw)==444*3 and not raw.duplicated(['draw','patient_index']).any()
    for draw in range(3):
        frame=raw[raw.draw==draw].set_index('patient_index').loc[np.arange(444)]
        np.testing.assert_allclose(frame.truth,y,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(frame.fold,fold)
        values[f'weight_shuffle_{draw}']=frame.prediction.to_numpy()[:,None]
    bb=bootstrap(y,values,fold,draws=20000,seed=202611113)
    perf=[]
    for name,v in values.items():
        point=metric(y,v)[0];ci=np.quantile(bb[name],[.025,.975],axis=0)
        perf.extend(dict(model=name,n=444,metric=m,estimate=point[j],ci_low=ci[0,j],ci_high=ci[1,j]) for j,m in enumerate(METRICS))
    pd.DataFrame(perf).to_csv(OUT/'performance.csv',index=False)
    cc=contrasts(y,values,bb,[(f'weight_shuffle_{d}','clinical_prior') for d in range(3)],draws=200000,seed=202611114)
    cc['estimand']='Shuffle minus clinical prior; frozen three-seed ensemble; positive MAE/RMSE favors clinical prior'
    holm(cc,'p_holm_6',cc.metric.isin(['MAE','RMSE']))
    for metric_ in ['MAE','RMSE']:holm(cc,'p_holm_3',cc.metric==metric_)
    cc.to_csv(OUT/'paired_comparisons.csv',index=False)
    rows=[]
    for name,v in values.items():
        for f in range(5):
            mask=fold==f;point=metric(y[mask],v[mask])[0]
            rows.extend(dict(model=name,fold=f,n=int(mask.sum()),metric=m,estimate=point[j]) for j,m in enumerate(METRICS))
    pd.DataFrame(rows).to_csv(OUT/'fold_performance.csv',index=False)
    audit=dict(status='complete',patient_count=444,draws=3,folds=5,seeds_per_draw=3,training_fits=45,
               original_model_retrained=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               design='same support, exact signed weight histogram, zero diagonal, training budgets, fold and model seeds; no control-result tuning',
               limitations='Conditional patient inference for three chosen graph draws. Does not integrate graph-randomization sampling or historical model-selection uncertainty. Topology preserved by design.')
    (OUT/'complete.json').write_text(json.dumps(audit,indent=2))
    print('WEIGHT_SHUFFLE_STATISTICS_COMPLETE',flush=True)

if __name__=='__main__':main()
