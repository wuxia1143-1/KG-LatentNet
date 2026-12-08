"""Frozen OOF sensitivity to exact PET intervals; patient data stay on server."""
from pathlib import Path
import sys, json, hashlib
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'final_jbhi_delayed_readout_revision/code'))
import summarize as summary
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.stats import norm, chi2
from analyse_prediction_statistics import metric, bootstrap, contrasts, holm, METRICS
OUT=ROOT/'results/reviewer_exact_time_20261111'
MODELS=('full','random_forest','xgboost','clinical_selected24')

def save(name,rows):
    pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)

def hc3(x,y):
    assert np.linalg.matrix_rank(x)==x.shape[1]
    inv=np.linalg.inv(x.T@x);beta=inv@x.T@y
    leverage=np.einsum('ij,jk,ik->i',x,inv,x)
    weighted=x*((y-x@beta)/(1-leverage))[:,None]
    return beta,inv@weighted.T@weighted@inv

def basis(t,lo,hi):
    knots=np.r_[[lo]*4,[9,15,21],[hi]*4]
    return BSpline(knots,np.eye(len(knots)-4),3)(t)[:,1:]

def main():
    OUT.mkdir(exist_ok=True,mode=0o700)
    plan=dict(model='delayed_duration_mse_1.2__0.4',retraining=False,
        interval='(endpoint PET date - baseline PET date).days / 30.4375; unknown dates excluded only from dated analyses',
        bins='[3,10), [10,16), [16,22), [22,28) months; non-overlapping completed-month interpretation; separate exact inclusive 3–27 sensitivity',
        estimates='Original OOF predictions, three-seed ensemble; no new prediction fitting. Same patients for each model.',
        inference='20000 patient bootstrap stratified by original outer fold; 200000 paired patient swaps. Holm across six MAE/RMSE contrasts per subset. Across all four exact bins, additionally Holm across 24 contrasts.',
        continuous='Diagnostic regressions of absolute OOF error or paired absolute-error difference on exact months, baseline TBR, and fold. Linear slope per 6 months and fixed cubic B-spline (knots 9,15,21; bounds 3,27), HC3 intervals and robust Wald tests. Holm over ten time tests in each dated subset. Not a model refit or causal analysis.',
        sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'protocol.json').write_text(json.dumps(plan,indent=2))
    ds,_,_,_,_=summary.run.ex.source()
    y,fold,allpred,_=summary.locked_predictions(ds)
    pred={k:allpred[k] for k in MODELS}
    dates=summary.calendar(ds)
    months=np.array([(end-base).days/30.4375 if base else np.nan for base,_,end,_ in dates])
    recorded=np.asarray(ds['endpoint_window'])
    dated=np.isfinite(months)
    exact=np.full(len(y),-1)
    for w,lo,hi in [(6,3,10),(12,10,16),(18,16,22),(24,22,28)]:
        exact[(months>=lo)&(months<hi)]=w
    dist=[]
    for label,mask in [('All dated',dated),*[(f'Recorded {w}',dated&(recorded==w)) for w in (6,12,18,24)]]:
        v=months[mask];q=np.quantile(v,[0,.05,.25,.5,.75,.95,1])
        dist.append(dict(group=label,n=len(v),minimum=q[0],p05=q[1],q1=q[2],median=q[3],q3=q[4],p95=q[5],maximum=q[6],mean=v.mean(),sd=v.std(ddof=1)))
    save('actual_time_distribution',dist)
    cross=pd.crosstab(pd.Series(recorded,name='recorded'),pd.Series(exact,name='exact_bin')).reset_index()
    save('assignment_crosstab',cross)
    bins=np.r_[np.arange(0,31),np.inf];h,_=np.histogram(months[dated],bins)
    save('followup_histogram',dict(left=bins[:-1],right=bins[1:],n=h))
    groups={'Original 444':np.ones(len(y),bool),'All dated':dated,
            'Exact 3–27 inclusive':dated&(months>=3)&(months<=27),
            'Exact 3–<28':exact>0,
            **{f'Exact bin {w}':exact==w for w in (6,12,18,24)}}
    perf=[];paired=[]
    for group,mask in groups.items():
        pp={k:v[mask] for k,v in pred.items()};yy=y[mask];ff=fold[mask]
        bb=bootstrap(yy,pp,ff,draws=20000,seed=202611111)
        for name,v in pp.items():
            value=metric(yy,v)[0];ci=np.quantile(bb[name],[.025,.975],axis=0)
            perf.extend(dict(group=group,n=len(yy),model=name,metric=m,estimate=value[j],ci_low=ci[0,j],ci_high=ci[1,j]) for j,m in enumerate(METRICS))
        cc=contrasts(yy,pp,bb,[('full',k) for k in MODELS[1:]],draws=200000,seed=202611112)
        cc['group']=group
        holm(cc,'p_holm_6',cc.metric.isin(['MAE','RMSE']))
        cc['estimand']='KG minus comparator; metrics of frozen three-seed ensemble'
        paired.append(cc)
        print('EXACT_SUBSET_COMPLETE',group,len(yy),flush=True)
    save('performance',perf)
    cc=pd.concat(paired,ignore_index=True)
    holm(cc,'p_holm_24_bins',cc.group.str.startswith('Exact bin')&cc.metric.isin(['MAE','RMSE']))
    save('paired_comparisons',cc)
    diagnostics=[];curves=[]
    base=ds['baseline_tbr_b'].reshape(-1)
    abs_error={k:np.abs(v[:,0]-y) for k,v in pred.items()}
    abs_error['KG_minus_clinical_absolute_error']=abs_error['full']-abs_error['clinical_selected24']
    for group,mask in [('All dated',dated),('Exact 3–27 inclusive',groups['Exact 3–27 inclusive'])]:
        t=months[mask];b=base[mask];f=fold[mask]
        nuisance=np.column_stack([np.ones(len(t)),b,*[(f==j).astype(float) for j in np.unique(f)[1:]]])
        # Fixed knot locations, with the same clinically reported 3–27 domain.
        # In all-dated analysis knots remain fixed and bounds extend to observed dates.
        bounds=(min(3.,t.min()),max(27.,t.max()))
        spline=basis(t,*bounds)
        for outcome,values in abs_error.items():
            z=values[mask]
            coef,cov=hc3(np.column_stack([nuisance,t/6]),z)
            se=np.sqrt(cov[-1,-1]);ci=coef[-1]+np.array([-1,1])*norm.ppf(.975)*se
            diagnostics.append(dict(group=group,outcome=outcome,test='linear_per_6_months',n=len(t),estimate=coef[-1],ci_low=ci[0],ci_high=ci[1],p_raw=2*norm.sf(abs(coef[-1]/se))))
            design=np.column_stack([nuisance,spline])
            beta,cov=hc3(design,z);count=spline.shape[1]
            statistic=beta[-count:]@np.linalg.solve(cov[-count:,-count:],beta[-count:])
            diagnostics.append(dict(group=group,outcome=outcome,test='spline_joint_time',n=len(t),p_raw=float(chi2.sf(statistic,count)),df=count))
            if group=='Exact 3–27 inclusive':
                grid=np.linspace(3,27,97)
                sp=basis(grid,3.,27.)
                # Marginal standardization over empirical baseline and fold distribution.
                dx=np.column_stack([np.tile(nuisance.mean(0),(len(grid),1)),sp])
                fitted=dx@beta;se=np.sqrt(np.einsum('ij,jk,ik->i',dx,cov,dx))
                curves.extend(dict(outcome=outcome,month=tt,estimate=v,ci_low=v-1.959964*s,ci_high=v+1.959964*s) for tt,v,s in zip(grid,fitted,se))
    dd=pd.DataFrame(diagnostics)
    for group in dd.group.unique():holm(dd,'p_holm_10',dd.group==group)
    save('continuous_time_diagnostics',dd);save('continuous_time_curves',curves)
    manifest=dict(patients=len(y),known_dates=int(dated.sum()),missing_dates=int((~dated).sum()),
        exact_3to27=int(groups['Exact 3–27 inclusive'].sum()),exact_3to28=int((exact>0).sum()),
        below_3=int((months<3).sum()),over_27=int((months>27).sum()),over_or_equal_28=int((months>=28).sum()),
        reassigned_within_exact_bins=int(((exact>0)&(exact!=recorded)).sum()),
        same_assignment_dated=int(((exact==recorded)&dated).sum()),
        frozen_prediction_checks='Truth and outer fold identities checked by locked_predictions; ensemble results reused unchanged.')
    (OUT/'audit.json').write_text(json.dumps(manifest,indent=2))
    print('EXACT_TIME_COMPLETE',json.dumps(manifest),flush=True)

if __name__=='__main__':main()
