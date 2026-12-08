"""Fixed-model444patient OOF assessment; current sources, nested baselines.

This assessment retains the failed development module screen. It does not
claim independent confirmation after extensive earlier adaptive development.
"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import argparse,json,pickle,subprocess,sys,time,hashlib
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from run_dual_clock_nested import RF,XGB,CLINICAL,tree,selector
from confirmed_source_corrections_v2 import load_shared_confirmed_exact_v2
from sparse_shrink_model import canonical_priors
from run_experiment import aligned_treatment_prior,metric
from src.data.preprocessing import fit_preprocess
from dual_clock_data import batches
from train_robust_head import features,predict,get_head,fitted_head,install
from robust_head_references import fit_references
from conditional_kernel_head import fit_kernel_head,predict_kernel_head
from paired_patient_statistics import analyze,METRICS,metrics
import kg_physiology_centered as neural

ROOT=Path('/root/KG_LatentNet_Project_444');OUT=ROOT/'results/confirmed6_fixed_oof_20261102'
MAIN='kg_physiology_centered';PRIMARY=['random_forest','xgboost','clinical_selected20']
ABLA=['no_short','no_delayed','no_knowledge','single_path','no_gate'];SECONDARY=['clinical_kernel_reference']
CFG=dict(hidden=16,latent=8,rank=2,reliability_prior=True,tau_short=1.,tau_long=12.,aux_kind='none',trajectory_readout='contrast')
LIBRARIES={
 'random_forest':[dict(c,kind='forest') for c in RF],
 'xgboost':[dict(c,kind='xgboost') for c in XGB],
 'clinical_selected20':[dict(c,id=f'{m}:{c["id"]}',kind='forest',feature_mode=m) for m in CLINICAL for c in RF]+
   [dict(id='ols_tbr',kind='ols')]+[dict(id=f'ridge_clinical_{a}',kind='ridge',alpha=a,feature_mode='strong_clinical_laboratory_baseline') for a in [1.,10.,100.]]+
   [dict(id='nonlinear_tbr',kind='kernel')]
}
assert len(LIBRARIES['clinical_selected20'])==20
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
PATHS=['run_confirmed6_oof.py','CONFIRMED6_FIXED_OOF_PROTOCOL.md','paired_patient_statistics.py','test_paired_patient_statistics.py',
 'confirmed_source_corrections_v2.py','confirmed_source_corrections.py','quantitative_exact_data.py','kg_physiology_centered.py',
 'kg_scalar_graph.py','kg_cumulative_delay.py','train_future_query.py','train_robust_head.py','robust_relative_head.py','robust_head_references.py',
 'conditional_kernel_head.py','run_dual_clock_nested.py','sparse_shrink_model.py']


def partitions(ds,outer):
    lookup={str(p):i for i,p in enumerate(ds['patient_id'])}
    split=json.loads((ROOT/f'data/splits/fold_{outer}.json').read_text())
    test=np.array([lookup[str(p)] for p in split['test_patient_ids']]);dev=np.array([i for i in range(444) if i not in set(test)])
    assert len(set(dev)&set(test))==0 and len(dev)+len(test)==444
    return dev,test


def fit_baseline(cfg,ds,raw,names,tr,query,seed,smoke=False):
    y=ds['endpoint_tbr_y'].reshape(-1);b=ds['baseline_tbr_b'].reshape(-1);start=time.perf_counter()
    if cfg['kind']=='kernel':
        model,_=fit_kernel_head(b[tr,None],b[tr],y[tr]);p=predict_kernel_head(model,b[query,None],b[query])
        artifact=dict(kind='kernel',model=model);parameters=len(tr)+2
    elif cfg['kind']=='ols':
        coef=np.linalg.lstsq(np.column_stack([np.ones(len(tr)),b[tr]]),y[tr],rcond=None)[0]
        p=np.column_stack([np.ones(len(query)),b[query]])@coef;artifact=dict(kind='ols',coefficients=coef);parameters=2
    else:
        cols=selector()(names,cfg['feature_mode']) if 'feature_mode' in cfg else list(range(raw.shape[1]))
        assert len(cols)>0
        if cfg['kind']=='ridge':estimator=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),Ridge(alpha=cfg['alpha']))
        else:
            estimator=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),tree('xgboost' if cfg['kind']=='xgboost' else 'random_forest',cfg,seed))
            if smoke:estimator[-1].set_params(n_estimators=8)
        estimator.fit(raw[tr][:,cols],y[tr]);p=estimator.predict(raw[query][:,cols])
        artifact=dict(kind=cfg['kind'],model=estimator,columns=cols)
        parameters=len(cols)+1 if cfg['kind']=='ridge' else float('nan')
    assert np.isfinite(p).all()
    return p,artifact,dict(fit_sec=time.perf_counter()-start,stored_coefficients=parameters,config=cfg['id'])


def priors(ds):
    knowledge=pickle.load((ROOT/'data/processed/knowledge_prior.pkl').open('rb'))
    _,rows=aligned_treatment_prior(ds,knowledge)
    p,tx,report=canonical_priors(ds['feature_names']['dynamic_features'],[r['input_feature'] for r in rows],knowledge)
    return torch.tensor(p,dtype=torch.float32,device='cuda'),tx,report


def smoke():
    torch.set_num_threads(1);ds,raw,names,_=load_shared_confirmed_exact_v2(ROOT);dev,test=partitions(ds,0)
    tr,va=dev[:24],dev[24:32]
    for cfg in [LIBRARIES['random_forest'][0],LIBRARIES['xgboost'][0],LIBRARIES['clinical_selected20'][0]]+LIBRARIES['clinical_selected20'][-5:]:
        pp,_,_=fit_baseline(cfg,ds,raw,names,tr,va,20261102,smoke=True);assert len(pp)==8
    p,tx,_=priors(ds);prep=fit_preprocess(ds,tr);train=batches(ds,prep,tr,p.device);val=batches(ds,prep,va,p.device)
    model,_=neural.fit(CFG,ds,train,None,p,tx,20261102,epochs=1)
    for _ in range(6):predict(model,val)
    pp=predict(model,val);unlabeled={k:v for k,v in val.items() if k!='endpoint_tbr_y'}
    np.testing.assert_array_equal(pp,predict(model,unlabeled));assert sum(q.numel() for q in model.parameters())==10593
    seen=[]
    for outer in range(5):seen.extend(partitions(ds,outer)[1].tolist())
    assert len(seen)==len(set(seen))==444
    saved=torch.load(ROOT/'results/minimal_physiology_centered_20261101/contrast_budget20_inner0/checkpoint.pt',weights_only=False,map_location='cpu')
    for key,value in CFG.items():assert saved['cfg'][key]==value
    pre=dict(status='passed',fixed_candidate_exact=True,baseline_runtime=True,folds_partition444=True,
        source_sha256={n:sha(ROOT/'paper_revision'/n) for n in PATHS})
    (ROOT/'paper_revision/confirmed6_oof_preflight.json').write_text(json.dumps(pre,indent=2));print('CONFIRMED6_OOF_PREFLIGHT_PASSED',flush=True)


def verify():
    protocol=json.loads((OUT/'locked_protocol.json').read_text())
    for n,h in protocol['source_sha256'].items():assert sha(ROOT/'paper_revision'/n)==h,'Changed frozen source:'+n
    for n,h in protocol['data_sha256'].items():assert sha(ROOT/n)==h,'Changed frozen data:'+n
    return protocol


def worker(outer):
    torch.set_num_threads(1);verify();ds,raw,names,metadata=load_shared_confirmed_exact_v2(ROOT)
    dev,test=partitions(ds,outer);y=ds['endpoint_tbr_y'].reshape(-1);d=OUT/f'outer_{outer}';d.mkdir(exist_ok=False);(d/'checkpoints').mkdir()
    rows=[];cv=StratifiedKFold(3,shuffle=True,random_state=20261101+outer)
    for inner,(a,b) in enumerate(cv.split(dev,ds['endpoint_window'][dev])):
        tr,va=dev[a],dev[b];low,high=np.quantile(y[tr],[.005,.995]);current=[]
        for group,configs in LIBRARIES.items():
            for cfg in configs:
                pp,_,info=fit_baseline(cfg,ds,raw,names,tr,va,20261101+1000*outer+inner)
                current.append(dict(outer=outer,inner=inner,group=group,candidate=cfg['id'],**metric(y[va],np.clip(pp,low,high)),**info))
        goals=(min(r['mae'] for r in current),min(r['rmse'] for r in current))
        for row in current:row['selection_score']=max(row['mae']/goals[0],row['rmse']/goals[1])
        rows.extend(current);pd.DataFrame(rows).to_csv(d/'baseline_inner_results.csv',index=False)
        print('BASELINE_INNER_COMPLETE',outer,inner,'outer metrics sealed',flush=True)
    choices={}
    for group,configs in LIBRARIES.items():
        frame=pd.DataFrame([r for r in rows if r['group']==group])
        chosen=frame.groupby('candidate',sort=False).selection_score.mean().sort_values(kind='stable').index[0]
        choices[group]=next(c for c in configs if c['id']==chosen)
    (d/'selected_baselines.json').write_text(json.dumps(choices,indent=2))
    teacher,_,reference_records=fit_references(ds,raw,dev,None,20261101+90000+100*outer+99)
    pd.DataFrame(reference_records).to_csv(d/'reference_records.csv',index=False)
    prior,tx,prior_report=priors(ds);prep=fit_preprocess(ds,dev);train,test_batch=[batches(ds,prep,i,prior.device) for i in [dev,test]]
    low,high=np.quantile(y[dev],[.005,.995]);predictions=[];records=[]
    clinical,_=fit_kernel_head(ds['baseline_tbr_b'][dev],ds['baseline_tbr_b'][dev],y[dev])
    cp=predict_kernel_head(clinical,ds['baseline_tbr_b'][test],ds['baseline_tbr_b'][test])
    def save(name,repeat,raw_prediction,info):
        pp=np.clip(raw_prediction,low,high)
        predictions.extend(dict(model=name,repeat=repeat,fold=outer,patient_id=str(ds['patient_id'][i]),
            endpoint_window=int(ds['endpoint_window'][i]),y_true=float(y[i]),y_pred=float(v),raw_y_pred=float(w)) for i,v,w in zip(test,pp,raw_prediction))
        records.append(dict(model=name,repeat=repeat,fold=outer,n_train=len(dev),n_test=len(test),**info))
        pd.DataFrame(predictions).to_csv(d/'patient_oof_predictions.csv',index=False);pd.DataFrame(records).to_csv(d/'training_records.csv',index=False)
    for group,cfg in choices.items():
        cached=None
        for repeat in range(3):
            if cached is None or cfg['kind'] in ['forest','xgboost']:
                cached=fit_baseline(cfg,ds,raw,names,dev,test,20261101+1000*outer+10000*repeat)
                actual_fit=True
            else:actual_fit=False
            pp,artifact,info=cached;joblib.dump(artifact,d/f'checkpoints/{group}_{repeat}.joblib')
            save(group,repeat,pp,dict(info,actual_new_fit=actual_fit,fit_sec=info['fit_sec'] if actual_fit else 0.))
    for repeat in range(3):save('clinical_kernel_reference',repeat,cp,dict(actual_new_fit=repeat==0,fit_sec=0.,stored_coefficients=len(dev)+2))
    for mode in ['full']+ABLA:
        name=MAIN if mode=='full' else mode
        for repeat in range(3):
            model,info=neural.fit(CFG,ds,train,None,prior,tx,20261101+1000*outer+10000*repeat,epochs=20,mode=mode)
            start=time.perf_counter();head,head_info=fitted_head(features(model.core,train),ds['baseline_tbr_b'][dev],y[dev],teacher,get_head(model.core),.04,1.)
            assert head_info['valid'],head_info;install(model.core,head)
            population,_=fit_kernel_head(ds['baseline_tbr_b'][dev],ds['baseline_tbr_b'][dev],predict(model,train))
            pop=predict_kernel_head(population,ds['baseline_tbr_b'][test],ds['baseline_tbr_b'][test])
            pp=cp+.5*(predict(model,test_batch)-pop)
            torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.core.state_dict().items()},cfg=CFG,mode=mode,repeat=repeat,
                input_version='confirmed6_20261102'),d/f'checkpoints/{mode}_{repeat}.pt')
            with (d/f'checkpoints/{mode}_{repeat}_calibration.pkl').open('wb') as file:pickle.dump(dict(preprocessing=prep,clinical=clinical,population=population),file)
            save(name,repeat,pp,dict(info,readout_calibration_sec=time.perf_counter()-start,head_valid=True,actual_new_fit=True))
            print('KG_FINAL_COMPLETE',outer,mode,repeat,'outer metrics sealed',flush=True);del model;torch.cuda.empty_cache()
    assert len(records)==30
    (d/'complete.json').write_text(json.dumps(dict(status='complete',outer=outer,neural_fits=18,baseline_inner_fits=len(rows),
        input_metadata=metadata,prior_report=prior_report),indent=2))


def summarize():
    verify();frames=[];records=[]
    for outer in range(5):
        d=OUT/f'outer_{outer}';assert json.loads((d/'complete.json').read_text())['status']=='complete'
        frames.append(pd.read_csv(d/'patient_oof_predictions.csv',dtype={'patient_id':str},float_precision='round_trip'))
        records.append(pd.read_csv(d/'training_records.csv'))
    data=pd.concat(frames,ignore_index=True);assert not data.duplicated(['model','repeat','patient_id']).any()
    reference=data[(data.model==MAIN)&(data['repeat']==0)].sort_values('patient_id');assert len(reference)==444
    names=[MAIN]+PRIMARY+ABLA+SECONDARY;y=reference.y_true.to_numpy();folds=reference.fold.to_numpy();p=[];seed_rows=[]
    for name in names:
        values=[]
        for repeat in range(3):
            block=data[(data.model==name)&(data['repeat']==repeat)].sort_values('patient_id')
            np.testing.assert_array_equal(block.patient_id,reference.patient_id);np.testing.assert_array_equal(block.fold,folds)
            np.testing.assert_array_equal(block.y_true,y);values.append(block.y_pred.to_numpy())
            seed_rows.append(dict(model=name,repeat=repeat,**dict(zip(METRICS,metrics(y,values[-1])))))
        p.append(np.mean(values,axis=0))
    summary,paired,diagnostic=analyze(y,np.stack(p),folds,names,PRIMARY,ABLA)
    def supported(frame,column):
        return bool(all((r.ci_low>0 if r.metric=='r2' else r.ci_high<0) and getattr(r,column)<.05 for r in frame.itertuples()))
    by=summary.set_index('model');main=by.loc[MAIN]
    def beats(name):
        row=by.loc[name];return bool(main.mae<row.mae and main.rmse<row.rmse and main.r2>row.r2)
    mask=paired.comparator.isin(PRIMARY)&paired.metric.isin(['mae','rmse'])
    goal=dict(all_three_points_beat_primary=all(beats(n) for n in PRIMARY),also_beats_fixed_nonlinear_clinical=beats(SECONDARY[0]),
        all_six_primary_error_tests_supported=supported(paired[mask],'p_holm_primary_errors6'),
        all_fifteen_ablation_tests_supported=supported(paired[paired.comparator.isin(ABLA)],'p_holm_family'),
        exploratory_after_adaptive_development=True,prior_development_module_screen_failed=True,independent_confirmation=False)
    for name,frame in [('patient_oof_predictions_all.csv',data),('training_records.csv',pd.concat(records,ignore_index=True)),
        ('performance_summary.csv',summary),('paired_comparisons.csv',paired),('paired_gain_diagnostics.csv',diagnostic),('seed_metrics.csv',pd.DataFrame(seed_rows))]:frame.to_csv(OUT/name,index=False)
    for table,models in [('V',[MAIN]+PRIMARY+SECONDARY),('VI',[MAIN]+ABLA)]:by.loc[models].to_csv(OUT/f'Table{table}_numeric.csv')
    (OUT/'goal_evidence.json').write_text(json.dumps(goal,indent=2))
    (OUT/'analysis_provenance.json').write_text(json.dumps(dict(patients=444,seeds=3,prediction_mean_before_metrics=True,
        bootstrap=20000,permutations=100000,bootstrap_stratified_by_outer_fold=True,patient_level_not_seed_level=True,
        independent_confirmation=False,earlier_model_selection_uncertainty_not_in_CI=True,all_unfavorable_arms_preserved=True),indent=2))
    (OUT/'complete.json').write_text(json.dumps(dict(status='complete',goal_evidence=goal),indent=2))
    print(summary[['model','mae','rmse','r2']].to_string(index=False));print('GOAL_EVIDENCE',json.dumps(goal))


def coordinate():
    processes=[]
    for outer in range(5):
        log=(OUT/f'outer_{outer}.log').open('w')
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--outer',str(outer)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT);processes.append((p,log))
    while any(p.poll() is None for p,_ in processes):
        if any(p.poll() not in [None,0] for p,_ in processes):
            for p,_ in processes:
                if p.poll() is None:p.terminate()
            raise RuntimeError('Outer worker failed; preserve outputs and logs')
        (OUT/'progress.json').write_text(json.dumps(dict(completed_outer=sum(p.poll()==0 for p,_ in processes),total_outer=5)));time.sleep(5)
    for p,log in processes:log.close();assert p.returncode==0
    summarize()


def launch():
    pre=json.loads((ROOT/'paper_revision/confirmed6_oof_preflight.json').read_text());assert pre['status']=='passed'
    for n,h in pre['source_sha256'].items():assert sha(ROOT/'paper_revision'/n)==h
    OUT.mkdir(exist_ok=False)
    files=['data/processed/dataset_latest444.pkl','data/processed/quantitative_exact_patch_latest444.npz','data/processed/dataset_latest444_patient_provenance.json',
           'data/processed/knowledge_prior.pkl']+[f'data/splits/fold_{i}.json' for i in range(5)]
    protocol=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),client_date='2026-11-02',patients=444,seeds=3,folds=5,
        cfg=CFG,epochs=20,head_rho=.04,head_alpha=1.,calibration_transport=.5,clinical_candidates=20,baseline_libraries=LIBRARIES,
        neural_fits=90,prior_development_module_screen_failed=True,independent_confirmation=False,
        purpose='Fixed-procedure corrected-input OOF assessment; no further model/hyperparameter selection using test metrics',
        source_sha256=pre['source_sha256'],data_sha256={n:sha(ROOT/n) for n in files})
    (OUT/'locked_protocol.json').write_text(json.dumps(protocol,indent=2))
    with (OUT/'driver.log').open('w') as log:
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--coordinate'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (OUT/'launch.json').write_text(json.dumps(dict(pid=p.pid)));print('CONFIRMED6_FIXED_OOF_LAUNCHED',p.pid)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--smoke',action='store_true');a.add_argument('--launch',action='store_true');a.add_argument('--coordinate',action='store_true');a.add_argument('--summarize',action='store_true');a.add_argument('--outer',type=int,default=0);args=a.parse_args()
    if args.smoke:smoke()
    elif args.launch:launch()
    elif args.coordinate:coordinate()
    elif args.summarize:summarize()
    else:worker(args.outer)
