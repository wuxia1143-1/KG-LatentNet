"""Same-host one-thread CPU costs plus fixed-recipe learning and holdouts."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,pickle,time,platform,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch,joblib
import frozen_runtime as runtime
from analyse_prediction_statistics import metric,bootstrap
from run_mae_primary_oof import extended_baseline
from robust_head_references import fit_references
from conditional_kernel_head import predict_kernel_head
from mae_clinical_calibration import predict as predict_clinical
from dual_clock_data import batches,compact
from src.data.preprocessing import fit_preprocess

OUT=runtime.OUT

def classical_predict(artifact,ds,raw,indices):
    b=ds['baseline_tbr_b'].reshape(-1)[indices];kind=artifact['kind']
    if kind=='mae_kernel':return predict_clinical(artifact['head'],b,predict_kernel_head(artifact['population'],b[:,None],b))
    if kind=='kernel':return predict_kernel_head(artifact['model'],b[:,None],b)
    if kind=='ols':return np.column_stack([np.ones(len(b)),b])@artifact['coefficients']
    if kind=='median':return artifact['model'].predict(b[:,None])
    return artifact['model'].predict(raw[indices][:,artifact['columns']])

def timed(call,repeats=31):
    for k in range(5):call()
    seconds=[]
    for k in range(repeats):
        tick=time.perf_counter();call();seconds.append(time.perf_counter()-tick)
    return dict(inference_median_ms=1000*np.median(seconds),inference_p95_ms=1000*np.quantile(seconds,.95),timing_repetitions=repeats,warmups=5)

def cpu_benchmark():
    torch.set_num_threads(1);ds,raw,names,_=runtime.load_shared_data(runtime.ROOT);prior,tx,_=runtime.priors(ds);prior=prior.cpu();lock=runtime.frozen();rows=[];architecture=[];directory=OUT/'reproducibility/private_cpu_benchmark';directory.mkdir(exist_ok=True)
    for outer in range(5):
        dev,test=runtime.partitions(ds,outer);seed=20261030+outer;cfg=lock['fold_recipes'][outer]['cfg'];epochs=lock['fold_recipes'][outer]['epochs']
        tick=time.perf_counter();prep=fit_preprocess(ds,dev);train=batches(ds,prep,dev,'cpu');preprocess_sec=time.perf_counter()-tick
        model,info=runtime.neural.fit(cfg,ds,train,None,prior,tx,seed,epochs=epochs);reference_sec=0.;head_sec=0.
        if cfg['head_candidate']!='original':
            refstart=time.perf_counter();teacher,_,rr=fit_references(ds,raw,dev,None,20261101+90000+100*outer+99);reference_sec=time.perf_counter()-refstart
            model.core,h=runtime.fit_frozen(model.core,train,teacher,cfg['head_rho'],cfg['head_alpha']);head_sec=h['fit_sec']
        total=preprocess_sec+info['fit_sec']+reference_sec+head_sec
        core=model.core;deploymentparams=sum(p.numel() for p in core.parameters());trainable=sum(p.numel() for p in core.parameters() if p.requires_grad);buffers=sum(b.numel() for b in core.buffers());path=directory/f'kg_outer{outer}.pt';torch.save(core.state_dict(),path)
        architecture.append(dict(fold=outer,hidden=cfg['hidden'],latent=cfg['latent'],training_parameters_including_aux=info['parameters'],deployment_module_parameters=deploymentparams,
            deployment_gradient_trainable_parameters=trainable,fitted_head_coefficients=info['fitted_head_coefficients'],deployment_buffer_elements=buffers,serialized_state_bytes=path.stat().st_size,
            includes_unused_legacy_readout_parameters=True,notes='counts deployed core module; auxiliary removed, head coefficients are buffers; serialized module still retains legacy unused readout heads'))
        with torch.no_grad():
            for size in [1,8,len(test)]:
                indices=test[:size]
                def kg_call():return core(compact(batches(ds,prep,indices,'cpu')))['y_pred'].detach().numpy()
                timing=timed(kg_call)
                rows.append(dict(model='full',fold=outer,seed=seed,hardware='same host CPU, one thread',training_seconds=total,preprocess_sec=preprocess_sec,encoder_sec=info['fit_sec'],reference_sec=reference_sec,head_sec=head_sec,
                    inference_patients=size,**timing,n_train=len(dev),epochs=epochs,cost_scope='fixed full-development fit including preprocessing, JIT, references and head; no historical search'))
        settings=json.loads((OUT/'protocol/classical_frozen_settings.json').read_text())[outer]['settings']
        for name in ['random_forest','xgboost','clinical_selected24']:
            tick=time.perf_counter();p,artifact,ci=extended_baseline(settings[name],ds,raw,names,dev,test,seed);training=time.perf_counter()-tick;path=directory/f'{name}_outer{outer}.joblib';joblib.dump(artifact,path)
            np.testing.assert_allclose(classical_predict(artifact,ds,raw,test),p,rtol=1e-6,atol=1e-7)
            architecture.append(dict(fold=outer,model=name,serialized_state_bytes=path.stat().st_size,configuration=json.dumps(settings[name]),notes='tree/clinical structures not comparable to neural parameter count'))
            for size in [1,8,len(test)]:
                indices=test[:size];timing=timed(lambda:classical_predict(artifact,ds,raw,indices));rows.append(dict(model=name,fold=outer,seed=seed,hardware='same host CPU, one thread',training_seconds=training,
                    inference_patients=size,**timing,n_train=len(dev),cost_scope='fixed full-development fit, includes imputer and clinical internal fitting; no historical outer development search'))
        pd.DataFrame(rows).to_csv(OUT/'supplement/same_cpu_cost_all_folds.csv',index=False);pd.DataFrame(architecture).fillna({'model':'full'}).to_csv(OUT/'supplement/model_size_all_folds.csv',index=False)
        print('CPU_BENCHMARK_FOLD_COMPLETE',outer,flush=True)
    (OUT/'protocol/benchmark_hardware.json').write_text(json.dumps(dict(platform=platform.platform(),processor=platform.processor(),torch=torch.__version__,cpu_threads=1,
        inference_boundaries='Input feature arrays already constructed; includes per-request training-fitted preprocessing/imputation, selection/tensor conversion and CPU model forward; excludes workbook parsing and disk reads.',
        training_repetitions='one deterministic CPU run per frozen outer recipe, base seed only; report five-fold range, not repeated timing confidence intervals',
        single_model_not_ensemble=True,gpu=torch.cuda.get_device_name(0),no_parallel_jobs_during_cpu_benchmark='No model training jobs remain; independent postprocessing may run and variability is reported.'),indent=2))

def learning():
    while not (OUT/'protocol/learning_complete.json').exists():time.sleep(10)
    ds,_,_,_=runtime.load_shared_data(runtime.ROOT);ids=list(map(str,ds['patient_id']));y=ds['endpoint_tbr_y'].reshape(-1);rows=[];sizes=[]
    for fraction in [.25,.5,.75,1.]:
        frames=[]
        for outer in range(5):
            if fraction==1.:
                a=pd.read_csv(OUT/'jobs'/f'full_outer{outer}/patient_oof_predictions.csv',dtype={'patient_id':str});a=a[a.model=='full'];b=pd.read_csv(OUT/'jobs'/f'classical_outer{outer}/patient_oof_predictions.csv',dtype={'patient_id':str});frames.extend([a,b[b.model.isin(['random_forest','xgboost','clinical_selected24'])]])
                dev,_=runtime.partitions(ds,outer)
                for r in range(3):sizes.append(dict(fraction=fraction,fold=outer,repeat=r,n_train=len(dev)))
            else:
                for r in range(3):
                    directory=OUT/'jobs'/f'learning_f{int(100*fraction)}_outer{outer}_repeat{r}';a=pd.read_csv(directory/'patient_oof_predictions.csv',dtype={'patient_id':str});a['model']='full';b=pd.read_csv(directory/'classical_predictions.csv',dtype={'patient_id':str});frames.extend([a,b]);sub=json.loads((directory/'subset.json').read_text());sizes.append(dict(fraction=fraction,fold=outer,repeat=r,n_train=len(sub['training_indices'])))
        frame=pd.concat(frames);pred={};fold=None
        for name,g in frame.groupby('model'):
            pp=[]
            for r in range(3):
                h=g[g.repeat==r].set_index('patient_id').loc[ids];pp.append(h.y_pred.to_numpy());fold=h.fold.to_numpy()
            pred[name]=np.stack(pp,1)
        boot=bootstrap(y,pred,fold,20000,202611021)
        for name,p in pred.items():
            v=metric(y,p)[0];ci=np.quantile(boot[name],[.025,.975],axis=0)
            for j,m in enumerate(['MAE','RMSE','R2']):rows.append(dict(fraction=fraction,model=name,metric=m,estimate=v[j],ci_low=ci[0,j],ci_high=ci[1,j],n_test=444,mean_training_patients=np.mean([s['n_train'] for s in sizes if s['fraction']==fraction]),no_retuning=True))
    pd.DataFrame(rows).to_csv(OUT/'supplement/fixed_recipe_learning_curves.csv',index=False);pd.DataFrame(sizes).to_csv(OUT/'supplement/learning_training_sizes.csv',index=False)
    holds=[]
    for kind in ['temporal','source']:
        directory=OUT/'jobs'/f'{kind}_sensitivity';a=pd.read_csv(directory/'patient_oof_predictions.csv',dtype={'patient_id':str});a['model']='full';b=pd.read_csv(directory/'classical_predictions.csv',dtype={'patient_id':str});frame=pd.concat([a,b]);holdids=sorted(set(frame.patient_id));yhold=frame[frame.model=='full'].drop_duplicates('patient_id').set_index('patient_id').loc[holdids].y_true.to_numpy();pred={n:np.stack([g[g.repeat==r].set_index('patient_id').loc[holdids].y_pred.to_numpy() for r in range(3)],1) for n,g in frame.groupby('model')};boot=bootstrap(yhold,pred,np.zeros(len(holdids)),20000,202611052)
        for name,p in pred.items():
            v=metric(yhold,p)[0];ci=np.quantile(boot[name],[.025,.975],axis=0)
            for j,m in enumerate(['MAE','RMSE','R2']):holds.append(dict(design=kind,model=name,metric=m,estimate=v[j],ci_low=ci[0,j],ci_high=ci[1,j],n_test=len(yhold),not_independent_external_confirmation=True))
    pd.DataFrame(holds).to_csv(OUT/'supplement/temporal_and_source_holdout_performance.csv',index=False)

if __name__=='__main__':
    runtime.frozen();learning()
    if '--learning-only' not in sys.argv:cpu_benchmark()
    (OUT/'protocol/cost_and_learning_complete.json').write_text(json.dumps(dict(status='complete',source_sha256=runtime.sha(__file__))))
