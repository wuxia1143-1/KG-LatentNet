"""One frozen, MAE-primary nested-readout assessment; current444 patients."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import argparse,json,pickle,hashlib,subprocess,sys,time,itertools
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import QuantileRegressor
import run_confirmed6_oof as legacy
from current_inputs import load_shared_data
from src.data.preprocessing import fit_preprocess
from dual_clock_data import batches,compact
from conditional_kernel_head import fit_kernel_head,predict_kernel_head
from robust_head_references import fit_references
from mae_primary_head_v2 import solve as fit_head,predict as predict_head
from mae_clinical_calibration import fit as fit_clinical,predict as predict_clinical
from paired_patient_statistics import analyze,metrics,METRICS
from three_metric_statistics import holm
import train_mae_primary as trainer
import kg_treatment_prior as neural

ROOT=Path('/root/KG_LatentNet_Project_444');OUT=ROOT/'results/mae_primary_oof_20261102'
MAIN='kg_treatment_fixed';PRIMARY=['random_forest','xgboost','clinical_selected24']
ABLA=['no_short','no_delayed','no_knowledge'];REFERENCES=['clinical_selected20','mae_calibrated_clinical','adaptive_gate_reference']
CFG=dict(hidden=16,latent=8,rank=2,reliability_prior=False,tau_short=1.,tau_long=12.,aux_kind='none',
    trajectory_readout='contrast',graph_nodewise=False,graph_mix_init=.1,freshness_both=True,
    compact_gate=True,physiology_prior_strength=0.,fixed_fusion=True)
GRID=[dict(alpha=a,mse_weight=m,rho=r) for a,m,r in itertools.product([1.,10.],[.1,.5],[0.,.01])]
NEW_CLINICAL=[dict(id=f'mae_kernel_{g}',kind='mae_kernel',mse_weight=g) for g in [0.,.1,.5]]+[dict(id='median_linear_tbr',kind='median')]
PATHS=['run_mae_primary_oof.py','summarize_mae_primary_oof.py','MAE_PRIMARY_OOF_PROTOCOL.md','mae_clinical_calibration.py','mae_primary_head_v2.py',
    'train_mae_primary.py','kg_treatment_prior.py','kg_fixed_fusion.py','kg_compact_gate.py','kg_forecast_freshness.py',
    'kg_graph_mixing.py','kg_physiology_centered.py','current_inputs.py','confirmed_source_corrections_v2.py',
    'confirmed_source_corrections.py','quantitative_exact_data.py','robust_head_references.py','run_confirmed6_oof.py',
    'paired_patient_statistics.py','conditional_kernel_head.py']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def extract(model,batch):
    result=[];model.eval()
    with torch.no_grad():
        for start in range(0,len(batch['baseline_tbr_b']),32):
            subset={k:v[start:start+32] for k,v in batch.items()}
            result.append(model.core(compact(subset))['mechanism_features'].cpu().numpy())
    return np.concatenate(result)


def extended_baseline(cfg,ds,raw,names,tr,query,seed):
    if cfg['kind'] not in ['mae_kernel','median']:return legacy.fit_baseline(cfg,ds,raw,names,tr,query,seed)
    start=time.perf_counter();b=ds['baseline_tbr_b'].reshape(-1);y=ds['endpoint_tbr_y'].reshape(-1)
    if cfg['kind']=='median':
        m=QuantileRegressor(quantile=.5,alpha=0.,solver='highs').fit(b[tr,None],y[tr]);p=m.predict(b[query,None])
        artifact=dict(kind='median',model=m);coefs=2
    else:
        m,_=fit_kernel_head(b[tr,None],b[tr],y[tr]);offset=predict_kernel_head(m,b[tr,None],b[tr])
        h=fit_clinical(b[tr],y[tr],offset,cfg['mse_weight']);p=predict_clinical(h,b[query],predict_kernel_head(m,b[query,None],b[query]))
        artifact=dict(kind='mae_kernel',population=m,head=h);coefs=len(tr)+4
    return p,artifact,dict(fit_sec=time.perf_counter()-start,stored_coefficients=coefs,config=cfg['id'])


def verify():
    p=json.loads((OUT/'locked_protocol.json').read_text())
    for name,value in p['source_sha256'].items():assert sha(ROOT/'paper_revision'/name)==value,'Changed source '+name
    for name,value in p['data_sha256'].items():assert sha(ROOT/name)==value,'Changed input '+name
    legacy.verify()
    return p


def inner_references(ds,raw,tr,outer,inner):
    if outer==0:
        p=ROOT/f'results/minimal_physiology_centered_20261101/references_{inner}.pkl';cached=pickle.load(p.open('rb'))
        np.testing.assert_array_equal(cached['tr'],tr)
        return cached['teacher'],dict(reused=True,source=str(p),source_sha256=sha(p),new_fit_sec=0.)
    start=time.perf_counter();p,_,records=fit_references(ds,raw,tr,None,20261101+90000+100*outer+inner)
    return p,dict(reused=False,new_fit_sec=time.perf_counter()-start,records=records)


def worker(outer):
    torch.set_num_threads(1);verify();trainer.neural=neural
    ds,raw,names,input_meta=load_shared_data(ROOT);dev,test=legacy.partitions(ds,outer)
    y=ds['endpoint_tbr_y'].reshape(-1);b=ds['baseline_tbr_b'].reshape(-1);prior,tx,prior_report=legacy.priors(ds)
    directory=OUT/f'outer_{outer}';directory.mkdir(exist_ok=False);(directory/'checkpoints').mkdir()
    source=ROOT/f'results/confirmed6_fixed_oof_20261102/outer_{outer}/baseline_inner_results.csv'
    old=pd.read_csv(source);baseline_rows=[];kg_rows=[];cal_rows=[];counts={};reuse_records=[]
    cv=StratifiedKFold(3,shuffle=True,random_state=20261101+outer)
    for inner,(a,c) in enumerate(cv.split(dev,ds['endpoint_window'][dev])):
        tr,va=dev[a],dev[c];counts[inner]=len(va);low,high=np.quantile(y[tr],[.005,.995])
        for row in old[old.inner==inner].to_dict('records'):
            baseline_rows.append(dict(row,n_validation=len(va),new_fit=False,source=str(source),source_sha256=sha(source)))
        population,poprecords=fit_kernel_head(b[tr,None],b[tr],y[tr]);cp=predict_kernel_head(population,b[tr,None],b[tr]);cq=predict_kernel_head(population,b[va,None],b[va])
        for cfg in NEW_CLINICAL:
            if cfg['kind']=='mae_kernel':
                start=time.perf_counter();h=fit_clinical(b[tr],y[tr],cp,cfg['mse_weight']);p=predict_clinical(h,b[va],cq);cost=time.perf_counter()-start
            else:p,_,info=extended_baseline(cfg,ds,raw,names,tr,va,20261101+1000*outer+inner);cost=info['fit_sec']
            scores=dict(zip(METRICS,metrics(y[va],np.clip(p,low,high))))
            row=dict(outer=outer,inner=inner,group='new_clinical',candidate=cfg['id'],n_validation=len(va),new_fit=True,fit_sec=cost,**scores)
            baseline_rows.append(row);cal_rows.append(row)
        prep=fit_preprocess(ds,tr);train,val=[batches(ds,prep,idx,prior.device) for idx in [tr,va]]
        teacher,refinfo=inner_references(ds,raw,tr,outer,inner);reuse_records.append(dict(inner=inner,references=refinfo))
        feature_pairs=[];fit_records=[]
        for repeat in range(3):
            if outer==0:
                stage='minimal_mae_treatment_prior_20261102' if repeat==0 else 'confirm_rx_fixed_20261102'
                cached=ROOT/f'results/{stage}/rx_fixed_full_repeat{repeat}_inner{inner}'
                saved=torch.load(cached/'checkpoint_budget20.pt',weights_only=False,map_location='cpu')
                for key,value in CFG.items():assert saved['cfg'][key]==value,'Wrong cached candidate '+key
                assert saved['info']['epochs']==20 and saved['info']['mse_weight']==.1 and saved['info']['encoder_head_alpha']==.1
                assert saved['info']['seed']==20261101+inner+10000*repeat
                identity=np.load(ROOT/f'results/minimal_mae_primary_v2_20261102/features_inner{inner}_budget20.npz')
                np.testing.assert_array_equal(identity['train_indices'],tr);np.testing.assert_array_equal(identity['validation_indices'],va)
                np.testing.assert_allclose(identity['train_offset'],cp,rtol=0,atol=1e-10)
                f=np.load(cached/'features_budget20.npz');ft,fv=f['train_features'],f['validation_features'];fit_info=dict(fit_sec=0.,reused=True,source=str(cached),source_sha256=sha(cached/'checkpoint_budget20.pt'),original_fit_sec=saved['info']['fit_sec'])
            else:
                snapshots,fit_info=trainer.fit(CFG,ds,train,prior,tx,20261101+1000*outer+inner+10000*repeat,mse_weight=.1,alpha=.1,budgets=(20,))
                model=torch.jit.script(neural.construct(CFG,ds,prior.cpu(),tx).to(prior.device));model.core.load_state_dict(snapshots[20])
                ft,fv=[extract(model,batch) for batch in [train,val]];del model;torch.cuda.empty_cache()
            feature_pairs.append((ft,fv));fit_records.append(fit_info)
        for j,cfg in enumerate(GRID):
            members=[];infos=[]
            for ft,fv in feature_pairs:
                head,info=fit_head(ft,b[tr],y[tr],cp,teacher,**cfg);members.append(np.clip(predict_head(head,fv,b[va],cq),low,high));infos.append(info)
            p=np.mean(members,axis=0)
            kg_rows.append(dict(inner=inner,head=j,n_validation=len(va),**cfg,**dict(zip(METRICS,metrics(y[va],p))),encoder_fit_info=json.dumps(fit_records),head_fit_info=json.dumps(infos)))
        print('MAE_PRIMARY_INNER_COMPLETE',outer,inner,'outer outcomes sealed',flush=True)
    pd.DataFrame(baseline_rows).to_csv(directory/'baseline_inner_results.csv',index=False);pd.DataFrame(kg_rows).to_csv(directory/'kg_inner_results.csv',index=False)
    def pooled(frame):
        rows=[]
        for candidate,g in frame.groupby('candidate',sort=False):
            n=g.n_validation.to_numpy();rows.append(dict(candidate=candidate,mae=float(np.sum(n*g.mae)/n.sum()),rmse=float(np.sqrt(np.sum(n*g.rmse**2)/n.sum()))))
        return pd.DataFrame(rows).sort_values(['mae','rmse','candidate'],kind='stable')
    allbase=pd.DataFrame(baseline_rows);choices={};choice_scores={}
    for group in ['random_forest','xgboost']:
        table=pooled(allbase[allbase.group==group]);chosen=table.iloc[0].candidate;choices[group]=next(c for c in legacy.LIBRARIES[group] if c['id']==chosen);choice_scores[group]=table.iloc[0].to_dict()
    oldclinical=allbase[allbase.group=='clinical_selected20'];newclinical=allbase[allbase.group=='new_clinical']
    clinical_configs=legacy.LIBRARIES['clinical_selected20']+NEW_CLINICAL
    for group,frame,library in [('clinical_selected20',oldclinical,legacy.LIBRARIES['clinical_selected20']),
        ('clinical_selected24',pd.concat([oldclinical,newclinical]),clinical_configs),
        ('mae_calibrated_clinical',newclinical[newclinical.candidate.str.startswith('mae_kernel')],NEW_CLINICAL[:-1])]:
        table=pooled(frame);chosen=table.iloc[0].candidate;choices[group]=next(c for c in library if c['id']==chosen);choice_scores[group]=table.iloc[0].to_dict()
    kg=pd.DataFrame(kg_rows).rename(columns={'head':'candidate'});selection=pooled(kg);guard=min(float(v['rmse']) for v in choice_scores.values())
    feasible=selection[selection.rmse<=guard];selected=feasible.iloc[0] if len(feasible) else selection.iloc[0];head_index=int(selected.candidate);head_cfg=GRID[head_index]
    (directory/'selected_configuration.json').write_text(json.dumps(dict(cfg=CFG,epochs=20,head_index=head_index,head=head_cfg,primary='MAE',
        rmse_compatibility_guard=guard,guard_passed=bool(len(feasible)),inner_selection=selection.to_dict('records'),baselines=choices,
        baseline_scores=choice_scores,reference_cache=reuse_records),indent=2))
    predictions=[];records=[];artifact_cache={};low,high=np.quantile(y[dev],[.005,.995])
    def save(name,repeat,p,info):
        pp=np.clip(p,low,high);predictions.extend(dict(model=name,repeat=repeat,fold=outer,patient_id=str(ds['patient_id'][i]),
            endpoint_window=int(ds['endpoint_window'][i]),y_true=float(y[i]),y_pred=float(v),raw_y_pred=float(w)) for i,v,w in zip(test,pp,p))
        records.append(dict(model=name,repeat=repeat,fold=outer,n_train=len(dev),n_test=len(test),**info))
        pd.DataFrame(predictions).to_csv(directory/'patient_oof_predictions.csv',index=False);pd.DataFrame(records).to_csv(directory/'training_records.csv',index=False)
    for group,cfg in choices.items():
        for repeat in range(3):
            seed=20261101+1000*outer+10000*repeat;key=(json.dumps(cfg,sort_keys=True),seed if cfg['kind'] in ['forest','xgboost'] else 0)
            fresh=key not in artifact_cache
            if fresh:artifact_cache[key]=extended_baseline(cfg,ds,raw,names,dev,test,seed)
            p,artifact,info=artifact_cache[key];joblib.dump(artifact,directory/f'checkpoints/{group}_{repeat}.joblib')
            save(group,repeat,p,dict(info,actual_new_fit=fresh,fit_sec=info['fit_sec'] if fresh else 0.))
    start=time.perf_counter();teacher,_,refrecords=fit_references(ds,raw,dev,None,20261101+90000+100*outer+99)
    pd.DataFrame(refrecords).to_csv(directory/'training_reference_records.csv',index=False);reference_sec=time.perf_counter()-start
    population,poprecords=fit_kernel_head(b[dev,None],b[dev],y[dev]);cp=predict_kernel_head(population,b[dev,None],b[dev]);cq=predict_kernel_head(population,b[test,None],b[test])
    prep=fit_preprocess(ds,dev);train,testbatch=[batches(ds,prep,idx,prior.device) for idx in [dev,test]]
    for mode in ['full']+ABLA+['adaptive_gate_reference']:
        name=MAIN if mode=='full' else mode;mcfg=dict(CFG);native_mode=mode
        if mode=='adaptive_gate_reference':mcfg.update(fixed_fusion=False,compact_gate=False);native_mode='full'
        for repeat in range(3):
            states,info=trainer.fit(mcfg,ds,train,prior,tx,20261101+1000*outer+10000*repeat,mse_weight=.1,alpha=.1,budgets=(20,),mode=native_mode)
            model=torch.jit.script(neural.construct(mcfg,ds,prior.cpu(),tx,native_mode).to(prior.device));model.core.load_state_dict(states[20]);start=time.perf_counter()
            ft,fv=[extract(model,batch) for batch in [train,testbatch]];head,head_info=fit_head(ft,b[dev],y[dev],cp,teacher,**head_cfg)
            p=predict_head(head,fv,b[test],cq)
            torch.save(dict(state_dict=states[20],cfg=mcfg,mode=native_mode,repeat=repeat,input_version='confirmed6_20261102'),directory/f'checkpoints/{mode}_{repeat}.pt')
            with (directory/f'checkpoints/{mode}_{repeat}_readout.pkl').open('wb') as file:pickle.dump(dict(preprocessing=prep,population=population,head=head),file)
            save(name,repeat,p,dict(info,actual_new_fit=True,readout_sec=time.perf_counter()-start,head_solver_info=json.dumps(head_info),training_reference_sec_shared=reference_sec))
            print('MAE_PRIMARY_FINAL_FIT_COMPLETE',outer,mode,repeat,'outer outcomes sealed',flush=True);del model;torch.cuda.empty_cache()
    (directory/'complete.json').write_text(json.dumps(dict(status='complete',outer=outer,input_metadata=input_meta,prior_report=prior_report,
        physiology_prior_strength=0.,used_physiology_prior_edges=0,used_treatment_prior_edges=prior_report['treatment_edges'],
        gate_removed=True,head=head_cfg,baseline_inner_cache_sha256=sha(source)),indent=2))


def smoke():
    torch.set_num_threads(1);legacy.verify();ds,raw,names,_=load_shared_data(ROOT);dev,test=legacy.partitions(ds,0);tr,va=dev[:30],dev[30:38]
    prior,tx,_=legacy.priors(ds);prep=fit_preprocess(ds,tr);train,val=[batches(ds,prep,idx,prior.device) for idx in [tr,va]]
    trainer.neural=neural;states,info=trainer.fit(CFG,ds,train,prior,tx,20261102,budgets=(1,));assert info['parameters']==10508
    model=torch.jit.script(neural.construct(CFG,ds,prior.cpu(),tx).to(prior.device));model.core.load_state_dict(states[1])
    for _ in range(5):extract(model,val)
    f=extract(model,val);unlabeled={k:v for k,v in val.items() if k!='endpoint_tbr_y'};np.testing.assert_array_equal(f,extract(model,unlabeled))
    for cfg in NEW_CLINICAL:
        p,_,_=extended_baseline(cfg,ds,raw,names,tr,va,20261102);assert len(p)==8 and np.isfinite(p).all()
    pre=dict(status='passed',label_blind_features=True,clinical24=24,core_parameters=10508,source_sha256={n:sha(ROOT/'paper_revision'/n) for n in PATHS})
    (ROOT/'paper_revision/mae_primary_oof_preflight.json').write_text(json.dumps(pre,indent=2));print('MAE_PRIMARY_OOF_PREFLIGHT_PASSED',flush=True)


def coordinate():
    running=[]
    for outer in range(5):
        log=(OUT/f'outer_{outer}.log').open('w');p=subprocess.Popen([sys.executable,'-u',__file__,'--outer',str(outer)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT);running.append((p,log))
    while any(p.poll() is None for p,_ in running):
        if any(p.poll() not in [None,0] for p,_ in running):
            for p,_ in running:
                if p.poll() is None:p.terminate()
            raise RuntimeError('MAE-primary outer worker failed; preserve all outputs')
        (OUT/'progress.json').write_text(json.dumps(dict(completed_outer=sum(p.poll()==0 for p,_ in running),total_outer=5)));time.sleep(3)
    for p,log in running:log.close()
    from summarize_mae_primary_oof import main
    main()


def launch():
    pre=json.loads((ROOT/'paper_revision/mae_primary_oof_preflight.json').read_text());assert pre['status']=='passed'
    for n,v in pre['source_sha256'].items():assert sha(ROOT/'paper_revision'/n)==v
    decision=json.loads((ROOT/'results/confirm_rx_fixed_20261102/complete.json').read_text());assert decision['eligible_for_one_full_assessment']
    OUT.mkdir(exist_ok=False);datafiles=['data/processed/dataset_latest444.pkl','data/processed/quantitative_exact_patch_latest444.npz',
        'data/processed/dataset_latest444_patient_provenance.json','data/processed/knowledge_prior.pkl']+[f'data/splits/fold_{i}.json' for i in range(5)]
    (OUT/'locked_protocol.json').write_text(json.dumps(dict(created_at_utc=datetime.now(timezone.utc).isoformat(),cfg=CFG,readout_grid=GRID,
        primary=PRIMARY,ablations=ABLA,references=REFERENCES,clinical24_new=NEW_CLINICAL,source_sha256=pre['source_sha256'],
        data_sha256={n:sha(ROOT/n) for n in datafiles},patients=444,folds=5,seeds=3,epochs=20,development_decision=decision,
        independent_confirmation=False,prior_adaptive_development_disclosed=True,
        per_fold_readout_and_baseline_selection_excludes_that_fold_labels=True,
        architecture_development_overlaps_four_outer_test_folds=True,
        not_unbiased_nested_assessment_of_entire_adaptive_search=True),indent=2))
    with (OUT/'driver.log').open('w') as log:
        p=subprocess.Popen([sys.executable,'-u',__file__,'--coordinate'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (OUT/'launch.json').write_text(json.dumps(dict(pid=p.pid)));print('MAE_PRIMARY_OOF_LAUNCHED',p.pid)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--launch',action='store_true');p.add_argument('--coordinate',action='store_true');p.add_argument('--outer',type=int);a=p.parse_args()
    if a.smoke:smoke()
    elif a.launch:launch()
    elif a.coordinate:coordinate()
    else:worker(a.outer)
