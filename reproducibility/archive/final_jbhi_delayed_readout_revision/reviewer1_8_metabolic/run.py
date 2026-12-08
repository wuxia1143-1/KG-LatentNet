"""Locked landmark prediction with target-blind, prefix-only KG refits."""
from pathlib import Path
from datetime import datetime,timedelta
import sys,json,hashlib,argparse,subprocess,time,os
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'final_jbhi_delayed_readout_revision/code'))
import refit as frozen
from current_inputs import load_shared_data
from jbhi_data import context as source_records,laboratory_columns
from src.data.build_tabular_features import raw_tabular_matrix
from src.data.preprocessing import fit_preprocess
from dual_clock_data import batches,compact
from train_aligned import observation_pretrain,fit_aligned
from endpoint_temporal_increment_20261105.relay import model_for
import numpy as np
import pandas as pd
import torch
OUT=ROOT/'results/reviewer1_8_metabolic_20261116'
MARKERS={'LDL':'低密度脂蛋白胆固醇','TG':'甘油三酯','TC':'胆固醇'}
SEEDS=(20261030,20261130,20261230)
STATINS=('阿托伐他汀','瑞舒伐他汀','辛伐他汀')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def day(s):return datetime.fromisoformat(s).date()
def save(name,rows):pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)

def source():
    ds,_,_,meta=load_shared_data(ROOT);records,manifest=source_records()
    dates=[]
    for i,pid in enumerate(ds['patient_id']):
        m=manifest[pid];b=day(m['baseline_pet_date']) if m.get('baseline_pet_date') else None
        lab=day(m['baseline_lab_date']) if m.get('baseline_lab_date') else None
        end=day(ds['endpoint_time'][i]);cut=b+timedelta(days=90) if b else None
        visits=[day(t) for t in records[pid]['eligible_visit_times']]
        dates.append((b,lab,end,cut if cut and cut<end else None,visits))
    return ds,dates

def medication(ds,dates):
    path=ROOT/'data/processed/treatment_identity_context_latest444.npz'
    meta=json.loads((ROOT/'data/processed/treatment_identity_context_metadata.json').read_text())
    assert sha(path)==meta['numerical_file_sha256']
    z=np.load(path,allow_pickle=False);np.testing.assert_array_equal(z['patient_id'].astype(str),np.asarray(ds['patient_id']).astype(str))
    columns=[meta['vocabulary'].index(s) for s in STATINS]
    rows=[]
    for i,(_,_,_,cut,visits) in enumerate(dates):
        positions=[k for k,t in enumerate(visits) if cut and t<cut]
        mention=z['drug_record_mention'][i,positions][:,:,columns]
        clear=z['drug_record_unambiguous'][i,positions][:,:,columns]
        rows.append(dict(statin_text_mention=int(mention.any()),statin_text_uncertain=int((mention>clear).any())))
    return pd.DataFrame(rows)

def measurements(ds,dates,name):
    j=ds['feature_names']['dynamic_features'].index(name);sj=ds['feature_names']['static_features'].index(name);rows=[]
    for i,(_,lab,end,cut,visits) in enumerate(dates):
        for k,t in enumerate(visits):
            if ds['dynamic_mask'][i,k,j]>0:
                v=float(ds['dynamic_features'][i,k,j])
                if np.isfinite(v) and v>0:rows.append((i,t,v))
        v=float(ds['static_features'][i,sj])
        if lab and lab<=end and np.isfinite(v) and v>0:rows.append((i,lab,v))
    frame=pd.DataFrame(rows,columns=['patient_index','day','value']);clean=[];conflicts=0
    for (i,t),g in frame.groupby(['patient_index','day']):
        if g.value.max()-g.value.min()>1e-6*max(1.,g.value.abs().max()):conflicts+=1;continue
        clean.append(dict(patient_index=i,day=t,value=float(g.value.iloc[0])))
    return pd.DataFrame(clean),conflicts

def prepare():
    ds,dates=source();med=medication(ds,dates);fold=np.full(444,-1)
    for f in range(5):fold[frozen.ex.partitions(ds,f)[1]]=f
    qc=[];flow=[];counts=[]
    for marker,name in MARKERS.items():
        obs,conflicts=measurements(ds,dates,name);pairs=[];haspre=0;active=0
        for i,(b,lab,end,cut,visits) in enumerate(dates):
            if not cut:continue
            active+=1;g=obs[obs.patient_index==i].sort_values('day')
            before=g[(g.day>=b-timedelta(days=90))&(g.day<cut)]
            if before.empty:continue
            haspre+=1;pre=before.iloc[-1]
            after=g[(g.day>cut)&(g.day<=cut+timedelta(days=90))&(g.day<=end)]
            if after.empty:continue
            post=after.iloc[0]
            pairs.append(dict(patient_index=i,fold=int(fold[i]),reference=pre.value,truth=post.value,
                relative_change=(post.value-pre.value)/pre.value,event20=int(post.value>=1.2*pre.value),
                reference_age_days=(cut-pre.day).days,future_lag_days=(post.day-cut).days,
                actual_sampling_interval_days=(post.day-pre.day).days,**med.iloc[i].to_dict()))
        pairs=pd.DataFrame(pairs);pairs.to_csv(OUT/f'private_pairs_{marker}.csv',index=False)
        flow.extend([dict(marker=marker,stage=s,n=n) for s,n in [('Original cohort',444),('Dated valid day90 landmark',active),('Available pre-landmark reference',haspre),('First actual future value days1to90',len(pairs))]])
        for f in range(5):
            test=pairs[pairs.fold==f];train=pairs[pairs.fold!=f]
            counts.append(dict(marker=marker,fold=f,n_secondary_train=len(train),n_test=len(test),events_test=int(test.event20.sum()),non_events_test=int((1-test.event20).sum()),events_secondary_train=int(train.event20.sum()),statin_mentions_test=int(test.statin_text_mention.sum())))
        qc.append(dict(marker=marker,measurements=len(obs),patients=int(obs.patient_index.nunique()),minimum=float(obs.value.min()),maximum=float(obs.value.max()),conflicting_patient_days=conflicts,
            statin_pre_mentions_pairs=int(pairs.statin_text_mention.sum()),statin_uncertain_pairs=int(pairs.statin_text_uncertain.sum())))
    save('sample_flow',flow);save('fold_sample_counts',counts);save('preflight_quality',qc)
    plan=dict(model='delayed_duration_mse_1.2__0.4 frozen architecture and encoder training recipe; new target-specific day90 refits',
        cohort=444,markers=['LDL primary','TG secondary','TC supplementary, separately blinded'],landmark_days=90,future_window_days=[1,90],
        reference='Last dated positive value from baseline PET minus90 days through landmark minus1 day; first future measurement, same-day conflicts excluded',
        unit_and_sampling='User confirmed longitudinal units identical to baseline and all measurement conditions identical. Absolute metrics in original baseline concentration units; literal mmol/L not independently encoded in processed labels, no conversion.',
        outcome='Future continuous value and relative change; 20% relative increase is exploratory operational outcome, not incident dyslipidemia or validated clinical event.',
        inputs='ALL training/test histories strictly before day90; static labs unknown or dated on/after cutoff masked. Own target static/dynamic/aux and named derived anchor columns masked. Future PET duration/window replaced with constant day90 horizon, actual future sampling interval NOT a predictor.',
        representation='Three model seeds, original outer patient folds; train KG on all valid landmark training patients, regardless of future lipid availability; original 40 auxiliary +24 alignment epochs. TBR labels only training targets; no future clinical measurement is an input. 2 shared-direction short/delayed scores, projection ridge .1 trained on outer-training TBR residuals.',
        predictions='Persistence; clinical ridge; same clinical ridge+2 KG scores. Both future level and relative change fitted separately. Fixed standardized Ridge alpha=1, no tuning on tests, no feature screening. Median imputation with missing indicators and scaling fit only secondary training patients.',
        clinical='Reference lipid, age, BMI, known reference-to-landmark interval, five cancer treatment categories, generic medication record, prelandmark statin text mention/uncertainty. Target lipid permitted ONLY in clinical comparator inputs, never KG inputs.',
        timing='Actual future sampling interval used only as a posthoc adjustment covariate, never in prediction. No interpolation or assumed treatment absence.',
        effects='OLS of relative change on outer-held-out KG short/delayed score, clinical covariates, actual sampling interval and fold; fold-stratified patient bootstrap conditional on OOF models. Not causal; pooled descriptive cross-fit association, no coefficient selection.',
        statistics='20000 within-original-fold paired patient bootstraps; percentile CI and centered-bootstrap P; Holm12 primary incremental comparisons (3 markers x 2 outcomes x 2 errors), also report primary LDL family4. Holm6 for 3 markers x 2 state coefficients. R2 descriptive. Binary logistic fixed C=1, exploratory AUC/Brier and OOF risk from both models; no threshold tuning.',
        medication='Literal timestamped source-text mentions from existing audited context, not adjudicated adherence, dose, start/stop or absence of treatment; only prelandmark records.',
        scope='Retrospective internal cross-fit evaluation, historically developed on this cohort; no external-validation or event-risk claim.',
        source_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},medication_context_sha256=sha(ROOT/'data/processed/treatment_identity_context_latest444.npz'))
    (OUT/'locked_protocol.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    print('METABOLIC_PREFLIGHT_LOCKED',len(qc),flush=True)

def prefix_blind(marker):
    source,dates=source_data=globals()['source']();ds={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in source.items()}
    labs=laboratory_columns(ds);name=MARKERS[marker]
    dyn=[j for j,n in enumerate(ds['feature_names']['dynamic_features']) if n==name]
    stat=[j for j,n in enumerate(ds['feature_names']['static_features']) if n==name]
    assert len(dyn)==1 and len(stat)==1
    # Unchanged graph dimensions; no own-target value or mask survives.
    ds['dynamic_features'][:,:,dyn]=0.;ds['dynamic_mask'][:,:,dyn]=0.;ds['static_features'][:,stat]=np.nan
    valid=np.array([d[3] is not None for d in dates])
    for i,(_,lab,end,cut,visits) in enumerate(dates):
        if not cut or not lab or lab>=cut:ds['static_features'][i,labs]=np.nan
        n=sum(t<cut for t in visits) if cut else 0
        for field in ['dynamic_features','dynamic_mask','treatment_features','forecast_allowed']:
            ds[field][i,n:]=0.
        active=np.flatnonzero((ds['dynamic_mask'][i]>0).any(1)|(ds['treatment_features'][i]!=0).any(1))
        ds['delta_time'][i]=0.;ds['time_to_endpoint'][i]=0.
        for before,after in zip(active,active[1:]):ds['delta_time'][i,after]=(visits[after]-visits[before]).days/30.4375
        if len(active):ds['time_to_endpoint'][i]=(cut-visits[active[-1]]).days/30.4375
        assert all(visits[k]<cut for k in active)
    ds['endpoint_month']=np.full_like(ds['endpoint_month'],90/30.4375)
    ds['endpoint_window']=np.full_like(ds['endpoint_window'],6)
    raw,names,_=raw_tabular_matrix(ds)
    for col,n in enumerate(names):
        if n=='history::gap_last_obs_to_assessment_month':mask=(ds['dynamic_mask']>0).any(2)|(ds['treatment_features']!=0).any(2)
        elif n.startswith('dynamic::') and '::gap_' in n:mask=ds['dynamic_mask'][:,:,ds['feature_names']['dynamic_features'].index(n.split('::')[1])]>0
        elif n.startswith('treatment::') and '::gap_' in n:mask=ds['treatment_features'][:,:,ds['feature_names']['treatment_features'].index(n.split('::')[1])]!=0
        else:continue
        raw[:,col]=np.nan
        for i,(_,_,_,cut,visits) in enumerate(dates):
            positions=np.flatnonzero(mask[i])
            if len(positions):raw[i,col]=(cut-visits[positions[-1]]).days/30.4375
    keep=[j for j,n in enumerate(names) if n!=f'static::{name}' and not n.startswith(f'dynamic::{name}::')]
    assert len(keep)<len(names)
    return ds,dates,valid,raw[:,keep],[names[j] for j in keep],dyn,stat

def vectors(model,batch):
    with torch.inference_mode():
        o=model(batch)
        return np.stack([torch.tanh(o[k]).cpu().numpy().astype(float) for k in ['short_state','delayed_state']],1)

def worker(marker,fold):
    plan=json.loads((OUT/'locked_protocol.json').read_text(encoding='utf-8'))
    assert sha(Path(__file__))==plan['source_sha256']['run.py']
    torch.set_num_threads(1);folder=OUT/f'{marker}_fold{fold}';folder.mkdir(mode=0o700,exist_ok=True)
    if (folder/'complete.json').exists():return
    ds,dates,eligible,raw,names,dyn,stat=prefix_blind(marker)
    tr,va=frozen.ex.partitions(ds,fold);tr=tr[eligible[tr]];va=va[eligible[va]]
    assert not np.intersect1d(tr,va).size
    p,tx,_=frozen.ex.priors(ds)
    env,episodes=frozen.make_env(ds,raw,names,tr,va,p,tx,fold)
    prep=fit_preprocess(ds,tr);features=[];times=[]
    for batch in [env['train'],env['val']]:
        assert 'endpoint_tbr_y' not in batch
        assert not batch['dynamic_mask'][:,:,dyn].any() and not batch['dynamic_features'][:,:,dyn].any()
        assert not batch['static_features'][:,stat].any()
    for repeat,base in enumerate(SEEDS):
        path=folder/f'encoder_{repeat}.pt'
        if path.exists():ck=torch.load(path,map_location='cpu',weights_only=False)
        else:
            initial=observation_pretrain(ds,env['train'],p,tx,base+fold,'full',folder/f'pretrain_{repeat}.pt')
            model,info=fit_aligned(ds,env['train'],torch.tensor(env['y'],device=p.device),p,tx,base+fold,'full',dict(confidence=True,reliability=True),initial,episodes)
            ck=dict(state=model.state_dict(),mode='full',train_indices=tr,test_indices=va,info=info)
            torch.save(ck,path)
        np.testing.assert_array_equal(tr,ck['train_indices']);np.testing.assert_array_equal(va,ck['test_indices'])
        model=model_for(ds,p,tx,env,ck,('lab',0.))
        htrain=vectors(model,env['train']);hval=vectors(model,env['val'])
        joint=htrain.sum(1);sd=joint.std(0).clip(min=1e-5);x=(joint-joint.mean(0))/sd;r=env['y']-env['st']
        beta=np.linalg.solve(x.T@x+.1*len(x)*np.eye(x.shape[1]),x.T@(r-r.mean()))/sd
        a=htrain@beta;b=hval@beta;mu=a.mean(0);scale=a.std(0).clip(min=1e-6)
        features.append(np.r_[(a-mu)/scale,(b-mu)/scale]);times.append(ck['info'])
        print('PREFIX_BLIND_SEED_COMPLETE',marker,fold,repeat,flush=True)
    score=np.mean(features,0);idx=np.r_[tr,va]
    pd.DataFrame(dict(patient_index=idx,split=['train']*len(tr)+['test']*len(va),short=score[:,0],delayed=score[:,1])).to_csv(folder/'private_scores.csv',index=False)
    pairs=pd.read_csv(OUT/f'private_pairs_{marker}.csv')
    clinical=clinical_features(ds,dates)
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge,LogisticRegression
    from sklearn.pipeline import make_pipeline
    clinical=clinical.loc[pairs.patient_index].copy();clinical.insert(0,'reference',pairs.reference.to_numpy());clinical.insert(1,'reference_age_days',pairs.reference_age_days.to_numpy())
    scoremap=pd.DataFrame(score,index=idx,columns=['short','delayed'])
    s=scoremap.loc[pairs.patient_index].to_numpy()
    train=pairs.fold.to_numpy()!=fold;test=~train
    assert set(pairs.loc[test,'patient_index'])<=set(va)
    outputs=pairs.loc[test].copy()
    outputs['short']=s[test,0];outputs['delayed']=s[test,1]
    for field in clinical.columns:outputs[f'clinical_{field}']=clinical.loc[test,field].to_numpy()
    records=[]
    for outcome in ['level','relative']:
        target=pairs.truth.to_numpy() if outcome=='level' else pairs.relative_change.to_numpy()
        outputs[f'{outcome}_persistence']=outputs.reference.to_numpy() if outcome=='level' else 0.
        for model_name,xx in [('clinical',clinical.to_numpy()),('clinical_KG',np.column_stack([clinical.to_numpy(),s]))]:
            model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),Ridge(alpha=1.))
            model.fit(xx[train],target[train]);outputs[f'{outcome}_{model_name}']=model.predict(xx[test])
            records.append(dict(outcome=outcome,model=model_name,training_patients=int(train.sum()),test_patients=int(test.sum()),alpha=1.))
    for model_name,xx in [('clinical',clinical.to_numpy()),('clinical_KG',np.column_stack([clinical.to_numpy(),s]))]:
        model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),LogisticRegression(C=1.,max_iter=3000,random_state=20261116))
        model.fit(xx[train],pairs.event20.to_numpy()[train]);outputs[f'binary_{model_name}']=model.predict_proba(xx[test])[:,1]
    outputs.to_csv(folder/'private_predictions.csv',index=False)
    (folder/'complete.json').write_text(json.dumps(dict(status='complete',marker=marker,fold=fold,n_kg_train=len(tr),n_kg_test=len(va),n_secondary_train=int(train.sum()),n_secondary_test=int(test.sum()),target_static_removed=[ds['feature_names']['static_features'][j] for j in stat],target_dynamic_removed=[ds['feature_names']['dynamic_features'][j] for j in dyn],all_inputs_before_landmark=True,secondary_parameters_fixed=True,records=records,encoder_training=times),indent=2))

def clinical_features(ds,dates):
    med=medication(ds,dates);data={}
    for field in ['年龄','BMI']:data[field]=ds['static_features'][:,ds['feature_names']['static_features'].index(field)]
    for field in ['免疫治疗','化疗','手术治疗','放疗','靶向治疗','常规用药（西/中药）','用药情况']:
        j=ds['feature_names']['treatment_features'].index(field);data[field]=(ds['treatment_features'][:,:,j]!=0).any(1).astype(float)
    result=pd.DataFrame(data);return pd.concat([result,med],axis=1)

def coordinate():
    pending=[(m,f) for m in MARKERS for f in range(5) if not (OUT/f'{m}_fold{f}/complete.json').exists()];active=[];count=0
    while pending or active:
        while pending and len(active)<4:
            m,f=pending.pop(0);log=(OUT/f'{m}_fold{f}.log').open('a');env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(count%2);count+=1
            process=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'fit','--marker',m,'--fold',str(f)],stdout=log,stderr=subprocess.STDOUT,env=env)
            active.append((process,log,m,f))
        keep=[]
        for proc,log,m,f in active:
            status=proc.poll()
            if status is None:keep.append((proc,log,m,f))
            else:
                log.close()
                if status:raise RuntimeError(f'Failed {m} fold{f}; retain log')
        active=keep
        (OUT/'progress.json').write_text(json.dumps(dict(pending=pending,running=[(m,f) for _,_,m,f in active])))
        if active:time.sleep(3)
    print('METABOLIC_ALL45_PREFIX_REFITS_COMPLETE',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('task',choices=['prepare','fit','run']);parser.add_argument('--marker',choices=list(MARKERS));parser.add_argument('--fold',type=int);a=parser.parse_args()
    OUT.mkdir(mode=0o700,exist_ok=True)
    if a.task=='prepare':
        assert not (OUT/'locked_protocol.json').exists(),'Existing protocol must not be overwritten.'
        prepare()
    elif a.task=='fit':worker(a.marker,a.fold)
    else:coordinate()
