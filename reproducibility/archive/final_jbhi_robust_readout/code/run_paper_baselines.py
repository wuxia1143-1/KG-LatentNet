"""Audited author-core endpoint baselines, same corrected patients and seeds.

Freeze hidden32 and MAE as in the original paper-exact endpoint runner;
select epochs only on the original within-development validation patients,
then refit the selected budget on the full outer development set.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,json,pickle,random,subprocess,sys,time
import numpy as np
import pandas as pd
import torch
from pathlib import Path
import frozen_runtime as runtime

sys.path[:0]=[str(runtime.ROOT),str(runtime.ROOT/'paper_revision')]
import run_latest444_suite as original
from run_experiment import take

MODELS=['hyperimts','dhgas','trans','tgnn4i','kedgn','graphcare','grud'];OUT=runtime.OUT


def refit(name,ds,train,prior,tx,seed,epochs):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.cuda.synchronize();tick=time.perf_counter()
    model=original.initialize(name,ds,train,prior,tx);optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.0007,weight_decay=.00001)
    y=train['endpoint_tbr_y'].reshape(-1)
    for epoch in range(epochs):
        model.train()
        for ix in torch.randperm(len(y),device=prior.device).split(32):
            part=take(train,ix);optimizer.zero_grad(set_to_none=True);p=model(part,prior_matrix=prior);loss=(p-part['endpoint_tbr_y'].reshape(-1)).abs().mean()
            if not torch.isfinite(loss):raise ArithmeticError('Nonfinite official endpoint baseline')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
    torch.cuda.synchronize()
    return model.eval(),dict(fit_sec=time.perf_counter()-tick,epochs=epochs,parameters=sum(p.numel() for p in model.parameters()),hidden=32,loss='MAE',lr=.0007,weight_decay=.00001,batch_size=32)


def worker(name,outer):
    torch.set_num_threads(1);runtime.frozen();ds,raw,names,_=runtime.load_shared_data(runtime.ROOT);dev,test=runtime.partitions(ds,outer)
    lookup={str(p):i for i,p in enumerate(ds['patient_id'])};split=json.loads((runtime.ROOT/f'data/splits/fold_{outer}.json').read_text());tr=np.array([lookup[str(p)] for p in split['train_patient_ids']]);va=np.array([lookup[str(p)] for p in split['val_patient_ids']])
    assert set(tr)|set(va)==set(dev) and not(set(tr)&set(va))
    prior,tx,_=runtime.priors(ds);batches,validation_prep=original.prepare(ds,raw,tr,va,test,prior.device)
    final_batches,prep=original.prepare(ds,raw,dev,dev[:1],test,prior.device);train,_,query=final_batches
    directory=OUT/'jobs'/f'baseline_{name}_outer{outer}';directory.mkdir(exist_ok=False)
    with (directory/'preprocessing.pkl').open('wb') as f:pickle.dump(prep,f)
    y=ds['endpoint_tbr_y'].reshape(-1);low,high=np.quantile(y[dev],[.005,.995]);rows=[];records=[]
    for repeat in range(3):
        seed=20261030+100*repeat+outer;warm,selection=original.fit_neural(name,ds,batches,prior,tx,seed,epochs=45)
        epochs=int(selection['best_epoch']);del warm;torch.cuda.empty_cache()
        model,info=refit(name,ds,train,prior,tx,seed,epochs);p=original.predict(model,name,query,prior)
        torch.save(dict(state_dict=original.snapshot(model),model=name,seed=seed,outer=outer,repeat=repeat,cfg=info,input_version='confirmed6_20261102'),directory/f'checkpoint_{repeat}.pt')
        rows.extend(dict(model=name,repeat=repeat,seed=seed,fold=outer,patient_id=str(ds['patient_id'][i]),endpoint_window=int(ds['endpoint_window'][i]),y_true=float(y[i]),raw_y_pred=float(v),y_pred=float(np.clip(v,low,high))) for i,v in zip(test,p))
        records.append(dict(model=name,outer=outer,repeat=repeat,seed=seed,n_train=len(dev),n_test=len(test),selection=selection,final_refit=info,author_core_endpoint_adaptation=True))
        pd.DataFrame(rows).to_csv(directory/'patient_oof_predictions.csv',index=False);(directory/'training_records.json').write_text(json.dumps(records,indent=2))
        (directory/'architecture.txt').write_text(str(model),encoding='utf-8');print('PAPER_BASELINE_COMPLETE',name,outer,repeat,epochs,flush=True);del model;torch.cuda.empty_cache()
    (directory/'complete.json').write_text(json.dumps(dict(status='complete',model=name,outer=outer,neural_selection_fits=3,neural_final_fits=3,data_version='confirmed6_20261102')))


def coordinate():
    queue=[(m,o) for m in MODELS for o in range(5)];running=[];done=[]
    while queue or running:
        while queue and len(running)<2:
            m,o=queue.pop(0);log=(OUT/'logs'/f'baseline_{m}_outer{o}.log').open('w');p=subprocess.Popen([sys.executable,'-u',__file__,'--model',m,'--outer',str(o)],cwd=runtime.ROOT,stdout=log,stderr=subprocess.STDOUT);running.append((p,log,m,o))
        left=[]
        for p,log,m,o in running:
            if p.poll() is None:left.append((p,log,m,o));continue
            log.close()
            if p.returncode:
                for q,_,_,_ in running:
                    if q.poll() is None:q.terminate()
                raise RuntimeError(f'Baseline failed {m} fold{o}; preserve source and logs')
            done.append(dict(model=m,outer=o))
        running=left;(OUT/'protocol/paper_baseline_progress.json').write_text(json.dumps(dict(completed=done,running=[dict(model=m,outer=o) for _,_,m,o in running],pending=len(queue),total_jobs=35)))
        if running:time.sleep(3)
    (OUT/'protocol/paper_baselines_complete.json').write_text(json.dumps(dict(status='complete',final_neural_fits=105,epoch_selection_neural_fits=105)))


def launch():
    runtime.frozen();path=OUT/'protocol/paper_baselines_execution_lock.json';assert not path.exists()
    path.write_text(json.dumps(dict(source_sha256={str(p.relative_to(runtime.ROOT)):runtime.sha(p) for p in [Path(__file__),runtime.ROOT/'paper_revision/run_latest444_suite.py',runtime.ROOT/'paper_revision/run_table_baseline.py',runtime.ROOT/'paper_revision/endpoint_baselines.py']},
        hidden=32,loss='MAE',maximum_validation_epochs=45,early_stopping_patience=8,full_development_refit=True,models=MODELS),indent=2))
    with (OUT/'logs/paper_baselines_driver.log').open('w') as f:p=subprocess.Popen([sys.executable,'-u',__file__,'--coordinate'],cwd=runtime.ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    (OUT/'protocol/paper_baselines_launch.json').write_text(json.dumps(dict(pid=p.pid)));print('PAPER_BASELINES_LAUNCHED',p.pid)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true');parser.add_argument('--coordinate',action='store_true');parser.add_argument('--model');parser.add_argument('--outer',type=int);a=parser.parse_args()
    if a.launch:launch()
    elif a.coordinate:coordinate()
    else:worker(a.model,a.outer)
