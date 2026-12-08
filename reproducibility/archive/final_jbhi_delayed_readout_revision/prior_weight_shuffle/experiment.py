"""Fixed-support signed-weight permutation controls, matched final KG recipe."""
from pathlib import Path
import sys,json,hashlib,argparse,subprocess,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'final_jbhi_delayed_readout_revision/code'))
import refit as frozen
import numpy as np
import pandas as pd
import torch
OUT=ROOT/'results/reviewer_prior_weight_shuffle_20261111'
SCRIPT=Path(__file__).resolve()

def shuffled(p,tx,draw):
    rng=np.random.default_rng(202611110+draw)
    arrays=[];audit=[]
    for kind,original in [('physiology',p.cpu().numpy()),('treatment',np.asarray(tx))]:
        result=original.copy();mask=original!=0
        if kind=='physiology':
            np.testing.assert_array_equal(np.diag(original),0)
        result[mask]=rng.permutation(original[mask])
        np.testing.assert_array_equal(result!=0,mask)
        np.testing.assert_array_equal(np.sort(result.ravel()),np.sort(original.ravel()))
        assert np.any(result!=original)
        audit.append(dict(draw=draw,kind=kind,nonzero=int(mask.sum()),total=mask.size,
                          changed=int((original!=result).sum()),support_identical=True,
                          signed_weight_multiset_identical=True,sha256=hashlib.sha256(result.tobytes()).hexdigest()))
        arrays.append(result)
    return torch.tensor(arrays[0],device=p.device),arrays[1],audit

def lock():
    OUT.mkdir(mode=0o700,exist_ok=True)
    protocol=dict(model='delayed_duration_mse_1.2__0.4',folds=5,model_seed_bases=list(frozen.ex.SEEDS),
        graph_draws=3,graph_seeds=[202611110+i for i in range(3)],
        permutation='Independently permute signed nonzero weights within each matrix; zero support, node labels and diagonal remain fixed. Same graph per draw across folds and model seeds.',
        scope='Tests clinical placement of signed strengths conditional on the original edge support; does not test clinical choice of topology. Existing node-relabel controls address a different null.',
        refitting='Retrain auxiliary and endpoint stages from scratch for each graph, fold and seed with original budgets; same training-only readout selection and final frozen readout recipe. No retuning to control results.',
        inference='20000 paired patient bootstraps within original fold; 200000 patient-swap permutations; Holm6 across 3 draws x MAE/RMSE. R2 descriptive. All draws reported.',
        sha256=hashlib.sha256(SCRIPT.read_bytes()).hexdigest())
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:path.write_text(json.dumps(protocol,indent=2))
    ds,_,_,p,tx=frozen.ex.source();rows=[];edges=[]
    for draw in range(3):
        pp,tt,audit=shuffled(p,tx,draw);rows.extend(audit)
        for kind,a in [('physiology',pp.cpu().numpy()),('treatment',tt)]:
            for i,j in np.argwhere(a!=0):edges.append(dict(draw=draw,kind=kind,source_index=i,target_index=j,weight=float(a[i,j])))
    pd.DataFrame(rows).to_csv(OUT/'graph_audit.csv',index=False)
    pd.DataFrame(edges).to_csv(OUT/'shuffled_edges.csv',index=False)

def worker(fold):
    assert json.loads((OUT/'protocol.json').read_text())['sha256']==hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    torch.set_num_threads(1)
    folder=OUT/f'fold_{fold}';folder.mkdir(mode=0o700,exist_ok=True)
    if (folder/'complete.json').exists():return
    ds,raw,names,p,tx=frozen.ex.source();tr,va=frozen.ex.partitions(ds,fold)
    env,episodes=frozen.make_env(ds,raw,names,tr,va,p,tx,fold)
    choice,readers=frozen.settings();predictions=[]
    for draw in range(3):
        pp,tt,_=shuffled(p,tx,draw)
        cfg=dict(env,graph=pp.cpu().numpy(),tx=tt)
        members=[]
        for repeat in range(3):
            checkpoint=folder/f'draw_{draw}_repeat_{repeat}.pt'
            if checkpoint.exists():
                ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
                alpha=frozen.train_only_alpha(ck,cfg,ds,pp,tt,episodes)
            else:
                ck,alpha,timing=frozen.ex.trained_member(ds,pp,tt,cfg,episodes,fold,repeat)
                ck.update(train_indices=tr,test_indices=va,graph_draw=draw,repeat=repeat,timing=timing)
                torch.save(ck,checkpoint)
            np.testing.assert_array_equal(ck['train_indices'],tr)
            np.testing.assert_array_equal(ck['test_indices'],va)
            torch.testing.assert_close(ck['state']['prior'].cpu(),pp.cpu(),rtol=0,atol=0)
            torch.testing.assert_close(ck['state']['tx_prior'].cpu(),torch.as_tensor(tt),rtol=0,atol=0)
            members.append(frozen.ex.long_rmse.seed_forecasts(ds,pp,tt,cfg,ck,alpha,readers))
            print('WEIGHT_SHUFFLE_MEMBER_COMPLETE',fold,draw,repeat,flush=True)
        v=frozen.ex.ensemble(members,cfg,choice,readers)
        predictions.extend(dict(patient_index=int(i),fold=fold,draw=draw,truth=float(ds['endpoint_tbr_y'].reshape(-1)[i]),prediction=float(z)) for i,z in zip(va,v))
        pd.DataFrame(predictions).to_csv(folder/'private_predictions.csv',index=False)
    (folder/'complete.json').write_text(json.dumps(dict(status='complete',fits=9)))

def coordinate():
    pending=[i for i in range(5) if not (OUT/f'fold_{i}/complete.json').exists()];active=[]
    while pending or active:
        while pending and len(active)<2:
            fold=pending.pop(0);log=(OUT/f'fold_{fold}.log').open('a')
            proc=subprocess.Popen([sys.executable,'-u',str(SCRIPT),'worker','--fold',str(fold)],stdout=log,stderr=subprocess.STDOUT)
            active.append((proc,log,fold))
        keep=[]
        for proc,log,fold in active:
            status=proc.poll()
            if status is None:keep.append((proc,log,fold))
            else:
                log.close()
                if status:raise RuntimeError(f'Failed fold {fold}; see log')
        active=keep
        (OUT/'progress.json').write_text(json.dumps(dict(pending=pending,running=[f for _,_,f in active])))
        if active:time.sleep(3)
    print('WEIGHT_SHUFFLE_ALL45_COMPLETE',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('task',choices=['lock','worker','run']);a.add_argument('--fold',type=int);args=a.parse_args()
    if args.task=='lock':lock()
    elif args.task=='worker':worker(args.fold)
    else:coordinate()
