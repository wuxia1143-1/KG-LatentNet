"""Refit the new author-core baselines on the frozen 444-patient folds."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
os.umask(0o077)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "reviewer1_2_final_cost_learning"))
import experiment as frozen
from filelock import FileLock
import numpy as np
import torch
from src.data.preprocessing import fit_preprocess, apply_preprocess
from endpoint_models import MODELS

SEEDS = (20261030, 20261130, 20261230)
PRETRAIN = {"vimts": 4, "tfmixer": 0, "llapdiff": 16}
MICRO = {"vimts": 8, "tfmixer": 32, "llapdiff": 32}
MAX_EPOCHS, PATIENCE, BATCH_SIZE = 45, 8, 32


def data():
    ds, _, _, _, _ = frozen.source()
    assert len(ds["patient_id"]) == 444
    drop = [44, 45]
    assert ds["static_features"].shape[1] == 49
    assert not np.isfinite(ds["static_features"][:, drop]).any()
    keep = np.ones(49, dtype=bool)
    keep[drop] = False
    names = dict(ds["feature_names"], static_features=[
        label for label, selected in zip(ds["feature_names"]["static_features"], keep) if selected])
    return dict(ds, static_features=ds["static_features"][:, keep].copy(), feature_names=names)


def pack(ds, support, requested, device):
    prep = fit_preprocess(ds, support)
    center = float(ds["endpoint_tbr_y"][support].mean())
    scale = max(float(ds["endpoint_tbr_y"][support].std()), .05)
    archive = []
    for indices in requested:
        proc = apply_preprocess(ds, prep, indices)
        dyn = proc["dynamic_features"].astype(np.float32)
        mask = (proc["dynamic_mask"] > 0)
        therapy = proc["treatment_features"].astype(np.float32)
        active = mask.any(2) | (therapy != 0).any(2)
        clock = np.cumsum(np.maximum(ds["delta_time"][indices], 0), axis=1)
        final_gap = ds["time_to_endpoint"][indices].reshape(-1)
        last = np.where(active, clock, 0).max(1)
        query = (last + final_gap) / 24
        present = np.isfinite(ds["static_features"][indices])
        baseline = (ds["baseline_tbr_b"][indices].reshape(-1) - center) / scale
        n, visits, measurements = dyn.shape
        assert measurements == 31 and therapy.shape == (n, visits, 7)
        history = np.zeros((n, visits + 1, measurements + 8), np.float32)
        observed = np.zeros_like(history)
        history[:, 0, -1] = baseline
        observed[:, 0, -1] = 1
        history[:, 1:, :measurements] = np.where(mask, dyn, 0)
        observed[:, 1:, :measurements] = mask
        history[:, 1:, measurements:-1] = therapy
        observed[:, 1:, measurements:-1] = active[:, :, None]
        timeline = np.column_stack((np.zeros(n), np.minimum(clock / 24, query[:, None])))
        static = np.column_stack((proc["static_features"], present, baseline, query, final_gap / 24))
        x = dict(values=history, mask=observed, times=timeline[:, :, None],
                 query=query[:, None, None], context=static)
        assert all(np.isfinite(v).all() for v in x.values())
        assert np.all(np.diff(timeline,axis=1) >= -1e-6)
        assert np.all(timeline<=query[:,None]+1e-6)
        inputs = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k,v in x.items()}
        y = (ds["endpoint_tbr_y"][indices].reshape(-1)-center)/scale
        archive.append((inputs,torch.as_tensor(y,dtype=torch.float32,device=device)))
    return archive,center,scale


def take(x, indices):
    return {k:v[indices] for k,v in x.items()}


def autocast(name):
    return torch.autocast("cuda", dtype=torch.bfloat16) if name=="vimts" else nullcontext()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_epoch(name, model, x, y, optimizer, *, pretrain=False):
    model.train()
    criterion = model.pretrain_loss if pretrain else model.loss
    parameters = [p for p in model.parameters() if p.requires_grad]
    for indices in torch.randperm(len(y), device=y.device).split(BATCH_SIZE):
        optimizer.zero_grad(set_to_none=True)
        for group in indices.split(MICRO[name]):
            with autocast(name):
                loss = criterion(take(x,group), y[group])
            if not torch.isfinite(loss):
                raise ArithmeticError(f"{name}: nonfinite training loss")
            (loss * (len(group)/len(indices))).backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
        optimizer.step()


@torch.no_grad()
def predict(name, model, x, seed):
    model.eval()
    generator = torch.Generator(device=x["values"].device).manual_seed(seed + 2000)
    values = []
    for start in range(0, len(x["values"]), MICRO[name]):
        with autocast(name):
            value = model.predict(take(x, slice(start,start+MICRO[name])), generator)
        values.append(value.float().cpu().numpy())
    result=np.concatenate(values)
    if result.shape!=(len(x["values"]),) or not np.isfinite(result).all():
        raise ValueError(f"{name}: invalid predictions")
    return result


def fit(name, train, seed, epochs, val=None, smoke=False):
    x, y = train
    seed_all(seed)
    model = MODELS[name](x["context"].shape[1], x["values"].shape[2], x["values"].shape[1]).to(y.device)
    if PRETRAIN[name]:
        pre_optimizer = torch.optim.Adam(
            (p for p in model.parameters() if p.requires_grad),
            lr=.0001 if name=="vimts" else .0007, weight_decay=.00001)
        for epoch in range(1 if smoke else PRETRAIN[name]):
            train_epoch(name, model, x, y, pre_optimizer, pretrain=True)
        if name=="llapdiff":
            model.finish_pretraining(y)
    lr = .0001 if name=="vimts" else .0007
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                  lr=lr, weight_decay=.00001)
    best_epoch, best, wait = 0, float("inf"), 0
    for epoch in range(1,epochs+1):
        train_epoch(name, model, x, y, optimizer)
        if val is None:
            continue
        vx,vy = val
        error=float(np.abs(predict(name, model, vx, seed)-vy.cpu().numpy()).mean())
        if error<best:
            best_epoch,best,wait=epoch,error,0
        else:
            wait+=1
        if wait>=PATIENCE:
            break
    return model, dict(best_epoch=best_epoch or epochs, epochs_run=epoch,
                        validation_mae_standardized=best if val is not None else None,
                        parameters=sum(p.numel() for p in model.parameters()))


def write_npz(path, **array):
    pending = path.with_suffix(".pending")
    with pending.open("wb") as stream:
        np.savez(stream,**array)
    pending.replace(path)


def work(name, fold, smoke=False):
    torch.set_num_threads(1)
    ds = data()
    dev,test = frozen.partitions(ds,fold)
    assert len(dev)+len(test)==444 and not np.intersect1d(dev,test).size
    lookup={str(p):i for i,p in enumerate(ds["patient_id"])}
    split=json.loads((ROOT/f"data/splits/fold_{fold}.json").read_text())
    support,validation = [np.array([lookup[str(p)] for p in split[key]])
                          for key in ("train_patient_ids","val_patient_ids")]
    assert set(support)|set(validation)==set(dev) and not np.intersect1d(support,validation).size
    evaluation_y=ds["endpoint_tbr_y"].reshape(-1)
    clip=np.quantile(evaluation_y[dev],[.005,.995])
    if smoke:
        support,validation,dev,test = support[:16],validation[:8],dev[:24],test[:8]
    part,_,_ = pack(ds, support, (support,validation), torch.device("cuda"))
    final,center,scale = pack(ds, dev, (dev,test), torch.device("cuda"))
    print("FOLD_START",name,fold,flush=True)
    out=HERE/"private_folds"
    out.mkdir(exist_ok=True)
    preds, budgets = [], []
    for r,base in enumerate(SEEDS[:1] if smoke else SEEDS):
        path=out/f"{name}_{fold}_{r}.npz"
        seed=base+fold
        if smoke or not path.exists():
            start=time.monotonic()
            model,selection=fit(name,part[0],seed,1 if smoke else MAX_EPOCHS,
                                val=part[1],smoke=smoke)
            del model
            print("SELECTED",name,fold,r,selection,flush=True)
            model,_=fit(name,final[0],seed,selection["best_epoch"],smoke=smoke)
            value=np.clip(predict(name,model,final[1][0],seed)*scale+center,*clip)
            del model
            print("SEED_DONE",name,fold,r,round(time.monotonic()-start,2),flush=True)
            if not smoke:
                write_npz(path,pred=value,test=test,truth=evaluation_y[test],epoch=selection["best_epoch"])
            else:
                print("SMOKE_OK",name,flush=True)
                return
        with np.load(path) as record:
            np.testing.assert_array_equal(record["test"],test)
            np.testing.assert_array_equal(record["truth"],evaluation_y[test])
            preds.append(record["pred"].astype(float))
            budgets.append(record["epoch"].item())
    write_npz(out/f"{name}_{fold}.npz",test=test,truth=evaluation_y[test],
              pred=np.mean(preds,axis=0),seed_predictions=np.stack(preds),epochs=budgets)
    print("FOLD_DONE",name,fold,flush=True)


def coordinate(model_filter, gpus):
    from collections import deque

    logs=HERE/"logs"
    logs.mkdir(exist_ok=True)
    queue=deque((name,fold) for name in model_filter for fold in range(5))
    running={}
    errors=[]
    while queue or running:
        for gpu in gpus:
            if gpu in running:
                proc,log,name,fold=running[gpu]
                if proc.poll() is None:
                    continue
                log.close()
                del running[gpu]
                if proc.returncode:
                    errors.append((name,fold))
            if not queue:
                continue
            name,fold=queue.popleft()
            log=(logs/f"{name}_{fold}.log").open("a")
            proc=subprocess.Popen([sys.executable,"-u",__file__,"--model",name,"--fold",str(fold)],
                                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
            running[gpu]=(proc,log,name,fold)
        if running:
            time.sleep(2)
    if errors:
        raise RuntimeError(f"Failed fold jobs: {errors}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=MODELS)
    parser.add_argument("--fold",type=int,choices=range(5),default=0)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--coordinate",nargs="+",choices=MODELS)
    parser.add_argument("--gpus",nargs="+",type=int,default=[0,1])
    args=parser.parse_args()
    if args.coordinate:
        coordinate(args.coordinate,args.gpus)
    elif args.smoke:
        work(args.model,args.fold,True)
    else:
        directory=HERE/"private_folds"
        directory.mkdir(exist_ok=True)
        with FileLock(str(directory/f"{args.model}_{args.fold}.lock")):
            if not (directory/f"{args.model}_{args.fold}.npz").exists():
                work(args.model,args.fold)
