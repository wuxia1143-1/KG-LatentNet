import random
import time
import numpy as np
import torch
from .encoder import AlignedResponseKG, PriorResponseKG, lab_schema, make_model
from .residual_head import fit, predict
from .design import prepare, estimate, encode

SEEDS = (20261030, 20261130, 20261230)
ALPHAS = (None, .01, .1, 1., 10., 100.)


def support_predict(features,baseline,y,offset,support,query,query_offset,alpha=10.):
    f=features.double();b=baseline.reshape(-1).double();y=y.reshape(-1).double()
    center=b[support].mean();scale=b[support].std(unbiased=False).clamp_min(.05)
    qb=(b-center)/scale;q=torch.stack([torch.ones_like(qb),qb,qb*qb],1)
    projection=torch.linalg.pinv(q[support])@f[support];residual=f-q@projection
    spread=residual[support].square().mean(0).clamp_min(1e-10).sqrt();x=residual/spread
    target=y[support]-offset.double();design=x[support];n=len(support)
    sigma=y[support].std(unbiased=False).clamp_min(1e-6);mix=.1/sigma;epsilon=.01*sigma
    coefficient=torch.zeros(f.shape[1],dtype=torch.float64,device=f.device)
    identity=torch.eye(f.shape[1],dtype=torch.float64,device=f.device)
    for _ in range(12):
        error=design@coefficient-target;weight=mix+.5/torch.sqrt(error.square()+epsilon.square())
        coefficient=torch.linalg.solve(design.T@(weight[:,None]*design)+n*alpha*identity,design.T@(weight*target))
    return query_offset.double()+x[query]@coefficient


def mix_gradients(main,aux,parameters,target_ratio=.1):
    gm=torch.autograd.grad(main,parameters,retain_graph=True,allow_unused=True)
    ga=torch.autograd.grad(aux,parameters,allow_unused=True)
    shared=[i for i,(m,a) in enumerate(zip(gm,ga)) if m is not None and a is not None]
    aa=main.new_zeros(());ab=aa.clone();bb=aa.clone()
    for i in shared:
        aa=aa+gm[i].square().sum();ab=ab+(gm[i]*ga[i]).sum();bb=bb+ga[i].square().sum()
    if not torch.isfinite(aa+ab+bb):raise ValueError('Nonfinite shared gradient')
    coefficient=ab.clamp(max=0.)/aa.clamp_min(1e-20)
    projected={i:ga[i]-coefficient*gm[i] for i in shared}
    norm=main.new_zeros(())
    for a in projected.values():norm=norm+a.square().sum()
    valid=(aa>1e-20)&(norm>1e-20)
    weight=torch.where(valid,target_ratio*aa.sqrt()/norm.sqrt().clamp_min(1e-10),torch.zeros_like(aa))
    for i,p in enumerate(parameters):
        if i in projected:p.grad=gm[i]+weight*projected[i]
        elif gm[i] is not None:p.grad=gm[i]
        elif ga[i] is not None:p.grad=weight*ga[i]
        else:p.grad=None
    return dict(auxiliary_weight=float(weight),conflict=bool(ab<0),
        cosine_before=float(ab/(aa*bb).sqrt().clamp_min(1e-20)),
        achieved_shared_norm_ratio=float(weight*norm.sqrt()/aa.sqrt().clamp_min(1e-10)))


def fit_aligned(ds,train,target,p,tx,seed,mode,kind,initial_state,head_cv,epochs=24):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    model=AlignedResponseKG(train['static_features'].shape[1],p.cpu(),tx,lab_schema(ds),mode=mode,
      confidence=kind['confidence'],reliability=kind['reliability']).to(p.device)
    model.load_observation_pretrain(initial_state)
    avg=AlignedResponseKG(train['static_features'].shape[1],p.cpu(),tx,lab_schema(ds),mode=mode,
      confidence=kind['confidence'],reliability=kind['reliability']).to(p.device);avg.load_state_dict(model.state_dict())
    for value in avg.parameters():value.requires_grad_(False)
    params=[value for value in model.parameters() if value.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=.002,weight_decay=.01)
    scale=max(float(target.std(unbiased=False)),1e-6)
    episodes=[(torch.tensor(s,device=p.device),torch.tensor(q,device=p.device),
      torch.tensor(cs,device=p.device),torch.tensor(cq,device=p.device)) for s,q,cs,cq in head_cv]
    start=time.perf_counter()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True);o=model(train);f=model.endpoint_features(o,train);loss=[]
        for s,q,cs,cq in episodes:
            pred=support_predict(f,train['baseline_tbr_b'],target,cs,s,q,cq,10.)
            error=pred-target[q].double()
            loss.append(torch.sqrt(error.square()+(.01*scale)**2).mean()+.1*error.square().mean()/scale)
        main=torch.stack(loss).mean().to(f.dtype)+o['prior_penalty']
        if not torch.isfinite(main+o['aux_loss']):raise ArithmeticError('Nonfinite aligned fit')
        mix_gradients(main,o['aux_loss'],params,.1);torch.nn.utils.clip_grad_norm_(params,1.);optimizer.step()
        with torch.no_grad():
            for q,r in zip(avg.parameters(),model.parameters()):q.lerp_(r,.1)
    return avg.eval(),dict(epochs=epochs,seed=seed,mode=mode,fit_seconds=time.perf_counter()-start,
      parameters=sum(v.numel() for v in model.parameters()),endpoint_aux_gradient_ratio=.1)


def train_only_alpha(ck,env,ds,p,tx,episodes):
    # Recreate the original reference alpha selection under the original
    # (unit-width) state and clinical offsets. No outer labels enter.
    model = make_model(ds,env["train"],p,tx,ck).eval()
    features = encode(model,env["train"],env)
    trials = []
    for s,q,cs,cq in episodes:
        ft,fv = [{k:v[idx] for k,v in features.items()} for idx in (s,q)]
        d = prepare("repeats_with_degree",ft,fv,env["b"][s],env["b"][q],env["y"][s],cs,env["graph"])
        trials.append((d,cq,env["y"][q],np.quantile(env["y"][s],[.005,.995])))
    rows = []
    for alpha in ALPHAS:
        err = np.concatenate([np.clip(estimate("repeats_with_degree",d,alpha,c)[0],*bd)-y
                              for d,c,y,bd in trials])
        rows.append((float(np.abs(err).mean()),float(np.mean(err**2)),ALPHAS.index(alpha),alpha))
    return min(rows)[-1]


def pretrain(ds, batch, p, tx, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = PriorResponseKG(batch['static_features'].shape[1], p.cpu(), tx, lab_schema(ds), 'full').to(p.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.01)
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        out = model(batch)
        (out['aux_loss']+out['prior_penalty']).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    if p.is_cuda:
        torch.cuda.synchronize(p.device)
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def trained_member(ds, p, tx, env, episodes, fold, repeat):
    seed = SEEDS[repeat]+fold
    tick = time.perf_counter()
    initial = pretrain(ds, env['train'], p, tx, seed)
    pretrain_seconds = time.perf_counter()-tick
    y = env['y']
    model, info = fit_aligned(ds, env['train'], torch.tensor(y, device=p.device), p, tx, seed,
                              'full', dict(confidence=True, reliability=True), initial, episodes)
    with torch.no_grad():
        features = model.endpoint_features(model(env['train']), env['train']).cpu().numpy()
    trials = []
    for alpha in ALPHAS:
        errors = []
        for s, q, cs, cq in episodes:
            h = fit(features[s], env['b'][s], y[s], cs, alpha)
            bounds = np.quantile(y[s], [.005, .995])
            errors.extend(np.clip(predict(h, features[q], env['b'][q], cq), *bounds)-y[q])
        trials.append((np.abs(errors).mean(), np.square(errors).mean(), ALPHAS.index(alpha)))
    ck = dict(state=model.state_dict(), mode='full', head={'alpha': ALPHAS[min(trials)[-1]]})
    extra_alpha = train_only_alpha(ck, env, ds, p, tx, episodes)
    return ck, extra_alpha, dict(pretrain_s=pretrain_seconds, aligned_s=info['fit_seconds'])
