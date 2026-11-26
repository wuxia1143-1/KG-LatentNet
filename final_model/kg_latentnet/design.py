import numpy as np
import torch
from scipy.optimize import minimize


def _normalise_pair(a,b,q,qv):
    projection = np.linalg.lstsq(q,a,rcond=None)[0]
    a,b = a-q@projection,b-qv@projection
    spread = np.maximum(np.sqrt(np.mean(a*a,axis=0)),1e-5)
    return a/spread,b/spread


def state_bundle(model, batch, result, prior, therapy_prior):
    base = model.endpoint_features(result, batch).detach().cpu().numpy().astype(float)
    repeats = (batch["dynamic_mask"].detach().cpu().numpy() > 0).sum(1)
    return dict(base=base, lab_repeats=base*np.log1p(np.maximum(repeats-1, 0)))

def prepare(name, tr, va, b, bv, y, anchor, prior):
    assert name == "repeats_with_degree"
    b, bv, y, anchor = (np.asarray(v).reshape(-1).astype(float) for v in (b,bv,y,anchor))
    center, spread = b.mean(), max(b.std(), .05)
    z, zv = (b-center)/spread, (bv-center)/spread
    q, qv = [np.column_stack([np.ones(len(v)), v, v*v]) for v in (z,zv)]
    x, xv = _normalise_pair(tr["base"], va["base"], q, qv)
    a, av = _normalise_pair(tr["lab_repeats"], va["lab_repeats"], q, qv)
    degree = np.abs(prior).sum(0)
    penalty = np.r_[np.clip((np.median(degree)+.1)/(degree+.1), .4, 4.), np.full(a.shape[1], 4.)]
    return (np.column_stack([x,a]), np.column_stack([xv,av]), y-anchor,
            max(y.std(), 1e-6), np.ones(len(y)), penalty, None)


def estimate(name, design, alpha, query_anchor):
    x,xv,target,scale,weights,penalty,pair = design
    if alpha is None:
        return np.asarray(query_anchor).reshape(-1),np.zeros(x.shape[1]),0.
    eps = .01*scale
    mix = .1/scale

    def objective(w):
        e = x@w-target
        if name == 'huber_loss':
            k = .3*scale
            loss = np.where(np.abs(e)<=k,.5*e*e/k,np.abs(e)-.5*k)
            grad = np.clip(e/k,-1.,1.)
        elif name == 'logcosh_loss':
            k = .15*scale
            loss = k*(np.logaddexp(e/k,-e/k)-np.log(2.))
            grad = np.tanh(e/k)
        else:
            loss = np.sqrt(e*e+eps*eps)
            grad = e/loss
        value = np.mean(weights*(loss+mix*e*e))+alpha*(penalty*w)@w
        derivative = (x.T@(weights*(grad+2*mix*e)))/len(e)+2*alpha*penalty*w
        if name == 'sparse_pseudo_lasso':
            root = np.sqrt(w*w+(.002*scale)**2)
            value += .08*np.sum(root)
            derivative += .08*w/root
        if pair is not None:
            value += alpha*(w@pair@w)
            derivative += 2.*alpha*(pair@w)
        return value,derivative

    precondition = np.sqrt(np.mean(x*x,axis=0)+2.*alpha*penalty+.01)
    def reparameterized(v):
        value,grad = objective(v/precondition)
        return value,grad/precondition

    fit = minimize(reparameterized,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',
                   options=dict(ftol=1e-15,gtol=1e-9,maxiter=1600,maxls=60))
    w = fit.x/precondition
    for _ in range(30):
        value,derivative = objective(w)
        if np.max(np.abs(derivative))<=1e-6:
            break
        e = x@w-target
        if name == 'huber_loss':
            k = .3*scale
            curvature = (np.abs(e)<k)/k
        elif name == 'logcosh_loss':
            k = .15*scale
            curvature = (1.-np.tanh(e/k)**2)/k
        else:
            curvature = eps**2/np.sqrt(e*e+eps*eps)**3
        diagonal = 2.*alpha*penalty
        if name == 'sparse_pseudo_lasso':
            k = .002*scale
            diagonal = diagonal+.08*k*k/(w*w+k*k)**1.5
        hessian = (x.T*(weights*(curvature+2.*mix)))@x/len(e)+np.diag(diagonal)
        if pair is not None:
            hessian += 2.*alpha*pair
        direction = np.linalg.solve(hessian,derivative)
        step = 1.
        while step>1e-9 and objective(w-step*direction)[0]>value-1e-4*step*(derivative@direction):
            step *= .5
        w -= step*direction
    gradient = float(np.max(np.abs(objective(w)[1])))
    if gradient>3e-5 or not np.isfinite(w).all():
        raise ArithmeticError(f'{name}: convergence gradient={gradient}')
    return np.asarray(query_anchor).reshape(-1)+xv@w,w,gradient


def trajectories(model,batch,graph,tx):
    with torch.no_grad():
        out = model(batch,traces=True)
        base = state_bundle(model,batch,out,graph,tx)
        short,long = [torch.tanh(out[k]).cpu().numpy().astype(float)
                      for k in ("short_trajectory","delayed_trajectory")]
        active = ((batch["dynamic_mask"]>0).any(2)|(batch["treatment_features"]!=0).any(2)).cpu().numpy()
        t = batch["delta_time"].cpu().numpy().clip(min=0.).cumsum(1)
        end = np.where(active,t,0.).max(1)+batch["time_to_endpoint"].reshape(-1).cpu().numpy()
        position = t/np.maximum(end[:,None],1e-8)
    return base,(short,long,active,position)


def feature(view,cutoff,kind):
    short,long,active,position = view
    x = short+long
    if kind=="slope":
        n = np.maximum(active.sum(1,keepdims=True),1)
        centered = (position-(position*active).sum(1,keepdims=True)/n)*active
        return (x*centered[:,:,None]).sum(1)/(.25+(centered*centered).sum(1,keepdims=True))
    early = (position<cutoff)&active
    late = (position>=cutoff)&active
    has_both = (early.any(1)&late.any(1))[:,None]
    if kind=="smooth":
        # Temper rather than assign unit weight to events near the split.
        distance = np.minimum(np.abs(position-cutoff)/.25,1.)
        early,late = early*distance,late*distance

    def contrast(z):
        first = (z*early[:,:,None]).sum(1)/np.maximum(early.sum(1)[:,None],1.)
        second = (z*late[:,:,None]).sum(1)/np.maximum(late.sum(1)[:,None],1.)
        return (second-first)*has_both

    if kind=="split":
        return np.column_stack([contrast(short),contrast(long)])
    return contrast(x)


def encode(model,batch,env):
    with torch.no_grad():
        return state_bundle(model,batch,model(batch,traces=True),env["graph"],env["tx"])


def aggregate(pairs,sq,bounds):
    o,e = np.stack(pairs,axis=-1)
    ordinary = np.clip(o.mean(1)+np.median(e-o,axis=1),*bounds)
    signed = .5*(o+e)-sq[:,None]
    coherence = np.abs(signed.sum(1))/np.maximum(np.abs(signed).sum(1),1e-12)
    return np.clip(sq+(.5+.5*coherence)*(ordinary-sq),*bounds)


def fit_revision(design, residual, clinical_error, kind, ridge):
    def objective(coef):
        e = design @ coef - residual
        a = np.hypot(e, .04)
        if kind == "mae":
            loss, derivative = a, e / a
        elif kind == "mse":
            loss, derivative = .5 * e**2, e
        elif kind == "hybrid":
            loss, derivative = .5 * a + .25 * e**2, .5 * (e / a + e)
        elif kind == "guarded_mae":
            harmful = np.maximum(a - np.abs(clinical_error) - .04, 0.)
            loss = a + .35 * harmful**2
            derivative = (1. + .7 * harmful) * e / a
        else:
            harmful = np.maximum(a - np.abs(clinical_error) - .04, 0.)
            loss = .5 * e**2 + .5 * harmful**2
            derivative = e + harmful * e / a
        return loss.mean() + .5 * ridge * (coef @ coef), (
            design.T @ derivative / len(e) + ridge * coef)

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                      options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": 220})
    if not result.success or not np.isfinite(result.x).all():
        raise ArithmeticError(result.message)
    return result.x


def weighted_mean(z, weight):
    return (z * weight[:, :, None]).sum(axis=1) / weight.sum(axis=1).clip(min=1e-8)[:, None]


def interval_features(view):
    short, delayed, active, position = view
    order = np.arange(active.shape[1])[None, :]
    previous = np.maximum.accumulate(np.where(active, order, -1), axis=1)
    previous = np.column_stack([np.full(len(active), -1), previous[:, :-1]])
    index = previous.clip(min=0)
    dt = np.maximum(position - np.take_along_axis(position, index, axis=1), 0.) * (active & (previous >= 0))
    supported = dt.sum(axis=1) > 0
    fused = short + delayed
    average = weighted_mean(fused, active)
    before = np.take_along_axis(fused, index[:, :, None], axis=1)
    return {
        "duration": (weighted_mean(fused, dt) - average, supported),
        "soft_cap": (weighted_mean(fused, .2 * -np.expm1(-dt/.2)) - average, supported),
        "previous": (weighted_mean(before, dt) - average, supported),
        "delayed_duration": (weighted_mean(delayed, dt) - weighted_mean(delayed, active),
                             supported & (np.abs(delayed).max(axis=(1, 2)) > 1e-8)),
    }
