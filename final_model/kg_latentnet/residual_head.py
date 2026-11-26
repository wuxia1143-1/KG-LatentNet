"""Shared or softly coupled branch readout; no train/test pooling."""
import numpy as np


def fit(features,baseline,y,offset,alpha,split=False,coupling=1.):
    f=np.asarray(features,dtype=float);b=np.asarray(baseline).reshape(-1);y=np.asarray(y).reshape(-1)
    bc=float(b.mean());bs=max(float(b.std()),.05);q=np.column_stack([np.ones(len(b)),(b-bc)/bs,((b-bc)/bs)**2])
    projection=np.linalg.lstsq(q,f,rcond=None)[0];r=f-q@projection
    variance=np.mean(r*r,axis=0)
    if split:
        d=f.shape[1]//2;assert f.shape[1]==2*d
        covariance=np.mean(r[:,:d]*r[:,d:],axis=0)
        common=np.sqrt(variance[:d]+variance[d:]+2*np.maximum(covariance,0.))
        spread=np.tile(np.maximum(common,1e-5),2)
        eye=np.eye(d);regularizer=.5*np.eye(2*d)+coupling*np.block([[eye,-eye],[-eye,eye]])
    else:
        spread=np.maximum(np.sqrt(variance),1e-5);regularizer=np.eye(f.shape[1])
    x=r/spread;coef=np.zeros(x.shape[1]);target=y-np.asarray(offset).reshape(-1)
    if alpha is not None:
        scale=max(float(np.std(y)),1e-6);mix=.1/scale;eps=.01*scale
        for _ in range(80):
            error=x@coef-target;weight=mix+.5/np.sqrt(error*error+eps*eps)
            updated=np.linalg.solve(x.T@(weight[:,None]*x)+len(x)*alpha*regularizer,x.T@(weight*target))
            if np.max(np.abs(updated-coef))<1e-9:
                coef=updated;break
            coef=updated
        # IRLS may converge slowly near an absolute-loss knot. Finish the SAME
        # strictly convex objective by damped Newton, not by changing the loss.
        def objective(beta):
            e=x@beta-target;root=np.sqrt(e*e+eps*eps)
            value=np.mean(root+mix*e*e)+alpha*beta@regularizer@beta
            gradient=x.T@(e/root+2*mix*e)/len(x)+2*alpha*regularizer@beta
            curvature=eps*eps/(root**3)+2*mix
            hessian=x.T@(curvature[:,None]*x)/len(x)+2*alpha*regularizer
            return value,gradient,hessian
        for _ in range(60):
            value,gradient,hessian=objective(coef)
            if np.max(np.abs(gradient))<1e-7:break
            direction=np.linalg.solve(hessian,gradient);step=1.
            while step>1e-10:
                candidate=coef-step*direction
                if objective(candidate)[0]<=value-1e-4*step*(gradient@direction):break
                step*=.5
            coef=candidate
        if not np.isfinite(coef).all() or np.max(np.abs(objective(coef)[1]))>1e-5:
            raise ArithmeticError('Residual convex head failed convergence check')
    return dict(center=bc,scale=bs,projection=projection,spread=spread,coefficient=coef,
                alpha=alpha,split=split,coupling=coupling)


def predict(head,features,baseline,offset):
    b=(np.asarray(baseline).reshape(-1)-head['center'])/head['scale']
    q=np.column_stack([np.ones(len(b)),b,b*b]);x=(features-q@head['projection'])/head['spread']
    return np.asarray(offset).reshape(-1)+x@head['coefficient']
