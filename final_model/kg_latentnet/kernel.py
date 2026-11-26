"""Semiparametric kernel ridge on frozen KG states; conditional head selection.

The linear smoother LOOCV is conditional on the already fitted representation
and fixed input transformations. It is not OOF evaluation of the whole neural
learner. Independent patient validation is performed by the pilot driver.
"""
import numpy as np
from scipy.spatial.distance import cdist


def fit_kernel_head(f,b,y):
    f=np.asarray(f,dtype=float);b=np.asarray(b,dtype=float).reshape(-1);y=np.asarray(y,dtype=float).reshape(-1);n=len(y)
    center=f.mean(0);spread=np.maximum(f.std(0),1e-6);x=np.clip((f-center)/spread,-5.,5.)
    bc=float(b.mean());bs=max(float(b.std()),.05);q=np.column_stack([np.ones(n),(b-bc)/bs]);pinv=np.linalg.pinv(q)
    hat=q@pinv;r=np.eye(n)-hat;theta=pinv@y;residual=r@y
    base_loo=(y-q@theta)/np.maximum(1-np.diag(hat),1e-8)
    goals=(max(float(np.abs(base_loo).mean()),1e-8),max(float(np.sqrt(np.mean(base_loo**2))),1e-8))
    dist=cdist(x,x,'sqeuclidean');positive=dist[np.triu_indices(n,1)];positive=positive[positive>1e-12]
    median=float(np.sqrt(np.median(positive))) if len(positive) else 1.
    best=dict(score=1.,kernel_used=False,linear=theta,weights=np.zeros(n),length=median,alpha=None)
    records=[dict(length_multiplier=0.,alpha=np.nan,loo_mae=goals[0],loo_rmse=goals[1],selection_score=1.,kernel_used=False)]
    for multiplier in [.5,1.,2.]:
        length=max(median*multiplier,1e-6);k=np.exp(-dist/(2*length*length));kr=r@k@r;kr=(kr+kr.T)*.5
        eigen,u=np.linalg.eigh(kr);eigen=np.maximum(eigen,0.)
        for alpha in [.001,.01,.1,1.]:
            total=n*alpha;inverse=1/(eigen+total);coeff=u@(inverse*(u.T@residual))
            correction=kr@coeff;fitted=q@theta+correction
            diagonal=np.diag(hat)+(u*u)@(eigen*inverse)
            loo=(y-fitted)/np.maximum(1-diagonal,1e-8)
            mae=float(np.abs(loo).mean());rmse=float(np.sqrt(np.mean(loo*loo)));score=max(mae/goals[0],rmse/goals[1])
            records.append(dict(length_multiplier=multiplier,alpha=alpha,loo_mae=mae,loo_rmse=rmse,selection_score=score,kernel_used=True))
            if score<best['score']-1e-12:
                weights=r@coeff;linear=theta-pinv@k@weights
                assert np.max(np.abs(q.T@correction))/n<1e-8
                best=dict(score=score,kernel_used=True,linear=linear,weights=weights,length=length,alpha=alpha)
    best.update(feature_center=center,feature_scale=spread,support_features=x,b_center=bc,b_scale=bs,training_patients=n)
    return best,records


def predict_kernel_head(model,f,b):
    x=np.clip((np.asarray(f,dtype=float)-model['feature_center'])/model['feature_scale'],-5.,5.)
    q=np.column_stack([np.ones(len(x)),(np.asarray(b).reshape(-1)-model['b_center'])/model['b_scale']])
    if not model['kernel_used']:return q@model['linear']
    k=np.exp(-cdist(x,model['support_features'],'sqeuclidean')/(2*model['length']**2))
    return q@model['linear']+k@model['weights']
