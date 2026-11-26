"""Purely clinical two-coefficient MAE calibration, without teacher predictions."""
import numpy as np
from scipy.optimize import minimize


def fit(b,y,offset,mse_weight=.1):
    b=np.asarray(b,dtype=float).reshape(-1);y=np.asarray(y,dtype=float).reshape(-1);offset=np.asarray(offset,dtype=float).reshape(-1)
    center=float(b.mean());spread=max(float(b.std()),.05);q=np.column_stack([np.ones(len(b)),(b-center)/spread])
    scale=max(float(y.std()),.05);epsilon=.005*scale
    def objective(w):
        e=offset+q@w-y;root=np.sqrt(e*e+epsilon*epsilon)
        value=np.mean((root-epsilon)/scale+mse_weight*e*e/(scale*scale))
        gradient=q.T@(e/root/scale+2*mse_weight*e/(scale*scale))/len(y)
        return value,gradient
    result=minimize(objective,np.array([np.median(y-offset),0.]),jac=True,method='L-BFGS-B',
        options=dict(maxiter=1000,ftol=1e-13,gtol=1e-9,maxls=80))
    gradient=float(np.max(abs(objective(result.x)[1])))
    if not np.isfinite(result.x).all() or gradient>1e-5:raise ArithmeticError('Clinical MAE calibration did not converge')
    return dict(center=center,spread=spread,coefficients=result.x,mse_weight=mse_weight,gradient_max=gradient)


def predict(model,b,offset):
    b=np.asarray(b,dtype=float).reshape(-1);q=np.column_stack([np.ones(len(b)),(b-model['center'])/model['spread']])
    return np.asarray(offset,dtype=float).reshape(-1)+q@model['coefficients']
