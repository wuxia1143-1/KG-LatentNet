"""Endpoint adaptations: real GRU-D decay and a common safe clinical readout."""
from typing import Dict,Optional
import torch
from torch import nn,Tensor


class DecayGRUD(nn.Module):
    """Che2018 input/hidden decay, with treatment/static regression adaptation.

    Input mean is0 because every biological channel is standardized TRAIN-only.
    Per-channel elapsed time is accumulated until that channel is observed.
    """
    def __init__(self,static_dim,dynamic_dim,treatment_dim,hidden_dim=32):
        super().__init__(); self.hidden_dim=hidden_dim
        self.input_decay_weight=nn.Parameter(torch.full((dynamic_dim,),.1))
        self.input_decay_bias=nn.Parameter(torch.zeros(dynamic_dim))
        self.hidden_decay=nn.Linear(dynamic_dim,hidden_dim)
        nn.init.uniform_(self.hidden_decay.weight,0.,.1); nn.init.zeros_(self.hidden_decay.bias)
        self.cell=nn.GRUCell(2*dynamic_dim+treatment_dim+1,hidden_dim)
        self.head=nn.Sequential(nn.Linear(hidden_dim+static_dim+1,hidden_dim),nn.ReLU(),nn.Linear(hidden_dim,1))

    def forward(self,batch:Dict[str,Tensor],prior_matrix:Optional[Tensor]=None)->Dict[str,Tensor]:
        x,mask,a,dt=batch['dynamic_features'],batch['dynamic_mask'],batch['treatment_features'],batch['delta_time']
        b,t,d=x.shape; last=torch.zeros(b,d,device=x.device,dtype=x.dtype)
        elapsed=torch.zeros_like(last); h=torch.zeros(b,self.hidden_dim,device=x.device,dtype=x.dtype)
        gx=torch.ones_like(last); gh=torch.ones_like(h)
        for k in range(t):
            elapsed=elapsed+dt[:,k:k+1].clamp_min(0.)
            gx=torch.exp(-torch.relu(elapsed*self.input_decay_weight+self.input_decay_bias))
            gh=torch.exp(-torch.relu(self.hidden_decay(elapsed)))
            observed=mask[:,k]; imputed=observed*x[:,k]+(1-observed)*gx*last
            input=torch.cat([imputed,observed,a[:,k],dt[:,k:k+1]],-1)
            next_h=self.cell(input,h*gh)
            active=observed.sum(-1,keepdim=True).gt(0)|a[:,k].abs().sum(-1,keepdim=True).gt(0)
            h=torch.where(active,next_h,h)
            last=torch.where(observed>0,x[:,k],last)
            elapsed=torch.where(observed>0,torch.zeros_like(elapsed),elapsed)
        pred=self.head(torch.cat([h,batch['static_features'],batch['baseline_tbr_b']],-1)).reshape(-1)
        return dict(y_pred=pred,hidden_state=h,input_decay=gx,hidden_decay=gh)


class CommonEndpointReadout(nn.Module):
    """Author adapter output + all safe baseline tabular features.

    This is explicitly a task adaptation, not an unmodified author architecture.
    Residual is unbounded; no clinical forest or outcome-fitted test calibrator.
    """
    def __init__(self,body,tabular_dim,hidden_dim):
        super().__init__(); self.body=body
        self.endpoint=nn.Sequential(nn.Linear(tabular_dim+1,hidden_dim),nn.GELU(),nn.Dropout(.1),nn.Linear(hidden_dim,1))
        nn.init.zeros_(self.endpoint[-1].weight); nn.init.zeros_(self.endpoint[-1].bias)

    def forward(self,batch,prior_matrix=None):
        pred=self.body(batch,prior_matrix=prior_matrix)
        if isinstance(pred,dict): pred=pred['y_pred']
        pred=pred.reshape(-1,1)
        correction=self.endpoint(torch.cat([pred,batch['tabular_features']],-1)).reshape(-1)
        return batch['baseline_tbr_b'].reshape(-1)+correction
