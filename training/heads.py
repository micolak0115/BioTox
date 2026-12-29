"""Locked top-3/top-5 versus full-eight fusion experiment; no test selection."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '2'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/biotox_topk_fusion_mpl')
import hashlib
import json
import time
import types
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from scipy.optimize import minimize, brentq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


from torch import nn
SEEDS = [11,22,33,44,55]
def bce(logits, y, pos_weight=None):
    mask = torch.isfinite(y)
    if not mask.any():
        raise ValueError('Empty observed-label batch')
    safe = torch.where(mask, y, torch.zeros_like(y))
    assert ((safe == 0) | (safe == 1)).all()
    losses = nn.functional.binary_cross_entropy_with_logits(logits, safe,
                            pos_weight=pos_weight, reduction='none')
    return losses[mask].mean()

from bootstrap import weighted_ap_batch

class Head(torch.nn.Module):
 def __init__(self,dim,width):
  super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(dim,width),torch.nn.ReLU(),torch.nn.Dropout(.5),torch.nn.Linear(width,12));torch.nn.init.normal_(self.net[-1].weight,std=.001);torch.nn.init.zeros_(self.net[-1].bias)
 def forward(self,x):return self.net(x)
def linear_model(x, y, offset, penalty, c):
    """Minimize summed binomial loss plus a penalty on slopes."""
    width = x.shape[1]

    def loss(params):
        if penalty == "l1":
            beta = params[1:width + 1] - params[width + 1:]
        else:
            beta = params[1:]
        eta = offset + params[0] + x @ beta
        error = expit(eta) - y
        value = np.sum(np.logaddexp(0, eta) - y * eta)
        gradient = x.T @ error
        if penalty == "l1":
            value += params[1:].sum() / c
            gradient = np.r_[gradient + 1 / c, -gradient + 1 / c]
        else:
            value += .5 * (beta @ beta) / c
            gradient += beta / c
        return value, np.r_[error.sum(), gradient]

    bounds = [(None, None)] + [(0, None)] * (2 * width) if penalty == "l1" else None
    size = 1 + (2 * width if penalty == "l1" else width)
    start = np.zeros(size)
    start[0] = brentq(lambda intercept: np.sum(expit(offset + intercept) - y),
                      -50 - np.max(offset), 50 - np.min(offset))
    for _ in range(5):
        fit = minimize(loss, start, method="L-BFGS-B", jac=True, bounds=bounds,
                       options={"maxiter": 3000, "ftol": 1e-12, "gtol": 1e-7, "maxls": 50})
        intercept = fit.x[0]
        if penalty == "l2":
            if np.abs(fit.jac).max() <= 1e-3:
                return intercept, fit.x[1:]
            start = fit.x
            continue
        beta = fit.x[1:width + 1] - fit.x[width + 1:]
        error = expit(offset + intercept + x @ beta) - y
        gradient = x.T @ error
        violation = np.where(beta != 0, np.abs(gradient + np.sign(beta) / c),
                             np.maximum(0, np.abs(gradient) - 1 / c))
        if max(abs(error.sum()), violation.max(initial=0)) <= 1e-3:
            return intercept, beta
        # Equivalent slopes can have overlapping positive and negative parts.
        # Restart from their canonical split if relative objective change stops the solver early.
        start = np.r_[intercept, np.maximum(beta, 0), np.maximum(-beta, 0)]
    raise RuntimeError(f"{penalty} optimality check failed at C={c}: {fit.message}")
def macro(y,p,tasks,scope):
 scores=[]
 for k,t in enumerate(tasks):
  if scope!='ALL' and not str(t).startswith(scope):continue
  m=np.isfinite(y[:,k]);assert len(np.unique(y[m,k]))==2;scores.append(average_precision_score(y[m,k],p[m,k]))
 assert len(scores)==(12 if scope=='ALL' else 7 if scope=='NR' else 5)
 return float(np.mean(scores))

def predict(model,x,offset):
 if isinstance(model,list):return np.mean([predict(m,x,offset) for m in model],axis=0)
 if model['type']=='linear':z=x@model['coef']+model['intercept']
 else:
  net=Head(model['dim'],model['width']);net.load_state_dict(model['state']);net.eval()
  with torch.no_grad():z=net(torch.tensor(x,dtype=torch.float32)).numpy()
 return expit(z+offset)

def mlp(x,y,xv,yv,off,ov,scope,tasks,width,seed,path,fixed_epoch=None):
 torch.manual_seed(seed);net=Head(x.shape[1],width);initial=net.net[0].weight.detach().clone();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01);xt=torch.tensor(x);yt=torch.tensor(y,dtype=torch.float32);vt=torch.tensor(xv);ot=torch.tensor(off,dtype=torch.float32);best=-np.inf;epochbest=0;hist=[];gradient=None;state=None
 for epoch in range(201 if fixed_epoch is None else fixed_epoch+1):
  if epoch:
   net.train();opt.zero_grad(set_to_none=True);loss=bce(net(xt)+ot,yt);loss.backward()
   if epoch==1:gradient=float(net.net[0].weight.grad.norm());assert gradient>0
   opt.step()
  if epoch%5==0 or epoch==1 or epoch==fixed_epoch:
   net.eval()
   with torch.no_grad():z=net(vt).numpy()+ov;score=macro(yv,expit(z),tasks,scope);tl=float(bce(net(xt)+ot,yt));vl=float(bce(torch.tensor(z),torch.tensor(yv)))
   hist.append(dict(epoch=epoch,train_BCE=tl,valid_BCE=vl,valid_AP=score))
   if score>best+1e-8 or fixed_epoch is not None:best=score;epochbest=epoch;state={k:v.detach().clone() for k,v in net.state_dict().items()}
  if fixed_epoch is None and epoch>=50 and epoch-epochbest>=40:break
 pd.DataFrame(hist).to_csv(path,sep='\t',index=False)
 return dict(type='mlp',dim=x.shape[1],width=width,seed=seed,state=state,best_epoch=epochbest,epochs_run=epoch,first_hidden_gradient=gradient,selected_hidden_weight_change=float((state['net.0.weight']-initial).norm()))

def fit_cfg(c,x,y,xv,yv,off,ov,scope,tasks,folder,prefix,fixed_epochs=None):
 if c['family']=='MLP':return [mlp(x,y,xv,yv,off,ov,scope,tasks,c['width'],seed,folder/f'{prefix}_seed{seed}.tsv',None if fixed_epochs is None else fixed_epochs[i]) for i,seed in enumerate(SEEDS)]
 coefs=[];inter=[]
 for k in range(12):
  m=np.isfinite(y[:,k]);assert len(np.unique(y[m,k]))==2
  if np.any(off):a,b=linear_model(x[m].astype(float),y[m,k],off[m,k].astype(float),'l1' if c['family']=='LASSO' else 'l2',c['C'])
  else:
   model=LogisticRegression(penalty='l1' if c['family']=='LASSO' else 'l2',C=c['C'],solver='liblinear',tol=1e-6,max_iter=5000,random_state=11).fit(x[m],y[m,k]);assert model.n_iter_[0]<5000;a,b=float(model.intercept_[0]),model.coef_[0]
  inter.append(a);coefs.append(b)
 return dict(type='linear',coef=np.asarray(coefs).T,intercept=np.asarray(inter))
