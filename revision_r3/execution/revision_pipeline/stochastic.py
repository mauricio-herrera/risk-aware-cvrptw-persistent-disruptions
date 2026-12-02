from __future__ import annotations
import math, numpy as np

def simulate_hawkes_ogata(cfg,rng):
    cfg.validate(); mu,a,b,H=cfg.mu,cfg.alpha_jump,cfg.beta,cfg.horizon_min
    ev=[]; t=0.; sx=0.
    while t<H:
        upper=mu+a*sx
        if upper<=0: break
        cand=t-math.log(max(rng.random(),1e-15))/upper
        if cand>H: break
        sx*=math.exp(-b*(cand-t)); actual=mu+a*sx
        if rng.random() <= actual/max(upper,1e-15): ev.append(cand); sx+=1.
        t=cand
    return np.asarray(ev,float)

def memory(events,t,cfg):
    p=np.asarray(events,float); p=p[p<t]
    return 0. if p.size==0 else float(cfg.alpha_jump*np.exp(-cfg.beta*(t-p)).sum())

def omi(events,t,cfg):
    m=memory(events,t,cfg); return 0. if cfg.mu+m<=1e-15 else float(m/(cfg.mu+m))

def multiplier(events,t,h,c): return float(np.clip(1+c.kappa*omi(events,t,h),c.clip_min,c.clip_max))

def pert_sample(lo,mode,hi,lam,rng):
    lo=float(lo); mode=float(mode); hi=float(hi)
    if hi<=lo+1e-15: return max(0.,mode)
    if not lo-1e-12 <= mode <= hi+1e-12: raise ValueError('regularized PERT mode outside bounds')
    a=1+lam*(mode-lo)/(hi-lo); b=1+lam*(hi-mode)/(hi-lo)
    return float(lo+(hi-lo)*rng.beta(a,b))

def triangular_sample(lo,mode,hi,rng):
    if hi<=lo+1e-15: return max(0.,float(mode))
    return float(rng.triangular(lo,mode,hi))

def fixed_mean_intensity_config(target_mean,beta,eta,horizon,ConfigClass):
    return ConfigClass(mu=target_mean*(1-eta),beta=beta,eta=eta,horizon_min=horizon)
