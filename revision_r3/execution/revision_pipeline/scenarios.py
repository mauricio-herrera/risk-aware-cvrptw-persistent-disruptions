from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json, numpy as np
from .stochastic import simulate_hawkes_ogata,pert_sample,triangular_sample

@dataclass(frozen=True)
class Scenario:
    scenario_id:int; seed:int; events:np.ndarray; base_tt_min:np.ndarray

@dataclass
class ScenarioBank:
    day:int; hawkes:object; cfg:object; scenarios:list
    def __len__(self): return len(self.scenarios)
    def subset(self,idx): return ScenarioBank(self.day,self.hawkes,self.cfg,[self.scenarios[int(i)] for i in idx])
    def save(self,path):
        p=Path(path); p.mkdir(parents=True,exist_ok=True)
        (p/'metadata.json').write_text(json.dumps({'day':self.day,'n':len(self),'hawkes':self.hawkes.__dict__,'scenario':self.cfg.__dict__,'seeds':[s.seed for s in self.scenarios]},indent=2))
        for s in self.scenarios: np.savez_compressed(p/f'scenario_{s.scenario_id:05d}.npz',events=s.events,base_tt_min=s.base_tt_min,seed=s.seed)

def generate_bank(d,h,cfg,n,master_seed):
    seq=np.random.SeedSequence(master_seed); children=seq.spawn(n); out=[]
    for sid,ch in enumerate(children):
        rng=np.random.default_rng(ch); seed=int(ch.generate_state(1,dtype=np.uint64)[0]%(2**63-1))
        base=np.zeros((d.n_nodes,d.n_nodes),float)
        for i in range(d.n_nodes):
            for j in range(d.n_nodes):
                if i==j: continue
                lo,mo,hi=d.time_lower[i,j],d.time_mode[i,j],d.time_upper[i,j]
                base[i,j]=pert_sample(lo,mo,hi,cfg.pert_lambda,rng) if cfg.method=='pert' else triangular_sample(lo,mo,hi,rng)
        out.append(Scenario(sid,seed,simulate_hawkes_ogata(h,rng),base))
    return ScenarioBank(d.day,h,cfg,out)
