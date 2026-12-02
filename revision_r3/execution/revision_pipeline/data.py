from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pandas as pd

@dataclass(frozen=True)
class DayData:
    day:int
    distance_km:np.ndarray
    time_opt_raw:np.ndarray
    time_ml_raw:np.ndarray
    time_pess_raw:np.ndarray
    time_lower:np.ndarray
    time_mode:np.ndarray
    time_upper:np.ndarray
    regularized_mask:np.ndarray
    orders:pd.DataFrame
    @property
    def n_nodes(self): return int(self.distance_km.shape[0])
    @property
    def n_customers(self): return self.n_nodes-1

def _mat(path):
    df=pd.read_excel(path,engine='openpyxl')
    if df.shape[1]==df.shape[0]+1: df=df.iloc[:,1:]
    a=df.to_numpy(float)
    if a.shape[0]!=a.shape[1]: raise ValueError(f"non-square {path}: {a.shape}")
    if not np.all(np.isfinite(a)): raise ValueError(f"nonfinite {path}")
    if np.any(a<0): raise ValueError(f"negative {path}")
    np.fill_diagonal(a,0.0)
    return a

def _orders(path,day):
    df=pd.read_excel(path,sheet_name=f'Day {day}',engine='openpyxl').rename(columns={
       'NODE_ID':'node_id','WEIGHT':'load_kg','VOLUME':'vol_m3','SERVICE_TIME':'service_time_min','EAT':'eat_min','LAT':'lat_min'})
    cols=['node_id','load_kg','vol_m3','service_time_min','eat_min','lat_min']
    missing=[c for c in cols if c not in df]
    if missing: raise ValueError(f"missing columns {missing}")
    df=df[cols].sort_values('node_id').reset_index(drop=True)
    if (df.lat_min<df.eat_min).any(): raise ValueError('LAT<EAT')
    if (df[['load_kg','vol_m3','service_time_min']]<0).any().any(): raise ValueError('negative order fields')
    return df

def load_day_data(data_root,day):
    root=Path(data_root); dd=root/'time_and_distance_matrices'/f'day_{day}'
    dist=_mat(dd/f'distance_matrix_{day}.xlsx')
    opt=_mat(dd/f'time_matrix_optimistic_{day}.xlsx')
    ml=_mat(dd/f'time_matrix_mostlikely_{day}.xlsx')
    pess=_mat(dd/f'time_matrix_pessimistic_{day}.xlsx')
    if not (dist.shape==opt.shape==ml.shape==pess.shape): raise ValueError('matrix shape mismatch')
    orders=_orders(root/'orders'/'orders_simul.xlsx',day)
    if dist.shape[0] != len(orders)+1: raise ValueError('node/order mismatch')
    # Auditable regularization: preserve the published most-likely value as PERT mode.
    lower=np.minimum.reduce([opt,ml,pess])
    upper=np.maximum.reduce([opt,ml,pess])
    mode=ml.copy()
    mask=((opt>ml)|(ml>pess)) & (~np.eye(len(opt),dtype=bool))
    return DayData(day,dist,opt,ml,pess,lower,mode,upper,mask,orders)

def characterize_day(d):
    n=d.n_nodes; off=~np.eye(n,dtype=bool)
    spread=(d.time_upper-d.time_lower)[off]
    widths=(d.orders.lat_min-d.orders.eat_min).to_numpy(float)
    return {'day':d.day,'n_customers':d.n_customers,
            'regularized_arcs':int(d.regularized_mask.sum()),
            'regularized_fraction':float(d.regularized_mask.sum()/off.sum()),
            'tw_width_mean_min':float(widths.mean()),'tw_width_median_min':float(np.median(widths)),
            'total_weight_kg':float(d.orders.load_kg.sum()),'total_volume_m3':float(d.orders.vol_m3.sum()),
            'od_envelope_spread_mean_min':float(spread.mean())}
