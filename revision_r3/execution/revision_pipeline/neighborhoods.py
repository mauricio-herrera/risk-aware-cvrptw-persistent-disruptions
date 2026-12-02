from __future__ import annotations
import numpy as np
from .objective import deterministic_stats

def cp(r): return [list(map(int,x)) for x in r]
def customers(r): return [x for rr in r for x in rr if x!=0]
def remove_random(routes,q,rng):
    r=cp(routes); pool=customers(r); rem=list(map(int,rng.choice(pool,min(q,len(pool)),replace=False))) if pool else []; S=set(rem); return [[x for x in rr if x==0 or x not in S] for rr in r],rem
def remove_worst(routes,q,d,rng):
    r=cp(routes); z=[]
    for rr in r:
        for k in range(1,len(rr)-1):
            a,x,b=rr[k-1],rr[k],rr[k+1]; z.append((d.distance_km[a,x]+d.distance_km[x,b]-d.distance_km[a,b],x))
    rem=[int(x) for _,x in sorted(z,reverse=True)[:q]]; S=set(rem); return [[x for x in rr if x==0 or x not in S] for rr in r],rem
def remove_shaw(routes,q,d,rng):
    r=cp(routes); pool=customers(r)
    if not pool: return r,[]
    seed=int(rng.choice(pool)); eat=d.orders.eat_min.to_numpy(float); lat=d.orders.lat_min.to_numpy(float)
    rel=lambda x: d.distance_km[seed,x]+.02*(abs(eat[seed-1]-eat[x-1])+abs(lat[seed-1]-lat[x-1]))
    rem=list(map(int,sorted(pool,key=rel)[:q])); S=set(rem); return [[x for x in rr if x==0 or x not in S] for rr in r],rem
def insert_regret2(routes,removed,d,K=6,slack=.15):
    r=cp(routes); left=list(removed)
    while left:
        best=None; bestreg=-1
        for x in left:
            opts=[]
            for ri,rr in enumerate(r):
                for pos in range(1,len(rr)):
                    cand=cp(r); cand[ri].insert(pos,x); st=deterministic_stats(cand,d,K,slack)
                    val=st['distance_km']+2*st['nominal_tardiness_min']+10*st['over_weight_kg']+10*st['over_volume_m3']; opts.append((val,ri,pos))
            opts.sort(); reg=(opts[1][0]-opts[0][0]) if len(opts)>1 else 0
            if reg>bestreg: bestreg=reg; best=(x,opts[0][1],opts[0][2])
        x,ri,pos=best; r[ri].insert(pos,x); left.remove(x)
    return r
def move(routes,d,a,q,rng,K=6,slack=.15):
    partial,rem=(remove_random(routes,q,rng) if a==0 else remove_worst(routes,q,d,rng) if a==1 else remove_shaw(routes,q,d,rng)); return insert_regret2(partial,rem,d,K,slack)
