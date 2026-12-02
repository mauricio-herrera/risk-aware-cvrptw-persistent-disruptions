from __future__ import annotations

def capacities(d,K=6,slack=.15):
    w=d.orders.load_kg.to_numpy(float); v=d.orders.vol_m3.to_numpy(float)
    return max(w.sum()/K*(1+slack),w.max()), max(v.sum()/K*(1+slack),v.max())

def deterministic_stats(routes,d,K=6,slack=.15):
    o=d.orders; eat=o.eat_min.to_numpy(float); lat=o.lat_min.to_numpy(float); serv=o.service_time_min.to_numpy(float)
    w=o.load_kg.to_numpy(float); v=o.vol_m3.to_numpy(float); cw,cv=capacities(d,K,slack)
    dist=tard=ow=ov=0.
    for r in routes:
        cust=[int(x) for x in r if int(x)!=0]; ow+=max(0.,sum(w[x-1] for x in cust)-cw); ov+=max(0.,sum(v[x-1] for x in cust)-cv)
        t=0.; prev=0
        for x in r[1:]:
            x=int(x); t+=(0 if prev==0 else serv[prev-1])+d.time_mode[prev,x]; dist+=d.distance_km[prev,x]
            if x!=0: t=max(t,eat[x-1]); tard+=max(0.,t-lat[x-1])
            prev=x
    return {'distance_km':float(dist),'nominal_tardiness_min':float(tard),'over_weight_kg':float(ow),'over_volume_m3':float(ov)}

def score(det,risk,obj):
    obj.validate(); rho=risk['tard_mean'] if obj.risk_mode=='mean' else risk['tard_cvar']
    return float(obj.lambda_distance*det['distance_km']+obj.lambda_tardiness*rho+obj.lambda_over_weight*det['over_weight_kg']+obj.lambda_over_volume*det['over_volume_m3'])
