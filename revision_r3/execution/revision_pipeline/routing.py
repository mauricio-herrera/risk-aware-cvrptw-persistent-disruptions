from __future__ import annotations
import numpy as np
from .objective import capacities,deterministic_stats

def integerization_audit(d,scaling,K=6,slack=.15):
    o=d.orders; cw,cv=capacities(d,K,slack)
    w=np.rint(o.load_kg.to_numpy(float)*scaling.weight_units_per_kg).astype(np.int64)
    v=np.rint(o.vol_m3.to_numpy(float)*scaling.volume_units_per_m3).astype(np.int64)
    return {'zero_positive_weight_after_scaling':int(((o.load_kg>0)&(w==0)).sum()),'zero_positive_volume_after_scaling':int(((o.vol_m3>0)&(v==0)).sum()),'capacity_weight_units':int(round(cw*scaling.weight_units_per_kg)),'capacity_volume_units':int(round(cv*scaling.volume_units_per_m3))}

def solve_ortools(d,scaling,K=6,slack=.15,time_limit_s=30):
    try: from ortools.constraint_solver import pywrapcp,routing_enums_pb2
    except ImportError as e: raise RuntimeError('OR-Tools unavailable: run this gate on target cluster') from e
    n=d.n_nodes; o=d.orders; manager=pywrapcp.RoutingIndexManager(n,K,0); routing=pywrapcp.RoutingModel(manager)
    dist=np.rint(d.distance_km*scaling.distance_units_per_km).astype(np.int64); tt=np.rint(d.time_mode*scaling.time_units_per_minute).astype(np.int64)
    serv=np.rint(o.service_time_min.to_numpy(float)*scaling.time_units_per_minute).astype(np.int64); eat=np.rint(o.eat_min.to_numpy(float)*scaling.time_units_per_minute).astype(np.int64); lat=np.rint(o.lat_min.to_numpy(float)*scaling.time_units_per_minute).astype(np.int64)
    di=routing.RegisterTransitCallback(lambda fi,ti:int(dist[manager.IndexToNode(fi),manager.IndexToNode(ti)])); routing.SetArcCostEvaluatorOfAllVehicles(di)
    def timecb(fi,ti):
        i,j=manager.IndexToNode(fi),manager.IndexToNode(ti); return int(tt[i,j]+(0 if i==0 else serv[i-1]))
    tc=routing.RegisterTransitCallback(timecb); H=int(lat.max()+180*scaling.time_units_per_minute); routing.AddDimension(tc,H,H,False,'Time'); td=routing.GetDimensionOrDie('Time')
    for k in range(K): td.CumulVar(routing.Start(k)).SetRange(0,H)
    for node in range(1,n): td.CumulVar(manager.NodeToIndex(node)).SetRange(int(eat[node-1]),int(lat[node-1]))
    cw,cv=capacities(d,K,slack); wu=np.rint(o.load_kg.to_numpy(float)*scaling.weight_units_per_kg).astype(np.int64); vu=np.rint(o.vol_m3.to_numpy(float)*scaling.volume_units_per_m3).astype(np.int64)
    wi=routing.RegisterUnaryTransitCallback(lambda idx:0 if manager.IndexToNode(idx)==0 else int(wu[manager.IndexToNode(idx)-1])); routing.AddDimensionWithVehicleCapacity(wi,0,[int(round(cw*scaling.weight_units_per_kg))]*K,True,'Weight')
    vi=routing.RegisterUnaryTransitCallback(lambda idx:0 if manager.IndexToNode(idx)==0 else int(vu[manager.IndexToNode(idx)-1])); routing.AddDimensionWithVehicleCapacity(vi,0,[int(round(cv*scaling.volume_units_per_m3))]*K,True,'Volume')
    p=pywrapcp.DefaultRoutingSearchParameters(); p.first_solution_strategy=routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC; p.local_search_metaheuristic=routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH; p.time_limit.FromSeconds(time_limit_s)
    sol=routing.SolveWithParameters(p)
    if sol is None: raise RuntimeError('No nominal feasible OR-Tools solution')
    routes=[]
    for k in range(K):
        idx=routing.Start(k); rr=[0]
        while not routing.IsEnd(idx):
            node=manager.IndexToNode(idx)
            if node: rr.append(node)
            idx=sol.Value(routing.NextVar(idx))
        rr.append(0); routes.append(rr)
    return routes,deterministic_stats(routes,d,K,slack)
