#!/usr/bin/env python3
"""Run the bounded historical Athens replay against a frozen v1.0.0 checkpoint."""
import argparse, hashlib, json, math, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; EXEC=ROOT/'revision_r3/execution'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',type=Path,required=True);a=ap.parse_args()
    for name in ('R5H_CONFIRMATORY_PROTOCOL_FREEZE_SHA256.txt','R5H_EXECUTION_CODE_FREEZE_SHA256.txt'):
        for line in (EXEC/name).read_text().splitlines():
            h,rel=line.split(maxsplit=1);assert sha(EXEC/rel)==h,rel
    sys.path.insert(0,str(EXEC))
    from revision_pipeline.data import load_day_data
    from revision_pipeline.config import HawkesConfig,CouplingConfig,ScenarioConfig
    from revision_pipeline.scenarios import generate_bank
    from r5_sequential_core_FROZEN_R5B import replay_static_sequential
    from r5g_sequential_dddas_FAST_R5H_FROZEN import replay_sequential_dddas
    from run_r5h_confirmatory_execution import summarize_recourse
    c=json.loads((ROOT/'frozen_outputs/R5H_CONFIRMATORY_OUTPUT/runs/day_02/replicate_01/path_001.json').read_text())
    route=ROOT/'frozen_outputs'/c['route_file'];assert sha(route)==c['route_sha256'];rr=json.loads(route.read_text())
    d=load_day_data(a.data_root,2);h=HawkesConfig(mu=.01,beta=.6,eta=.35,horizon_min=float(d.orders.lat_min.max()+60));coupling=CouplingConfig(kappa=.9);cfg=ScenarioConfig(method='pert',pert_lambda=4.)
    s=generate_bank(d,h,cfg,1,c['realized_seed']).scenarios[0];start=time.monotonic()
    x=replay_static_sequential(rr,d,s,h,coupling);y=replay_sequential_dddas(rr,d,s,h,coupling,replanning=True,scenario_cfg=cfg,trigger_omi=.55,minimum_remaining_customers=2,conditional_search_scenarios=100,recourse_master_seed=c['recourse_master_seed']);count=summarize_recourse(y)
    checks={'realized_path_hash':x['realized_path_hash']==y['realized_path_hash']==c['realized_path_hash']}
    for label,z in [('static',x),('dddas',y)]:
        for k,v in c[label+'_metrics'].items():
            got=z['distance']+2*z['tardiness'] if k=='J_realized' else z[k];checks[label+'_'+k]=math.isclose(float(got),float(v),rel_tol=1e-10,abs_tol=1e-9)
    for k,v in count.items():
        if 'runtime' not in k:checks[k]=v==c['operational'][k]
    checks['prefix_invariant']=all(r['prefix_hash_before']==r['prefix_hash_after'] for r in y['replan_log']);ok=len(checks)==33 and all(checks.values());print(json.dumps({'run_id':c['run_id'],'checks':checks,'elapsed_seconds':time.monotonic()-start,'pass':ok},indent=2));return 0 if ok else 2
if __name__=='__main__':raise SystemExit(main())
