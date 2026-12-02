"""Descriptive audit of frozen R5H attempts, not a threshold-policy replay."""
import csv, sys, hashlib, json
from pathlib import Path
p=Path(sys.argv[1]); rows=list(csv.DictReader(p.open(newline="")))
assert len(rows)==523
b=lambda r,k:r[k].strip().lower()=="true"
res={"input_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"git_blob_sha1":hashlib.sha1(f"blob {p.stat().st_size}\0".encode()+p.read_bytes()).hexdigest(),"threshold_screen":[]}
assert res["git_blob_sha1"] == "e8b16e6d8f754d8123e4b757e335c9d7dc2ba203", "Input does not match the tagged archive blob"
for q in (.55,.575,.60):
 a=[r for r in rows if float(r["omi"])>=q];res["threshold_screen"].append([q,len(a),sum(b(r,"route_changed") for r in a),sum(b(r,"decision_cap_hit") for r in a)])
a=[r for r in rows if b(r,"decision_cap_hit")]; two=[r for r in rows if int(r["remaining_customers"])==2]
res.update(capped=len(a),zero=sum(int(r["evaluated_candidates"])==0 for r in a),at_most_one=sum(int(r["evaluated_candidates"])<=1 for r in a),decisions=sum(int(r["operator_decisions"]) for r in a),nulls=sum(int(r["null_proposals"]) for r in a),scenario_evaluations=sum(int(r["scenario_evals"]) for r in a),two_remaining=len(two),two_remaining_zero=sum(int(r["evaluated_candidates"])==0 for r in two),two_remaining_capped=sum(b(r,"decision_cap_hit") for r in two))
assert res["threshold_screen"]==[[.55,523,87,194],[.575,499,83,184],[.60,484,80,179]]
assert (res["capped"],res["zero"],res["at_most_one"],res["decisions"],res["nulls"],res["scenario_evaluations"],res["two_remaining"],res["two_remaining_zero"],res["two_remaining_capped"])==(194,182,186,4850000,4848840,135400,43,43,43)
print(json.dumps(res,indent=2))
