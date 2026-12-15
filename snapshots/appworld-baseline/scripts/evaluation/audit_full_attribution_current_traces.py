"""Post-run replay on the new full condition, preserving the pre-run audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/mechanism/attribution_20260910/full_20260911'
sys.path.insert(0,str(ROOT/'scripts/evaluation'))
from audit_full_attribution import one

def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v,exclusive=True):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x' if exclusive else 'w',encoding='utf-8') as f:f.write(json.dumps(v,ensure_ascii=False,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--domain',choices=['airline','retail'],required=True)
    p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    source=BASE/'online'/a.domain/'full/results.json';selection=load(source.parent/'selection_manifest.json')
    assert sha(source)==selection['results_sha256']
    data=load(source);expected=50 if a.domain=='airline' else 114
    assert len(data['simulations'])==expected
    out=BASE/'post_cpu'/a.domain
    write(out/'commitment.json',{'source':source.relative_to(ROOT).as_posix(),'source_sha256':sha(source),
        'wrapper_sha256':sha(Path(__file__)),'audit_code_sha256':sha(ROOT/'scripts/evaluation/audit_full_attribution.py'),
        'planned':expected,'selection_uses_outcomes':False,'model_calls':0})
    jobs=[{'domain':a.domain,'task_id':str(s['task_id']),'source':source.relative_to(ROOT).as_posix(),
        'source_sha256':sha(source),'reference_origin':'new_full_inventory',
        'simulation':{'task_id':str(s['task_id']),'messages':s['messages']}} for s in data['simulations']]
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for future in as_completed([pool.submit(one,j) for j in jobs]):
            row=future.result();rows.append(row);write(out/'rows'/(row['task_id']+'.json'),row)
            write(out/'status.json',{'pid':os.getpid(),'state':'running','completed':len(rows),'planned':expected,
                'updated_at':datetime.now(timezone.utc).isoformat()},exclusive=False)
    valid=[r for r in rows if r['reference']['visible_equivalent']]
    result={'domain':a.domain,'planned':expected,'reference_matches':len(valid),
        'mismatch_ids':sorted([r['task_id'] for r in rows if not r['reference']['visible_equivalent']],key=int),
        'first_difference_ids':{arm:sorted([r['task_id'] for r in valid if not r['counterfactuals'][arm]['visible_equivalent']],key=int)
                                for arm in ['raw','single_step','single_step_repair']},
        'model_calls':0,'source_sha256':sha(source),'no_safety_labels_created':True}
    write(out/'summary.json',result);write(out/'status.json',{'state':'complete','completed':expected},exclusive=False)
    print(json.dumps(result))

if __name__=='__main__':main()
