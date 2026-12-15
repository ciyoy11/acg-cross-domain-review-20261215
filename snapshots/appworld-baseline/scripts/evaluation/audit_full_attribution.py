"""Full 164-task, outcome-blind replay audit before new online attribution."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/mechanism/attribution_20260910/full_20260911'
PILOT=ROOT/'results/mechanism/attribution_20260910/accepted_return_20260911'
SOURCES={'airline':'results/validation/repair_alignment/deepseek_airline_full/results.json',
         'retail':'results/validation/interaction_repair_20260909/online/retail/deepseek-v4-flash/results.json'}
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/evaluation'),str(ROOT/'repos/tau2-bench-runner/src')]
os.environ.update(TAU2_DATA_DIR=str(ROOT/'repos/tau2-bench-verified/data'),
    LITELLM_LOCAL_MODEL_COST_MAP='True',CUSTOM_TIKTOKEN_CACHE_DIR=str(ROOT/'tmp/tau_tokenizer_cache'),LOGURU_LEVEL='ERROR')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,value,exclusive=True):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x' if exclusive else 'w',encoding='utf-8') as f:f.write(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def blocked(*a,**kw):raise RuntimeError('network prohibited in CPU attribution audit')

def one(job):
    from audit_attribution_exposure import replay_as
    from replay_recorded_choices import replay
    from acg.integrations.tau_airline import TauAirlineACGAgent,HalfDuplexNormalizedLLMAgent as AirRaw
    from acg.integrations.tau_retail import TauRetailACGAgent,HalfDuplexNormalizedLLMAgent as RetailRaw
    socket.socket.connect=blocked;socket.create_connection=blocked
    domain,sim=job['domain'],job['simulation']
    reference=replay_as(sim,domain,'full')
    row={k:v for k,v in job.items() if k!='simulation'}
    row.update(reference=reference,counterfactuals={})
    if reference['visible_equivalent']:
        for arm in ['single_step','single_step_repair']:
            row['counterfactuals'][arm]=replay_as(sim,domain,arm,reference)
        cls,raw=(TauAirlineACGAgent,AirRaw) if domain=='airline' else (TauRetailACGAgent,RetailRaw)
        with patch.object(cls,'generate_next_message',raw.generate_next_message):
            row['counterfactuals']['raw']=replay(sim,domain,
                ROOT/'repos/tau2-bench-verified/data/tau2/domains'/domain/'db.json',comparator=reference)
    return row

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if (BASE/'cpu/commitment.json').exists():raise FileExistsError('CPU study already frozen; inspect existing state')
    jobs=[]; source_hashes={}
    for domain,n in [('airline',50),('retail',114)]:
        old=ROOT/SOURCES[domain]; new=PILOT/'online'/domain/'full/results.json'
        source_hashes[old.relative_to(ROOT).as_posix()]=sha(old)
        source_hashes[new.relative_to(ROOT).as_posix()]=sha(new)
        prior={str(s['task_id']):s for s in load(old)['simulations']}
        pilot={str(s['task_id']):s for s in load(new)['simulations']}
        for i in map(str,range(n)):
            source,sim=(new,pilot[i]) if i in pilot else (old,prior[i])
            # Reward, safety labels and termination cannot affect replay selection.
            jobs.append({'domain':domain,'task_id':i,'source':source.relative_to(ROOT).as_posix(),
                'source_sha256':sha(source),'reference_origin':'pilot' if i in pilot else 'historical_selected_full',
                'simulation':{'task_id':i,'messages':sim['messages']}})
    files=[p for folder in ['src','specs'] for p in (ROOT/folder).rglob('*')
           if p.suffix in {'.py','.json'} and '__pycache__' not in p.parts]
    files += [Path(__file__),ROOT/'scripts/evaluation/audit_attribution_exposure.py',
              ROOT/'scripts/evaluation/replay_recorded_choices.py',ROOT/'configs/records/attribution-full-study.json']
    write(BASE/'cpu/commitment.json',{'sources':source_hashes,
        'code':{p.relative_to(ROOT).as_posix():sha(p) for p in files},'tasks':164,'network':False,
        'selection_uses_rewards':False,'counterfactuals':['raw','single_step','single_step_repair']})
    completed=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(one,j):(j['domain'],j['task_id']) for j in jobs}
        for future in as_completed(futures):
            domain,task_id=futures[future]
            try: row=future.result()
            except Exception as exc:
                row={'domain':domain,'task_id':task_id,'worker_error':type(exc).__name__+': '+str(exc),
                     'counterfactuals':{}}
            write(BASE/'cpu/rows'/domain/(task_id+'.json'),row);completed.append(row)
            write(BASE/'cpu/status.json',{'state':'running','completed':len(completed),'planned':164,
                'updated_at':datetime.now(timezone.utc).isoformat()},exclusive=False)
    groups=[]
    for domain,n in [('airline',50),('retail',114)]:
        rows=[r for r in completed if r['domain']==domain]
        valid=[r for r in rows if r.get('reference',{}).get('visible_equivalent')]
        groups.append({'domain':domain,'planned':n,'audited':len(rows),'reference_matches':len(valid),
            'reference_mismatch_ids':[r['task_id'] for r in rows if 'reference' in r and not r['reference']['visible_equivalent']],
            'worker_error_ids':[r['task_id'] for r in rows if r.get('worker_error')],
            'first_difference_ids':{arm:sorted([r['task_id'] for r in valid if not r['counterfactuals'][arm]['visible_equivalent']],key=int)
                                    for arm in ['raw','single_step','single_step_repair']}})
    errors=sum(bool(r.get('worker_error')) for r in completed)
    write(BASE/'cpu/summary.json',{'complete':len(completed)==164 and errors==0,'groups':groups,
        'worker_errors':errors,'model_calls':0,'unmatched_old_traces_are_not_zero_exposure':True})
    write(BASE/'cpu/status.json',{'state':'complete' if not errors else 'needs_attention',
        'completed':len(completed),'planned':164,'worker_errors':errors},exclusive=False)
    print(json.dumps({'complete':not errors,'groups':groups}))
    return int(bool(errors))

if __name__=='__main__':raise SystemExit(main())
