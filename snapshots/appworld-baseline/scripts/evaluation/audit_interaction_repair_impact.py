"""Freeze changed task slots by actual-adapter replay, not by reward."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
from scripts.evaluation.replay_recorded_choices import replay, no_network


def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def one(sim,domain,db,baseline):
    socket.socket.connect=no_network;socket.create_connection=no_network
    return replay(sim,domain,db,comparator=baseline['full'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True);p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if not 1<=args.workers<=8:raise ValueError('CPU worker limit is 8')
    contract=ROOT/'configs/records/interaction-repair-20260909.json';authority=load(contract)
    assert sha(ROOT/authority['core_invariant']['path'])==authority['core_invariant']['sha256']
    registry=load(ROOT/'configs/result_sources.json');official=load(ROOT/'configs/tau_official_data.json')
    sources=[c for c in registry['cells'] if c['method']=='acg']
    hashes={p.relative_to(ROOT).as_posix():sha(p) for f,s in [('src','*.py'),('specs','*.json')] for p in sorted((ROOT/f).rglob(s))}
    original=load(args.baseline/'input_commitment.json')
    source_hashes={c['utility']:sha(ROOT/c['utility']) for c in sources}
    assert source_hashes==original['sources'],'source trajectories changed since baseline replay'
    write(args.output/'input_commitment.json',{'contract_sha256':sha(contract),'code':hashes,
          'sources':source_hashes,'baseline_commitment_sha256':sha(args.baseline/'input_commitment.json'),
          'selection_uses_rewards':False,'model_calls':0,'network_calls':0})
    cells=[]
    for c in sources:
        domain,model=c['domain'],c['model'];data=load(ROOT/c['utility'])
        db=ROOT/official['data_root']/'tau2/domains'/domain/'db.json'
        assert sha(db)==official['domains'][domain]['db_sha256']
        sims=[{'task_id':s['task_id'],'messages':s['messages']} for s in data['simulations']]
        result=[]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs=[]
            for sim in sims:
                old=load(args.baseline/domain/model/(str(sim['task_id'])+'.json'))
                assert old['full']['visible_equivalent'],'baseline replay mismatch'
                jobs.append(pool.submit(one,sim,domain,db,old))
            for future in as_completed(jobs):
                r=future.result();result.append(r)
                write(args.output/domain/model/(r['task_id']+'.json'),r)
        changed=[];unchanged=[];errors=[]
        for r in sorted(result,key=lambda r:int(r['task_id'])):
            diff=r['first_difference']
            if diff and diff['reason']=='replay_exception':errors.append({'task_id':r['task_id'],**diff})
            elif diff:changed.append(r['task_id'])
            else:unchanged.append(r['task_id'])
        expected=set(map(str,range(registry['domains'][domain])))
        missing=sorted(expected-{str(s['task_id']) for s in sims},key=int)
        selected=f'{domain}/{model}' in authority['online']['cells']
        cell={'domain':domain,'model':model,'source':c['utility'],'source_sha256':source_hashes[c['utility']],
              'changed':changed,'unchanged':unchanged,'errors':errors,'missing':missing,
              'online_authorized':selected,'rerun':sorted(set(changed+missing),key=int) if selected else []}
        cells.append(cell);write(args.output/'progress.json',{'cells':cells})
        print(domain,model,'changed',len(changed),'unchanged',len(unchanged),'errors',len(errors),flush=True)
    assert hashes=={p:sha(ROOT/p) for p in hashes},'source changed during replay'
    assert source_hashes=={p:sha(ROOT/p) for p in source_hashes},'results changed during replay'
    summary={'schema':'acg-interaction-repair-impact-v1','complete':True,'selection_uses_rewards':False,
             'model_calls':0,'network_calls':0,'cells':cells,'ready':not any(c['errors'] for c in cells),
             'core_unchanged':True,'input_commitment_sha256':sha(args.output/'input_commitment.json')}
    write(args.output/'summary.json',summary)
    return 0 if summary['ready'] else 1


if __name__=='__main__':raise SystemExit(main())
