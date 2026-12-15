"""Freeze full inventory independent of CPU effects; validate all pilot reuse."""
import copy
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/mechanism/attribution_20260910/full_20260911'
PILOT=ROOT/'results/mechanism/attribution_20260910/accepted_return_20260911'
CONTRACT=ROOT/'configs/records/attribution-full-study.json'
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def new(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:f.write(json.dumps(v,ensure_ascii=False,indent=2)+'\n')

def main():
    contract=load(CONTRACT);cpu=load(BASE/'cpu/summary.json');tests=load(BASE/'cpu_ready.json')
    assert cpu['complete'] and sum(g['audited'] for g in cpu['groups'])==164
    assert tests['passed'] and not tests['skipped']
    pilot_plan=load(PILOT/'online_plan.runtime_ready.json')
    # Shared execution code must be unchanged; new orchestration is separate.
    for f,h in pilot_plan['runtime_code'].items():
        if f.startswith(('src/','specs/','scripts/run_tau')) or f.endswith('simulation_guidelines.md'):
            assert sha(ROOT/f)==h,'pilot method no longer reusable: '+f
    inputs={CONTRACT.relative_to(ROOT).as_posix():sha(CONTRACT),
        (BASE/'cpu/summary.json').relative_to(ROOT).as_posix():sha(BASE/'cpu/summary.json'),
        (BASE/'cpu_ready.json').relative_to(ROOT).as_posix():sha(BASE/'cpu_ready.json')}
    jobs=[]
    for domain,n in contract['domains'].items():
        source=PILOT/'configs'/f'{domain}.json';target=BASE/'configs'/f'{domain}.json'
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():raise FileExistsError(target)
        shutil.copy2(source,target);inputs[target.relative_to(ROOT).as_posix()]=sha(target)
        for arm in contract['arms']:
            result=PILOT/'online'/domain/arm/'results.json';m=PILOT/'online'/domain/arm/'selection_manifest.json'
            assert load(m)['results_sha256']==sha(result)
            assert load(m)['plan_sha256']==sha(PILOT/'online_plan.runtime_ready.json')
            data=load(result);ids=[str(s['task_id']) for s in data['simulations']]
            assert len(ids)==len(set(ids))==4
            assert all(s['termination_reason']=='user_stop' and s['reward_info']['reward'] in {0,1} for s in data['simulations'])
            for s in data['simulations']:assert s['seed']==378192
            inputs[result.relative_to(ROOT).as_posix()]=sha(result);inputs[m.relative_to(ROOT).as_posix()]=sha(m)
            jobs.append({'domain':domain,'arm':arm,'all_ids':list(map(str,range(n))),
                'pilot_ids':ids,'new_ids':[str(i) for i in range(n) if str(i) not in ids],
                'pilot_source':result.relative_to(ROOT).as_posix(),'config':target.relative_to(ROOT).as_posix()})
    assert sum(len(j['all_ids']) for j in jobs)==656
    assert sum(len(j['new_ids']) for j in jobs)==624
    files=[p for folder in ['src','specs'] for p in (ROOT/folder).rglob('*')
           if p.suffix in {'.py','.json'} and '__pycache__' not in p.parts]
    files+=list((ROOT/'scripts').glob('run_tau*.py'))
    files += [Path(__file__),ROOT/'scripts/evaluation/run_full_attribution.py',ROOT/'scripts/evaluation/run_attribution_pilot.py',
        ROOT/'scripts/launch_full_attribution.cjs',ROOT/'repos/tau2-bench-verified/data/tau2/user_simulator/simulation_guidelines.md']
    official=load(ROOT/'configs/tau_official_data.json')
    for domain in official['domains']:
        for name in ['db.json','tasks.json','policy.md']:files.append(ROOT/official['data_root']/'tau2/domains'/domain/name)
    new(BASE/'online_plan.json',{'schema':'full-four-condition-attribution-v1','jobs':jobs,
        'runtime_code':{p.relative_to(ROOT).as_posix():sha(p) for p in files},'inputs':inputs,
        'return_contract':CONTRACT.relative_to(ROOT).as_posix(),'official_data':official,
        'total':656,'pilot_reused':32,'new_required':624,'monitor_seconds':600,'concurrency':3,
        'blind_review_authorized':False,'paper_edits_authorized':False,'online_selection_uses_cpu_exposure':False})
    print(json.dumps({'sealed':True,'total':656,'pilot_reused':32,'new_required':624,'cpu_tests':tests['test_count']}))

if __name__=='__main__':main()
