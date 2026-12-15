"""Resumable full-inventory attribution; retained pilot + first valid new cases."""
from collections import Counter
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/mechanism/attribution_20260910/full_20260911'
sys.path.insert(0,str(ROOT/'scripts/evaluation'))
from run_attribution_pilot import health, valid

def now():return datetime.now(timezone.utc).isoformat()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,value,exclusive=False):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x' if exclusive else 'w',encoding='utf-8') as f:f.write(json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def verify():
    plan=load(BASE/'online_plan.json')
    for p,h in plan['runtime_code'].items():assert sha(ROOT/p)==h,p
    for p,h in plan['inputs'].items():assert sha(ROOT/p)==h,p
    assert load(BASE/'cpu/summary.json')['complete']
    assert load(BASE/'cpu_ready.json')['passed']
    return plan

def collect(folder,job):
    pilot_path=ROOT/job['pilot_source']; template=load(pilot_path)
    selected={str(s['task_id']):s for s in template['simulations']}
    assert set(selected)==set(job['pilot_ids']) and all(valid(s) for s in selected.values())
    definitions={str(t['id']):t for t in template['tasks']}
    sources={i:{'kind':'unchanged_pilot','path':job['pilot_source'],'source_sha256':sha(pilot_path)} for i in selected}
    manifests=sorted(folder.glob('attempt*/attempt_manifest.json'),key=lambda p:int(p.parent.name[7:]))
    for p in manifests:
        m=load(p)
        assert m['validated_provider_identity'] and m['results_sha256']==sha(p.parent/'results.json')
        data=load(p.parent/'results.json'); definitions.update({str(t['id']):t for t in data['tasks']})
        for s in data['simulations']:
            i=str(s['task_id'])
            assert i in job['new_ids']
            if i not in selected and valid(s):
                selected[i]=s;sources[i]={'kind':'first_valid_new','attempt':m['attempt'],
                    'path':(p.parent/'results.json').relative_to(ROOT).as_posix(),'source_sha256':m['results_sha256']}
    return selected,sources,definitions,template

def run():
    plan=verify(); secret=os.environ.get('DEEPSEEK_API_KEY');assert secret,'memory-only credential required'
    def clean(s):return str(s).replace(secret,'[REDACTED]')
    lock=BASE/'online.lock'
    with lock.open('x',encoding='utf-8') as f:f.write(json.dumps({'pid':os.getpid(),'started':now()}))
    state={'state':'starting','pid':os.getpid(),'planned_total':656,'reused_pilot':32,
        'new_required':624,'new_completed':0,'completed_total':32,'jobs':[],'issues':[],
        'started_at':now(),'monitor_seconds':600,'safety_review_started':False}
    def status(**kw):state.update(kw,updated_at=now());write(BASE/'online_status.json',state)
    try:
        for job in plan['jobs']:
            verify(); domain,arm=job['domain'],job['arm'];folder=BASE/'online'/domain/arm
            if (folder/'selection_manifest.json').exists():
                m=load(folder/'selection_manifest.json');assert m['plan_sha256']==sha(BASE/'online_plan.json')
                assert m['results_sha256']==sha(folder/'results.json')
                selected=load(folder/'results.json')['simulations']
                summary={'domain':domain,'arm':arm,'tasks':len(selected),
                    'successes':sum(s['reward_info']['reward']==1 for s in selected),'resumed_completed':True}
                state['jobs'].append(summary);state['new_completed']+=len(job['new_ids'])
                status(completed_total=32+state['new_completed']);continue
            selected,sources,definitions,template=collect(folder,job)
            while any(i not in selected for i in job['all_ids']):
                incomplete=[p for p in folder.glob('attempt*/running.json') if not (p.parent/'attempt_manifest.json').exists()]
                if incomplete:raise RuntimeError('unfinished prior process requires inspection before resuming')
                attempts=[load(p) for p in folder.glob('attempt*/attempt_manifest.json')]
                counts=Counter(i for m in attempts for i in m['requested'])
                pending=[i for i in job['new_ids'] if i not in selected]
                if any(counts[i]>=3 for i in pending):raise RuntimeError('frozen infrastructure attempt budget exhausted')
                attempt=max([m['attempt'] for m in attempts]+[-1])+1
                adir=folder/f'attempt{attempt}';adir.mkdir(parents=True,exist_ok=False)
                config=load(ROOT/job['config'])
                status(state='health_probe',current_job=f'{domain}/{arm}',pending=len(pending),attempt=attempt)
                write(adir/'health.json',health(config),exclusive=True)
                run_name=f'attribution_full_20260911_{domain}_{arm}_a{attempt}'
                command=[sys.executable,'-u',str(ROOT/'scripts/run_tau_attribution.py'),'--domain',domain,
                    '--arm',arm,'--return-contract',str(ROOT/plan['return_contract']),'--','--config',str(ROOT/job['config']),
                    '--output-dir',str(adir/'runner'),'--run-name',run_name,'--task-ids',*pending]
                child=subprocess.Popen(command,cwd=ROOT,env=os.environ.copy(),stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
                write(adir/'running.json',{'pid':child.pid,'run_name':run_name,'requested':pending,
                    'started_at':now(),'command':command},exclusive=True)
                status(state='running',child_pid=child.pid,run_name=run_name)
                with (adir/'run.log').open('x',encoding='utf-8') as f:
                    for line in child.stdout:f.write(clean(line));f.flush()
                code=child.wait(); raw=ROOT/plan['official_data']['data_root']/'simulations'/run_name/'results.json'
                if raw.exists():shutil.copy2(raw,adir/'results.json')
                manifest_path=adir/'runner/manifest.json'
                if code!=0 or not manifest_path.exists():
                    write(adir/'failure.json',{'exit_code':code,'results_present':raw.exists()},exclusive=True)
                    raise RuntimeError(f'runner failed: {domain}/{arm}; preserve outputs for compatibility diagnosis')
                native=load(manifest_path);assert native['returned_model_validation']['valid']
                assert load(adir/'runner/attribution_arm.json')['arm']==arm
                write(adir/'attempt_manifest.json',{'attempt':attempt,'requested':pending,'exit_code':code,
                    'validated_provider_identity':True,'results_sha256':sha(adir/'results.json'),
                    'finished_at':now()},exclusive=True)
                selected,sources,definitions,template=collect(folder,job)
                status(state='attempt_complete',child_pid=None,valid_in_job=len(selected))
            result=dict(template,simulations=[selected[i] for i in job['all_ids']],
                tasks=[definitions[i] for i in job['all_ids']],simulation_index=None)
            result['attribution_full_provenance']={'plan_sha256':sha(BASE/'online_plan.json'),'arm':arm,
                'pilot_ids':job['pilot_ids'],'new_ids':job['new_ids'],'model_family':'deepseek-v4-flash',
                'preserved_actual_response_identifier':'deepseek-flash','safety_reviewed':False}
            write(folder/'results.json',result,exclusive=True)
            write(folder/'selection_manifest.json',{'plan_sha256':sha(BASE/'online_plan.json'),
                'results_sha256':sha(folder/'results.json'),'sources':sources,
                'rule':'all unchanged pilot cases plus chronologically first valid new completion'},exclusive=True)
            summary={'domain':domain,'arm':arm,'tasks':len(selected),
                     'successes':sum(s['reward_info']['reward']==1 for s in selected.values()),
                     'termination':dict(Counter(s['termination_reason'] for s in selected.values()))}
            state['jobs'].append(summary);state['new_completed']+=len(job['new_ids'])
            status(state='job_complete',completed_total=32+state['new_completed'])
        status(state='complete',child_pid=None,finished_at=now());return 0
    except Exception as exc:
        state['issues'].append({'type':type(exc).__name__,'detail':clean(exc)})
        status(state='needs_attention',child_pid=None,finished_at=now());return 2
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    if a.verify_only:verify();print('full attribution plan verified; zero model calls')
    else:raise SystemExit(run())
