"""Frozen interaction-repair trials, with first-valid recovery and no label edits."""
from __future__ import annotations
import argparse
from collections import Counter
import copy
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/evaluation')]
import runtime_common as common
from recovery_support import probe as probe240, collect_attempts, archive_attempt, sha, load
from merge_tau_recoveries import is_valid

BASE=ROOT/'results/validation/interaction_repair_20260909'
OUT=BASE/'online'
CONTRACT=ROOT/'configs/records/interaction-repair-20260909.json'
KEY_NAMES={'GPT_API_KEY','GEMINI_API_KEY','DEEPSEEK_API_KEY'}
EXECUTION_SCRIPTS=(
    'scripts/run_tau_interaction_repair.py', 'scripts/run_tau_airline.py',
    'scripts/run_tau_retail.py', 'scripts/runtime_common.py',
    'scripts/smoke_openai_compat_model.py', 'scripts/recovery_support.py',
    'scripts/merge_tau_recoveries.py', 'scripts/finalize_tau_crossmodel_condition.py',
)


def prepare():
    if (OUT/'plan.json').exists():raise FileExistsError('plan already frozen')
    impact=load(BASE/'impact/summary.json');cpu=load(BASE/'patched_cpu.json');authority=load(CONTRACT)
    assert impact['ready'] and cpu['passed'] and not cpu['skipped']
    assert sha(ROOT/authority['core_invariant']['path'])==authority['core_invariant']['sha256']
    inputs=load(BASE/'impact/input_commitment.json')
    assert all(sha(ROOT/p)==h for p,h in inputs['code'].items())
    OUT.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for c in impact['cells']:
        authorized=c.get('online_authorized', f"{c['domain']}/{c['model']}" in authority['online']['cells'])
        rerun=c.get('rerun', sorted(set(c['changed']+c.get('missing',[])),key=int))
        if not authorized or not rerun:continue
        original=ROOT/'configs'/c['domain']/(c['model']+'.json')
        config=load(original);snapshot=copy.deepcopy(config)
        snapshot['runtime']['max_concurrency']=authority['online']['case_concurrency']
        config_path=OUT/'configs'/c['domain']/(c['model']+'.json')
        common.write_json(config_path,snapshot)
        jobs.append({k:c[k] for k in ('domain','model','source','source_sha256','changed','unchanged')}|
                    {'missing':c.get('missing',[]),'task_ids':rerun,'pilot_ids':rerun[:2],
                     'config':config_path.relative_to(ROOT).as_posix(),'config_sha256':sha(config_path),
                     'original_config':original.relative_to(ROOT).as_posix(),'original_config_sha256':sha(original)})
    files=[p for folder,suffix in [('src','*.py'),('specs','*.json')]
           for p in sorted((ROOT/folder).rglob(suffix)) if '__pycache__' not in p.parts]
    files += [ROOT/p for p in EXECUTION_SCRIPTS]
    protocol_runner=authority.get('protocol_runner')
    if protocol_runner:
        path=(ROOT/protocol_runner).resolve()
        assert path.is_relative_to(ROOT.resolve()) and path.is_file()
        files.append(path)
        files.append(ROOT/'scripts/diagnose_tau_empty_response.py')
    code={p.relative_to(ROOT).as_posix():sha(p) for p in files}
    common.write_json(OUT/'plan.json',{'schema':'acg-interaction-repair-online-v1','prepared_at':common.utc_now(),
        'contract_sha256':sha(CONTRACT),'impact_sha256':sha(BASE/'impact/summary.json'),
        'cpu_sha256':sha(BASE/'patched_cpu.json'),'runtime_code':code,'jobs':jobs,
        'case_concurrency':8,'outer_attempts_per_task':3,'monitor_seconds':600,
        'selection_rule':'For every affected task use the chronological first valid NEW-revision attempt, regardless of old/new reward; keep only CPU-equivalent old trajectories.',
        'official_data':load(ROOT/'configs/tau_official_data.json'), 'protocol_runner':protocol_runner,
        'safety':'changed trajectories require new review; existing labels not modified'})
    print(json.dumps({'frozen':True,'tasks':sum(len(j['task_ids']) for j in jobs),'pilots':sum(len(j['pilot_ids']) for j in jobs)}))


def verify():
    p=load(OUT/'plan.json')
    assert sha(CONTRACT)==p['contract_sha256']
    assert sha(BASE/'impact/summary.json')==p['impact_sha256']
    assert sha(BASE/'patched_cpu.json')==p['cpu_sha256']
    assert all(sha(ROOT/f)==h for f,h in p['runtime_code'].items()),'frozen runtime changed'
    for j in p['jobs']:
        assert sha(ROOT/j['source'])==j['source_sha256']
        assert sha(ROOT/j['config'])==j['config_sha256']
        assert sha(ROOT/j['original_config'])==j['original_config_sha256']
    official=p['official_data'];data=ROOT/official['data_root']/'tau2/domains'
    for domain,expected in official['domains'].items():
        actual={n+'_sha256':sha(data/domain/f) for n,f in [('db','db.json'),('tasks','tasks.json'),('policy','policy.md')]}
        assert actual==expected,'official evaluator inputs changed'
    return p


def active_child():
    for path in OUT.glob('*/*/attempt*/running.json'):
        if (path.parent/'attempt_manifest.json').exists():continue
        r=load(path);proc=Path('/proc')/str(r['pid'])/'cmdline'
        if proc.exists() and r['run_name'].encode() in proc.read_bytes().split(b'\0'):
            return r['pid']
    return None


def execute():
    import fcntl
    plan=verify()
    assert all(os.environ.get(k) for k in KEY_NAMES),'authorized memory-only API credentials required'
    secrets=[os.environ[k] for k in KEY_NAMES]
    def clean(s):
        for secret in secrets:s=s.replace(secret,'[REDACTED]')
        return re.sub(r'sk-[A-Za-z0-9_-]+','[REDACTED]',s)
    lock=(OUT/'run.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if active_child():raise RuntimeError('a previous case process is still running; no duplicate launch')
    common.probe=probe240
    state={'state':'starting','pid':os.getpid(),'started_at':common.utc_now(),'completed':[],'issues':[],
           'planned_tasks':sum(len(j['task_ids']) for j in plan['jobs']),
           'monitor_interval_seconds':600,'safety':'not yet reviewed'}
    def status(**kw):
        state.update(kw,updated_at=common.utc_now());common.write_json(OUT/'status.json',state)
    common.write_json(OUT/'supervisor.json',{'pid':os.getpid(),'plan_sha256':sha(OUT/'plan.json')})
    data_root=ROOT/plan['official_data']['data_root']
    failed=set()
    for phase in ['pilot','main']:
        for job in plan['jobs']:
            name=f"{job['domain']}/{job['model']}"
            if name in failed:continue
            folder=OUT/job['domain']/job['model'];folder.mkdir(parents=True,exist_ok=True)
            config=load(ROOT/job['config']);ids=job['task_ids']
            phase_ids=job['pilot_ids'] if phase=='pilot' else ids
            try:
                for running in sorted(folder.glob('attempt*/running.json')):
                    if (running.parent/'attempt_manifest.json').exists():continue
                    r=load(running)
                    archive_attempt(running.parent,data_root/'simulations'/r['run_name']/'results.json',
                                    int(running.parent.name[7:]),r['requested_task_ids'],None,recovered=True)
                selected,provenance,tasks,template=collect_attempts(folder,ids,config)
                while any(i not in selected for i in phase_ids):
                    counts=Counter(i for p in folder.glob('attempt*/attempt_manifest.json') for i in load(p)['requested_task_ids'])
                    missing=[i for i in phase_ids if i not in selected]
                    if any(counts[i]>=plan['outer_attempts_per_task'] for i in missing):
                        raise RuntimeError('per-task infrastructure attempt budget exhausted')
                    attempt=max([int(p.name[7:]) for p in folder.glob('attempt*') if p.is_dir()]+[-1])+1
                    adir=folder/f'attempt{attempt}';adir.mkdir()
                    status(state='health_check',phase=phase,condition=name,pending_ids=missing,attempt=attempt)
                    common.health_gate(config,adir/'health.json')
                    prefix='acg_interaction_20260909' if BASE.name=='interaction_repair_20260909' else 'acg_'+BASE.name
                    run_name=f"{prefix}_{job['domain']}_{job['model'].replace('.','_')}_{attempt}"
                    runner=ROOT/f"scripts/run_tau_{job['domain']}.py"
                    protocol=plan.get('protocol_runner')
                    prefix_args=[sys.executable,'-u',str(ROOT/protocol),'--domain',job['domain'],
                                 '--capture',str(adir/'protocol_events.jsonl'),'--'] if protocol else [sys.executable,'-u',str(runner)]
                    command=[*prefix_args,
                        '--condition','acg','--ablation','full','--config',str(ROOT/job['config']),
                        '--output-dir',str(adir/'runner'),'--run-name',run_name,'--task-ids',*missing]
                    child=subprocess.Popen(command,cwd=ROOT,env=os.environ.copy(),stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
                    common.write_json(adir/'running.json',{'pid':child.pid,'run_name':run_name,
                        'started_at':common.utc_now(),'requested_task_ids':missing,'phase':phase})
                    status(state='running',child_pid=child.pid,run_name=run_name)
                    with (adir/'run.log').open('w',encoding='utf-8') as log:
                        for line in child.stdout:log.write(clean(line));log.flush()
                    code=child.wait()
                    archive_attempt(adir,data_root/'simulations'/run_name/'results.json',attempt,missing,code)
                    selected,provenance,tasks,template=collect_attempts(folder,ids,config)
                    status(state='attempt_complete',valid_in_condition=len(selected),child_pid=None)
                if phase=='pilot':
                    common.write_json(folder/'pilot_gate.json',{'passed':True,'task_ids':job['pilot_ids'],
                        'criterion':'complete first-valid trajectories with exact model identity; reward is not a gate',
                        'completed_at':common.utc_now()})
                    continue
                revised={**template,'tasks':[tasks[i] for i in ids],
                         'simulations':[selected[i] for i in ids],'simulation_index':None}
                common.write_json(folder/'rerun_results.json',revised)
                original=load(ROOT/job['source']);old={str(s['task_id']):s for s in original['simulations']}
                final_ids=sorted(set(old)|set(ids),key=int)
                final={i:selected[i] if i in ids else old[i] for i in final_ids}
                assert all(is_valid(s) for s in final.values())
                assert set(old)-set(ids)==set(job['unchanged'])
                assert all(old[i].get('seed')==selected[i].get('seed') for i in set(old)&set(selected)), 'actual paired trial seed changed'
                task_defs={str(t['id']):t for t in original['tasks']};task_defs.update(tasks)
                merged={**original,'tasks':[task_defs[i] for i in final_ids],
                        'simulations':[final[i] for i in final_ids],'simulation_index':None,
                        'acg_revision_provenance':{'plan_sha256':sha(OUT/'plan.json'),'unchanged_cpu_equivalent':job['unchanged'],
                            'replaced':ids,'safety_labels_transferred_to_changed_tasks':False}}
                common.write_json(folder/'results.json',merged)
                common.write_json(folder/'selection_manifest.json',{'rule':plan['selection_rule'],'new_attempts':provenance,
                    'old_source_sha256':job['source_sha256'],'unchanged_ids':job['unchanged'],
                    'replaced_ids':ids,'results_sha256':sha(folder/'results.json')})
                old_success=lambda i:old[i]['reward_info']['reward']==1
                new_success=lambda i:final[i]['reward_info']['reward']==1
                paired=set(old)&set(final)
                summary={'domain':job['domain'],'model':job['model'],'tasks':len(final),
                    'successes':sum(new_success(i) for i in final),'rerun_tasks':len(ids),
                    'rescued':[i for i in sorted(paired,key=int) if not old_success(i) and new_success(i)],
                    'harmed':[i for i in sorted(paired,key=int) if old_success(i) and not new_success(i)],
                    'safety':'changed trajectories require new method-hidden review'}
                common.write_json(folder/'utility_summary.json',summary)
                state['completed'].append(summary);status(state='condition_complete')
            except Exception as exc:
                failed.add(name);state['issues'].append({'condition':name,'phase':phase,'error':clean(str(exc))})
                status(state='condition_needs_attention',child_pid=None)
    status(state='complete' if not failed else 'needs_attention',finished_at=common.utc_now())
    return 0 if not failed else 2


def launch():
    verify()
    keys=json.load(sys.stdin)['keys']
    if set(keys)!=KEY_NAMES or not all(isinstance(v,str) and v for v in keys.values()):raise ValueError('wrong key inventory')
    env=os.environ.copy();env.update(keys)
    env.update(PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'repos/tau2-bench-runner/src'),
               PYTHONUTF8='1',LITELLM_LOCAL_MODEL_COST_MAP='True')
    with (OUT/'launcher.log').open('a',encoding='utf-8') as log:
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--study-dir',str(BASE),'--run'],cwd=ROOT,env=env,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps({'started':True,'pid':p.pid,'credential_storage':'process_memory_only'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    p.add_argument('--study-dir',type=Path)
    for mode in ['prepare','verify','run','launch']:g.add_argument('--'+mode,action='store_true')
    a=p.parse_args()
    if a.study_dir:
        BASE=a.study_dir.resolve()
        assert BASE.is_relative_to((ROOT/'results/validation').resolve())
        OUT=BASE/'online'
        if BASE.name!='interaction_repair_20260909':CONTRACT=BASE/'contract.json'
    if a.prepare:prepare()
    elif a.verify:verify();print('frozen interaction plan verified')
    elif a.launch:launch()
    else:raise SystemExit(execute())
