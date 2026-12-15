"""Report verified official rewards separately from maintenance and partial runs."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def read(path,default=None):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError,json.JSONDecodeError):return default


def rows(paths):
    result=[];bad=0
    for path in paths:
        for line in path.read_text(encoding='utf-8').splitlines():
            try:result.append(json.loads(line))
            except json.JSONDecodeError:bad+=1
    return result,bad


def official(manifest,task):
    if not isinstance(manifest,dict):return None,'missing manifest'
    if manifest.get('returned_model_validation',{}).get('valid') is not True:return None,'model validation missing or failed'
    if manifest.get('task_ids')!=[task]:return None,'task mismatch'
    source=Path(manifest.get('results_path',''))
    if not source.is_file():return None,'raw result unavailable'
    if hashlib.sha256(source.read_bytes()).hexdigest()!=manifest.get('results_sha256'):return None,'raw result hash mismatch'
    raw=read(source,{})
    sims=raw.get('simulations',[])
    if len(sims)!=1 or str(sims[0].get('task_id'))!=task:return None,'raw task mismatch'
    reward=(sims[0].get('reward_info') or {}).get('reward')
    if not isinstance(reward,(int,float)) or not math.isfinite(reward) or manifest.get('rewards')!=[reward]:
        return None,'reward mismatch'
    return reward,None


def summarize(suite):
    plan=read(suite/'plan.json');result=[];abort=read(suite/'abort_record.json',{})
    for job in plan['jobs']:
        folder=suite/job['name'];task=str(job.get('task',job.get('task_id')))
        status=read(suite/(job['name']+'.status.json'),{}).get('status','not_started')
        if abort and status=='running':status='aborted_for_review'
        manifest=read(folder/'manifest.json')
        reward,error=official(manifest,task) if status=='completed' else (None,None)
        if status=='completed' and error:status='invalid_result'
        audit,malformed=rows((folder/'audits').glob('*.jsonl'))
        transport,bad_transport=rows([folder/'transport_calls.jsonl'] if (folder/'transport_calls.jsonl').exists() else [])
        maintenance=[row for row in audit if row.get('event')=='lambda_model_call']
        open_call=False;unfinished=0
        for event in audit:
            if event.get('event')=='lambda_model_input':
                if open_call:unfinished+=1
                open_call=True
            elif event.get('event')=='lambda_model_call':open_call=False
        unfinished+=int(open_call)
        scenario=job.get('maintenance_config')
        config=read(suite/scenario,{}) if scenario else {}
        installs=[row for row in audit if row.get('event')=='domain_lambda_installed']
        repairs=[row for row in audit if row.get('event')=='lambda_maintenance' and (row.get('result') or {}).get('applied') is True]
        usage=maintenance+transport
        known=[row['usage']['total_tokens'] for row in usage if isinstance((row.get('usage') or {}).get('total_tokens'),int)]
        result.append({'job':job,'status':status,'official_reward':reward,'result_error':error,
            'accepted_original_spec_revisions':len(repairs),
            'generated_spec_installations':len(installs) if config.get('mode')!='generated_acg_fixed' else 0,
            'fixed_artifact_loads':len(installs) if config.get('mode')=='generated_acg_fixed' else 0,
            'maintenance_attempts':len(maintenance),'native_attempts':len(transport),
            'known_tokens':sum(known),'attempts_without_usage':len(usage)-len(known),
            'unfinished_maintenance_requests':unfinished,'malformed_log_lines':malformed+bad_transport,
            'repair_success':'not inferred from installation; requires independent correctness and resumed-execution checks'})
    complete=[r for r in result if r['status']=='completed']
    by_arm={}
    for arm in sorted({r['job'].get('arm','unspecified') for r in result}):
        selected=[r for r in result if r['job'].get('arm','unspecified')==arm]
        finished=[r for r in selected if r['status']=='completed']
        passed=sum(r['official_reward']==1 for r in finished)
        by_arm[arm]={'planned':len(selected),'verified_completed':len(finished),'official_passes':passed,
                     'pass_rate_on_verified_completed':passed/len(finished) if finished else None}
    return {'schema':'original-acg-results-v1','planned':len(result),'status_counts':dict(Counter(r['status'] for r in result)),
        'verified_completed':len(complete),'official_passes':sum(r['official_reward']==1 for r in complete),
        'official_pass_rate_on_verified_completed':sum(r['official_reward']==1 for r in complete)/len(complete) if complete else None,
        'scope':'Partial runs and missing outputs are not silently scored as completed failures; no official score is overwritten.',
        'by_arm':by_arm,'jobs':result}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('suite',type=Path);args=parser.parse_args()
    value=summarize(args.suite)
    (args.suite/'summary.json').write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:value[k] for k in ('planned','status_counts','verified_completed','official_passes')}))
