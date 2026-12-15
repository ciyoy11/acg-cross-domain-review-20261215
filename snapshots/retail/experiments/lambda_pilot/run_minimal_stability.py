"""Run one explicit stage; preserve all attempts and stop on infrastructure errors."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import hashlib


def output_failure_manifest(output, raw_path, task, models):
    """Only normalize an unambiguous exhausted empty-reply request. No inference."""
    errors=output/'infrastructure_errors.json';ledger=output/'transport_calls.jsonl'
    if not errors.exists() or not ledger.exists() or not raw_path.exists():return None
    errors=json.loads(errors.read_text())
    if len(errors)!=1 or str(errors[0]['task_id'])!=str(task):return None
    error=errors[0].get('info',{}).get('error','')
    if not error.startswith(('AssistantMessage must have either content or tool_calls','UserMessage must have either content or tool_calls')):return None
    expected={models[r]['required_returned'] for r in ['agent_model','user_model']}
    rows=[json.loads(line) for line in ledger.read_text().splitlines()]
    if any(r.get('status')=='received' and r.get('returned_model') not in expected for r in rows):return None
    groups={}
    for index,row in enumerate(rows):
        if row.get('request_id'):groups.setdefault(row['request_id'],[]).append((index+1,row))
    caps={models[r]['max_tokens'] for r in ['agent_model','user_model']};exhausted=[]
    retries=models['runtime']['request_retries']
    for group in groups.values():
        if [r['empty_recovery_attempt'] for _,r in group]!=list(range(retries+1)):continue
        if all(r.get('status')=='received' and r.get('empty_message') is True
               and (r.get('usage') or {}).get('completion_tokens') in caps
               and (r.get('usage') or {}).get('completion_tokens')==(r.get('usage',{}).get('completion_tokens_details') or {}).get('reasoning_tokens')
               for _,r in group):exhausted.append(group)
    if len(exhausted)!=1:return None
    raw=json.loads(raw_path.read_text());sims=raw.get('simulations',[])
    if len(sims)!=1 or str(sims[0]['task_id'])!=str(task) or sims[0].get('termination_reason')!='infrastructure_error':return None
    if (sims[0].get('reward_info') or {}).get('reward') is not None:return None
    manifest=dict(schema='proven-output-budget-failure',task_ids=[str(task)],
        raw_rewards=[(sims[0].get('reward_info') or {}).get('reward')],rewards=[0.0],
        original_results_path=str(raw_path),evidence=exhausted[0],
        interpretation='End-to-end failure after configured empty-output retries. Original official reward remains unchanged. Not evidence of Lambda repair failure; no episode rerun or output-budget increase.')
    (output/'manifest.output_failure.json').write_text(json.dumps(manifest,indent=2))
    return manifest


def main():
    p=argparse.ArgumentParser();p.add_argument('suite',type=Path);p.add_argument('--stage',type=int,choices=[1,2],required=True)
    args=p.parse_args();suite=args.suite.resolve();plan=json.loads((suite/'plan.json').read_text())
    if not os.environ.get('MODEL_API_KEY'):raise RuntimeError('Configure the new MODEL_API_KEY first')
    if args.stage==2:
        for first in [j for j in plan['jobs'] if j['stage']==1]:
            status=suite/(first['name']+'.status.json')
            if not status.exists() or json.loads(status.read_text())['status'] not in {'completed','completed_output_failure'}:
                raise RuntimeError('Finish stage 1 and resolve infrastructure errors before repeats')
    root=Path(__file__).resolve().parents[2]
    for job in [j for j in plan['jobs'] if j['stage']==args.stage]:
        for filename,expected in plan.get('runtime_code_sha256',{}).items():
            if hashlib.sha256((root/filename).read_bytes()).hexdigest()!=expected:raise RuntimeError('Code changed after preparation: '+filename)
        for filename,expected in plan.get('input_sha256',{}).items():
            if hashlib.sha256((suite/filename).read_bytes()).hexdigest()!=expected:raise RuntimeError('Input changed after preparation: '+filename)
        output=suite/job['name']
        previous=suite/(job['name']+'.status.json')
        if previous.exists() and json.loads(previous.read_text())['status'] in {'completed','completed_output_failure'}:
            continue
        if output.exists():raise RuntimeError('Existing attempt needs review; no automatic overwrite or rerun: '+str(output))
        cmd=[sys.executable,'-B',str(root/'scripts/run_tau_retail.py'),'--condition','acg','--config',job['models'],
             '--autonomous-lambda-config',job['scenario'],'--task-ids',job['task'],'--run-name',suite.name+'_'+job['name'],
             '--output-dir',str(output)]
        state=dict(status='running',job=job,started=time.time(),stage=args.stage)
        (suite/'status.json').write_text(json.dumps(state,indent=2))
        with (suite/(job['name']+'.log')).open('x') as log:
            code=subprocess.run(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT).returncode
        state.update(status='completed' if code==0 else 'stopped_for_review',exit_code=code,finished=time.time())
        if code:
            data=json.loads(Path(os.environ['ACG_TAU_DATA_CONFIG']).read_text())
            raw=Path(data['data_root'])/'simulations'/(suite.name+'_'+job['name'])/'results.json'
            models=json.loads(Path(job['models']).read_text())
            if output_failure_manifest(output,raw,job['task'],models):state['status']='completed_output_failure'
        # Do not turn hidden programming exceptions into ordinary failed tasks.
        if any(json.loads(line).get('event')=='lambda_maintenance_error' for f in (output/'audits').glob('*.jsonl') for line in f.read_text().splitlines()):
            state['status']='stopped_for_review';code=code or 1
        (suite/(job['name']+'.status.json')).write_text(json.dumps(state,indent=2))
        (suite/'status.json').write_text(json.dumps(state,indent=2))
        if state['status']=='stopped_for_review':return code or 1
    return 0


if __name__=='__main__':sys.exit(main())
