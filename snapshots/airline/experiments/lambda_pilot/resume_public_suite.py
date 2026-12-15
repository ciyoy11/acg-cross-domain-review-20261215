"""Resume unchanged inference settings; distinguish output limits from outages.

Original records are retained. Completed conditions are never re-sampled.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def classify(output):
    infrastructure=[];output_failures=[]
    for path in sorted((output/'audits').glob('*.jsonl')):
        calls=[]
        for line in path.read_text().splitlines():
            event=json.loads(line)
            if event.get('event')=='lambda_model_input':calls=[]
            elif event.get('event')=='lambda_model_call':calls.append(event)
            failed=(event.get('event')=='lambda_maintenance_error' or
                    (event.get('event')=='lambda_maintenance' and event.get('result',{}).get('reason')=='model_call_failed'))
            if not failed:continue
            record=dict(audit=path.name,result=event.get('result'),error_type=event.get('error_type'))
            # HTTP responses were received, but never produced a usable object.
            # These consume the original bounded output budget and remain failures.
            exhausted=bool(calls) and all(c.get('status') in {'truncated','empty_content','invalid_json'}
                and isinstance(c.get('usage',{}).get('total_tokens'),int) for c in calls)
            if exhausted:
                record.update(classification='model_output_budget_exhausted',attempts=len(calls),
                    reported_tokens=sum(c['usage']['total_tokens'] for c in calls),
                    finish_reasons=[c['usage'].get('_finish_reason') for c in calls])
                output_failures.append(record)
            else:infrastructure.append(record)
    return dict(model_output_failures=output_failures,infrastructure_errors=infrastructure)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('suite',type=Path)
    parser.add_argument('--timeout',type=int,default=21600);args=parser.parse_args()
    suite=args.suite.resolve();root=Path(__file__).resolve().parents[2]
    config=json.loads((suite/'suite.json').read_text())
    if not os.environ.get('MODEL_API_KEY'):raise RuntimeError('MODEL_API_KEY required')
    import fcntl
    lock_handle=(suite/'.continuation.lock').open('a+')
    fcntl.flock(lock_handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock_handle.seek(0);lock_handle.truncate();lock_handle.write(str(os.getpid()));lock_handle.flush()
    for filename in ['progress.json','launch_status.json']:
        old=suite/filename;backup=suite/(filename+'.first_stop')
        if old.exists() and not backup.exists():backup.write_bytes(old.read_bytes())
    previous=json.loads((suite/'progress.json').read_text()) if (suite/'progress.json').exists() else []
    by_name={r['condition']:r for r in previous};progress=[]
    def status(state,**extra):
        (suite/'launch_status.json').write_text(json.dumps(dict(status=state,resumed=True,updated=time.time(),pid=os.getpid(),**extra),indent=2))
        (suite/'progress.json').write_text(json.dumps(progress,indent=2))
    def summarize():
        from summarize_public_suite import summarize as original
        result=original(suite)
        for row in result['rows']:
            normalized=suite/(row['family']+'_'+row['arm'])/'manifest.budget_terminated.json'
            if normalized.exists():
                normalized_data=json.loads(normalized.read_text())
                row.update(finished=True,rewards=normalized_data['rewards'],raw_rewards=normalized_data['raw_rewards'],
                    mean_original_reward=None,end_to_end_success_rate=normalized_data['mean_reward'],
                    task_model_output_budget_failures=len(normalized_data['model_output_budget_failed_tasks']),
                    budget_termination_note=normalized_data['interpretation'])
            path=suite/(row['family']+'_'+row['arm'])/'failure_classification.json'
            if path.exists():
                classification=json.loads(path.read_text())
                row['model_output_exhaustions']=len(classification['model_output_failures'])
                row['infrastructure_valid']=not classification['infrastructure_errors'] and (not (path.parent/'infrastructure_errors.json').exists() or normalized.exists())
        result['continuation_note']='Output-limit failures retained with original rewards, tokens and attempts. No completed condition re-run.'
        (suite/'summary.json').write_text(json.dumps(result,indent=2))
    env=dict(os.environ,ACG_TAU_DATA_CONFIG=str(suite/'data.json'),MODEL_BASE_URL='https://agi.tongji.edu.cn/v1',
             AGENT_MODEL='DeepSeek-V4.1-Flash',MODEL_THINKING='disabled')
    for family,arm in config['order']:
        for filename,expected in config.get('runtime_code_sha256',{}).items():
            if hashlib.sha256((root/filename).read_bytes()).hexdigest()!=expected:
                status('stopped_code_drift',file=filename);return 5
        for filename,expected in config.get('input_sha256',{}).items():
            if hashlib.sha256((suite/filename).read_bytes()).hexdigest()!=expected:
                status('stopped_input_drift',file=filename);return 5
        name=family+'_'+arm;output=suite/name;manifest=output/'manifest.json'
        from normalize_budget_termination import normalize
        if not manifest.exists():manifest=normalize(suite,name) or manifest
        row=dict(by_name.get(name,dict(condition=name,started=time.time())))
        progress.append(row)
        if not manifest.exists():
            if output.exists():status('stopped_incomplete_output',condition=name);return 2
            row.update(status='running');status('full_running',condition=name)
            cmd=[sys.executable,'-B',str(root/'scripts/run_tau_retail.py'),'--condition','acg','--config',str(suite/'models.json'),
                 '--maintenance-config',str(suite/(name+'.json')),'--output-dir',str(output),'--run-name',suite.name+'_'+name,
                 '--task-ids',*config['task_ids']]
            with (suite/(name+'.log')).open('w') as log:
                process=subprocess.Popen(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                row['pid']=process.pid;status('full_running',condition=name)
                try:code=process.wait(timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    import signal
                    os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=30)
                    row.update(status='timeout',finished=time.time());status('stopped_timeout',condition=name);return 3
            row['finished']=time.time();row['exit_code']=code
            if code:
                manifest=normalize(suite,name) or manifest
                if not manifest.exists():
                    row['status']='runner_failed';status('stopped_runner_error',condition=name);return code
        classification=classify(output)
        (output/'failure_classification.json').write_text(json.dumps(classification,indent=2))
        if classification['infrastructure_errors']:
            row['status']='infrastructure_error';status('stopped_for_review',condition=name);summarize();return 4
        actor_budget_file=output/'manifest.budget_terminated.json'
        row.update(status='completed',model_output_exhaustions=len(classification['model_output_failures']),
            task_output_budget_exhaustions=len(json.loads(actor_budget_file.read_text())['model_output_budget_failed_tasks']) if actor_budget_file.exists() else 0)
        from score_repaired_specs import score_condition
        score_condition(suite/(name+'.json'),output)
        if family in {'new_user_requirement','continuous_changes'}:
            from score_evolving_tasks import score
            (output/'constraint_scores.json').write_text(json.dumps([score(p,2 if family=='continuous_changes' else 1)
                for p in sorted((output/'audits').glob('*.jsonl'))],indent=2))
        summarize();status('full_running',last_completed=name)
        print(name,'completed',flush=True)
    status('full_completed');return 0

if __name__=='__main__':sys.exit(main())
