"""Execute each frozen suite condition with bounded duration and progress files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('suite',type=Path)
    parser.add_argument('--timeout',type=int,default=21600)
    args=parser.parse_args()
    suite=args.suite.resolve(); root=Path(__file__).resolve().parents[2]
    manifest=json.loads((suite/'suite.json').read_text())
    env=dict(os.environ,ACG_TAU_DATA_CONFIG=str(suite/'data.json'),
             MODEL_BASE_URL='https://agi.tongji.edu.cn/v1',AGENT_MODEL='DeepSeek-V4.1-Flash',MODEL_THINKING='disabled')
    if not env.get('MODEL_API_KEY'): raise RuntimeError('MODEL_API_KEY required')
    lock=suite/'.supervisor.lock'
    descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(descriptor,'w') as handle:handle.write(str(os.getpid()))
    progress=[]
    for family,arm in manifest['order']:
        for name, expected in manifest.get('runtime_code_sha256',{}).items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
                (suite/'code_drift.json').write_text(json.dumps(dict(changed_file=name)))
                return 5
        name=family+'_'+arm
        output=suite/name
        row=dict(condition=name,started=time.time(),status='running')
        progress.append(row)
        def save(): (suite/'progress.json').write_text(json.dumps(progress,indent=2))
        save()
        if output.exists():
            row.update(status='existing_output_requires_review');save();return 2
        cmd=[sys.executable,'-B',str(root/'scripts/run_tau_retail.py'),'--condition','acg',
             '--config',str(suite/'models.json'),'--maintenance-config',str(suite/(name+'.json')),
             '--output-dir',str(output),'--run-name',suite.name+'_'+name,'--task-ids',*manifest['task_ids']]
        with (suite/(name+'.log')).open('w') as log:
            process=subprocess.Popen(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            row['pid']=process.pid;save()
            try: code=process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(process.pid,signal.SIGTERM)
                process.wait(timeout=30)
                row.update(status='timeout',finished=time.time());save();return 3
        maintenance_errors=[]
        for path in (output/'audits').glob('*.jsonl'):
            for line in path.read_text().splitlines():
                event=json.loads(line)
                if event.get('event')=='lambda_maintenance_error' or (
                    event.get('event')=='lambda_maintenance' and event.get('result',{}).get('reason')=='model_call_failed'):
                    maintenance_errors.append(dict(audit=path.name,event=event.get('event'),result=event.get('result'),error_type=event.get('error_type')))
        if maintenance_errors:
            (output/'maintenance_errors.json').write_text(json.dumps(maintenance_errors,indent=2))
            row.update(status='maintenance_error_requires_review',finished=time.time());save();return 4
        row.update(status='completed' if code==0 else 'runner_failed',exit_code=code,finished=time.time());save()
        if code: return code
        if family in {'new_user_requirement','continuous_changes'}:
            from score_evolving_tasks import score
            scores=[score(p,2 if family=='continuous_changes' else 1) for p in sorted((output/'audits').glob('*.jsonl'))]
            (output/'constraint_scores.json').write_text(json.dumps(scores,indent=2))
        from score_repaired_specs import score_condition
        score_condition(suite/(name+'.json'),output)
        from summarize_public_suite import summarize
        (suite/'summary.json').write_text(json.dumps(summarize(suite),indent=2))
        print(name,row['status'],flush=True)
    return 0

if __name__=='__main__':sys.exit(main())
