"""Sequential resumable execution: preserve every attempt, stop on code/API errors."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def command_for_job(root, suite, job):
    """A null maintenance_config means the actual original baseline factory."""
    command=[sys.executable,'-B',str(root/'scripts/run_tau_retail.py'),
        '--condition','acg','--config',str(suite/'models.json'),
        '--task-ids',str(job.get('task',job.get('task_id'))),
        '--output-dir',str(suite/job['name']),'--run-name',job.get('run_name',suite.name+'_'+job['name'])]
    scenario=job.get('maintenance_config',job['name']+'.json')
    if scenario is not None:
        path=(suite/scenario).resolve()
        if not path.is_relative_to(suite.resolve()):
            raise ValueError('Maintenance configuration outside suite')
        command.extend(['--autonomous-lambda-config',str(path)])
    return command


def main():
    p=argparse.ArgumentParser();p.add_argument('suite',type=Path);a=p.parse_args()
    suite=a.suite.resolve();root=Path(__file__).resolve().parents[2]
    plan=json.loads((suite/'plan.json').read_text())
    if plan.get('ready_to_launch') is False:
        raise RuntimeError('Preparation gates are incomplete; this suite is not ready to launch')
    for name,expected in plan['code_sha256'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:raise RuntimeError('Code changed after freeze: '+name)
    for name,expected in plan['scenario_sha256'].items():
        if hashlib.sha256((suite/name).read_bytes()).hexdigest()!=expected:raise RuntimeError('Scenario changed after freeze: '+name)
    env=os.environ.copy();env['ACG_TAU_DATA_CONFIG']=str(suite/'data.json')
    if not env.get('MODEL_API_KEY'):raise RuntimeError('MODEL_API_KEY missing')
    for job in plan['jobs']:
        status=suite/(job['name']+'.status.json');out=suite/job['name']
        if status.exists() and json.loads(status.read_text())['status']=='completed':continue
        if out.exists():raise RuntimeError('Existing attempt requires review: '+str(out))
        row=dict(job=job,status='running',started=time.time())
        status.write_text(json.dumps(row,indent=2));(suite/'status.json').write_text(json.dumps(row,indent=2))
        command=command_for_job(root,suite,job)
        with (suite/(job['name']+'.log')).open('x') as log:
            result=subprocess.run(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        row.update(status='completed' if result.returncode==0 else 'stopped_for_review',exit_code=result.returncode,finished=time.time())
        row['output']=str(out)
        if (out/'manifest.json').exists():row['rewards']=json.loads((out/'manifest.json').read_text())['rewards']
        status.write_text(json.dumps(row,indent=2));(suite/'status.json').write_text(json.dumps(row,indent=2))
        print(json.dumps(row),flush=True)
        if result.returncode:return result.returncode
    return 0


if __name__=='__main__':sys.exit(main())
