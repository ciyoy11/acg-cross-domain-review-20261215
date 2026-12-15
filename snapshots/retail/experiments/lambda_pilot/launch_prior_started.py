"""Detach a frozen, explicitly selected rerun; stop on code/API runner failure.

    python launch_prior_started.py ROOT SUITE < key-on-stdin

The credential is inherited in memory by the worker, never saved in metadata.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    root, suite = map(lambda x: Path(x).resolve(), sys.argv[1:3])
    worker = len(sys.argv) == 4 and sys.argv[3] == '--worker'
    gate = json.loads((root / 'offline_gate.json').read_text())
    plan = json.loads((suite / 'plan.json').read_text())
    if not gate.get('accepted') or gate['final_code_sha256'] != plan['code_sha256']:
        raise RuntimeError('Final offline validation does not match the frozen code')
    for name, expected in plan['code_sha256'].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Code changed after offline validation: ' + name)
    prior = json.loads((suite / 'prior_started_inventory.json').read_text())
    if {r['name'] for r in prior} != {r['name'] for r in plan['jobs']}:
        raise RuntimeError('Rerun contains jobs outside the prior-started inventory')
    env = os.environ.copy()
    if not worker:
        key = sys.stdin.read().strip()
        if not key:
            raise RuntimeError('API credential required on stdin')
        model = json.loads((suite / 'models.json').read_text())['agent_model']
        env.update(MODEL_API_KEY=key, MODEL_BASE_URL=model['endpoint'], AGENT_MODEL=model['wire_model'],
                   PYTHONPATH=str(root / 'src') + ':' + str(root / 'experiments/lambda_pilot') + ':' + str(root / 'tests'),
                   PYTHONUNBUFFERED='1', LITELLM_LOCAL_MODEL_COST_MAP='True', LOGURU_LEVEL='ERROR')
        env.update(json.loads((suite / 'lambda_call_settings.json').read_text()))
        with (suite / 'launcher.log').open('x') as log:
            child = subprocess.Popen([sys.executable, '-B', __file__, str(root), str(suite), '--worker'],
                cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        row = dict(pid=child.pid, started=time.time(), jobs=len(plan['jobs']), suite=str(suite))
        (suite / 'launcher_pid.json').write_text(json.dumps(row, indent=2))
        print(json.dumps(row))
        return 0
    row = dict(status='running', pid=os.getpid(), started=time.time(), jobs=len(plan['jobs']))
    status = suite / 'launcher_status.json'
    status.write_text(json.dumps(row, indent=2))
    result = subprocess.run([sys.executable, '-B', str(root / 'experiments/lambda_pilot/run_domain_suite.py'), str(suite)],
                            cwd=root, env=env)
    row.update(status='completed' if result.returncode == 0 else 'stopped_for_review',
               exit_code=result.returncode, finished=time.time())
    status.write_text(json.dumps(row, indent=2))
    return result.returncode


if __name__ == '__main__':
    sys.exit(main())
