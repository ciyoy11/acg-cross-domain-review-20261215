"""Run selected existing tests with one source snapshot; never provide API credentials."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('domain',choices=['airline','retail','appworld'])
a=p.parse_args()
source=root/'snapshots'/a.domain
stage2=root/'snapshots/InterventionBench-stage02'
stage1=root/'snapshots/InterventionBench-stage01-20261203'
env={k:v for k,v in os.environ.items() if not (k.endswith('API_KEY') or k in ('MODEL_API_KEY','OPENAI_API_KEY'))}
env.update(PYTHONPATH=os.pathsep.join(map(str,[source/'src',source/'experiments/lambda_pilot',source,stage2,stage1,root/'vendor/tau2/src'])),
    TAU2_DATA_DIR=str(root/'vendor/tau2/data'),ACG_AIRLINE_DATA_ROOT=str(root/'vendor/tau2/data'),ACG_REPO_SRC=str(source/'src'),ACG_STAGE1_ROOT=str(stage1),
    PYTHONUTF8='1',LITELLM_LOCAL_MODEL_COST_MAP='True')
if a.domain=='airline':
    files=[source/'tests/test_airline_plan_transactions.py',source/'tests/test_airline_provider_protocol.py',source/'tests/test_airline_v5_handoff.py']
elif a.domain=='retail':
    files=[f for f in (source/'tests').glob('test*oneshot*.py')]
else:
    files=[stage2/'test_creation_footprints.py',stage2/'test_plan_transactions.py']
if not files: raise SystemExit('No selected tests found')
raise SystemExit(subprocess.call([sys.executable,'-m','pytest',*[str(f) for f in files],'-q'],cwd=source,env=env))
