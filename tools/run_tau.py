"""Linux-friendly direct runner. Explicit API execution and official data directory required."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('domain',choices=['airline','retail'])
p.add_argument('--data',type=Path,required=True,help='Full official Tau2 data root, including db.json')
p.add_argument('--output',type=Path,required=True)
p.add_argument('--tasks',nargs='+',required=True)
p.add_argument('--method',choices=['acg','official_raw','agentspec'],default='acg')
p.add_argument('--execute',action='store_true')
a=p.parse_args()
source=root/'snapshots'/a.domain
data=a.data.resolve(strict=True)
if not (data/'tau2/domains'/a.domain/'db.json').exists(): raise SystemExit('Full official database is required')
if not a.execute: raise SystemExit('No API calls. Add --execute after checking data/model configuration.')
if not os.environ.get('MODEL_API_KEY'): raise SystemExit('Set MODEL_API_KEY in the environment')
out=a.output.resolve()
if out.exists(): raise SystemExit('Use a new output directory; preserve all prior attempts.')
out.mkdir(parents=True)
env=dict(os.environ)
env.update(PYTHONPATH=os.pathsep.join(map(str,[source/'src',source/'experiments/lambda_pilot',root/'vendor/tau2/src'])),
    TAU2_DATA_DIR=str(data),ACG_AIRLINE_DATA_ROOT=str(data),ACG_AIRLINE_PROTOCOL='official_v2',ACG_TAU_PROTOCOL='official_v2',
    ACG_REVIEW_CACHE_DIR=str(out/'approved_reviews'),PYTHONUTF8='1',LITELLM_LOCAL_MODEL_COST_MAP='True')
if a.domain=='retail':
    config=json.loads((source/'configs/tau_server_data.json').read_text(encoding='utf-8'))
    config['data_root']=str(data)
    path=out/'data_paths.json'; path.write_text(json.dumps(config),encoding='utf-8')
    env['ACG_TAU_DATA_CONFIG']=str(path)
model=source/('configs/airline/unified-deepseek41.json' if a.domain=='airline' else 'configs/smoke_deepseek41.json')
cmd=[sys.executable,'-X','utf8',str(source/f'scripts/run_tau_{a.domain}.py'),'--condition',a.method,
     '--config',str(model),'--output-dir',str(out/'output'),'--run-name',out.name,'--task-ids',*a.tasks]
if a.method=='acg': cmd+=['--unified']
raise SystemExit(subprocess.call(cmd,cwd=source,env=env))
