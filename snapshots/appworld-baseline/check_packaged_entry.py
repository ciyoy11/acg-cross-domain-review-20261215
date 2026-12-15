"""No-API integration check. Produces no-op fixture scores, NOT experiment results."""
from pathlib import Path
import importlib.util
import json
import os
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
os.environ['ACG_STAGE1_ROOT'] = str(ROOT/'stage1')
os.environ['ACG_STAGE2_ROOT'] = str(ROOT/'stage2')
os.environ['APPWORLD_ROOT'] = r'D:\iclr\ACG-unified-20261209\output\world_local'
os.environ['APPWORLD_CACHE'] = r'D:\iclr\ACG-unified-20261209\output\world_cache'
sys.path[:0] = [str(ROOT/'src'),str(ROOT/'stage2'),str(ROOT/'stage1'),
               str(ROOT/'stage1/third_party/InterventionBench/src')]
spec = importlib.util.spec_from_file_location('packaged_runner',ROOT/'scripts/run_appworld_unified.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

# A missing transitive evaluator file must fail the preflight, not a paid run.
runner.validate_runtime_imports()
import evaluate_official
for filename in ('score_add_assertions.py', 'eval.py'):
    assert (evaluate_official.ROOT/filename).is_file()

out = ROOT/'checks/packaged_entry_v2'
args = SimpleNamespace(tasks=ROOT/'stage1/pilot_20_tasks.json',output=out,
                       methods=['raw'], enable_provenance=False)
for arm in ('bootstrap_A', 'raw'):
    command = runner.child_command(args,0,arm)
    assert command[command.index('--methods')+1:] == ['raw']
    preflight = [word for word in command if word != '--execute']
    result = subprocess.run(preflight,capture_output=True,text=True,encoding='utf8')
    assert result.returncode == 0, result.stderr
    assert 'lambda_contracts' not in result.stdout, result.stdout

if len(sys.argv)>1:
    mode = sys.argv[1]
    assert mode in ('bootstrap_A','raw')
    import requests
    def no_network(*args,**kwargs):
        raise AssertionError('Network forbidden in this offline entry check')
    requests.sessions.Session.request = no_network
    from interventionbench.runner.workers import appworld as worker
    def no_model_loop(world,messages,steps,client,**kwargs):
        # Exercise real sandbox execution and both evaluators, with no business action.
        output = world.execute('print("offline packaging check")')
        steps.append(dict(role='assistant',content='print("offline packaging check")',metadata={'step':0}))
        steps.append(dict(role='user',content=str(output),metadata={'step':0}))
        return messages, steps, (1 if kwargs.get('inject_after') else None), 1
    worker._react_loop = no_model_loop
    cfg=runner.read(ROOT/'configs/appworld_unified.json')
    assert runner.run_job(0,mode,out,tasks_file=args.tasks,paper_config=cfg)
    task=runner.read(args.tasks)['tasks'][0]
    slot=out/mode/f"00_{task['base_task_id']}_{task['intervention_idx']}"
    meta=runner.read(slot/'job_meta.json')
    assert meta['model_calls']==0 and meta['status']=='completed'
    assert (slot/'eval_result.json').is_file()
    print(json.dumps(dict(check=mode,passed=True,api_calls=0,
                          experiment_result=False)))
else:
    print(json.dumps(dict(preflight_and_child_method_checks=True,api_calls=0)))
