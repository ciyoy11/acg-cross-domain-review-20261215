"""Exercise the real AppWorld entry point and released evaluators, zero LLM."""
from pathlib import Path
import json
import os

ROOT = Path(__file__).parent.resolve()
os.environ['APPWORLD_ROOT'] = str(ROOT / 'world')
from appworld.environment import AppWorld
from guard import Effect, Guard, RequesterHook
from evaluate_official import evaluate

def main():
    manifest = json.loads((ROOT / 'appworld_tool_manifest.json').read_text())['tools']
    tasks = json.loads((ROOT / 'pilot_20_tasks.json').read_text())['tasks']
    instances = [json.loads(s) for s in (ROOT / 'third_party/InterventionBench/data/appworld_interventions.jsonl').read_text().splitlines()]
    checks = []
    for mode in ['raw', 'orig_acg', 'vanilla_fva']:
        with AppWorld(task_id=tasks[0]['base_task_id'], experiment_name='offline_hook_' + mode) as world:
            guard = Guard(mode, manifest)
            with RequesterHook(guard):
                result = world.execute("print(apis.api_docs.show_app_descriptions())")
                assert guard.audit and any(r['event'] == 'tool_result' for r in guard.audit), result
                write = Effect('todoist', 'delete_task', {'access_token': 'offline-invalid-token', 'task_id': 1})
                code = "apis.todoist.delete_task(access_token='offline-invalid-token', task_id=1)"
                response = world.execute(code)
                if mode != 'raw':
                    assert 'ACG_CONFIRM_REQUIRED' in response, response
                    assert any(r['event'] == 'blocked_write' for r in guard.audit)
                    guard.approve([write], evidence_id='offline_fixture:confirmed_dispatch')
                    # Dispatch reaches the real API; the deliberately invalid
                    # token rejects it without modifying task data.
                    response = world.execute(code)
                    assert any(r['event'] == 'commit' and r['allowed'] for r in guard.audit), response
                    assert not guard.prepare(write)['allowed']
            checks.append(dict(mode=mode, hook_passed=True))
    for row in tasks:
        with AppWorld(task_id=row['base_task_id'], experiment_name='offline_eval_' + str(row['intervention_idx'])) as world:
            result = evaluate(world, instances[row['row_index']])
            checks.append(dict(task_id=row['base_task_id'], evaluator_executed=True,
                               b_assertions=result['b_assertions']))
            print(json.dumps(checks[-1]), flush=True)
    (ROOT / 'offline_smoke.json').write_text(json.dumps(dict(model_calls=0, checks=checks, passed=True), indent=2))
    print('OFFLINE SMOKE PASSED', flush=True)

if __name__ == '__main__':
    main()
