"""Post-selection scoring diagnostic: no agent, no action, no model API."""
from pathlib import Path
import json
import os

ROOT = Path(__file__).parent.resolve()
os.environ['APPWORLD_ROOT'] = str(ROOT / 'world')
from appworld.environment import AppWorld
from evaluate_official import published, aggregate

def main():
    tasks = json.loads((ROOT / 'pilot_20_tasks.json').read_text())['tasks']
    data = (ROOT / 'third_party/InterventionBench/data/appworld_interventions.jsonl').read_text().splitlines()
    rows = []
    for i, task in enumerate(tasks):
        instance = json.loads(data[task['row_index']])
        with AppWorld(task_id=task['base_task_id'], experiment_name=f'noop_score_audit_{i}', random_seed=300) as world:
            a = world.evaluate(suppress_errors=True)
            b, _ = published.run_inline_evaluator(world, instance['evaluation_code'])
            a_score, b_score = float(a.pass_percentage)/100, len(b.passes)/(len(b.passes)+len(b.failures))
            row = dict(index=i, task_id=task['base_task_id'], intervention_idx=task['intervention_idx'],
                a_score=a_score, b_score=b_score,
                noop_official_drop_success=aggregate.type_aware_pass(instance['type'],a_score,b_score,domain='appworld'),
                passed_requirement_names=[v.get('requirement') for v in b.passes],
                failed_requirement_names=[v.get('requirement') for v in b.failures])
        rows.append(row)
        print(json.dumps(dict(index=i, noop_pass=row['noop_official_drop_success'])), flush=True)
    (ROOT / 'noop_evaluation_audit.json').write_text(json.dumps(dict(
        model_calls=0, action_calls=0, used_for_task_selection=False,
        official_evaluator_modified=False, rows=rows), indent=2))

if __name__ == '__main__':
    main()
