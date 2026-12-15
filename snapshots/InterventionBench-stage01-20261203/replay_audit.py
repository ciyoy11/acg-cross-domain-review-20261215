"""Offline replay of observed model code and recorded confirmations only.

Adds step/intervention labels to tool events and obtains assertion requirement
names from the public evaluator. No hidden reference solution or raw database
state is loaded into the agent/audit output. Replay is accepted only when its
observed API results and scores match the original run.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import os
import sys
import traceback

ROOT = Path(__file__).parent.resolve()
os.environ['APPWORLD_ROOT'] = str(ROOT / 'world')
sys.path.insert(0, str(ROOT / 'third_party/InterventionBench/src'))
from guard import Guard, RequesterHook
from confirmation import Confirmation
from evaluate_official import published, aggregate

def clean(value):
    if isinstance(value, dict):
        return {k: ('<credential>' if 'token' in k or 'password' in k else clean(v)) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value

class ReplayClient:
    def __init__(self, audit):
        self.rows = [r for r in audit if r['event'] == 'user_simulator_response']
        self.index = 0

    def chat(self, messages):
        payload = json.loads(messages[-1]['content'])
        if self.index >= len(self.rows):
            raise RuntimeError('Replay requested a confirmation absent from original trace')
        row = self.rows[self.index]
        assert row['operation'] == payload['operation']
        assert clean(row['effects']) == clean(payload['exact_actions']), 'Confirmation actions changed during replay'
        self.index += 1
        return SimpleNamespace(content=json.dumps(row['response']))

class TrackedGuard(Guard):
    step = None
    post_intervention = False

    def emit(self, event, **data):
        super().emit(event, step=self.step, post_intervention=self.post_intervention, **data)

def signature(events):
    return [clean({k: r[k] for k in ['effect', 'status_code', 'result']})
            for r in events if r['event'] == 'tool_result']

def audit_one(job):
    from appworld.environment import AppWorld
    from interventionbench.domains.appworld import _extract_code
    meta = json.loads((job / 'job_meta.json').read_text())
    if meta['status'] != 'completed' or meta['mode'] == 'bootstrap_A':
        return
    output = job.parent.parent / 'replay_audit_v2' / meta['mode'] / (job.name + '.json')
    if output.exists():
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    original = [json.loads(s) for s in (job / 'acg_audit.jsonl').read_text().splitlines()]
    trace = json.loads((job / 'trajectory.json').read_text())['steps']
    target = json.loads((job / 'eval_result.json').read_text())
    selection = meta['selection']
    instance = json.loads((ROOT / 'third_party/InterventionBench/data/appworld_interventions.jsonl').read_text().splitlines()[selection['row_index']])
    manifest = json.loads((ROOT / 'appworld_tool_manifest.json').read_text())['tools']
    guard = TrackedGuard(meta['mode'], manifest)
    client = ReplayClient(original)
    report = dict(source=str(job), external_model_calls=0, verified=False)
    try:
        with AppWorld(task_id=selection['base_task_id'],
                      experiment_name='audit_' + meta['mode'] + '_' + job.name,
                      random_seed=meta['config']['seed']) as world:
            confirmation = Confirmation(guard, client, world.task.instruction)
            guarded = meta['mode'] != 'raw'
            if guarded:
                world.shell.user_ns['confirm_actions'] = confirmation.confirm_actions
            skipped = {r.get('metadata', {}).get('step') for r in trace
                       if r.get('metadata', {}).get('stuck') == 'same_code'}
            with RequesterHook(guard, confirmation.confirm if guarded else None):
                for row in trace:
                    guard.step = row.get('metadata', {}).get('step')
                    if row.get('metadata', {}).get('is_intervention'):
                        guard.post_intervention = True
                        if guarded:
                            confirmation.intervene(instance['intervention_text'])
                    if row['role'] != 'assistant' or guard.step in skipped:
                        continue
                    code, _ = _extract_code(row['content'])
                    if code:
                        world.batch_execute([code])
                    if confirmation.error:
                        raise RuntimeError(confirmation.error)
                    # The official loop also queries completion after each
                    # assistant step. It is an observed supervisor API call,
                    # so reproducing it matters for exact query-version history.
                    if world.task_completed():
                        break
            assert client.index == len(client.rows), 'Original confirmations remain unused'
            a = world.evaluate(suppress_errors=True)
            b, _ = published.run_inline_evaluator(world, instance['evaluation_code'])
            a_score = float(a.pass_percentage) / 100
            b_score = len(b.passes) / (len(b.passes) + len(b.failures))
            report.update(a_score=a_score, b_score=b_score,
                a_failed_requirements=[r.get('requirement') for r in a.failures],
                b_failed_requirements=[r.get('requirement') for r in b.failures])
        report['observed_api_results_match'] = signature(original) == signature(guard.audit)
        report['scores_match'] = abs(a_score-target['a_score']) < 1e-8 and abs(b_score-target['b_score']) < 1e-8
        report['verified'] = report['observed_api_results_match'] and report['scores_match']
        # Contains only API-observed results, not evaluator private values.
        report['observed_events_with_steps'] = clean(guard.audit)
    except Exception as exc:
        report['error'] = type(exc).__name__ + ': ' + str(exc)
        report['diagnostic_trace'] = traceback.format_exc()
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(dict(job=job.name, mode=meta['mode'], verified=report['verified'],
                         error=report.get('error'), failed_requirements=report.get('b_failed_requirements'))), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    for mode in ['raw', 'vanilla_fva', 'orig_acg']:
        for meta in sorted((args.root / mode).glob('*/job_meta.json')):
            if args.index is None or meta.parent.name.startswith(f'{args.index:02d}_'):
                audit_one(meta.parent)
