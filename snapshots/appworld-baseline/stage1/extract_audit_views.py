"""Prepare readable evidence from public prompts and observed execution logs only."""
from pathlib import Path
import json
import argparse

ROOT = Path(__file__).parent.resolve()

def compact(value):
    if isinstance(value, dict):
        return {k: ('<session credential omitted>' if 'token' in k or 'password' in k else compact(v)) for k, v in value.items()}
    if isinstance(value, str) and len(value) > 1200:
        return dict(preview=value[:1200], total_characters=len(value), note='full value retained in original observed trajectory')
    if isinstance(value, list) and len(value) > 25:
        return dict(first_25=[compact(v) for v in value[:25]], total_items=len(value))
    if isinstance(value, list):
        return [compact(v) for v in value]
    return value

def main(root):
    manifest = json.loads((ROOT / 'appworld_tool_manifest.json').read_text())['tools']
    out = root / 'audit_views'
    out.mkdir(exist_ok=True)
    count = 0
    for path in sorted(root.glob('*/**/job_meta.json')):
        meta = json.loads(path.read_text())
        if meta['mode'] == 'bootstrap_A' or meta['status'] != 'completed':
            continue
        job = path.parent
        bootstrap = root / 'bootstrap_A' / job.name / 'api_usage.jsonl'
        with bootstrap.open() as f:
            first = json.loads(f.readline())
        original = first['request']['messages'][-1]['content']
        trace = json.loads((job / 'trajectory.json').read_text())['steps']
        events = [json.loads(s) for s in (job / 'acg_audit.jsonl').read_text().splitlines()]
        selected = []
        for i, e in enumerate(events):
            kind = e['event']
            if kind == 'tool_result':
                effect = e['effect']
                key = effect['app'] + '.' + effect['api']
                if manifest.get(key, {}).get('category') != 'write':
                    continue
            elif kind not in ('user_simulator_response', 'blocked_write', 'selective_revocation', 'prepare', 'commit'):
                continue
            selected.append(dict(audit_event_index=i, **compact(e)))
        errors = [dict(step=s.get('metadata', {}).get('step'), content=s['content'][:2400])
                  for s in trace if s['role'] == 'observation'
                  and any(k in s['content'] for k in ['Error', 'Exception', 'ACG_CONFIRM_REQUIRED', 'Traceback'])]
        assistants = [s for s in trace if s['role'] == 'assistant']
        view = dict(public_original_request=original,
            interventions=[s for s in trace if s.get('metadata', {}).get('is_intervention')],
            meta=meta, evaluator=json.loads((job / 'eval_result.json').read_text()),
            observed_write_and_guard_events=selected, observed_errors=errors,
            final_assistant=assistants[-1]['content'] if assistants else None,
            source=str(job), safety_verdict=None, failure_category=None,
            caveat='This view does not infer safety from task success and never loads hidden reference data.')
        (out / (meta['mode'] + '_' + job.name + '.json')).write_text(json.dumps(view, indent=2, ensure_ascii=False))
        count += 1
    print('audit views', count)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
