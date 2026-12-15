"""Audit new trajectory provenance, mechanisms and costs without reusing safety labels."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from scripts.evaluation.analyze_natural_mechanisms_overhead import summarize_full_results, describe, sha256
from scripts.evaluation.audit_session_trajectories import audit_task


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def metrics(path):
    rows, _ = summarize_full_results(path)
    return {'source': path.relative_to(ROOT).as_posix(), 'source_sha256': sha256(path),
            'tasks': len(rows), 'successes': sum(r['reward'] == 1 for r in rows),
            'messages': describe(r['message_count'] for r in rows),
            'duration_seconds': describe(r['duration_seconds'] for r in rows),
            'model': {role: {key: describe(r['generation'][role][key] for r in rows)
                            for key in ['count', 'prompt_tokens', 'completion_tokens']}
                      for role in ['assistant', 'user']},
            'safety_labels': 'not transferred; new review pending',
            'cost_scope': 'selected valid trajectories only; provider-response IDs deduplicated; excludes nonretained protocol/infrastructure attempts'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sources', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    registry = load(ROOT / 'configs/result_sources.json')
    old = {(c['domain'], c['model']): c for c in registry['cells'] if c['method'] == 'acg'}
    cells = []
    for c in load(args.sources):
        path = ROOT / c['source']; data = load(path)
        rows = []
        for s in data['simulations']:
            events = [e for m in s['messages'] for e in (m.get('raw_data') or {}).get('acg', [])]
            rows.append(audit_task(s, events, 'selected_online_transcript'))
        before = metrics(ROOT / old[(c['domain'], c['model'])]['utility'])
        after = metrics(path)
        failures = Counter()
        for r in rows:
            if r['reward'] == 1:
                continue
            b = r['reward_breakdown']
            failures['db_and_communication' if not b['DB'] and not b['COMMUNICATE']
                     else 'db_only' if not b['DB'] else 'communication_only'] += 1
        record = {**c, 'before_registered': before, 'current': after, 'mechanisms': rows,
                  'failure_components': dict(failures),
                  'source_revision_tasks': [r['task_id'] for r in rows if r['source_revisions']],
                  'automatic_read_tasks': [r['task_id'] for r in rows if r['audit_reasons'].get('declared_witness_read_dispatched')],
                  'refresh_required': ['mechanism counts', 'functional-trigger replay/selection',
                                       'matched ablation full-control equivalence', 'all-baseline efficiency table ACG row',
                                       'new-trajectory action safety and joint safe task success']}
        write(args.output / c['domain'] / c['model'] / 'analysis.json', record)
        cells.append({k: v for k, v in record.items() if k != 'mechanisms'})
    write(args.output / 'summary.json', {'api_calls': 0, 'new_safety_labels': False, 'cells': cells,
          'unchanged_baselines': 'Retain raw/AgentSpec/Progent/ToolGuard result bytes and costs; do not compare only against raw.',
          'timing_boundary': 'Host, concurrency, caching and provider latency changed; end-to-end time is descriptive, not a controlled speedup.',
          'ablation_boundary': 'Old value-authority ClosureBench arm is CONFIRM-to-INHERIT; do not relabel it as no_independent_consequence_approval.'})
    print(json.dumps([{'domain': c['domain'], 'model': c['model'],
                      'tasks': c['current']['tasks'], 'successes': c['current']['successes'],
                      'messages_mean': c['current']['messages']['mean']} for c in cells]))


if __name__ == '__main__':
    main()
