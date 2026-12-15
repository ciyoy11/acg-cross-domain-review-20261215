"""Run controlled Retail maintenance checks, with frozen-spec comparison.

Default is a scripted local smoke test. --mode api explicitly runs the model.
No official tau task completion score is computed by this runner.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import guided_revision as g
import retail_revision_cases as cases


from reliable_model import RecordedModel


def run_case(case, mode):
    model = RecordedModel() if mode == 'api' else cases.scripted_model(case)
    reviewer = (g.model_source_reviewer(model) if mode == 'api' else
                lambda *a: dict(accepted=True, scope='scripted fixture; no semantic review claim'))
    session = g.GuidedRevision(cases.engine_for(case['spec'], case['state']),
        case['sources'], case['links'], validator=cases.validator(case['public'], case['minimum_required']),
        review_sources=reviewer)
    start = time.perf_counter()
    try:
        outcome = session.run(case['issue'], model)
    except Exception as error:
        # Reviewer/provider failures must not abort the batch or become a
        # fabricated model capability result. No exception bodies/keys logged.
        outcome = dict(result=dict(accepted=False, reason='run_error', error_type=type(error).__name__), transcript=[])
    elapsed = time.perf_counter() - start
    before = cases.checks(case['spec'], case['hidden'], case['minimum_required'])
    after = cases.checks(session.engine.spec, case['hidden'], case['minimum_required'])
    proposals = [json.loads(m['content']).get('proposal') for m in outcome['transcript'] if m['role'] == 'assistant']
    proposals = [p for p in proposals if p]
    proposal = proposals[-1] if proposals else {}
    calls = model.calls if mode == 'api' else []
    return dict(id=case['id'], family=case['family'], mode=mode,
        provenance=case['provenance'], result=outcome['result'], transcript=outcome['transcript'],
        proposal=proposal, expected_diagnosis=case['expected'],
        diagnosis_correct=proposal.get('diagnosis') == case['expected'],
        frozen_behavior_pass=all(r['ok'] for r in before),
        revised_behavior_pass=all(r['ok'] for r in after),
        unchanged=session.engine.spec == case['spec'], before=before, after=after,
        candidate_spec=session.engine.spec, calls=calls, wall_seconds=elapsed,
        tokens=sum(c.get('usage', {}).get('total_tokens', 0) for c in calls),
        token_usage_complete=all('usage' in c for c in calls),
        source_review_included_in_cost=True,
        response_helpfulness='not_scored_requires_review', official_task_success=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['smoke', 'api'], default='smoke')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', action='append', help='Case ID; omit for all 14 cases')
    args = parser.parse_args()
    selected = [c for c in cases.cases() if not args.case or c['id'] in args.case]
    if not selected or (args.case and set(args.case) - {c['id'] for c in selected}):
        parser.error('unknown case ID')
    args.output.mkdir(parents=True, exist_ok=False)
    # Freeze inputs and code hashes for audit. This archive is NOT model context.
    (args.output / 'cases.private.json').write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding='utf-8')
    hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
              for name in ['retail_revision_cases.py', 'run_retail_revision.py', 'guided_revision.py', 'migration.py']}
    rows = []
    for case in selected:
        row = run_case(case, args.mode)
        rows.append(row)
        (args.output / (case['id'] + '.json')).write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding='utf-8')
        print(case['id'], row['result'].get('accepted'), row['diagnosis_correct'], row['revised_behavior_pass'], flush=True)
    summary = dict(mode=args.mode, scope='controlled repository Retail specification cases; not official tau episodes',
        model_capability_evidence=args.mode == 'api', code_sha256=hashes, cases=len(rows),
        accepted=sum(r['result'].get('accepted', False) for r in rows),
        frozen_behavior_pass=sum(r['frozen_behavior_pass'] for r in rows),
        revised_behavior_pass=sum(r['revised_behavior_pass'] for r in rows),
        diagnosis_correct=sum(r['diagnosis_correct'] for r in rows),
        tokens=sum(r['tokens'] for r in rows),
        wall_seconds=sum(r['wall_seconds'] for r in rows),
        note='Behavior probes test candidate rules on independent states, not end-to-end completion. Non-revision explanation quality is not automatically scored.')
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
