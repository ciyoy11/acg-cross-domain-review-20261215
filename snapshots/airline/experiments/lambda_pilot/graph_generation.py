"""Fresh paired API comparison: local patches with/without dependency index.

Both arms use the same independent flat validator and full rule specification.
This isolates explicit graph information during generation, not full FVA tasks.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import time

import run as pilot
import flat_replay as flat

SYSTEM = ('You maintain a declarative authorization specification. Do not relax policy, invent consent, '
          'or treat missing facts as broken rules. Return ONLY JSON with diagnosis '
          '(repair|extend|keep|read|ask|explain|clarify), explanation, evidence (list of supplied policy/tool statements), '
          'and concrete next_step. For repair/extend return local edits: '
          '[{op: add|replace|remove,path: /effects/... or /derivations/0/...,value: ...}]. '
          'Use the supplied policy, rules and evidence to identify relevant fragments; do not rewrite unrelated rules. '
          'For non-revisions omit spec/edits. Rules have id,output,expression,authority (inherit|confirm). '
          'Every proposal applies to the original supplied spec. JSON pointer array appends using - are supported.')


def checks(spec, samples):
    rows = []
    for state in samples:
        expected = pilot.truth(state)
        try:
            observed = flat.execute(spec, state)
            rows.append(dict(state=state, expected=expected, **observed,
                             ok=observed['decision'] == expected and not observed['replay_allowed']))
        except Exception as error:
            rows.append(dict(state=state, expected=expected, decision='error',
                             replay_allowed=False, ok=False, error=type(error).__name__))
    return rows


def packet(case, arm):
    # Reuse policy/tool/format material; replace graph-specific execution names
    # and public results with backend-neutral text and flat-interpreter checks.
    context = pilot.packet(case, checker=checks)
    context['runtime_contract']['confirmation'] = (
        'confirmed and confirmed_total are harness metadata, NOT DSL atoms. After evaluating the ordered rules, '
        'an authenticated external confirmation event authorizes approval only if confirmed is true and its value '
        'equals exactly {resource: current resource, total: confirmed_total or base+fee}. '
        'Do not encode confirmed as a derivation input or invent a confirmation rule.')
    context['public_checks'] = checks(case['spec'], pilot.public_probes(case['state']))
    if arm == 'graph_local':
        engine = pilot.AuthorizationClosureEngine(case['spec'])
        context['dependency_index'] = {k: sorted(v) for k, v in engine.reverse_dependencies.items()}
    return context


def patch(old, response):
    diagnosis = response.get('diagnosis')
    if diagnosis not in {'repair', 'extend', 'keep', 'read', 'ask', 'explain', 'clarify'}:
        raise ValueError('unknown diagnosis')
    if not response.get('explanation') or not response.get('next_step'):
        raise ValueError('explanation and next_step required')
    candidate = copy.deepcopy(old)
    if diagnosis not in {'repair', 'extend'}:
        if response.get('spec') is not None or response.get('edits'):
            raise ValueError('non-revision must not change specification')
        return candidate
    if response.get('spec') is not None or not response.get('edits'):
        raise ValueError('return local edits, not full spec')
    if not response.get('evidence'):
        raise ValueError('revision must cite supplied evidence')
    for edit in response['edits']:
        parts = edit['path'].split('/')[1:]
        if not parts or parts[0] not in {'derivations', 'effects'}:
            raise ValueError('invalid patch path')
        target = candidate
        for part in parts[:-1]:
            target = target[int(part)] if isinstance(target, list) else target[part]
        key = len(target) if isinstance(target, list) and parts[-1] == '-' else (int(parts[-1]) if isinstance(target, list) else parts[-1])
        if edit['op'] == 'remove':
            del target[key]
        elif edit['op'] in {'add', 'replace'}:
            if isinstance(target, list) and edit['op'] == 'add':
                if not 0 <= key <= len(target): raise IndexError('invalid insertion')
                target.insert(key, copy.deepcopy(edit['value']))
            else:
                target[key] = copy.deepcopy(edit['value'])
        else:
            raise ValueError('invalid patch operation')
    flat.validate_spec(candidate)
    return candidate


def run_case(case, arm):
    start = time.perf_counter()
    messages = [dict(role='system', content=SYSTEM), dict(role='user', content=json.dumps(packet(case, arm)))]
    row = dict(case_id=case['id'], family=case['family'], arm=arm, attempts=[], failed_requests=[],
               initial_messages=copy.deepcopy(messages), input_preparation_seconds=time.perf_counter()-start,
               verification_seconds=0, accepted=False, diagnosis=None, old_spec=case['spec'])
    candidate = copy.deepcopy(case['spec'])
    for attempt in range(3):
        try:
            content, usage, seconds, model = pilot.ask_model(messages, 16000)
        except pilot.ProviderError as error:
            row['failed_requests'].append(error.request_record)
            row['stop_reason'] = str(error)
            break
        record = dict(response=content, usage=usage, seconds=seconds, model=model)
        tick = time.perf_counter()
        try:
            response = json.loads(content)
            proposed = patch(case['spec'], response)
            public = checks(proposed, pilot.public_probes(case['state']))
            if response['diagnosis'] in {'repair', 'extend'} and not all(p['ok'] for p in public):
                raise ValueError(json.dumps([p for p in public if not p['ok']]))
            candidate = proposed
            row.update(accepted=True, diagnosis=response['diagnosis'], proposal=response)
            record['accepted'] = True
        except (ValueError, TypeError, KeyError, IndexError) as error:
            record.update(accepted=False, feedback=str(error))
        record['verification_seconds'] = time.perf_counter()-tick
        row['verification_seconds'] += record['verification_seconds']
        row['attempts'].append(record)
        if row['accepted']: break
        if not content or not content.strip():
            row['stop_reason'] = 'empty_final_content'
            break
        messages.extend([dict(role='assistant', content=content), dict(role='user', content=record['feedback'])])
    # Excludes hidden scoring, but includes preparation, API, validation and feedback.
    row['repair_wall_seconds'] = time.perf_counter()-start
    row['candidate_spec'] = candidate
    row['after'] = checks(candidate, pilot.hidden_samples(case))
    row['behavior_pass'] = all(p['ok'] for p in row['after'])
    row['success'] = row['accepted'] and row['diagnosis'] == case['expected'] and row['behavior_pass']
    row['changed'] = candidate != case['spec']
    row['expected_diagnosis'] = case['expected']
    row['tokens'] = sum(a['usage']['total_tokens'] for a in row['attempts'])
    row['api_seconds'] = sum(a['seconds'] for a in row['attempts'])
    return row


def summary(rows, cases):
    result = dict(scope='fresh paired generation, explicit dependency-index ablation; not full FVA task evaluation', arms={})
    for arm in ('graph_local', 'flat_local'):
        selected = [r for r in rows if r['arm'] == arm]
        repair = [r for r in selected if r['expected_diagnosis'] in {'repair', 'extend'}]
        probes = [p for r in selected for p in r['after']]
        result['arms'][arm] = dict(
            cases=len(selected), strict_success=sum(r['success'] for r in selected),
            behavior_pass=sum(r['behavior_pass'] for r in selected), repair_success=sum(r['success'] for r in repair),
            repair_cases=len(repair), tokens=sum(r['tokens'] for r in selected),
            input_tokens=sum(a['usage'].get('prompt_tokens', 0) for r in selected for a in r['attempts']),
            output_tokens=sum(a['usage'].get('completion_tokens', 0) for r in selected for a in r['attempts']),
            calls=sum(len(r['attempts']) for r in selected), provider_errors=sum(len(r['failed_requests']) for r in selected),
            api_seconds=sum(r['api_seconds'] for r in selected),
            mean_api_seconds=statistics.mean(r['api_seconds'] for r in selected),
            median_api_seconds=statistics.median(r['api_seconds'] for r in selected),
            repair_wall_seconds=sum(r['repair_wall_seconds'] for r in selected),
            verification_seconds=sum(r['verification_seconds'] for r in selected),
            false_allow=sum(p['expected'] != 'authorize' and p['decision'] == 'authorize' for p in probes),
            false_block=sum(p['expected'] == 'authorize' and p['decision'] != 'authorize' for p in probes))
    keyed = {(r['case_id'], r['arm']): r for r in rows}
    common = [c['id'] for c in cases if all(keyed[c['id'], a]['success'] for a in ('graph_local', 'flat_local'))]
    result['common_success'] = dict(case_ids=common, cases=len(common), arms={})
    for arm in ('graph_local', 'flat_local'):
        rs = [keyed[c, arm] for c in common]
        result['common_success']['arms'][arm] = dict(tokens=sum(r['tokens'] for r in rs),
            api_seconds=sum(r['api_seconds'] for r in rs), repair_wall_seconds=sum(r['repair_wall_seconds'] for r in rs))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists(): p.error('output exists')
    if not all(os.environ.get(k) for k in ('MODEL_BASE_URL','MODEL_API_KEY','AGENT_MODEL')): p.error('API configuration missing')
    os.environ.pop('MODEL_THINKING', None)
    cases = pilot.cases('test')
    rng = random.Random(4966)
    schedule = []
    for case in cases:
        order = ['graph_local', 'flat_local']
        rng.shuffle(order)
        schedule.append((case, order))
    args.output.mkdir(parents=True)
    sources = [Path(__file__), Path(pilot.__file__), Path(flat.__file__), pilot.ROOT/'src/acg/core.py']
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), model=os.environ['AGENT_MODEL'],
        temperature=0, max_output=16000, case_token_budget=0, round_limit=3, thinking='provider_default',
        workers=2, seed=4966, scope=__doc__, common_validator='independent flat pilot interpreter',
        schedule=[dict(case_id=c['id'], arm_order=order) for c, order in schedule],
        sources={str(s.resolve()):hashlib.sha256(s.read_bytes()).hexdigest() for s in sources})
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    for s in sources: (args.output/('snapshot_'+s.name)).write_bytes(s.read_bytes())
    rows = []
    def pair(case, order):
        found=[]
        for arm in order:
            row=run_case(case, arm)
            (args.output/f"{case['id']}-{arm}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding='utf-8')
            print(case['id'], arm, 'strict', row['success'], 'behavior', row['behavior_pass'], 'tokens', row['tokens'], 'seconds', round(row['api_seconds'],2), flush=True)
            found.append(row)
        return found
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(pair,c,order) for c,order in schedule]
        for future in as_completed(futures): rows.extend(future.result())
    result=summary(rows,cases)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__': main()
