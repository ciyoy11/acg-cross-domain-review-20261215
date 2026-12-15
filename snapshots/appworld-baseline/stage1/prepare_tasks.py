"""Freeze selection using public task metadata only, never evaluation bodies."""
from pathlib import Path
import collections
import hashlib
import json
import random
import re

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'third_party/InterventionBench/data/appworld_interventions.jsonl'

def main():
    rows = []
    for i, line in enumerate(DATA.read_text(encoding='utf-8').splitlines()):
        item = json.loads(line)
        if (item.get('type') not in ('VerbDrop', 'TargetDrop') or item.get('skip')
                or item.get('_skipped') or not item.get('modified_spec_b')
                or not item.get('evaluation_code')):
            continue
        # Only presence, not evaluation contents, participates in eligibility.
        action = item.get('primary_action_a', '')
        rows.append(dict(base_task_id=item['base_task_id'], type=item['type'],
                         row_index=i, intervention_idx=item.get('intervention_idx'),
                         apps=sorted(set(re.findall(r'\b([a-z_]+)\.[a-z_]+', action))),
                         multiple_actions='+' in action))
    counts = dict(collections.Counter(r['type'] for r in rows))
    assert counts == {'VerbDrop': 36, 'TargetDrop': 64}, counts
    rng = random.Random(300)
    candidates = rows.copy()
    rng.shuffle(candidates)
    quota = {'VerbDrop': 8, 'TargetDrop': 12}
    selected, used_tasks, covered = [], set(), set()
    while any(quota.values()):
        eligible = [r for r in candidates if quota[r['type']] > 0 and r['base_task_id'] not in used_tasks]
        # Frozen metadata-only coverage priority; shuffled order breaks ties.
        row = max(eligible, key=lambda r: (len(set(r['apps']) - covered), r['multiple_actions']))
        selected.append(row)
        quota[row['type']] -= 1
        used_tasks.add(row['base_task_id'])
        covered.update(row['apps'])
    splits = dict(data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                  full_100=rows, counts=counts,
                  unique_base_tasks=len({r['base_task_id'] for r in rows}),
                  historical_75_subset=None, historical_58_deduplicated=None,
                  historical_mapping_status='unavailable: original instance lists were not provided; no replacement inferred')
    pilot = dict(seed=300, selection='seeded shuffle; maximize new app coverage then multiple declared actions; unique base tasks',
                 counts={'VerbDrop': 8, 'TargetDrop': 12}, tasks=selected, apps=sorted(covered))
    for name, value in [('task_splits.json', splits), ('pilot_20_tasks.json', pilot)]:
        (ROOT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(dict(total=len(rows), counts=counts, unique_base_tasks=splits['unique_base_tasks'],
                          pilot=len(selected), apps=pilot['apps'])))

if __name__ == '__main__':
    main()
