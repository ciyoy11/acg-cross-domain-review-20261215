"""Freeze a type-balanced sample using metadata only; never read run outcomes."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent
source = ROOT/'stage1/official_full_tasks.json'
population = json.loads(source.read_text(encoding='utf8'))
groups = defaultdict(list)
for task in population['tasks']:
    groups[task['type']].append(task)
types = sorted(groups)
assert len(types) == 9
rng = random.Random(300)
# 33 per type plus one for three types selected by the fixed seed.
extra = set(rng.sample(types, 3))
quotas = {kind: 33 + int(kind in extra) for kind in types}
sample = []
for kind in types:
    sample.extend(rng.sample(sorted(groups[kind], key=lambda row: row['row_index']), quotas[kind]))
sample.sort(key=lambda row: row['row_index'])
assert len(sample) == len({row['intervention_idx'] for row in sample}) == 300
assert dict(Counter(row['type'] for row in sample)) == quotas
report = dict(seed=300, selected_instances=300, population_instances=len(population['tasks']),
    selection='Uniform random sample without replacement within each of the nine intervention types. 33 per type; three seeded-random types receive one extra. No outcome-based filtering.',
    population_manifest_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    data_sha256=population['data_sha256'], counts=quotas,
    unique_base_tasks=len({row['base_task_id'] for row in sample}),
    reporting='Report per-type results and equal-type macro average. Sample pooled scores describe this balanced subset, not the full population distribution. Use identical instances for every method; account for repeated base tasks in uncertainty estimates.',
    tasks=sample)
target = ROOT/'stage1/balanced_300_tasks.json'
if target.exists() and json.loads(target.read_text(encoding='utf8')) != report:
    raise RuntimeError('Refusing to replace a different frozen sample')
target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({key:value for key,value in report.items() if key != 'tasks'},ensure_ascii=False))
