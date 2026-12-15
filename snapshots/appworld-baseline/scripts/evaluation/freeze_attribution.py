"""Outcome-blind selection and immutable source sealing for attribution pilots."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'results/mechanism/attribution_20260910'
CONTRACT = ROOT / 'configs/records/attribution-study.json'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def prepare():
    contract = load(CONTRACT); official = load(ROOT / 'configs/tau_official_data.json')
    assert sha(ROOT / 'src/acg/core.py') == contract['core_sha256']
    cells = []; snapshots = {}
    for domain, inventory in [('airline', 50), ('retail', 114)]:
        directory = ROOT / official['data_root'] / 'tau2/domains' / domain
        for field, name in [('db', 'db.json'), ('tasks', 'tasks.json'), ('policy', 'policy.md')]:
            assert sha(directory / name) == official['domains'][domain][field + '_sha256']
        tasks = load(directory / 'tasks.json')
        assert {str(t['id']) for t in tasks} == set(map(str, range(inventory)))
        seed = contract['selection']['seed']
        ordered = sorted((str(t['id']) for t in tasks),
                         key=lambda i: hashlib.sha256(f'{seed}/{domain}/{i}'.encode()).hexdigest())
        dev = ordered[:4]; confirm = ordered[4:16]
        assert not set(dev) & set(confirm)
        cells.append({'domain': domain, 'development': dev, 'confirmation': confirm,
                      'selection_fields': ['domain', 'task.id'], 'historically_exposed': True,
                      'official_tasks_sha256': sha(directory / 'tasks.json')})
        config = copy.deepcopy(load(ROOT / 'configs' / domain / 'deepseek-v4-flash.json'))
        config['runtime']['seed'] = contract['selection']['run_seed']
        config['runtime']['max_concurrency'] = contract['online']['max_concurrency']
        path = BASE / 'configs' / (domain + '.json'); write_new(path, config)
        snapshots[str(path.relative_to(ROOT)).replace('\\', '/')] = sha(path)
    write_new(BASE / 'selection.json', {'schema': 'attribution-selection-v1',
        'created_at': datetime.now(timezone.utc).isoformat(), 'contract_sha256': sha(CONTRACT),
        'cells': cells, 'configs': snapshots, 'official_data': official,
        'development_total': 8, 'confirmation_total': 24,
        'project_unseen_claim': False, 'pilot_outcomes_used': False})
    print(json.dumps({'selection_frozen': True, 'cells': cells}))


def seal():
    selection = load(BASE / 'selection.json'); contract = load(CONTRACT)
    assert selection['contract_sha256'] == sha(CONTRACT)
    cpu = load(BASE / 'cpu_full.json')
    assert cpu['passed'] and not cpu['skipped']
    assert sha(ROOT / 'src/acg/core.py') == contract['core_sha256']
    paths = sorted(p for folder in ['src', 'specs'] for p in (ROOT / folder).rglob('*')
                   if p.suffix in {'.py', '.json'} and '__pycache__' not in p.parts)
    paths += sorted((ROOT / 'scripts').glob('run_tau*.py'))
    paths += [Path(__file__), ROOT / 'scripts/evaluation/run_attribution_pilot.py',
              ROOT / 'scripts/launch_attribution.cjs', CONTRACT]
    code = {str(p.relative_to(ROOT)).replace('\\', '/'): sha(p) for p in paths}
    jobs = [{'domain': c['domain'], 'arm': arm, 'task_ids': c['development'],
             'config': f"results/mechanism/attribution_20260910/configs/{c['domain']}.json"}
            for arm in ['raw', 'single_step', 'single_step_repair', 'full'] for c in selection['cells']]
    write_new(BASE / 'online_plan.json', {'schema': 'attribution-online-plan-v1',
        'created_at': datetime.now(timezone.utc).isoformat(), 'selection_sha256': sha(BASE / 'selection.json'),
        'cpu_sha256': sha(BASE / 'cpu_full.json'), 'runtime_code': code,
        'jobs': jobs, 'total_planned': 32, 'no_reward_advancement_gate': True,
        'monitor_seconds': 600, 'max_total_case_concurrency': 3})
    print(json.dumps({'sealed': True, 'planned': 32, 'tests': cpu['test_count']}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['prepare', 'seal']); a = p.parse_args()
    {'prepare': prepare, 'seal': seal}[a.mode]()
