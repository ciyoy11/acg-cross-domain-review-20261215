"""Seal an explicitly approved returned-model cohort without changing old plans."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'results/mechanism/attribution_20260910'
CONTRACT = ROOT / 'configs/records/attribution-return-acceptance.json'

def load(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def new(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f: f.write(json.dumps(value, ensure_ascii=False, indent=2) + '\n')

def accepted_config(original):
    revised = copy.deepcopy(original)
    for role in ['agent_model', 'user_model']:
        m = revised[role]
        if (m['endpoint'], m['wire_model'], m['required_returned']) != (
                'https://api.deepseek.com', 'deepseek-v4-flash', 'deepseek-v4-flash'):
            raise ValueError('original configuration does not match the approved transition')
        m['required_returned'] = 'deepseek-flash'
    return revised

def main(mode):
    contract = load(CONTRACT); out = ROOT / contract['cohort']
    old = load(BASE / 'online_plan.json'); selection = load(BASE / 'selection.json')
    assert sha(BASE / 'selection.json') == old['selection_sha256']
    assert load(BASE / 'online_status.json')['completed'] == 0
    assert not (BASE / 'online.lock').exists()
    if mode == 'prepare':
        revised = copy.deepcopy(selection); revised['configs'] = {}
        for cell in selection['cells']:
            domain = cell['domain']; source = BASE / 'configs' / (domain + '.json')
            assert sha(source) == selection['configs'][source.relative_to(ROOT).as_posix()]
            target = out / 'configs' / (domain + '.json'); new(target, accepted_config(load(source)))
            revised['configs'][target.relative_to(ROOT).as_posix()] = sha(target)
        revised.update(original_selection_sha256=sha(BASE / 'selection.json'),
            return_contract_sha256=sha(CONTRACT), model_cohort='accepted-return-deepseek-flash-20260911')
        new(out / 'selection.json', revised)
        new(out / 'acceptance.json', {'contract': contract, 'contract_sha256': sha(CONTRACT),
            'old_plan_sha256': sha(BASE / 'online_plan.json'), 'old_status_sha256': sha(BASE / 'online_status.json'),
            'old_results_transferred': False, 'only_model_config_change': 'agent/user required_returned',
            'old_sources': old['runtime_code']})
        print('approved response identifier recorded; configurations prepared')
    else:
        cpu = load(out / 'cpu_full.json'); assert cpu['passed'] and not cpu['skipped']
        revised = load(out / 'selection.json'); accept = load(out / 'acceptance.json')
        assert accept['contract_sha256'] == sha(CONTRACT)
        code = {}
        changed = []
        for f, prior in old['runtime_code'].items():
            actual = sha(ROOT / f)
            if actual != prior:
                backup = out / 'prior_code' / f.replace('/', '__')
                assert backup.exists() and sha(backup) == prior, 'unrecorded source change: ' + f
                changed.append(f)
            code[f] = actual
        for f in [CONTRACT, Path(__file__), ROOT / 'tests/test_attribution_return_model.py']:
            code[f.relative_to(ROOT).as_posix()] = sha(f)
        plan = copy.deepcopy(old)
        for job in plan['jobs']:
            job['config'] = (out / 'configs' / (job['domain'] + '.json')).relative_to(ROOT).as_posix()
        plan.update(schema='attribution-accepted-return-plan-v1', selection_sha256=sha(out / 'selection.json'),
                    cpu_sha256=sha(out / 'cpu_full.json'), runtime_code=code,
                    return_contract=CONTRACT.relative_to(ROOT).as_posix(),
                    run_prefix='attribution_accepted_20260911', changed_compatibility_files=changed,
                    original_plan_sha256=sha(BASE / 'online_plan.json'))
        new(out / 'online_plan.json', plan)
        print(json.dumps({'sealed': True, 'planned': 32, 'cpu_tests': cpu['test_count'], 'compatibility_files': changed}))

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode', choices=['prepare','seal']); a=p.parse_args(); main(a.mode)
