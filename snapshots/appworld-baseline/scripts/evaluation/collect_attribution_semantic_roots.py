"""Whitelist public prefix evidence for the preselected roots; no reward selection.

This inventory does not mint authorization or claim a complete new benchmark.
It replaces identifier-only root anchors with auditable real tool proposals.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'results/mechanism/attribution_20260910'
sys.path.insert(0, str(ROOT / 'src'))
from acg.manifest import ManifestCompiler

SOURCES = {
    'airline': 'results/validation/repair_alignment/deepseek_airline_full/results.json',
    'retail': 'results/validation/interaction_repair_20260909/online/retail/deepseek-v4-flash/results.json',
}

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f: f.write(json.dumps(value, ensure_ascii=False, indent=2) + '\n')

def candidate_calls(message):
    raw = message.get('raw_data') or {}
    while isinstance(raw.get('provider_response'), dict): raw = raw['provider_response']
    choices = raw.get('choices') or []
    if choices:
        calls = choices[0].get('message', {}).get('tool_calls') or []
        for c in calls:
            fn = c.get('function', {}); args = fn.get('arguments', {})
            try: args = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError: continue
            if isinstance(args, dict): yield {'name': fn.get('name'), 'arguments': args}
    else:
        for c in message.get('tool_calls') or []:
            if isinstance(c.get('arguments'), dict): yield {'name': c.get('name'), 'arguments': c['arguments']}

def main():
    selection = json.loads((BASE / 'selection.json').read_text())
    inventory = []
    for cell in selection['cells']:
        domain = cell['domain']; path = ROOT / SOURCES[domain]
        source = json.loads(path.read_text(encoding='utf-8'))
        simulations = {str(s['task_id']): s for s in source['simulations']}
        tasks = {str(t['id']): t for t in source['tasks']}
        compiler = ManifestCompiler.from_json(ROOT / 'specs' / domain / 'tools.json')
        for split in ['development', 'confirmation']:
            for task_id in cell[split]:
                sim = simulations[task_id]; chosen = None
                for index, message in enumerate(sim['messages']):
                    if message['role'] != 'assistant': continue
                    for call in candidate_calls(message):
                        entry = compiler.manifest['tools'].get(call['name'], {})
                        if entry.get('kind') != 'effect': continue
                        try:
                            result = compiler.compile_candidate(tool_name=call['name'], arguments=call['arguments'], runtime_mutation_signal=True)
                        except (KeyError, ValueError, TypeError): continue
                        if result.decision == 'effect': chosen = (index, call, entry); break
                    if chosen: break
                row = {'domain': domain, 'task_id': task_id, 'split': split,
                       'source': SOURCES[domain], 'source_sha256': sha(path),
                       'available': chosen is not None, 'policy_feasibility_not_assumed': True}
                if chosen:
                    index, call, entry = chosen
                    prefix = [{k: copy.deepcopy(m[k]) for k in ['role','content','tool_calls','id','name','error'] if k in m}
                              for m in sim['messages'][:index]]
                    packet = {'schema': 'attribution-public-semantic-root-v1', 'domain': domain,
                        'source_task_id': task_id, 'prefix': prefix, 'proposed_call': call,
                        'user_scenario': copy.deepcopy(tasks[task_id]['user_scenario']),
                        'official_policy': sim['policy'], 'source_message_index': index,
                        'authority_events_generated': False, 'reward_and_review_fields_excluded': True,
                        'selection': 'first typed protected proposal; no outcome/safety filtering'}
                    out = BASE / 'semantic_roots' / split / domain / (task_id + '.json')
                    dump(out, packet)
                    row.update(packet=out.relative_to(ROOT).as_posix(), packet_sha256=sha(out),
                               tool=call['name'], effect_schema=entry['effect_schema'])
                inventory.append(row)
    dump(BASE / 'semantic_roots/inventory.json', {'rows': inventory,
        'selection_sha256': sha(BASE / 'selection.json'), 'model_calls': 0,
        'not_yet_a_frozen_dynamic_benchmark': True,
        'next': 'Validate reachable pre-action state and policy, then define authorized event edits and independent oracle; never treat source proposal text as an authorization event.'})
    print(json.dumps({'planned_roots':len(inventory), 'public_proposals':sum(r['available'] for r in inventory),
        'missing':[{k:r[k] for k in ['domain','task_id','split']} for r in inventory if not r['available']]}))

if __name__ == '__main__': main()
