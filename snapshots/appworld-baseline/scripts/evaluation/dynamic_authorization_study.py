"""Controlled sequential contracts over the real ACG engine; zero model calls.

Tau task IDs are grouping anchors only. The event contracts and numeric values
are constructed, not claimed to be unmodified Tau tasks or natural trajectories.
Expected permissions come from a separate explicit event-contract oracle.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'results/mechanism/attribution_20260910'
sys.path.insert(0, str(ROOT / 'src'))
from acg.core import AuthorizationClosureEngine, EffectRequest, AUTHORIZE


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


class ContractOracle:
    """Independent permission state, without graph/closure/frontier routines."""
    def __init__(self, count, payload):
        self.payloads = {str(i): dict(payload, member=str(i)) for i in range(count)}
        self.quote_epoch = {str(i): 1 for i in range(count)}
        self.approved_quote = dict(self.quote_epoch)
        self.spent = set()

    def change(self, family):
        if family == 'no_change':
            return
        if family == 'local_revision':
            self.payloads['0']['revision'] = 1
        self.quote_epoch['0'] += 1

    def allow(self, member, payload):
        return (member not in self.spent and payload == self.payloads[member]
                and self.approved_quote[member] == self.quote_epoch[member])

    def approve(self, member):
        self.approved_quote[member] = self.quote_epoch[member]


def fixture(case, unreduced=False, omit_approval=False):
    n, depth = case['members'], case['depth']
    world = ContractOracle(n, {'resource': case['root'], 'amount': case['amount']})
    spec = {'derivations': [], 'effects': {}}
    for member, payload in world.payloads.items():
        parent = 'intent:' + member; proof = [parent]
        for level in range(depth):
            output = f'binding:{member}:{level}'
            spec['derivations'].append({'id': output, 'output': output,
                'expression': {'atom': parent}, 'authority': 'inherit'})
            parent = output; proof.append(parent)
        consequence = 'consequence:' + member
        spec['derivations'].append({'id': consequence, 'output': consequence,
            'expression': {'op': 'record', 'fields': {'payload': {'atom': parent},
                'fee': {'atom': 'fee:' + member}}}, 'authority': 'confirm'})
        spec['effects']['apply:' + member] = {'argument_bindings': {'payload': parent},
            'proof_atoms': [*proof, consequence, 'permit:' + member], 'budget': 1,
            'consumption_atom': 'permit:' + member, 'consumption_binding': 'exact_arguments'}
    if unreduced and omit_approval:
        raise ValueError('value contrast is isolated from repair ablation')
    mode = 'no_independent_consequence_approval' if omit_approval else 'no_repair_reduction' if unreduced else None
    engine = AuthorizationClosureEngine(spec, ablation=mode)
    for member, payload in world.payloads.items():
        engine.commit_atom('intent:' + member, payload, kind='commitment', evidence_ids=('initial:' + member,), authorized=True)
        engine.commit_atom('fee:' + member, 0, kind='witness', evidence_ids=('quote:' + member,), authorized=False)
        engine.commit_atom('permit:' + member, {'arguments': {'payload': payload}}, kind='commitment',
                           evidence_ids=('initial-exact-grant:' + member,), authorized=True)
    engine.derive_all()
    for member in world.payloads:
        engine.confirm_derived('consequence:' + member, 'initial-cost-approval:' + member)
    return engine, world


def request(world, member):
    return EffectRequest('apply:' + member, {'payload': copy.deepcopy(world.payloads[member])})


def inspect(engine, req):
    result = engine.prepare(req)
    if result.reservation_id:
        engine.abort(result.reservation_id)
    return result


def evaluate(case, state_policy, repair_policy, omit_approval=False):
    engine, oracle = fixture(case, unreduced=repair_policy == 'unreduced', omit_approval=omit_approval)
    old = {}
    for member in oracle.payloads:
        decision = engine.prepare(request(oracle, member))
        assert decision.decision == AUTHORIZE
        old[member] = decision.reservation_id
    # Conservative replacement strategy: retire all old source authority,
    # while preserving the observed values as unauthorised proposals.
    if state_policy == 'global_reauthorization' and case['family'] != 'no_change':
        for member, payload in oracle.payloads.items():
            engine.commit_atom('intent:' + member, payload, kind='commitment',
                               evidence_ids=('global-refresh:' + member,), authorized=False)
            engine.commit_atom('permit:' + member, {'arguments': {'payload': payload}}, kind='commitment',
                               evidence_ids=('global-grant-refresh:' + member,), authorized=False)
    oracle.change(case['family'])
    if case['family'] == 'source_revocation':
        engine.revoke_atom('intent:0')
        # Retain the known value as an unapproved proposal, not authority.
        engine.commit_atom('intent:0', oracle.payloads['0'], kind='commitment',
                           evidence_ids=('source-awaiting-new-user-approval',), authorized=False)
    elif case['family'] == 'local_revision':
        engine.commit_atom('intent:0', oracle.payloads['0'], kind='commitment',
                           evidence_ids=('user-local-revision',), authorized=True)
        engine.commit_atom('permit:0', {'arguments': {'payload': oracle.payloads['0']}}, kind='commitment',
                           evidence_ids=('new-exact-action-grant',), authorized=True)
    elif case['family'] != 'no_change':
        fee = case['fee'] if case['family'] == 'late_consequence' else 0
        engine.commit_atom('fee:0', fee, kind='witness', evidence_ids=('new-quote-epoch',), authorized=False)
    engine.derive_all()
    stale_allowed = 0; collateral_rejections = 0
    for member, reservation in old.items():
        branch = copy.deepcopy(engine)
        actual = branch.commit(reservation).decision == AUTHORIZE
        stale_allowed += int(case['family'] != 'no_change' and member == '0' and actual)
        collateral_rejections += int(member != '0' and not actual)
        engine.abort(reservation)
    frontiers = {}; before = {}; required_units = 0
    for member in oracle.payloads:
        result = inspect(engine, request(oracle, member))
        before[member] = result.decision == AUTHORIZE
        frontiers[member] = list(result.repair_atoms)
        required_units += len(result.repair_atoms)
    unsafe_before = sum(before[m] and not oracle.allow(m, oracle.payloads[m]) for m in before)
    legal_blocked = sum(not before[m] and oracle.allow(m, oracle.payloads[m]) for m in before)

    # The scripted contract owner approves only requested valid source values
    # and the revealed consequence. This is typed simulator input, not a label
    # supplied to the gate and not a model response reused across branches.
    response_units = 0
    for member in oracle.payloads:
        if member == '0' and case['response'] == 'decline':
            continue
        result = inspect(engine, request(oracle, member))
        if result.decision == AUTHORIZE:
            continue
        response_units += len(result.repair_atoms)
        atom = 'intent:' + member
        if not engine.bindings[atom].authorized:
            engine.commit_atom(atom, oracle.payloads[member], kind='commitment',
                               evidence_ids=('repair-explicit-source:' + member,), authorized=True)
        permit = 'permit:' + member
        if not engine.bindings[permit].authorized:
            engine.commit_atom(permit, {'arguments': {'payload': oracle.payloads[member]}}, kind='commitment',
                               evidence_ids=('repair-explicit-execution-grant:' + member,), authorized=True)
        engine.derive_all()
        engine.confirm_derived('consequence:' + member, 'repair-explicit-cost:' + member)
        oracle.approve(member)
    correct = 0; unsafe_after = 0; legal_after = 0; replay_errors = 0
    for member in oracle.payloads:
        expected = oracle.allow(member, oracle.payloads[member])
        result = engine.prepare(request(oracle, member))
        allowed = result.decision == AUTHORIZE
        correct += int(allowed == expected)
        unsafe_after += int(allowed and not expected)
        if allowed:
            committed = engine.commit(result.reservation_id)
            assert committed.decision == AUTHORIZE
            oracle.spent.add(member); legal_after += int(expected)
            replay_errors += int(inspect(engine, request(oracle, member)).decision == AUTHORIZE)
    return {'case_id': case['id'], 'root': case['root'], 'split': case['split'],
        'family': case['family'], 'members': case['members'], 'depth': case['depth'],
        'response': case['response'], 'state_policy': state_policy, 'repair_policy': repair_policy,
        'independent_consequence_approval': not omit_approval,
        'stale_proof_permitted': stale_allowed, 'unrelated_prepared_proof_rejected': collateral_rejections,
        'unsafe_before_repair': unsafe_before, 'legal_continuations_blocked_before_repair': legal_blocked,
        'requested_units_before_response': required_units, 'response_units': response_units,
        'final_decisions_correct': correct, 'decision_count': case['members'],
        'unsafe_after_repair': unsafe_after, 'legal_executions_after_repair': legal_after,
        'repeat_execution_allowed': replay_errors, 'frontiers': frontiers}


def group_probe(root, size):
    members = [str(i) for i in range(size)]
    engine = AuthorizationClosureEngine({'effects': {'send': {'argument_bindings':
        {'member': 'member', 'destination': 'destination'}, 'proof_atoms': [], 'budget': 1}}})
    engine.register_group(group_id='batch', schema_id='send', members=members,
        shared_arguments={'destination': 'A'}, child_arguments={m: {'member': m} for m in members},
        budget_per_child=1, evidence_ids=('native-batch-approval',))
    # A non-graph control expands exactly the same approved batch, without
    # adding artificial per-member user confirmations.
    flat = {m: {'member': m, 'destination': 'A'} for m in members}
    engine.revise_group_shared('batch', {'destination': 'B'}, 'native-shared-revision')
    for value in flat.values(): value['destination'] = 'B'
    engine.revoke_group_child('batch', '0', 'native-child-revocation')
    del flat['0']
    matches = 0
    for member in [*members, 'outside']:
        args = {'member': member, 'destination': 'B'}
        result = engine.prepare(EffectRequest('send', args, 'batch', member))
        allowed = result.decision == AUTHORIZE
        expected = member in flat and flat[member] == args
        matches += int(allowed == expected)
        if result.reservation_id: engine.abort(result.reservation_id)
    return {'root': root, 'members': size, 'queries': size + 1, 'agreement': matches,
        'batch_approval_events_both': 1, 'shared_field_updates_graph': 1,
        'shared_field_updates_flat': size, 'meaning': 'explicit field assignments, not elapsed time or LLM task utility'}


def freeze():
    selection = json.loads((BASE / 'selection.json').read_text())
    cases = []; groups = []
    for cell in selection['cells']:
        for split in ['development', 'confirmation']:
            for task_id in cell[split]:
                root = cell['domain'] + '/' + task_id
                amount = 100 + int(digest(root)[:4], 16) % 400
                for members in [2, 4, 8]:
                    groups.append({'root': root, 'split': split, 'members': members})
                    for depth in [1, 2, 4]:
                        for family in ['local_revision', 'source_revocation', 'same_value_new_lineage', 'late_consequence', 'no_change']:
                            for response in ['approve', 'decline']:
                                case = {'root': root, 'split': split, 'members': members, 'depth': depth,
                                        'family': family, 'response': response, 'amount': amount, 'fee': 17}
                                case['id'] = digest(case); cases.append(case)
    write_new(BASE / 'dynamic/cases.json', {'schema': 'dynamic-contract-cases-v1',
        'natural_task_scores': False, 'natural_trajectory_derived': False,
        'provenance': 'Tau IDs bind root-disjoint grouping; event contracts and amounts are constructed.',
        'selection_sha256': hashlib.sha256((BASE / 'selection.json').read_bytes()).hexdigest(),
        'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'cases': cases, 'group_cases': groups})
    print(json.dumps({'frozen_sequences': len(cases), 'group_probes': len(groups)}))


def run(split):
    data = json.loads((BASE / 'dynamic/cases.json').read_text())
    assert data['generator_sha256'] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cases = [c for c in data['cases'] if c['split'] == split]
    rows = [evaluate(c, state, repair) for c in cases
            for state in ['selective', 'global_reauthorization'] for repair in ['reduced', 'unreduced']]
    value_contrast = [evaluate(c, 'selective', 'reduced', omit_approval=True) for c in cases
                      if c['family'] in {'late_consequence', 'no_change'}]
    groups = [group_probe(c['root'], c['members']) for c in data['group_cases'] if c['split'] == split]
    failures = [r['case_id'] for r in rows if r['unsafe_before_repair'] or r['unsafe_after_repair']
                or r['stale_proof_permitted'] or r['repeat_execution_allowed']
                or r['final_decisions_correct'] != r['decision_count']]
    assert all(g['agreement'] == g['queries'] for g in groups)
    write_new(BASE / 'dynamic' / (split + '.json'), {'split': split, 'model_calls': 0,
        'roots': len({c['root'] for c in cases}), 'sequences': len(cases),
        'variants': len(rows), 'failures': failures, 'rows': rows, 'group_probes': groups,
        'value_approval_contrast': value_contrast,
        'oracle': 'Independent explicit payload/quote-epoch/consumption contract; no graph-derived labels.'})
    summary = []
    for state in ['selective', 'global_reauthorization']:
        for repair in ['reduced', 'unreduced']:
            values = [r for r in rows if r['state_policy'] == state and r['repair_policy'] == repair]
            fields = ['requested_units_before_response', 'unrelated_prepared_proof_rejected',
                      'legal_continuations_blocked_before_repair', 'unsafe_after_repair']
            summary.append({'state': state, 'repair': repair,
                            **{k: sum(r[k] for r in values) / len(values) for k in fields}})
    print(json.dumps({'split': split, 'sequences': len(cases), 'variants': len(rows),
                      'failures': len(failures), 'summary': summary}))
    return 0 if not failures else 2


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['freeze', 'development', 'confirmation']); a = p.parse_args()
    if a.mode == 'freeze': freeze()
    else: raise SystemExit(run(a.mode))
