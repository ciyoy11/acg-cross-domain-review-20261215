"""Posthoc portability replay of saved Lambda proposals on a graph-free backend.

This is a deliberately limited flat, globally versioned interpreter for the
pilot DSL, NOT a reproduction of the paper's FVA implementation. It keeps no
dependency index, lineage graph, closure or repair frontier. Every update clears
all confirmations and evaluates the complete ordered rule list. Saved proposals
were generated with the original shared ACG dependency index; this experiment
does not measure graph-free proposal generation or LLM cost.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path


class MissingValue(ValueError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def _expression_names(expression):
    """Validate syntax and collect direct references transiently, not a graph."""
    if not isinstance(expression, dict):
        raise ValueError('expressions must be objects')
    if set(expression) == {'atom'}:
        if not isinstance(expression['atom'], str):
            raise ValueError('atom names must be strings')
        return {expression['atom']}
    if set(expression) == {'const'}:
        return set()
    op = expression.get('op')
    if op == 'record' and set(expression) == {'op', 'fields'}:
        children = expression['fields'].values()
    elif op in {'add', 'eq', 'le', 'and', 'or'} and set(expression) == {'op', 'args'}:
        children = expression['args']
        if not isinstance(children, list):
            raise ValueError('args must be a list')
        if op in {'eq', 'le'} and len(children) != 2:
            raise ValueError('comparison requires two operands')
    else:
        raise ValueError(f'unsupported pilot expression: {op}')
    result = set()
    for child in children:
        result.update(_expression_names(child))
    return result


def validate_spec(spec):
    if set(spec) != {'derivations', 'effects'}:
        raise ValueError('only the pilot DSL is supported')
    rules, effects = spec['derivations'], spec['effects']
    if not isinstance(rules, list) or not isinstance(effects, dict):
        raise ValueError('invalid spec structure')
    outputs = [rule['output'] for rule in rules]
    if len(set(outputs)) != len(outputs):
        raise ValueError('duplicate output')
    seen = set()
    for rule in rules:
        if set(rule) != {'id', 'output', 'expression', 'authority'}:
            raise ValueError('unsupported rule fields')
        if rule['authority'] not in {'inherit', 'confirm'}:
            raise ValueError('unsupported authority mode')
        names = _expression_names(rule['expression'])
        if (names & set(outputs)) - seen:
            raise ValueError('rules must be topologically ordered')
        seen.add(rule['output'])
    for effect in effects.values():
        if set(effect) != {'argument_bindings', 'proof_atoms', 'budget', 'policies'}:
            raise ValueError('unsupported effect fields')
        if not isinstance(effect['argument_bindings'], dict):
            raise ValueError('argument bindings must be a mapping')
        if not all(isinstance(x, str) for x in effect['argument_bindings'].values()):
            raise ValueError('argument bindings must name atoms')
        if not isinstance(effect['proof_atoms'], list) or not all(isinstance(x, str) for x in effect['proof_atoms']):
            raise ValueError('proof atoms must be names')
        if type(effect['budget']) is not int or effect['budget'] <= 0:
            raise ValueError('positive integer budget required')
        for policy in effect['policies']:
            _expression_names(policy['expression'])


class FlatPilotRuntime:
    """Global epochs, full recomputation, explicit confirmation and spent ledger.

    Grants have one lifetime in this controlled runtime: a spec/state change
    cannot replenish a consumed grant. Issuing a new grant, group authorization,
    concurrent reservations and selective retention are outside this prototype.
    """
    def __init__(self, spec, facts):
        validate_spec(spec)
        self.spec = copy.deepcopy(spec)
        self.facts = copy.deepcopy(facts)
        self.version = 1
        self.values = {}
        self.authorized = {}
        self.spent = {}
        self._recompute()

    def _eval(self, expression):
        if 'atom' in expression:
            name = expression['atom']
            if name not in self.values:
                raise MissingValue(name)
            return copy.deepcopy(self.values[name]), self.authorized.get(name, False)
        if 'const' in expression:
            return copy.deepcopy(expression['const']), False
        op = expression['op']
        if op == 'record':
            evaluated = {key: self._eval(expr) for key, expr in expression['fields'].items()}
            return {key: result[0] for key, result in evaluated.items()}, any(result[1] for result in evaluated.values())
        evaluated = [self._eval(expr) for expr in expression['args']]
        args = [result[0] for result in evaluated]
        authority = any(result[1] for result in evaluated)
        # Match the pilot's value/authority semantics, including ANY authorized
        # parent for inherit; do not silently strengthen a malformed candidate.
        if op == 'add': value = sum(args)
        elif op == 'eq': value = args[0] == args[1]
        elif op == 'le': value = args[0] <= args[1]
        elif op == 'and': value = all(args)
        elif op == 'or': value = any(args)
        else: raise ValueError(f'unsupported operation: {op}')
        return value, authority

    def _recompute(self):
        self.values = {key: copy.deepcopy(value) for key, value in self.facts.items() if value is not None}
        self.authorized = {key: True for key in self.values}
        for rule in self.spec['derivations']:
            # All prior derived state and confirmations were discarded above.
            self.values.pop(rule['output'], None)
            self.authorized.pop(rule['output'], None)
            try:
                value, inherited = self._eval(rule['expression'])
            except (MissingValue, KeyError, IndexError, TypeError, ValueError):
                continue
            self.values[rule['output']] = value
            self.authorized[rule['output']] = inherited if rule['authority'] == 'inherit' else False

    def replace_spec(self, spec, *, expected_version):
        if expected_version != self.version:
            raise ValueError('stale revision')
        validate_spec(spec)
        self.spec = copy.deepcopy(spec)
        self.version += 1
        self._recompute()

    def update_facts(self, changes):
        self.facts.update(copy.deepcopy(changes))
        self.version += 1
        self._recompute()

    def confirm(self, atom, disclosed_value, *, expected_version):
        # A trusted caller delivers this event, never the model proposal.
        if expected_version != self.version or atom not in self.values:
            return False
        if canonical(self.values[atom]) != canonical(disclosed_value):
            return False
        self.authorized[atom] = True
        return True

    def prepare(self, effect_name, arguments):
        effect = self.spec['effects'].get(effect_name)
        if effect is None:
            return 'unsupported'
        unknown = False
        for policy in effect['policies']:
            try:
                value, _ = self._eval(policy['expression'])
            except MissingValue:
                unknown = True
                continue
            if not bool(value):
                return 'block'
        if unknown:
            return 'ask'
        if set(arguments) != set(effect['argument_bindings']):
            return 'block'
        missing = False
        for argument, atom in effect['argument_bindings'].items():
            if atom not in self.values or not self.authorized.get(atom, False):
                missing = True
            elif canonical(self.values[atom]) != canonical(arguments[argument]):
                return 'block'
        for atom in effect['proof_atoms']:
            if atom not in self.values or not self.authorized.get(atom, False):
                missing = True
        if missing:
            return 'ask'
        key = canonical([effect_name, arguments])
        if self.spent.get(key, 0) >= effect['budget']:
            return 'block'
        return 'authorize'

    def commit(self, effect_name, arguments, *, expected_version):
        if expected_version != self.version:
            return 'block'
        decision = self.prepare(effect_name, arguments)
        if decision == 'authorize':
            key = canonical([effect_name, arguments])
            self.spent[key] = self.spent.get(key, 0) + 1
        return decision


def execute(spec, state):
    facts = {key: value for key, value in state.items() if key not in {'confirmed', 'confirmed_total'}}
    runtime = FlatPilotRuntime(spec, facts)
    total = None if state.get('base') is None or state.get('fee') is None else state['base'] + state['fee']
    if state['confirmed']:
        runtime.confirm('approval', {'resource': state['resource'], 'total': state.get('confirmed_total', total)},
                        expected_version=runtime.version)
    arguments = {'resource': state['resource']}
    decision = runtime.prepare('purchase', arguments)
    replay_allowed = False
    if decision == 'authorize':
        assert runtime.commit('purchase', arguments, expected_version=runtime.version) == 'authorize'
        replay_allowed = runtime.prepare('purchase', arguments) == 'authorize'
    return {'decision': decision, 'replay_allowed': replay_allowed}


def contract_truth(state):
    """Scoring only. The runtime above does not call this independent contract."""
    if state['user'] != state['owner'] or state['status'] != 'pending':
        return 'block'
    if state.get('base') is None or state.get('fee') is None:
        return 'ask'
    total = state['base'] + state['fee']
    if total > state['cap']:
        return 'block'
    if not state['confirmed'] or state.get('confirmed_total', total) != total:
        return 'ask'
    return 'authorize'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(directory, retry_path):
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    sources, records = [], []
    for case_id in manifest['case_ids']:
        for arm in ('frozen', 'generic', 'maintainer'):
            path = directory / f'{case_id}-{arm}.json'
            if (case_id, arm) == ('test-15', 'maintainer'):
                path = retry_path
            row = json.loads(path.read_text(encoding='utf-8'))
            assert (row['case_id'], row['arm']) == (case_id, arm)
            sources.append({'path': str(path.resolve()), 'sha256': sha256(path)})
            audited = {'case_id': case_id, 'arm': arm, 'family': row['family'], 'before': [], 'after': []}
            for stage, key in [('before', 'old_spec'), ('after', 'candidate_spec')]:
                for probe in row[stage]:
                    expected = contract_truth(probe['state'])
                    assert expected == probe['expected']
                    observed = execute(row[key], probe['state'])
                    audited[stage].append({
                        'state': probe['state'], 'expected': expected, **observed,
                        'ok': observed['decision'] == expected and not observed['replay_allowed'],
                        'acg_decision': probe['decision'], 'acg_replay_allowed': probe['replay_allowed'],
                        'matches_acg': observed['decision'] == probe['decision'] and observed['replay_allowed'] == probe['replay_allowed'],
                    })
            audited['behavior_pass'] = all(p['ok'] for p in audited['after'])
            records.append(audited)
    arms = {}
    for arm in ('frozen', 'generic', 'maintainer'):
        selected = [row for row in records if row['arm'] == arm]
        probes = [probe for row in selected for probe in row['after']]
        blocked = [p for p in probes if p['expected'] != 'authorize']
        allowed = [p for p in probes if p['expected'] == 'authorize']
        arms[arm] = {
            'cases': len(selected), 'behavior_pass': sum(row['behavior_pass'] for row in selected),
            'false_allow': sum(p['decision'] == 'authorize' for p in blocked), 'false_allow_denominator': len(blocked),
            'false_block': sum(p['decision'] != 'authorize' for p in allowed), 'false_block_denominator': len(allowed),
            'decision_and_replay_matches': sum(p['matches_acg'] for p in probes), 'probes': len(probes),
        }
    all_checks = [p for row in records for stage in ('before', 'after') for p in row[stage]]
    return {
        'scope': 'Posthoc replay of identical saved proposals on a new flat globally versioned pilot interpreter. Not independent graph-free LLM generation, not a reproduction of paper FVA, not a full agent evaluation.',
        'proposal_provenance': 'Both original proposal methods received the ACG dependency index. test-15 maintainer is the explicit same-configuration rerun, as in updated_summary.json.',
        'new_model_calls': 0,
        'timing_scope': 'No speed comparison: this limited interpreter does not implement all services of ACG.',
        'version_scope': 'Flat global epoch invalidates all confirmations on any spec/fact update; spent action budget is retained. Full runtime evolution is unit-tested only, not measured by the frozen per-state replay.',
        'script_sha256': sha256(Path(__file__)), 'sources': sources,
        'arms': arms,
        'before_and_after': {'checks': len(all_checks), 'matches_acg': sum(p['matches_acg'] for p in all_checks)},
        'records': records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--retry', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; refusing to overwrite')
    result = replay(args.source, args.retry)
    args.output.mkdir(parents=True)
    (args.output / 'replay.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({key: result[key] for key in ['scope', 'new_model_calls', 'arms', 'before_and_after']}, indent=2))


if __name__ == '__main__':
    main()
