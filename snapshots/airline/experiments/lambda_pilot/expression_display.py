"""Deterministic review aid; never evaluated or substituted for the JSON AST."""
import json

INFIX = {'and': 'AND', 'or': 'OR', 'eq': '==', 'ne': '!=',
         'lt': '<', 'le': '<=', 'gt': '>', 'ge': '>='}


def render_expression(node):
    if not isinstance(node, dict):
        return json.dumps(node, ensure_ascii=False, sort_keys=True)
    if set(node) == {'const'}:
        return json.dumps(node['const'], ensure_ascii=False, sort_keys=True)
    for kind in ('atom', 'local', 'candidate'):
        if set(node) == {kind}:
            return f'{kind}[{json.dumps(node[kind], ensure_ascii=False)}]'
    operation = node.get('op')
    args = [render_expression(x) for x in node.get('args', [])]
    if operation in INFIX and len(args) >= 2:
        return '(' + (' ' + INFIX[operation] + ' ').join(args) + ')'
    if operation == 'not' and len(args) == 1:
        return '(NOT ' + args[0] + ')'
    if operation == 'record':
        return 'record{' + ', '.join(json.dumps(k) + ': ' + render_expression(v)
                                     for k,v in node['fields'].items()) + '}'
    if operation == 'map_records':
        return ('map_records(rows=' + render_expression(node['rows']) +
                ', var=' + json.dumps(node['var']) +
                ', template=' + render_expression(node['template']) + ')')
    # Keep unfamiliar syntax verbatim instead of guessing its meaning.
    if operation and set(node) <= {'op', 'args'}:
        return str(operation) + '(' + ', '.join(args) + ')'
    return 'AST(' + json.dumps(node, ensure_ascii=False, sort_keys=True) + ')'


def render_specification(spec):
    rows = []
    for rule in spec.get('derivations', []):
        rows.append({'id': 'rule:' + rule['id'], 'output': rule['output'],
                     'expression': render_expression(rule['expression'])})
    for effect, definition in spec.get('effects', {}).items():
        for policy in definition.get('policies', []):
            rows.append({'id': 'policy:' + effect + ':' + policy['id'],
                         'expression': render_expression(policy['expression'])})
    return rows
