"""Validate and project generated, data-only domain specifications.

This module reads only an installed tool catalog and observed tool results. It
never reads a benchmark database, executes a tool, calls a model, or grants
authority. Validation here establishes structural executability, not that a
natural-language policy has been faithfully translated.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping

from .core import AuthorizationClosureEngine, canonical, expression_atoms
from .manifest import ManifestCompiler


@dataclass(frozen=True)
class Projection:
    fields: dict[str, Any]
    evidence_ids: tuple[str, ...]
    missing: tuple[str, ...]
    read_requests: tuple[dict[str, Any], ...]
    findings: tuple[str, ...] = ()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _object(value, name):
    _require(isinstance(value, Mapping), name + ' must be an object')
    return value


def _strings(value, name):
    _require(isinstance(value, list) and all(isinstance(x, str) and x for x in value),
             name + ' must be a list of nonempty strings')
    _require(len(value) == len(set(value)), name + ' must not contain duplicates')
    return set(value)


def _parameters(tool):
    schema = _object(tool.get('parameters'), 'tool parameters')
    _require(schema.get('type', 'object') == 'object', 'tool parameters must have object type')
    return _object(schema.get('properties', {}), 'parameter properties')


def _matches_type(value, kind):
    if isinstance(kind, list):
        return any(_matches_type(value, k) for k in kind)
    return {'string': lambda: isinstance(value, str),
            'number': lambda: (isinstance(value, int) and not isinstance(value, bool)) or isinstance(value, float) and math.isfinite(value),
            'integer': lambda: isinstance(value, int) and not isinstance(value, bool),
            'boolean': lambda: isinstance(value, bool),
            'object': lambda: isinstance(value, dict),
            'array': lambda: isinstance(value, list),
            'null': lambda: value is None}.get(kind, lambda: False)()


def _check_value(value, schema, name):
    if schema.get('type') is not None:
        _require(_matches_type(value, schema['type']), name + ' has incompatible type')
    if 'enum' in schema:
        _require(any(canonical(value) == canonical(v) for v in schema['enum']), name + ' is outside enum')
    if isinstance(value, dict):
        _require(set(schema.get('required', [])) <= set(value), name + ' lacks required fields')
        for key, child in schema.get('properties', {}).items():
            if key in value:
                _check_value(value[key], child, name + '.' + key)
    if isinstance(value, list) and isinstance(schema.get('items'), Mapping):
        for child in value:
            _check_value(child, schema['items'], name + '[]')


def _argument_expr(expr, parameter_names, witness_names, *, foreach=False):
    _require(isinstance(expr, Mapping) and len(expr) == 1, 'read argument needs one data selector')
    kind, value = next(iter(expr.items()))
    _require(kind in {'argument', 'witness', 'context', 'const', 'item'}, 'unknown read argument selector: ' + kind)
    if kind == 'item':
        _require(foreach and isinstance(value, str), 'item selector requires foreach and a JSON path')
        ManifestCompiler._validate_path(value)
    if kind == 'argument':
        _require(value in parameter_names, 'unknown action argument: ' + str(value))
    elif kind == 'witness':
        _require(value in witness_names, 'unknown witness dependency: ' + str(value))
        return {value}
    elif kind == 'context':
        _require(value in ('authenticated_user_id', 'presented_user_id'), 'unknown trusted context field')
    return set()


def _witness_order(witnesses):
    pending = {name: {v['witness'] for v in list(decl.get('arguments', {}).values()) + [decl.get('foreach', {})] if 'witness' in v}
               for name, decl in witnesses.items()}
    order = []
    while pending:
        ready = sorted(name for name, deps in pending.items() if deps <= set(order))
        _require(bool(ready), 'cyclic witness retrieval dependencies')
        for name in ready:
            order.append(name)
            del pending[name]
    return order


def _path_type(schema, path):
    """Infer only types declared by the host schema; unknown is not an error."""
    current, many = schema or {}, False
    for key, index in re.findall(r'\.([A-Za-z_][A-Za-z0-9_-]*)|\[(\d+|\*)\]', path):
        if '$ref' in current:
            return {}  # _check_path_schema validates references separately.
        current = current.get('properties', {}).get(key, {}) if key else current.get('items', {})
        many = many or index == '*'
    return {'type': 'array', 'items': current} if many else current


def _compatible_schema(actual, expected, name):
    a, b = actual.get('type'), expected.get('type')
    if a is not None and b is not None:
        aa, bb = set(a if isinstance(a, list) else [a]), set(b if isinstance(b, list) else [b])
        _require(all(t in bb or t == 'integer' and 'number' in bb for t in aa), name + ' has incompatible selector type')
        if aa == {'array'} and 'array' in bb:
            _compatible_schema(actual.get('items', {}), expected.get('items', {}), name + '[]')


def _check_path_schema(schema, path):
    """Reject a path absent from an explicitly described result object.

    Missing/underspecified result schemas are checked against actual observed
    results at projection time, never treated as invented evidence.
    """
    if not isinstance(schema, Mapping):
        return
    root = schema
    current = schema
    for key, index in re.findall(r'\.([A-Za-z_][A-Za-z0-9_-]*)|\[(\d+|\*)\]', path):
        seen = set()
        while '$ref' in current:
            ref = current['$ref']
            _require(ref.startswith('#/'), 'only local result-schema references are supported')
            _require(ref not in seen, 'cyclic result-schema reference')
            seen.add(ref)
            current = root
            for part in ref[2:].split('/'):
                current = current[part.replace('~1', '/').replace('~0', '~')]
        if key:
            props = current.get('properties')
            if props is None:
                return
            _require(key in props, 'result schema has no field at ' + path)
            current = props[key]
        else:
            if 'items' not in current:
                return
            current = current['items']


def _observed_value(document, path):
    # A wildcard denotes a collection even for zero or one match. Collapsing
    # one match into a scalar would make generated calculations depend on order
    # cardinality (e.g. sum of payment amounts fails on a one-payment order).
    ManifestCompiler._validate_path(path)
    values = [document]
    for key, index in re.findall(r'\.([A-Za-z_][A-Za-z0-9_-]*)|\[(\d+|\*)\]', path):
        selected = []
        for value in values:
            if key:
                if not isinstance(value, Mapping):
                    raise TypeError('field selection requires an object')
                selected.append(value[key])
            elif index == '*':
                if not isinstance(value, list):
                    raise TypeError('wildcard selection requires an array')
                selected.extend(value)
            else:
                if not isinstance(value, list):
                    raise TypeError('index selection requires an array')
                selected.append(value[int(index)])
        values = selected
    return copy.deepcopy(values if '[*]' in path else values[0])


def _projection_finding(atom, declaration, result, error):
    """Describe a broken mapping without exposing tool-result values."""
    if isinstance(result, Mapping):
        result_type = 'object'
    elif isinstance(result, list):
        result_type = 'array'
    elif result is None:
        result_type = 'null'
    elif isinstance(result, bool):
        result_type = 'boolean'
    elif isinstance(result, str):
        result_type = 'string'
    elif isinstance(result, (int, float)):
        result_type = 'number'
    else:
        result_type = type(result).__name__
    return json.dumps(dict(
        issue='observed_result_mapping_failed', witness=atom,
        tool=declaration['tool'], value_path=declaration['value_path'],
        error_type=type(error).__name__, result_type=result_type,
        result_fields=sorted(str(key) for key in result) if isinstance(result, Mapping) else []),
        ensure_ascii=False, sort_keys=True)


def manifest_entry(bundle):
    """A loader key, not a path to a pre-authored domain specification."""
    tool = bundle['tool_name']
    effects = bundle['spec']['effects']
    _require(len(effects) == 1, 'one generated tool bundle must declare one effect')
    effect_id, effect = next(iter(effects.items()))
    entry = dict(kind='effect', mutates_state=True, effect_schema=effect_id,
                generated_tool=tool,
                effect_spec='generated/' + hashlib.sha256(tool.encode()).hexdigest() + '.json',
                argument_bindings={name: '$.' + name for name in effect['argument_bindings']})
    if bundle.get('predicted_transition') is not None:
        entry['predicted_transition'] = copy.deepcopy(bundle['predicted_transition'])
    return entry


def validate_bundle(bundle, catalog):
    """Collect independent errors once; malformed parents skip their children."""
    findings = []
    def check(label, fn):
        try:
            fn()
            return True
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError) as error:
            findings.append(label + ': ' + str(error))
            return False
    def shape():
        json.dumps(bundle, allow_nan=False)
        _object(bundle, 'bundle')
        _require(set(bundle) <= {'tool_name', 'spec', 'witnesses', 'task_inputs', 'predicted_transition', 'dependency_footprint'}, 'unknown bundle fields')
        _require(bundle['tool_name'] in catalog, 'tool is not registered')
        _object(bundle['spec'], 'spec')
        _object(bundle.get('witnesses', {}), 'witnesses')
        _object(bundle.get('task_inputs', {}), 'task_inputs')
        _require(isinstance(bundle['spec'].get('derivations', []), list), 'derivations must be an array')
        _object(bundle['spec'].get('effects'), 'effects')
    if not check('bundle', shape):
        return dict(accepted=False, findings=findings)
    tool_name, spec = bundle['tool_name'], bundle['spec']
    tool = catalog[tool_name]
    if not check('tool parameters', lambda: _parameters(tool)):
        return dict(accepted=False, findings=findings)
    params = _parameters(tool)
    witnesses, slots = bundle.get('witnesses', {}), bundle.get('task_inputs', {})
    check('tool', lambda: _require(tool.get('mutates_state') is True, 'generated effect must bind a real write tool'))
    rules, effects = spec.get('derivations', []), spec['effects']
    outputs = [r.get('output') for r in rules if isinstance(r, Mapping)]
    def names():
        _require(all(isinstance(x, str) and x for x in list(witnesses) + list(slots) + outputs), 'atom names must be nonempty strings')
        _require(len(outputs) == len(set(outputs)), 'duplicate derivation output')
        groups = [set(params), set(witnesses), set(slots), set(outputs)]
        _require(all(not a & b for i, a in enumerate(groups) for b in groups[i+1:]), 'argument, witness, task input and derivation names must be disjoint')
    def transition():
        t = bundle.get('predicted_transition')
        if t is None: return
        _object(t, 'predicted_transition')
        _require(set(t) == {'collection', 'key_argument', 'field_updates'}, 'transition requires collection, key_argument, field_updates')
        _require(isinstance(t['collection'], str) and bool(t['collection']), 'transition collection required')
        _require(t['key_argument'] in params, 'transition key_argument must be a native parameter')
        updates = _object(t['field_updates'], 'transition field_updates')
        _require(bool(updates), 'transition field_updates must not be empty')
        for field, expr in updates.items():
            _require(isinstance(field, str) and bool(field), 'transition field name required')
            _require(isinstance(expr, Mapping) and len(expr) == 1 and set(expr) <= {'const', 'atom'}, 'transition value requires one const or atom')
            if 'atom' in expr:
                _require(expr['atom'] in set(params) | set(witnesses) | set(slots) | set(outputs), 'transition references unknown atom')
    check('predicted_transition', transition)
    def footprint():
        f = bundle.get('dependency_footprint')
        if f is None: return
        _object(f, 'dependency_footprint')
        _require(set(f) == {'reads', 'writes', 'complete'} and f['complete'] is True,
                 'footprint requires reads, writes and complete=true; omit when unknown')
        for kind in ('reads', 'writes'):
            _require(isinstance(f[kind], list) and all(isinstance(x, str) and x for x in f[kind]),
                     'footprint scopes must be nonempty collection strings')
            _require(len(f[kind]) == len(set(f[kind])), 'duplicate footprint scope')
        _require(bool(f['writes']), 'mutating tool needs a write footprint')
    check('dependency_footprint', footprint)

    names_valid = check('atom names', names)
    def scope():
        value = _object(spec.get('authorization_scope'), 'authorization_scope')
        _require(isinstance(value.get('namespace'), str) and bool(value['namespace']), 'scope namespace required')
        _require(_strings(value.get('arguments'), 'scope arguments') <= set(params), 'scope references unknown argument')
        _require(value.get('lifecycle', 'resource') in {'resource', 'new_effect'}, 'invalid scope lifecycle')
    check('scope', scope)
    def metadata():
        value = _object(spec.get('execution_metadata'), 'execution_metadata')
        _require(_strings(value.get('required_witnesses'), 'required_witnesses') == set(witnesses) | set(slots), 'required_witnesses must exactly name declared witnesses and task inputs')
        _require(not _strings(value.get('context_commitments', []), 'context_commitments'), 'generated task inputs are projected state; context_commitments must be empty')
    check('execution_metadata', metadata)
    for atom, decl in slots.items():
        def slot():
            _object(decl, 'task input')
            _require(set(decl) <= {'type', 'description', 'default', 'enum'}, 'task inputs are typed values, not executable rules')
            types = decl.get('type'); types = types if isinstance(types, list) else [types]
            _require(bool(types) and all(t in {'string', 'number', 'integer', 'boolean', 'object', 'array', 'null'} for t in types), 'task input requires a JSON type')
            _require(isinstance(decl.get('description'), str) and bool(decl['description']), 'task input description required')
            if 'default' in decl: _check_value(decl['default'], decl, atom)
        check('task_input:' + str(atom), slot)
    for atom, decl in witnesses.items():
        def witness():
            _object(decl, 'witness')
            if set(decl) == {'context'}:
                _require(decl['context'] in ('authenticated_user_id', 'presented_user_id'), 'unknown trusted context field')
                return
            _require(set(decl) in ({'tool', 'arguments', 'value_path'}, {'tool', 'arguments', 'value_path', 'foreach'}), 'witness requires tool, arguments and value_path; optional foreach')
            source = catalog[decl['tool']]
            _require(source.get('mutates_state') is False, 'witness queries must use registered read tools')
            read_params = _parameters(source)
            args = _object(decl['arguments'], 'witness arguments')
            _require(set(source['parameters'].get('required', [])) <= set(args) <= set(read_params), 'witness query arguments do not match read tool')
            item_schema = {}
            if 'foreach' in decl:
                _argument_expr(decl['foreach'], params, witnesses)
                _require('item' not in decl['foreach'], 'foreach cannot reference itself')
                schema = _selector_schema(decl['foreach'], params, witnesses, catalog)
                _compatible_schema(schema, {'type': 'array'}, 'foreach')
                if 'const' in decl['foreach']: _require(isinstance(decl['foreach']['const'], list), 'foreach constant must be an array')
                item_schema = schema.get('items', {})
            for key, expr in args.items():
                def argument():
                    # A host may declare an application-scoped read credential.
                    # Never allow model-provided context names or token constants.
                    credential = source.get("credential_context")
                    if credential and key == "access_token" and expr == {"context":credential}:
                        return
                    _argument_expr(expr, params, witnesses, foreach='foreach' in decl)
                    if 'const' in expr: _check_value(expr['const'], read_params[key], key)
                    _compatible_schema(_selector_schema(expr, params, witnesses, catalog, item_schema), read_params[key], key)
                check('witness:' + str(atom) + '.' + key, argument)
            _require(isinstance(decl['value_path'], str), 'value_path must be a string')
            ManifestCompiler._validate_path(decl['value_path'])
            _check_path_schema(source.get('returns'), decl['value_path'])
        check('witness:' + str(atom), witness)
    check('witness dependencies', lambda: _witness_order(witnesses))
    check('effects', lambda: _require(len(effects) == 1, 'one generated tool bundle must declare one effect'))
    for name, effect in effects.items():
        if not check('effect:' + str(name), lambda: _object(effect, 'effect')): continue
        check('bindings:' + str(name), lambda: _require(effect.get('argument_bindings') == {p: p for p in params}, 'effect argument bindings must preserve all native parameter names'))
        check('budget:' + str(name), lambda: _require(effect.get('budget') == 1, 'native action confirmation grants one execution'))
        check('grant ownership:' + str(name), lambda: _require(not any(k in effect for k in ('consumption_atom','consumption_binding','group_family')), 'execution grants are owned by the runtime'))
        policies = effect.get('policies', [])
        if isinstance(policies, list):
            for policy in policies:
                check('policy expression', lambda: AuthorizationClosureEngine({'derivations': [], 'effects': {'check': {'argument_bindings': {}, 'proof_atoms': [], 'policies': [policy]}}}))
            check('policy IDs', lambda: _require(len([p['id'] for p in policies]) == len({p['id'] for p in policies}), 'duplicate policy ID'))
    for rule in rules:
        check('derivation expression', lambda: AuthorizationClosureEngine({'derivations': [rule], 'effects': {}}))
    check('rule IDs', lambda: _require(len([r['id'] for r in rules]) == len({r['id'] for r in rules}), 'duplicate rule ID'))
    compiled = check('compiled specification', lambda: AuthorizationClosureEngine(spec))
    if compiled:
        check('expression fields', lambda: _check_expression_fields(bundle, catalog))
    if names_valid:
        known = set(params) | set(witnesses) | set(slots) | set(outputs)
        check('rule inputs', lambda: _require(expression_atoms(spec) <= known, 'unknown rule inputs: ' + str(sorted(expression_atoms(spec) - known))))
        if compiled:
            by_output = {r['output']: r for r in rules}
            def approved(atom):
                rule = by_output.get(atom)
                if rule is None: return atom in params
                mode, _ = AuthorizationClosureEngine._authority_config(rule)
                parents = expression_atoms(rule['expression'])
                return mode == 'confirm' or bool(parents) and all(approved(p) for p in parents)
            def contains_confirm(atom):
                rule = by_output.get(atom)
                return rule is not None and (AuthorizationClosureEngine._authority_config(rule)[0] == 'confirm' or any(contains_confirm(p) for p in expression_atoms(rule['expression'])))
            for effect in effects.values():
                def proofs():
                    atoms = _strings(effect.get('proof_atoms'), 'proof_atoms')
                    _require(bool(atoms) and atoms <= known, 'proof_atoms must name known approval requirements')
                    _require(all(approved(a) for a in atoms), 'a proof atom has no user-approval path')
                    _require(any(contains_confirm(a) for a in atoms), 'the disclosed consequence must require confirmation')
                check('generated confirmation', proofs)
    check('manifest', lambda: ManifestCompiler({'tools': {tool_name: manifest_entry(bundle)}}))
    return dict(accepted=not findings, findings=list(dict.fromkeys(findings)))


def _check_expression_fields(bundle, catalog, *, roots=None):
    """Propagate documented result shapes; open/dynamic/union shapes stay unknown."""
    def resolve(s, root, seen=()):
        if not isinstance(s, Mapping):return {}
        if '$ref' in s:
            ref=s['$ref']
            if ref in seen or not ref.startswith('#/'):return {}
            target=root
            for k in ref[2:].split('/'):target=target.get(k.replace('~1','/').replace('~0','~'),{})
            return resolve(target,root,seen+(ref,))
        if any(k in s for k in ('anyOf','oneOf','allOf')):return {}
        return {k:({n:resolve(v,root,seen) for n,v in value.items()} if k=='properties'
                   else resolve(value,root,seen) if k in {'items','additionalProperties'} and isinstance(value,Mapping)
                   else value) for k,value in s.items() if k not in {'$defs','definitions'}}
    def field(s,key,where):
        if not isinstance(s,Mapping) or not isinstance(key,str):return {}
        props=s.get('properties',{})
        if key in props:return props[key]
        # JSON Schema permits extra fields unless explicitly closed. Unknown is
        # not a defect; actual projections remain checked at runtime.
        if s.get('additionalProperties') is False:
            raise ValueError(where+': return schema excludes field '+key)
        return s.get('additionalProperties',{}) if isinstance(s.get('additionalProperties'),Mapping) else {}
    def known_types(s):
        t=s.get('type')
        return set(t if isinstance(t,list) else [t]) if t else set()
    def comparable(a,b,where):
        aa,bb=known_types(a),known_types(b)
        # Null/union/unknown must not be mistaken for a definitely wrong mapping.
        if not aa or not bb or 'null' in aa | bb:return
        containers={'object','array'}
        if (aa <= containers and not bb & containers) or (bb <= containers and not aa & containers):
            raise ValueError(where+': structural type mismatch: '+str(sorted(aa))+' compared with '+str(sorted(bb)))
    def literal(value):
        if isinstance(value,bool):return {'type':'boolean'}
        if isinstance(value,str):return {'type':'string'}
        if isinstance(value,(int,float)):return {'type':'number'}
        if value is None:return {'type':'null'}
        if isinstance(value,dict):return {'type':'object','properties':{k:literal(v) for k,v in value.items()},'additionalProperties':False}
        if isinstance(value,list):
            shapes=[literal(v) for v in value]
            return {'type':'array','items':shapes[0] if shapes and all(s==shapes[0] for s in shapes) else {}}
        return {}
    rules={r['output']:r for r in bundle['spec'].get('derivations',[])}
    selected=[] if roots is None else list(roots)
    needed=set(rules) if roots is None else expression_atoms(selected)
    queue=list(needed)
    while queue:
        atom=queue.pop()
        if atom in rules:
            for parent in expression_atoms(rules[atom]['expression'])-needed:
                needed.add(parent);queue.append(parent)
    env=dict(_parameters(catalog[bundle['tool_name']]))
    env.update(bundle.get('task_inputs',{}))
    for name,w in bundle.get('witnesses',{}).items():
        if roots is not None and name not in needed:continue
        if 'context' in w:env[name]={'type':'string'};continue
        root=catalog[w['tool']].get('returns',{});s=resolve(root,root)
        for key,index in re.findall(r'\.([A-Za-z_][A-Za-z0-9_-]*)|\[(\d+|\*)\]',w['value_path']):
            s=field(s,key,'witness:'+name) if key else s.get('items',{})
        if '[*]' in w['value_path']:s={'type':'array','items':s}
        env[name]={'type':'array','items':s} if 'foreach' in w else s
    def infer(e,where,local=None):
        if not isinstance(e,Mapping):return {}
        if 'atom' in e:return env.get(e['atom'],{})
        if 'local' in e:return (local or {}).get(e['local'],{})
        if 'const' in e:return literal(e['const'])
        op=e.get('op');args=e.get('args',[])
        types=[infer(a,where,local) for a in args]
        key=lambda i:args[i].get('const') if i<len(args) and isinstance(args[i],Mapping) else None
        if op=='record':return {'type':'object','properties':{k:infer(v,where,local) for k,v in e['fields'].items()},'additionalProperties':False}
        if op=='map_records':
            rows=infer(e['rows'],where,local)
            return {'type':'array','items':infer(e['template'],where,{**(local or {}),e.get('var','row'):rows.get('items',{})})}
        if op in {'map_get','get_or'} and types:
            # Membership/default lookup of a missing dynamic key is legitimate.
            if key(1) is None:return types[0].get('additionalProperties',{}) if isinstance(types[0].get('additionalProperties'),Mapping) else {}
            return field(types[0],key(1),where)
        if op=='zip_records' and len(types)==4:
            return {'type':'array','items':{'type':'object','properties':{
                str(key(2)):types[0].get('items',{}),str(key(3)):types[1].get('items',{})},'additionalProperties':False}}
        if op in {'pluck','index_by','filter_eq'} and types:
            item=types[0].get('items',{});selected=field(item,key(1),where)
            if op=='index_by':
                selected_value=copy.deepcopy(field(item,key(2),where))
                # Preserve the projection's structural provenance, not guessed entity IDs.
                selected_value['_projected_field']=key(2)
                return {'type':'object','additionalProperties':selected_value}
            if op=='filter_eq' and len(types)==3:comparable(selected,types[2],where+'.filter_eq('+str(key(1))+')')
            return {'type':'array','items':item if op=='filter_eq' else selected}
        if op=='map_list' and types:return {'type':'array','items':types[0].get('additionalProperties',{})}
        if op=='keys':return {'type':'array','items':{'type':'string'}}
        if op=='eq' and len(types)==2:comparable(types[0],types[1],where+'.eq')
        if op=='in' and len(types)==2 and known_types(types[1])=={'array'}:
            comparable(types[0],types[1].get('items',{}),where+'.in')
        if op in {'paired_nested_contains','paired_nested_lookup'} and len(types)>=4:
            outer=types[0].get('additionalProperties',{})
            if not isinstance(outer,Mapping):outer={}
            middle=key(2)
            # A projected homogeneous map is not its original enclosing record.
            # Do not apply this to untyped maps or ordinary missing business keys.
            if (middle is not None and outer.get('_projected_field')==middle
                    and isinstance(outer.get('additionalProperties'),Mapping)
                    and outer['additionalProperties'].get('required')
                    and middle not in outer.get('properties',{})):
                raise ValueError(where+': '+op+' repeats projected field '+repr(middle)+
                    '; index_by already selected that field; mapped values are its contents, not enclosing records')
            # contains is explicitly an existence test; an absent optional key
            # (even in a closed record) is a legitimate false, not a lookup error.
            nested=({} if op=='paired_nested_contains' and middle not in outer.get('properties',{})
                    and outer.get('additionalProperties') is False else field(outer,middle,where+'.'+op))
            if op=='paired_nested_lookup':
                value=nested.get('additionalProperties',{})
                return {'type':'array','items':field(value if isinstance(value,Mapping) else {},key(4),where+'.'+op)}
            return {'type':'array','items':{'type':'boolean'}}
        if op in {'eq','in','and','or','not','all','le','lt','ge','gt'}:return {'type':'boolean'}
        if op in {'len','sum','add','sub','mul','div','round','max','min'}:return {'type':'number'}
        return {}
    pending={k:r for k,r in rules.items() if k in needed}
    while pending:
        ready=[k for k,r in pending.items() if not expression_atoms(r['expression']) & pending.keys()]
        if not ready:break  # Compiler reports cycles; never guess their shapes.
        for k in ready:
            r=pending.pop(k);env[k]=infer(r['expression'],'rule:'+r['id'])
    if roots is None:
        selected=[p['expression'] for effect in bundle['spec']['effects'].values() for p in effect.get('policies',[])]
    for expression in selected:infer(expression,'policy expression')


def _selector_schema(expr, params, witnesses, catalog, item_schema=None):
    kind, value = next(iter(expr.items()))
    if kind == 'argument':
        return params.get(value, {})
    if kind == 'context':
        return {'type': 'string'}
    if kind == 'item':
        _check_path_schema(item_schema, value)
        return _path_type(item_schema, value)
    if kind == 'witness':
        decl = witnesses.get(value, {})
        if 'context' in decl:
            return {'type': 'string'}
        schema = _path_type(catalog.get(decl.get('tool'), {}).get('returns'), decl.get('value_path', '$'))
        return {'type': 'array', 'items': schema} if 'foreach' in decl else schema
    if kind == 'const':
        return {'type': 'array'} if isinstance(value, list) else {}
    return {}


def project_bundle(bundle, arguments, observations, context=None, task_values=None):
    """Project unapproved facts using exact read arguments and latest observations.

    Caller validates/installs the bundle first. Observations and context must be
    host-owned records, never records supplied by generated model output.
    A latest failed/invalid observation does not fall back to an older value.
    """
    context, task_values = dict(context or {}), dict(task_values or {})
    _require(set(task_values) <= set(bundle.get('task_inputs', {})), 'undeclared task input values')
    fields, evidence, missing, reads, findings = {}, [], [], {}, []
    for name, declaration in bundle.get('task_inputs', {}).items():
        if name not in task_values and 'default' not in declaration:
            missing.append(name)
            continue
        value = task_values[name] if name in task_values else declaration['default']
        _check_value(value, declaration, name)
        fields[name] = copy.deepcopy(value)
    witnesses = bundle.get('witnesses', {})
    def evaluate(expr, item=None):
        kind, value = next(iter(expr.items()))
        if kind == 'argument':
            return arguments[value]
        if kind == 'witness':
            return fields[value]
        if kind == 'context':
            if context.get(value) is None:
                raise KeyError(value)
            return context[value]
        if kind == 'item':
            return _observed_value(item, value)
        return copy.deepcopy(value)
    for atom in _witness_order(witnesses):
        declaration = witnesses[atom]
        if 'context' in declaration:
            value = context.get(declaration['context'])
            if value is None:
                missing.append(atom)
            else:
                fields[atom] = copy.deepcopy(value)
                evidence.append('host-context:' + declaration['context'])
            continue
        if 'foreach' in declaration:
            # Each occurrence keeps its position; equal queries share a read,
            # not a collection element. Never publish a partially observed array.
            try:
                items = evaluate(declaration['foreach'])
            except KeyError:
                missing.append(atom)
                continue
            try:
                _require(isinstance(items, list), 'foreach source must be an array')
                calls = [{k: evaluate(v, item) for k, v in declaration['arguments'].items()} for item in items]
            except (ValueError, TypeError, IndexError, KeyError) as error:
                missing.append(atom)
                findings.append(json.dumps(dict(issue='collection_mapping_failed', witness=atom, error_type=type(error).__name__)))
                continue
            values, ids, complete = [], [], True
            for read_args in calls:
                # Reuse the scalar projection's exact-match/latest/error rules.
                scalar = {'witnesses': {atom: {k: v for k, v in declaration.items() if k != 'foreach'}}, 'task_inputs': {}}
                scalar['witnesses'][atom]['arguments'] = {k: {'const': v} for k, v in read_args.items()}
                part = project_bundle(scalar, {}, observations, context=context)
                if atom in part.fields:
                    values.append(part.fields[atom])
                    ids.extend(part.evidence_ids)
                else:
                    complete = False
                findings.extend(part.findings)
                for request in part.read_requests:
                    key = canonical([request['tool'], request['arguments']])
                    merged = reads.setdefault(key, copy.deepcopy(request))
                    merged['witnesses'] = list(dict.fromkeys(merged['witnesses'] + list(request['witnesses'])))
            if complete:
                fields[atom] = values
                evidence.extend(ids)
            else:
                missing.append(atom)
            continue
        try:
            read_args = {key: evaluate(expr) for key, expr in declaration['arguments'].items()}
        except KeyError:
            missing.append(atom)
            continue
        matching = [(i, row) for i, row in enumerate(observations)
                    if row.get('tool') == declaration['tool']
                    and canonical(row.get('arguments')) == canonical(read_args)]
        latest = max(matching, key=lambda pair: (pair[1].get('sequence', pair[0]), pair[0]))[1] if matching else None
        observed = (latest is not None and latest.get('valid', True) is True
                    and not latest.get('error') and isinstance(latest.get('evidence_id'), str)
                    and bool(latest['evidence_id']) and 'result' in latest)
        projected = False
        if observed:
            try:
                value = _observed_value(latest['result'], declaration['value_path'])
                fields[atom] = copy.deepcopy(value)
                evidence.append(latest['evidence_id'])
                projected = True
            except (ValueError, KeyError, IndexError, TypeError) as error:
                findings.append(_projection_finding(atom, declaration, latest['result'], error))
        if not projected:
            missing.append(atom)
            key = canonical([declaration['tool'], read_args])
            request = reads.setdefault(key, dict(tool=declaration['tool'], arguments=copy.deepcopy(read_args), witnesses=[]))
            request['witnesses'].append(atom)
    return Projection(fields, tuple(dict.fromkeys(evidence)), tuple(sorted(set(missing))),
                      tuple(reads.values()), tuple(findings))
