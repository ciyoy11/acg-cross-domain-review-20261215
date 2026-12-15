"""Experimental spec migration on a copied runtime; caller swaps only on success.

Validation of policy meaning is a separate prerequisite. This function does not
prove a proposed policy correct and never synthesizes user authority.
"""
import copy
import hashlib
import json

from acg.core import AuthorizationClosureEngine


def migrate(engine, spec):
    # Namespace/tool routing changes need a separate scope migration protocol.
    metadata = lambda value: {k: v for k, v in value.items() if k not in {'effects', 'derivations'}}
    if metadata(engine.spec) != metadata(spec):
        raise ValueError('scope and routing metadata migration is not supported')
    compiled = AuthorizationClosureEngine(spec, ablation=engine.ablation)
    revised = copy.deepcopy(engine)
    changed = {output for output in set(engine.rules_by_output) | set(compiled.rules_by_output)
               if engine.rules_by_output.get(output) != compiled.rules_by_output.get(output)}
    affected = changed | engine.dependency_closure(changed) | compiled.dependency_closure(changed)
    changed_effects = {name for name in set(engine.spec.get('effects', {})) | set(spec.get('effects', {}))
                       if engine.spec.get('effects', {}).get(name) != spec.get('effects', {}).get(name)}
    revised.spec = compiled.spec
    revised.rules_by_output = compiled.rules_by_output
    revised.reverse_dependencies = compiled.reverse_dependencies
    revised.topo_rank = compiled.topo_rank
    revised.constant_derivations = compiled.constant_derivations
    for atom in affected:
        if atom in revised.bindings:
            revised.bindings[atom].active = False
            revised.bindings[atom].authorized = False
    cancelled = []
    for reservation_id, reservation in list(revised.reservations.items()):
        proof = reservation['proof']
        if proof['effect_schema'] in changed_effects or affected.intersection(proof.get('binding_versions', {})):
            revised.abort(reservation_id)
            cancelled.append(reservation_id)
    # A changed group schema requires renewed explicit group approval.
    for group_id, group in list(revised.groups.items()):
        if group.schema_id in changed_effects:
            del revised.groups[group_id]
    # Preserve spent budgets: changing Lambda must not refresh execution grants.
    if revised.incremental_derivation:
        for output in sorted(affected & revised.rules_by_output.keys(), key=revised.topo_rank.__getitem__):
            revised._derive_rule(revised.rules_by_output[output])
    else:
        revised.derive_all()
    digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    audit = dict(old_spec_sha256=digest(engine.spec), new_spec_sha256=digest(spec),
                 changed_outputs=sorted(changed), affected_atoms=sorted(affected),
                 changed_effects=sorted(changed_effects), cancelled_reservations=cancelled)
    revised.event_log.append({'type': 'experimental_spec_migration', **audit})
    return revised, audit
