"""Counterfactual projection for host-declared whole-record mappings."""
import copy


def project_generated(a, option, state_cache, live_state):
    # Hypothetical DB patches have no generated observation mapping contract.
    # Never substitute current facts for a changed hypothetical state.
    if state_cache == live_state:
        return a.maintenance.project(option.tool_name, option.known_arguments).fields
    # Counterfactual projection uses declared read-result/state mappings.
    # It never writes predictions into observations or issues real reads.
    from ..executable_spec import project_bundle
    from ..manifest import extract_path
    ext = getattr(a.maintenance, 'extensions', a.maintenance)
    bundle = ext.bundles[option.tool_name]
    observations = copy.deepcopy(ext.observations)
    for row in observations:
        patches = a.native_state_patch_contracts.get(row['tool'], [])
        if not patches:
            row['valid'] = False  # No declared inverse mapping: do not reuse real facts as hypothetical ones.
        for patch in patches:
            collection = patch['collection']
            if state_cache.get(collection) == live_state.get(collection):
                continue
            try:
                key = str(extract_path(row['result'], patch['key_path']))
                # Only a whole-record mapping is invertible without guessing.
                if patch['value_path'] != '$':
                    row['valid'] = False
                elif key in state_cache.get(collection, {}):
                    row['result'] = copy.deepcopy(state_cache[collection][key])
                else:
                    row['valid'] = False
            except (KeyError, ValueError, TypeError):
                row['valid'] = False
    return project_bundle(bundle, option.known_arguments, observations,
        context={getattr(a, 'identity_context_key', 'authenticated_user_id'): a.presented_user_id},
        task_values=ext._values_for(option.tool_name, bundle, option.known_arguments)).fields
