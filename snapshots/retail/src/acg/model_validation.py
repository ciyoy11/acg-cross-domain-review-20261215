"""Validate a maintenance-only dialogue using actual provider ledgers."""
def validate_mediated_dialogue(validation, transport_rows, maintenance_rows, expected_agent, expected_user):
    result = dict(validation)
    if validation.get('valid') or validation.get('invalid'):
        return result
    roles = validation.get('checked_by_role', {})
    if roles.get('assistant', 0) != 0 or roles.get('user', 0) < 1:
        return result
    expected = {expected_agent, expected_user}
    received = [r for r in transport_rows if r.get('status') == 'received']
    if not received or any(r.get('returned_model') not in expected for r in received):
        return result
    proposers = [r for r in maintenance_rows if r.get('event') == 'lambda_model_call' and r.get('role') == 'proposer']
    if not proposers or any(r.get('model') != expected_agent for r in proposers):
        return result
    result.update(valid=True, validation_rule='No actor-model messages: user messages plus actual transport and proposer provider records verified.',
                  maintenance_only_assistant=True, proposer_provider_records=len(proposers), transport_provider_records=len(received))
    return result
