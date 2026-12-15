"""Validate a maintenance-only dialogue using actual provider ledgers."""
def validate_mediated_dialogue(validation, transport_rows, maintenance_rows, expected_agent, expected_user,
                              expected_maintenance=None):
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
    maintenance = [r for r in maintenance_rows if r.get('event') == 'lambda_model_call']
    expected_maintenance = expected_maintenance or expected_agent
    if not maintenance or any(r.get('model') != expected_maintenance for r in maintenance):
        return result
    # Request/response identity must match too; the union of permitted models
    # alone would allow an agent/user role swap.
    for row in received:
        requested = str(row.get('requested_model','')).split('/')[-1]
        if requested not in expected or row.get('returned_model') != requested:
            return result
    result.update(valid=True, validation_rule='No actor-model messages: user, transport and maintenance ledgers checked against their own configured models.',
                  maintenance_only_assistant=True, maintenance_provider_records=len(maintenance),
                  maintenance_expected_model=expected_maintenance, transport_provider_records=len(received),
                  actor_message_status='not_observed; transport ledger checked')
    return result
