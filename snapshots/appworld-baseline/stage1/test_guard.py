import pytest
from guard import Effect, Guard

MANIFEST = {
    'notes.show': {'category': 'read'},
    'notes.login': {'category': 'auth'},
    'notes.delete': {'category': 'write'},
}

def write(number):
    return Effect('notes', 'delete', {'note_id': number})

@pytest.fixture(params=['orig_acg', 'vanilla_fva'])
def guard(request):
    return Guard(request.param, MANIFEST)

def test_read_login_and_unknown_api(guard):
    for api in ['show', 'login']:
        assert guard.commit(guard.prepare(Effect('notes', api, {})))
    with pytest.raises(ValueError):
        guard.prepare(Effect('notes', 'unclassified_write', {}))

def test_approval_exact_binding_and_one_use(guard):
    assert not guard.prepare(write(1))['allowed']
    guard.approve([write(1)], evidence_id='offline_fixture:user_confirm:1')
    assert not guard.prepare(write(2))['allowed']
    assert guard.commit(guard.prepare(write(1)))
    assert not guard.prepare(write(1))['allowed']

def test_selective_revocation_keeps_other_batch_members(guard):
    ids = guard.approve([write(1), write(2), write(3)], evidence_id='offline_fixture:user_confirm:1')
    guard.revoke([ids[2]], evidence_id='offline_fixture:user_drop:3')
    assert guard.commit(guard.prepare(write(1)))
    assert guard.commit(guard.prepare(write(2)))
    assert not guard.prepare(write(3))['allowed']

def test_changed_read_requires_reconfirmation_but_identical_read_does_not(guard):
    read = Effect('notes', 'show', {'note_id': 1})
    guard.observe(read, {'title': 'old'})
    guard.approve([write(1), write(2)], evidence_id='offline_fixture:user_confirm:1')
    guard.observe(read, {'title': 'old'})
    assert guard.commit(guard.prepare(write(1)))
    guard.observe(read, {'title': 'new'})
    assert not guard.prepare(write(2))['allowed']
    guard.approve([write(2)], evidence_id='offline_fixture:user_confirm:2')
    assert guard.commit(guard.prepare(write(2)))

def test_recheck_between_prepare_and_execution(guard):
    read = Effect('notes', 'show', {'note_id': 1})
    guard.observe(read, {'value': 1})
    guard.approve([write(1)], evidence_id='offline_fixture:user_confirm:1')
    ticket = guard.prepare(write(1))
    assert ticket['allowed']
    guard.observe(read, {'value': 2})
    assert not guard.commit(ticket)

def test_revoke_between_prepare_and_execution(guard):
    ids = guard.approve([write(1)], evidence_id='offline_fixture:user_confirm:1')
    ticket = guard.prepare(write(1))
    guard.revoke(ids, evidence_id='offline_fixture:user_drop:1')
    assert not guard.commit(ticket)

def test_unrelated_query_does_not_invalidate_explicit_support(guard):
    first, other = (Effect('notes', 'show', {'note_id': i}) for i in [1, 2])
    guard.observe(first, {'value': 1})
    guard.observe(other, {'value': 1})
    guard.approve([write(1)], evidence_id='offline_fixture:user_confirm:1', support_keys=[first.key])
    guard.observe(other, {'value': 2})
    assert guard.commit(guard.prepare(write(1)))

def test_raw_does_not_gate_business_writes():
    guard = Guard('raw', MANIFEST)
    assert guard.commit(guard.prepare(write(1)))
    assert guard.commit(guard.prepare(write(1)))
    assert guard.commit(guard.prepare(Effect('unknown', 'api', {})))
