"""Regression checks for controlled experiment accounting and flat controls."""
import pytest
from run_controlled_mechanisms import setup, validity, FlatGuard, Effect


@pytest.mark.parametrize('mode', ['clear_all', 'full_scan', 'acg_incremental'])
def test_unchanged_observation_preserves_grants(mode):
    guard, reads, actions, _ = setup(mode)
    guard.observe(reads[0], {'value': 0})
    assert validity(guard, actions) == []


@pytest.mark.parametrize('mode', ['clear_all', 'full_scan', 'acg_incremental'])
def test_spent_and_explicitly_revoked_grants_are_not_reused(mode):
    guard, _, actions, ids = setup(mode)
    assert guard.commit(guard.prepare(actions[0]))
    assert not guard.prepare(actions[0])['allowed']
    guard.revoke([ids[1]], evidence_id='withdraw')
    assert not guard.prepare(actions[1])['allowed']
    assert guard.prepare(actions[2])['allowed']


@pytest.mark.parametrize('mode', ['clear_all', 'full_scan', 'acg_incremental'])
def test_fact_change_between_prepare_and_commit_blocks_execution(mode):
    guard, reads, actions, _ = setup(mode)
    ticket = guard.prepare(actions[0])
    guard.observe(reads[0], {'value': 'changed'})
    assert not guard.commit(ticket)


def test_flat_batch_is_one_approval_event():
    guard, _, _, ids = setup('full_scan')
    assert guard.sequence == 1
    assert len(ids) == 3
    assert len({guard.grants[g]['group'] for g in ids}) == 1


def test_invalid_dependency_declaration_does_not_partially_install():
    guard = FlatGuard({'test.write': {'category': 'write'}})
    actions = [Effect('test', 'write', {'id': 1}), Effect('test', 'write', {'id': 2})]
    with pytest.raises(ValueError):
        guard.approve(actions, evidence_id='batch', per_effect_support_keys=[[], ['missing']])
    assert not guard.grants
    assert guard.sequence == 0


@pytest.mark.parametrize('mode', ['full_scan', 'flat_indexed', 'incremental'])
def test_upstream_grant_revoke_cascades_and_normal_commit_preserves(mode):
    from maintenance_guard import MaintenanceGuard

    manifest = {'test.read': {'category': 'read'}, 'test.write': {'category': 'write'}}
    g = MaintenanceGuard(mode, manifest)
    r0 = Effect('test', 'read', {'id': 0})
    g.observe(r0, {'v': 1})
    a = Effect('test', 'write', {'id': 'a'})
    b = Effect('test', 'write', {'id': 'b'})
    c = Effect('test', 'write', {'id': 'c'})
    id_a = g.approve([a], evidence_id='u:1', per_effect_support_keys=[[r0.key]])[0]
    id_b = g.approve([b], evidence_id='u:2', per_effect_support_keys=[[]], per_effect_upstream_grants=[[id_a]])[0]
    g.approve([c], evidence_id='u:3', per_effect_support_keys=[[]], per_effect_upstream_grants=[[id_b]])

    # Revoking A between prepare(C) and commit(C) must block 2-hop downstream C
    ticket_c = g.prepare(c)
    assert ticket_c['allowed']
    g.revoke([id_a], evidence_id='u:withdraw')
    assert not g.prepare(b)['allowed']
    assert not g.commit(ticket_c)

    # Normal commit(A) must NOT revoke downstream B
    g2 = MaintenanceGuard(mode, manifest)
    g2.observe(r0, {'v': 1})
    id_a2 = g2.approve([a], evidence_id='u:1', per_effect_support_keys=[[r0.key]])[0]
    g2.approve([b], evidence_id='u:2', per_effect_support_keys=[[]], per_effect_upstream_grants=[[id_a2]])
    assert g2.commit(g2.prepare(a))
    assert not g2.prepare(a)['allowed']
    assert g2.commit(g2.prepare(b))


@pytest.mark.parametrize('mode', ['vanilla_fva', 'orig_acg', 'acg_graph'])
def test_provenance_slice_toggle_is_symmetric_across_guarded_modes(mode):
    from confirmation_v2 import ConfirmationV2
    from guard_v2 import GuardV2

    manifest = {'phone.search_contacts': {'category': 'read'}, 'venmo.add_friend': {'category': 'write'}}
    read = Effect('phone', 'search_contacts', {})
    write = Effect('venmo', 'add_friend', {'user_id': 10})
    for enabled in (False, True):
        g = GuardV2(mode, manifest, enable_provenance_slice=enabled)
        g.observe(read, [{'id': 10, 'first_name': 'Alice'}])
        payload = ConfirmationV2(g, None, 'Add Alice')._build_simulator_payload([write], 'confirm')
        assert ('action_entity_provenance' in payload) is enabled
        if enabled:
            assert len(payload['action_entity_provenance'][0]['linked_entities']) == 1
