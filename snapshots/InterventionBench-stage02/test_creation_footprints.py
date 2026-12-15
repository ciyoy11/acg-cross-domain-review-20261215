"""Synthetic audited contracts; never claim actual Venmo has empty prerequisites."""
import copy
import world_lambda  # ensures experiments/lambda_pilot is on sys.path
from acg.dependency_planner import FullRecomputeDependencyPlanner
from test_unified_appworld import MANIFEST, UnifiedGuard, fake_proposal, fake_review, Effect
from domain_lambda import bundle_entries

def proposal_with_footprint(reads):
    def propose(messages):
        result=fake_proposal(messages)
        if 'proposal' in result:
            p=result['proposal']; b=p['bundle']
            path=MANIFEST[b['tool_name']]['path']
            b['dependency_footprint']={'reads':([path] if reads else []),'writes':[path],'complete':True}
            p['source_links']={k:p['evidence'] for k in bundle_entries(b)}
        return result
    return propose

def actions():
    return [Effect('venmo','create_transaction',{'access_token':'test','receiver_email':str(i)+'@example.com','amount':1,'note':'test'}) for i in range(7)]

def _full_report(guard):
    return FullRecomputeDependencyPlanner(
        {'tools': guard.rules.bundles},
        guard.rules.projected,
        {n: b['spec'] for n, b in guard.rules.bundles.items()},
    ).set_state(guard.rules.current, list(guard.rules.planner.obligations.values()))

def test_unknown_creation_keeps_all_holds():
    g=UnifiedGuard(MANIFEST,fake_proposal,fake_review); es=actions()
    g.rules.ensure(es[0]); report=g.rules.order(es)
    full=_full_report(g)
    assert len(report.uncertainty_holds)==7
    assert len(g.rules.planner.obligations)==7
    assert report.uncertainty_holds==full.uncertainty_holds
    assert report.ordering_unblocked_frontier==full.ordering_unblocked_frontier

def test_audited_no_read_creation_not_confused_with_collection_reads():
    g=UnifiedGuard(MANIFEST,proposal_with_footprint(False),fake_review); es=actions()
    g.rules.ensure(es[0]); report=g.rules.order(es)
    full=_full_report(g)
    assert not report.uncertainty_holds
    assert len(report.ordering_unblocked_frontier)==7
    assert report.ordering_unblocked_frontier==full.ordering_unblocked_frontier
    assert not g.grants  # ordering is not permission to write

def test_shared_state_without_transition_still_held():
    g=UnifiedGuard(MANIFEST,proposal_with_footprint(True),fake_review); es=actions()
    g.rules.ensure(es[0]); report=g.rules.order(es)
    full=_full_report(g)
    assert len(report.uncertainty_holds)==7
    assert report.uncertainty_holds==full.uncertainty_holds
    assert report.ordering_unblocked_frontier==full.ordering_unblocked_frontier

def test_strict_unknown_effects_full_equals_incremental_on_distinct_item_ids():
    g=UnifiedGuard(MANIFEST,fake_proposal,fake_review)
    es=[Effect('phone','delete_text_message',{'access_token':'test','text_message_id':i}) for i in range(1,11)]
    g.rules.ensure(es[0])
    inc=g.rules.order(es)
    full=_full_report(g)
    assert len(inc.uncertainty_holds)==10
    assert inc.ordering_unblocked_frontier==()
    assert inc.uncertainty_holds==full.uncertainty_holds
    assert inc.ordering_unblocked_frontier==full.ordering_unblocked_frontier

def test_audited_entity_scoped_footprint_unblocks_distinct_item_ids():
    g=UnifiedGuard(MANIFEST,proposal_with_footprint(True),fake_review)
    es=[Effect('phone','delete_text_message',{'access_token':'test','text_message_id':i}) for i in range(1,11)]
    g.rules.ensure(es[0])
    inc=g.rules.order(es)
    full=_full_report(g)
    assert not inc.uncertainty_holds
    assert len(inc.ordering_unblocked_frontier)==10
    assert inc.uncertainty_holds==full.uncertainty_holds
    assert inc.ordering_unblocked_frontier==full.ordering_unblocked_frontier

def test_audited_entity_scoped_footprint_holds_same_item_or_collection_read():
    g=UnifiedGuard(MANIFEST,proposal_with_footprint(True),fake_review)
    e1=Effect('phone','delete_text_message',{'access_token':'test','text_message_id':101})
    e2=Effect('phone','delete_text_message',{'access_token':'test','text_message_id':102})
    # Add a collection-level read observation that e2 depends on via footprint
    g.rules.ensure(e1)
    # Two distinct actions on same ID (e.g. different optional/extra args or update vs delete)
    e1_upd=Effect('phone','update_alarm',{'access_token':'test','alarm_id':7,'repeat_days':['monday']})
    e1_del=Effect('phone','delete_alarm',{'access_token':'test','alarm_id':7})
    g.rules.ensure(e1_upd); g.rules.ensure(e1_del)
    inc=g.rules.order([e1_upd,e1_del])
    full=_full_report(g)
    assert len(inc.uncertainty_holds)==2
    assert inc.ordering_unblocked_frontier==()
    assert inc.uncertainty_holds==full.uncertainty_holds
    assert inc.ordering_unblocked_frontier==full.ordering_unblocked_frontier

def test_missing_footprint_source_rejected():
    def propose(messages):
        r=proposal_with_footprint(False)(messages)
        if 'proposal' in r:
            p=r['proposal'];p['source_links'].pop('footprint:'+p['bundle']['tool_name'])
        return r
    import pytest
    g=UnifiedGuard(MANIFEST,propose,fake_review)
    with pytest.raises(ValueError):g.rules.ensure(actions()[0])
