from types import SimpleNamespace
import pytest
from test_unified_appworld import UnifiedGuard, MANIFEST, fake_proposal, fake_review, Effect
from test_creation_footprints import actions
from acg.dependency_planner import _entities_disjoint
from world_plan import WorldPlan

@pytest.mark.parametrize("read_path", ["/things", "/things/{other_id}", "/things/{id}/details"])
def test_collection_item_overlap(read_path):
    assert not _entities_disjoint({("/things/{id}", "1")}, {(read_path, "*")})

def test_proven_unrelated_resources_stay_independent():
    assert _entities_disjoint({("/things/{id}", "1")}, {("/things/{id}", "2")})
    assert _entities_disjoint({("/gmail/messages", "*")}, {("/venmo/transactions", "*")})

def test_declared_cross_endpoint_write_invalidates_observation():
    g=UnifiedGuard(MANIFEST, fake_proposal, fake_review)
    read=Effect("venmo","show_payment_card",{"access_token":"test","payment_card_id":7})
    write=actions()[0]
    g.observe(read,{"payment_card_id":7})
    path=MANIFEST["venmo.show_payment_card"]["path"]
    g.rules.ensure(write)
    g.rules.bundles["venmo.create_transaction"]["dependency_footprint"]={"reads":[],"writes":[path],"complete":True}
    g.receipt(write, True)
    assert read.key in g.dirty
    assert g.observations[read.key]["stale_after_write"]

@pytest.mark.parametrize("outcome", ["timeout", "rejected", "unconfirmed", "completed", "authorization_changed"])
def test_dispatch_always_closes_without_replaying_unknown_write(outcome):
    g=UnifiedGuard(MANIFEST,fake_proposal,fake_review)
    e=actions()[0]
    g.has_valid_grant=lambda effect: "changed" if outcome=="authorization_changed" else "grant"
    def request(*args,**kwargs):
        if outcome=="timeout": raise TimeoutError("lost response")
        if outcome=="rejected":
            g.receipt(e,False,status=400)
            raise ValueError("business refusal")
        if outcome=="completed":
            g.success.add(e.key); g.automated.add(e.key)
        return {"id":42}
    plan=WorldPlan(SimpleNamespace(guard=g,requester=SimpleNamespace(request=request)))
    plan.rows=[e.payload()];plan.ready=(0,e,"grant");plan.active=plan.sent=True
    if outcome in ("timeout","rejected"):
        with pytest.raises((TimeoutError,ValueError)):plan.advance()
    else:plan.advance()
    assert plan.ready is None and not plan.sent and g.advancing is None
    assert plan.rows == [e.payload()]
    assert (0 in plan.results) == (outcome=="completed")
    expected={"timeout":"outcome_unconfirmed","rejected":"rejected","unconfirmed":"outcome_unconfirmed","completed":"completed","authorization_changed":"not_dispatched"}
    assert plan.outcomes[0]==expected[outcome]
    if outcome in ("timeout","unconfirmed","rejected"):
        assert e.key in g.automated and not plan.active
