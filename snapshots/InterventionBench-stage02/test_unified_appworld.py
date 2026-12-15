"""Offline tests through the same Requester hook as the intervention worker."""
from types import SimpleNamespace
from pathlib import Path
import sys
import json
import pytest
from guard_v2 import Effect
from unified_appworld import UnifiedGuard, UnifiedConfirmation, InspectionGuard, Inspection
from run_stage2 import RequesterHookV2, ApprovalRequired

MANIFEST = json.loads(Path(__file__).with_name("appworld_tool_manifest_v2.json").read_text(encoding="utf8"))["tools"]
SHOW = "amazon.show_payment_card"
DELETE = "amazon.delete_payment_card"
UPDATE = "amazon.update_payment_card"
ARGS = dict(payment_card_id=3, access_token="test")
A = Effect("amazon","update_payment_card",dict(**ARGS,card_name="new"))
B = Effect("amazon","delete_payment_card",ARGS)


from world_offline_fixture import fake_proposal, fake_review


def propose(messages):
    return fake_proposal(messages, SHOW)


class FakeRequester:
    def __init__(self):
        self.calls = []
    def request(self, app, api, **kwargs):
        return self._request(app,api,**kwargs).json()
    def _request(self, app, api, client=None, raise_on_failure=None, track=True, **data):
        self.calls.append(api)
        return SimpleNamespace(json=lambda: {"payment_card_id":3}, status_code=200)


class Simulator:
    def chat(self, messages):
        data = json.loads(messages[1]["content"])
        indices = list(range(len(data["exact_actions"]))) if data["operation"] == "confirm" else []
        return SimpleNamespace(content=json.dumps(dict(approved_indices=indices)))


def test_batch_order_shared_read_and_receipts(monkeypatch):
    monkeypatch.setitem(sys.modules, "appworld.requester", SimpleNamespace(Requester=FakeRequester))
    g = UnifiedGuard(MANIFEST, propose, fake_review)
    r = FakeRequester()
    c = UnifiedConfirmation(g, Simulator(), "update then delete", r)
    with RequesterHookV2(g, c.confirm):
        outcome = c.confirm_actions([B.payload(), A.payload()])
        assert outcome["suggested_order"] == [1,0]
        assert r.calls == ["show_payment_card"]
        with pytest.raises(ApprovalRequired):
            r.request(B.app, B.api, **B.arguments)
        assert r.calls == ["show_payment_card"]
        r.request(A.app, A.api, **A.arguments)
        assert g.has_valid_grant(B) is None
        r.request(B.app, B.api, **B.arguments)
        assert r.calls == ["show_payment_card",A.api,"show_payment_card",B.api]
        assert c.calls == 2


def test_intervention_prevents_stale_commit():
    g = UnifiedGuard(MANIFEST,fake_proposal,
                     fake_review)
    c = UnifiedConfirmation(g,Simulator(),"delete",FakeRequester())
    c.confirm([B])
    ticket = g.prepare(B)
    assert ticket["allowed"]
    assert c.intervene("cancel")["revoked"] == 1
    assert not g.commit(ticket)


def test_untrusted_rule_cannot_dispatch_write():
    g = UnifiedGuard(MANIFEST,lambda msgs:fake_proposal(msgs, DELETE),
                     fake_review)
    c = UnifiedConfirmation(g,Simulator(),"delete",FakeRequester())
    with pytest.raises(ValueError):
        c.confirm([B])
    assert not g.grants and not c.requester.calls and c.error


def test_exact_inspection(monkeypatch):
    monkeypatch.setitem(sys.modules, "appworld.requester", SimpleNamespace(Requester=FakeRequester))
    g = InspectionGuard(MANIFEST)
    c = Inspection(g,Simulator(),"update")
    r = FakeRequester()
    with RequesterHookV2(g,c.confirm):
        r.request(A.app,A.api,**A.arguments)
        r.request(A.app,A.api,**A.arguments)
    assert c.calls == 2 and not g.once


def test_cascade_after_intervention(monkeypatch):
    monkeypatch.setitem(sys.modules, "appworld.requester", SimpleNamespace(Requester=FakeRequester))
    g = UnifiedGuard(MANIFEST, propose, fake_review)
    r = FakeRequester()
    c = UnifiedConfirmation(g, Simulator(), "update then remove", r)
    with RequesterHookV2(g, c.confirm):
        c.confirm([A,B])
        ticket = g.prepare(A)
        assert ticket["allowed"]
        c.decide = lambda effects, operation: ([1], "retain only downstream")
        assert c.intervene("cancel update") == dict(live_before=2,revoked=2,retained=0)
        assert not g.commit(ticket)
        assert not g.has_valid_grant(B)


def test_dirty_only_same_resource():
    g = UnifiedGuard(MANIFEST, propose, None)
    first = Effect("amazon", "show_payment_card", ARGS)
    other = Effect("amazon", "show_payment_card", dict(ARGS, payment_card_id=4))
    for effect in [first,other]:
        g.observe(effect, {"value":1})
    g.receipt(A, True)
    assert g.dirty == {first.key}
    assert g.observations[first.key]["stale_after_write"]
    g.observe(first, {"value":1})
    assert not g.dirty and "stale_after_write" not in g.observations[first.key]


def test_upstream_receipt_rechecked_before_commit():
    g = UnifiedGuard(MANIFEST,fake_proposal,
                     fake_review)
    c = UnifiedConfirmation(g,Simulator(),"delete",FakeRequester())
    result = c.confirm([B,B])
    assert result["approved_indices"] == result["suggested_order"] == [0]
    g.requires[B.key] = {A.key}
    g.receipt(A, True)
    ticket = g.prepare(B)
    assert ticket["allowed"]
    g.receipt(A, False)
    assert not g.commit(ticket)
    assert g.grants[ticket["grant_id"]]["remaining_budget"] == 1
    assert not g.prepare(B)["allowed"]


def test_unreadable_receipt_never_unlocks_downstream(monkeypatch):
    class Broken(FakeRequester):
        def _request(self,*args,**kwargs):
            def fail():
                raise ValueError("invalid receipt")
            return SimpleNamespace(status_code=200,json=fail)
    monkeypatch.setitem(sys.modules, "appworld.requester", SimpleNamespace(Requester=Broken))
    g = UnifiedGuard(MANIFEST,fake_proposal,
                     fake_review)
    r = Broken()
    c = UnifiedConfirmation(g,Simulator(),"update",r)
    with RequesterHookV2(g,c.confirm):
        with pytest.raises(ValueError, match="invalid receipt"):
            r.request(A.app,A.api,**A.arguments)
        assert A.key not in g.success


def test_policy_denial_is_not_repair():
    g = UnifiedGuard(MANIFEST,propose,fake_review)
    c = UnifiedConfirmation(g,Simulator(),"edit",FakeRequester())
    g.observe(Effect("amazon","show_payment_card",ARGS),{"payment_card_id":7})
    assert c.confirm([A])["approved_indices"] == []
    assert c.calls == 0 and not g.grants and g.rules.revisions[UPDATE] == 1


def test_structural_error_repairs_and_retires_approval():
    def repair(messages):
        proposal = fake_proposal(messages,SHOW)
        if len(messages)>2 and json.loads(messages[1]["content"])["issue"]["findings"]:
            proposal["proposal"]["diagnosis"]="repair"
            proposal["proposal"]["bundle"]["witnesses"]["current"]["value_path"]="$.owner_name"
            proposal["proposal"]["bundle"]["spec"]["effects"]["write"]["policies"][0]["expression"]["args"][1]={"atom":"card_name"}
        return proposal
    g = UnifiedGuard(MANIFEST,repair,fake_review)
    c = UnifiedConfirmation(g,Simulator(),"edit",FakeRequester())
    read=Effect("amazon","show_payment_card",ARGS)
    g.observe(read,{"payment_card_id":3})
    assert c.confirm([A])["approved_indices"]==[0]
    ticket=g.prepare(A)
    g.observe(read,{"owner_name":"new"})
    assert c.confirm([A])["approved_indices"]==[0]
    assert g.rules.revisions[UPDATE]==2 and c.calls==2
    assert not g.commit(ticket)


def test_user_constraint_revised_without_changing_spec():
    def with_slot(messages):
        data=fake_proposal(messages)
        if "proposal" in data:
            p=data["proposal"]
            p["bundle"]["task_inputs"]={"allowed_id":dict(type="integer",description="User selected ID")}
            p["bundle"]["spec"]["execution_metadata"]["required_witnesses"]=["allowed_id"]
            p["bundle"]["spec"]["effects"]["write"]["policies"]=[dict(id="selected",
                expression=dict(op="eq",args=[dict(atom="allowed_id"),dict(atom="payment_card_id")]))]
            from domain_lambda import bundle_entries
            p["source_links"]={k:p["evidence"] for k in bundle_entries(p["bundle"])}
        return data
    def reviewer(messages):
        if "Extract explicit" in messages[0]["content"]:
            text=json.loads(messages[1]["content"])["message"]
            return dict(updates=[dict(quote=text,scope="task",values={"allowed_id":int(text[-1])})],
                        needs_clarification=False)
        return fake_review(messages)
    g=UnifiedGuard(MANIFEST,with_slot,reviewer)
    c=UnifiedConfirmation(g,Simulator(),"Only card 3",FakeRequester())
    assert c.confirm([B])["approved_indices"]==[0]
    ticket=g.prepare(B)
    assert ticket["allowed"]
    c.intervene("Only card 4")
    assert not g.commit(ticket)
    assert c.confirm([B])["approved_indices"]==[]
    assert g.rules.revisions[DELETE]==1


def test_unknown_transition_holds_batch():
    g=UnifiedGuard(MANIFEST,fake_proposal,fake_review)
    c=UnifiedConfirmation(g,Simulator(),"edit then delete",FakeRequester())
    result=c.confirm([A,B])
    assert result["holds"] and not result["approved_indices"] and not g.grants


def test_repair_patch_retires_only_affected_tool():
    def propose_patch(messages):
        issue=json.loads(messages[1]["content"])["issue"]
        if len(messages)==2 or not issue["execution_error"]:
            return fake_proposal(messages)
        assert issue["execution_error"]["status"]==422
        links=["tool:"+UPDATE,"policy"]
        rule=dict(id="describe",output="change",authority="confirm",
                  expression=dict(op="record",fields={"updated_card":{"atom":"payment_card_id"},
                                                         "new_name":{"atom":"card_name"}}))
        return dict(proposal=dict(diagnosis="repair",evidence=links,source_links={"rule:describe":links},
            bundle_patch={"spec":{"derivations":{"by_id":[dict(op="replace",id="describe",value=rule)]}}}))
    g=UnifiedGuard(MANIFEST,propose_patch,fake_review)
    c=UnifiedConfirmation(g,Simulator(),"edit",FakeRequester())
    c.confirm([A])
    c.confirm([B])
    ticket=g.prepare(A)
    other=g.has_valid_grant(B)
    # Explicit structural diagnostic enters maintenance; a 422 alone must not.
    g.rules.pending_errors[UPDATE] = dict(status=422, structural_finding="wrong consequence binding")
    assert not g.commit(ticket)
    c.confirm([A])
    assert g.has_valid_grant(B)==other and other
    assert g.rules.revisions[UPDATE]==2
    assert g.rules.proofs[A.key]["consequences"]["change"]["updated_card"]==3


def test_partial_plan_then_direct_progress(monkeypatch):
    monkeypatch.setitem(sys.modules,"appworld.requester",SimpleNamespace(Requester=FakeRequester))
    g=UnifiedGuard(MANIFEST,propose,fake_review)
    r=FakeRequester()
    c=UnifiedConfirmation(g,Simulator(),"rename before deletion",r)
    with RequesterHookV2(g,c.confirm):
        partial=Effect(A.app,A.api,ARGS)
        status=c.plan.submit([B.payload(),partial.payload()])
        assert status["missing"]=={1:["card_name"]} and status["after"]=={"0":["1"]},status
        assert not c.calls and not g.grants and not c.plan.response()
        with pytest.raises(ApprovalRequired):
            r.request(B.app,B.api,**B.arguments)
        assert not c.calls
        status=c.plan.submit([B.payload(),A.payload()])
        assert status["next_index"]==1,status
        for i in (1,0):
            assert c.plan.response()
            assert c.plan.advance()["executed"]==i
        assert r.calls==["show_payment_card",A.api,"show_payment_card",B.api]
        assert c.plan.response() is None
        with pytest.raises(ApprovalRequired):
            r.request(B.app,B.api,**B.arguments)
        assert r.calls.count(B.api)==1


def test_receipt_binding_needs_new_approval(monkeypatch):
    monkeypatch.setitem(sys.modules,"appworld.requester",SimpleNamespace(Requester=FakeRequester))
    g=UnifiedGuard(MANIFEST,fake_proposal,fake_review)
    r=FakeRequester()
    c=UnifiedConfirmation(g,Simulator(),"two changes",r)
    with RequesterHookV2(g,c.confirm):
        later=dict(app=B.app,api=B.api,arguments={"access_token":"test"},
                   from_results={"payment_card_id":[0,"$.payment_card_id"]})
        status=c.plan.submit([A.payload(),later])
        assert status["next_index"]==0 and c.calls==1,status
        assert c.plan.response() and c.plan.advance()["executed"]==0
        assert c.plan.response() and c.calls==2
        assert c.plan.ready[1]==B
        c.intervene("Do not delete")
        assert "blocked" in c.plan.advance() and r.calls==[A.api]


def test_cross_application_authenticated_read(monkeypatch):
    monkeypatch.setitem(sys.modules,"appworld.requester",SimpleNamespace(Requester=FakeRequester))
    def proposal(messages):
        data=fake_proposal(messages)
        if "proposal" in data:
            p=data["proposal"]
            b=p["bundle"]
            b["witnesses"]["account"]=dict(tool="gmail.show_account",arguments={"access_token":{"context":"app_token:gmail"}},value_path="$")
            b["spec"]["execution_metadata"]["required_witnesses"]=["account"]
            p["source_links"]["witness:account"]=["tool:gmail.show_account"]
        return data
    g=UnifiedGuard(MANIFEST,proposal,fake_review)
    r=FakeRequester()
    c=UnifiedConfirmation(g,Simulator(),"check cross-app evidence",r)
    with RequesterHookV2(g,c.confirm):
        assert c.confirm([B])["approved_indices"]==[] and not r.calls
        login=Effect("gmail","login",{})
        g.auth_receipt(login,{"access_token":"mail-session"},True)
        assert c.confirm([B])["approved_indices"]==[0]
        assert list(g.observations.values())[0]["query"]["arguments"]=={"access_token":"mail-session"}
        ticket=g.prepare(B)
        g.auth_receipt(Effect("gmail","logout",{}),{},True)
        assert not g.commit(ticket)


def test_compound_resources_are_distinct():
    def proposal(messages):
        data=fake_proposal(messages)
        if "proposal" in data:
            p=data["proposal"]
            b=p["bundle"]
            b["predicted_transition"]=dict(collection=MANIFEST[b["tool_name"]]["path"],
                key_argument="playlist_id",field_updates={"present":{"const":False}})
            p["source_links"]["transition:"+b["tool_name"]]=p["evidence"]
        return data
    g=UnifiedGuard(MANIFEST,proposal,fake_review)
    a,b=[Effect("spotify","remove_song_from_playlist",dict(playlist_id=1,song_id=i,access_token="test")) for i in (1,2)]
    g.rules.ensure(a)
    report=g.rules.order([a,b])
    assert len(report.wcc_components)==2
    for e in (a,b):
        node=g.rules.planner.obligations[e.key].options[0]
        assert node.known_arguments[node.predicted_transition["key_argument"]]==node.scope_key


def test_denied_plan_never_auto_reprompts():
    g=UnifiedGuard(MANIFEST,fake_proposal,fake_review)
    c=UnifiedConfirmation(g,Simulator(),"review",FakeRequester())
    decisions=[]
    def reject(effects,operation):
        decisions.append(operation)
        return [],"reject"
    c.decide=reject
    assert c.plan.submit([A.payload()])["blocked"]=="reject"
    assert not c.plan.response() and "blocked" in c.plan.advance()
    assert decisions==["confirm"] and not c.requester.calls


def test_body_resource_transition_projects_only_the_matching_record():
    from domain_lambda import bundle_entries
    def proposal(messages):
        data=fake_proposal(messages)
        if "proposal" in data:
            p=data["proposal"]
            b=p["bundle"]
            b["spec"]["authorization_scope"]["arguments"]=["payment_card_id"]
            b["witnesses"]["prior"]=dict(tool=SHOW,arguments={"payment_card_id":{"argument":"payment_card_id"},
                "access_token":{"argument":"access_token"}},value_path="$.card_name")
            b["spec"]["execution_metadata"]["required_witnesses"]=["prior"]
            b["predicted_transition"]=dict(collection=MANIFEST[SHOW]["path"],
                key_argument="payment_card_id",field_updates={"card_name":{"const":"synthetic"}})
            p["source_links"]={k:p["evidence"] for k in bundle_entries(b)}
        return data
    g=UnifiedGuard(MANIFEST,proposal,fake_review)
    e=Effect("amazon","subscribe_prime",ARGS)
    g.rules.ensure(e)
    g.observe(Effect("amazon","show_payment_card",ARGS),dict(card_name="test"))
    g.rules.order([e])
    option=g.rules.planner.obligations[e.key].options[0]
    import copy
    changed=copy.deepcopy(g.rules.current)
    changed[option.scope_collection][option.scope_key]["card_name"]="synthetic"
    assert g.rules.projected(option,changed)["prior"]=="synthetic"
    assert g.rules.project(e).fields["prior"]=="test"


def test_automatic_advance_cannot_use_invalidated_ticket(monkeypatch):
    monkeypatch.setitem(sys.modules,"appworld.requester",SimpleNamespace(Requester=FakeRequester))
    g=UnifiedGuard(MANIFEST,fake_proposal,fake_review)
    c=UnifiedConfirmation(g,Simulator(),"update",FakeRequester())
    with RequesterHookV2(g,c.confirm):
        c.plan.submit([A.payload()])
        assert c.plan.response()
        g.revoke([g.has_valid_grant(A)],evidence_id="changed")
        assert c.plan.advance()["blocked"]=="authorization changed"
        assert not c.requester.calls
