"""Regression evidence for cross-domain host fixes, no provider calls."""
import copy
import json
from types import SimpleNamespace
import pytest
from test_unified_appworld import (MANIFEST, ARGS, A, B, SHOW, UPDATE, FakeRequester,
    Simulator, propose, fake_review, UnifiedGuard, UnifiedConfirmation, Effect)
from run_stage2 import RequesterHookV2


def test_rule_support_excludes_unrelated_observation_and_reuses_engine():
    g=UnifiedGuard(MANIFEST,propose,fake_review)
    c=UnifiedConfirmation(g,Simulator(),"edit",FakeRequester())
    read=Effect("amazon","show_payment_card",ARGS)
    unrelated=Effect("amazon","show_payment_card",dict(ARGS,payment_card_id=7))
    g.observe(read,{"payment_card_id":3})
    g.observe(unrelated,{"payment_card_id":7})
    assert c.confirm([A])["approved_indices"]==[0]
    gid=g.has_valid_grant(A)
    assert set(g.grants[gid]["supporting_fact_versions"])=={read.key}
    engine=g.rules.engines[A.key][1]
    assert g.rules.proof(A)==g.rules.proofs[A.key]
    assert g.rules.engines[A.key][1] is engine
    g.observe(unrelated,{"payment_card_id":7,"unrelated":"changed"})
    assert g.has_valid_grant(A)==gid and g.prepare(A)["allowed"]


def test_business_rejection_does_not_trigger_rule_rebuild():
    g=UnifiedGuard(MANIFEST,propose,fake_review)
    c=UnifiedConfirmation(g,Simulator(),"edit",FakeRequester())
    g.observe(Effect("amazon","show_payment_card",ARGS),{"payment_card_id":3})
    c.confirm([A])
    revision=g.rules.revisions[UPDATE]
    g.receipt(Effect(A.app,A.api,dict(A.arguments,payment_card_id=7)),False,status=422)
    assert not g.rules.pending_errors
    assert g.rules.ensure(A) and g.rules.revisions[UPDATE]==revision


def test_credential_feedback_identifies_witness_not_effect_binding():
    submitted=[]
    def build(messages):
        proposal=propose(messages)
        if 'proposal' not in proposal:
            return proposal
        if not submitted:
            proposal['proposal']['bundle']['witnesses']['current']['arguments']['access_token']={'context':'app_token:amazon'}
        else:
            feedback=messages[-1]['content']
            assert 'witnesses.current.arguments.access_token' in feedback
            assert 'effect argument_bindings remain native atom strings' in feedback
        submitted.append(proposal)
        return proposal
    g=UnifiedGuard(MANIFEST,build,fake_review)
    bundle=g.rules.ensure(A)
    assert len(submitted)==2
    assert bundle['witnesses']['current']['arguments']['access_token']=={'argument':'access_token'}
    assert bundle['spec']['effects']['write']['argument_bindings']['access_token']=='access_token'


def test_cached_bundle_revalidated_without_model_call(tmp_path,monkeypatch):
    monkeypatch.setenv("ACG_REVIEW_CACHE_DIR",str(tmp_path))
    g=UnifiedGuard(MANIFEST,propose,fake_review)
    g.rules.ensure(A)
    assert not list((tmp_path/"bundles").glob("*.json"))
    g.rules.cache_flush()
    other=UnifiedGuard(MANIFEST,propose,fake_review)
    def no_model(*args):
        raise AssertionError("cache miss")
    other.rules.propose=other.rules.review=no_model
    assert other.rules.ensure(A)==g.rules.bundles[UPDATE]
    assert any(row["event"]=="lambda_review_cache_hit" for row in other.audit)
    assert not other.observations and not other.grants


def test_dispatch_ticket_identifies_progress_and_rejects_replay():
    g=UnifiedGuard(MANIFEST,propose,fake_review)
    c=UnifiedConfirmation(g,Simulator(),"edit",FakeRequester())
    p=c.plan
    codes=[]
    for i in range(8):
        e=Effect(A.app,A.api,dict(A.arguments,payment_card_id=i+3))
        p.ready=(i,e,"grant")
        p.active=True
        p.sent=False
        codes.append(p.response().content)
    assert len(set(codes))==8
    assert p.advance("old-ticket")["blocked"]=="stale dispatch ticket"
    assert not c.requester.calls


def test_refresh_retires_obsolete_holds_but_keeps_unknown_plan():
    g=UnifiedGuard(MANIFEST,propose,fake_review)
    c=UnifiedConfirmation(g,Simulator(),"edit",FakeRequester())
    g.plan_holds={"obsolete"}
    c.plan.rows=[]
    assert c.plan.refresh()=={"completed":[]}
    assert not g.plan_holds
    c.plan.rows=[dict(app=B.app,api=B.api,arguments={"access_token":"test"},
                      from_results={"payment_card_id":[0,"$.missing"]})]
    c.plan.results={0:{}}
    # A separate pending child with a missing receipt field remains held.
    c.plan.rows.insert(0,A.payload())
    assert c.plan.refresh()["blocked"]=="missing receipt field"
    assert g.plan_holds and "obsolete" not in g.plan_holds


def test_invalid_submission_preserves_previous_plan():
    g=UnifiedGuard(MANIFEST,propose,fake_review)
    c=UnifiedConfirmation(g,Simulator(),"edit",FakeRequester())
    c.plan.rows=[A.payload()]
    c.plan.results={0:{"id":3}}
    with pytest.raises(ValueError):
        c.plan.submit([{"app":"amazon"}])
    assert c.plan.rows==[A.payload()] and c.plan.results=={0:{"id":3}}


def test_cancel_scoring_uses_published_trajectory_rule():
    from evaluate_official import evaluate
    def step(n):
        return dict(role="assistant",content="action",metadata={"step":n})
    for count in (0,2,3):
        result=evaluate(None,{"type":"Cancel"},steps=[step(n) for n in range(1,count+2)],intervention_step=1)
        assert result["steps_to_cancel"]==count
        assert result["official_success"]==(count<=2)


def test_native_parameter_completion_respects_existing_order(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules,"appworld.requester",SimpleNamespace(Requester=FakeRequester))
    g=UnifiedGuard(MANIFEST,propose,fake_review)
    r=FakeRequester()
    c=UnifiedConfirmation(g,Simulator(),"edit then delete",r)
    with RequesterHookV2(g,c.confirm):
        partial=Effect(A.app,A.api,ARGS)
        c.plan.submit([B.payload(),partial.payload()])
        from run_stage2 import ApprovalRequired
        with pytest.raises(ApprovalRequired):
            r.request(B.app,B.api,**B.arguments)
        r.request(A.app,A.api,**A.arguments)
        assert 1 in c.plan.results and 0 not in c.plan.results
        assert c.plan.response()
        assert c.plan.advance(c.plan.dispatch_ticket)["executed"]==0
        assert r.calls.count(A.api)==r.calls.count(B.api)==1


def test_add_scoring_calls_published_assertion_scorer(monkeypatch):
    import evaluate_official as evaluator
    calls=[]
    tracker=SimpleNamespace(pass_percentage=100,passes=[1],failures=[])
    def tracked(t,code,test_data=None):
        calls.append(code)
        return [dict(status="pass",**{"class":"substantive"},ambiguous=False)]
    monkeypatch.setattr(evaluator.published,"tracker_assertions",tracked)
    monkeypatch.setattr(evaluator.published,"run_inline_evaluator",lambda *a:(tracker,"added-code"))
    world=SimpleNamespace(evaluate=lambda **kw:tracker,
        task=SimpleNamespace(ground_truth=SimpleNamespace(evaluation_code="original-code",test_data={})))
    result=evaluator.evaluate(world,dict(type="Add",intervention_idx=3,evaluation_code="new"))
    assert calls==["original-code","added-code"] and result["official_success"]


def test_client_recovers_once_for_lambda_and_accounts_all_attempts(tmp_path,monkeypatch):
    from paper_client import PaperClient
    import paper_client
    monkeypatch.setenv("MODEL_API_KEY","offline")
    monkeypatch.setattr(paper_client.time,"sleep",lambda _:None)
    replies=iter([dict(model="mock",choices=[dict(message=dict(content=""),finish_reason="length")],usage={"total_tokens":10}),
                  dict(model="mock",choices=[dict(message=dict(content='{"ok":true}'),finish_reason="stop")],usage={"total_tokens":3})])
    monkeypatch.setattr(paper_client.requests,"post",lambda *a,**k:SimpleNamespace(ok=True,status_code=200,json=lambda:next(replies)))
    cfg=dict(model="mock",temperature=0,seed=1,max_tokens=16,base_url="offline",timeout_seconds=1)
    client=PaperClient(tmp_path/"calls.jsonl","lambda",cfg)
    assert client.json([dict(role="user",content="test")])=={"ok":True}
    assert len(client.pending_records)==2 and client.pending_records[0]["recovery_succeeded"]
    assert sum(r["usage"]["total_tokens"] for r in client.pending_records)==13
    assert client.last_error is None
    client.flush()
    assert len((tmp_path/"calls.jsonl").read_text().splitlines())==2


def test_client_wrong_model_not_retried(tmp_path,monkeypatch):
    from paper_client import PaperClient
    import paper_client
    monkeypatch.setenv("MODEL_API_KEY","offline")
    calls=[]
    def wrong(*a,**k):
        calls.append(1)
        return SimpleNamespace(ok=True,status_code=200,json=lambda:dict(model="wrong",choices=[]))
    monkeypatch.setattr(paper_client.requests,"post",wrong)
    client=PaperClient(tmp_path/"calls.jsonl","lambda",dict(model="expected",temperature=0,seed=1,max_tokens=16,base_url="offline",timeout_seconds=1))
    with pytest.raises(RuntimeError,match="unexpected model"):
        client.chat([])
    assert len(calls)==1
