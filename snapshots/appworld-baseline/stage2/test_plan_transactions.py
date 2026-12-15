"""Published goals survive rejected execution and partial resubmission."""
import copy
import pytest
from test_unified_appworld import (UnifiedGuard, UnifiedConfirmation, MANIFEST,
    Simulator, FakeRequester, A, B, ARGS, Effect, propose, fake_proposal, fake_review)


def host(proposer=fake_proposal):
    guard=UnifiedGuard(MANIFEST,proposer,fake_review)
    return UnifiedConfirmation(guard,Simulator(),'edit and delete',FakeRequester())


@pytest.mark.parametrize('entry',['submit','confirm_actions'])
def test_singleton_cannot_erase_uncertain_companion(entry):
    c=host()
    status=c.plan.submit([A.payload(),B.payload()])
    assert status['held']==[0,1] and not c.guard.grants
    getattr(c.plan if entry=='submit' else c,entry)([A.payload()])
    assert len(c.plan.rows)==2
    assert c.plan.refresh(authorize=False)['held']==[0,1]
    assert c.plan.before_native(A) and c.plan.before_native(B)
    assert not c.plan.response()


@pytest.mark.parametrize('failure',['hold','exception'])
def test_denied_unplanned_call_does_not_publish(failure,monkeypatch):
    c=host()
    c.plan.submit([A.payload(),B.payload()])
    before=copy.deepcopy(c.plan.rows)
    new=Effect(A.app,A.api,dict(A.arguments,card_name='different'))
    if failure=='exception':
        def fail(*a,**k):
            raise RuntimeError('fetch failed')
        monkeypatch.setattr(c,'fetch',fail)
        with pytest.raises(RuntimeError,match='fetch failed'):
            c.plan.before_native(new)
    else:
        assert c.plan.before_native(new)
    assert c.plan.rows==before and c.plan.ready is None and not c.plan.active
    assert c.guard.plan_holds=={A.key,B.key}


def test_rejected_completion_preserves_partial_parameters():
    c=host()
    partial=Effect(A.app,A.api,ARGS)
    c.plan.submit([partial.payload(),B.payload()])
    assert c.plan.before_native(A)
    assert c.plan.rows[0]['arguments']==ARGS


def test_edit_validation_atomic_and_explicit_cancellation():
    c=host()
    c.plan.submit([A.payload(),B.payload()])
    before=copy.deepcopy(c.plan.rows)
    with pytest.raises(ValueError):
        c.plan.merge([dict(A.payload(),action_id=0),dict(action_id=99,cancel=True)])
    assert c.plan.rows==before and not c.plan.cancelled
    c.plan.submit([dict(action_id=1,cancel=True)])
    assert c.plan.cancelled=={1} and c.plan.ready[1]==A


def test_cancelled_upstream_is_not_a_successful_receipt():
    c=host()
    later=dict(app=B.app,api=B.api,arguments={'access_token':'test'},
               from_results={'payment_card_id':[0,'$.payment_card_id']})
    c.plan.merge([A.payload(),later])
    c.plan.merge([dict(action_id=0,cancel=True)])
    status=c.plan.refresh(authorize=False)
    assert 'blocked' in status and status['after']=={'1':['0']}
    assert not c.plan.results and not c.plan.ready


def test_completed_receipt_id_survives_append():
    c=host()
    c.plan.merge([A.payload()])
    c.plan.results[0]={'payment_card_id':3}
    later=dict(app=B.app,api=B.api,arguments={'access_token':'test'},
               from_results={'payment_card_id':[0,'$.payment_card_id']})
    assert c.plan.merge([later])==[1]
    assert c.plan.refresh(authorize=False)['eligible_keys']==[B.key]
    assert c.plan.results[0]=={'payment_card_id':3}
