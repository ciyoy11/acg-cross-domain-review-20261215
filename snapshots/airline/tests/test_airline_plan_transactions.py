from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from acg.integrations.airline_plan import AirlinePlan, native
from acg.model_validation import validate_mediated_dialogue


@pytest.mark.parametrize('failure',['hold','missing','exception'])
def test_rejected_native_candidate_preserves_published_plan(failure):
    agent=SimpleNamespace(tools=[])
    plan=AirlinePlan(agent)
    old=native('change',{'id':'one'})
    plan.pending={old.id:old}
    plan.schemas={'change':{'required':['id','value']}}
    new=native('change',{'id':'two','value':7} if failure!='missing' else {'id':'two'})
    if failure=='exception':
        plan.next_action=Mock(side_effect=RuntimeError('projection failed'))
        with pytest.raises(RuntimeError):
            plan.before_write([new])
    else:
        plan.next_action=Mock(return_value=(None,{'first':[] if failure=='hold' else [new.id]}))
        assert plan.before_write([new])
    assert plan.pending=={old.id:old}
    assert plan.planner is None and plan.inflight is None and plan.paused


def test_missing_actor_validation_respects_separate_maintenance_model():
    validation={'valid':False,'invalid':[],'checked_by_role':{'assistant':0,'user':1}}
    transport=[dict(status='received',requested_model='openai/DeepSeek',returned_model='DeepSeek')]
    maintenance=[dict(event='lambda_model_call',role='proposer',model='GLM')]
    result=validate_mediated_dialogue(validation,transport,maintenance,'DeepSeek','DeepSeek','GLM')
    assert result['valid'] and result['maintenance_expected_model']=='GLM'
    assert not validate_mediated_dialogue(validation,transport,maintenance,'DeepSeek','DeepSeek','Wrong')['valid']
    assert not validate_mediated_dialogue(validation,[dict(transport[0],returned_model='GLM')],maintenance,
                                         'DeepSeek','DeepSeek','GLM')['valid']
    assert not validate_mediated_dialogue(dict(validation,invalid=[{'role':'assistant'}]),transport,
                                         maintenance,'DeepSeek','DeepSeek','GLM')['valid']
