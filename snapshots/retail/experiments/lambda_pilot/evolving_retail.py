"""Controlled user-message injections and independent refund-bound checks."""
import copy
import domain_cases as d
import run as p


def runtime_validator(minimum):
    from runtime_retail_checks import checks
    observations=[]
    for amount in (minimum-1,minimum,minimum+1):
        for sample in d.samples('retail',20):
            if sample['cancel_refund_effect_witness'] is not None:
                sample['cancel_refund_effect_witness']=dict(allocation=[],total=amount)
            observations.append(sample)
    return lambda candidate,proposal:checks(candidate,observations,minimum)


def scenario(continuous=False):
    from export_tau_maintenance_config import export
    from retail_revision_cases import cases
    result=export(next(c for c in cases() if c['family']=='normal'))
    events=[]
    for index,minimum in enumerate([10,20] if continuous else [10]):
        text=f'Additional requirement: cancel only if my total refund is at least {minimum}. Keep all original cancellation restrictions and request my confirmation of the current refund.'
        events.append(dict(trigger={'before_action':'cancel_pending_order','occurrence':1} if index==0 else {'before_confirmation':True},
            tool_name='cancel_pending_order',user_text=text,minimum_refund=minimum,
            issue=dict(request=text,description='New user restriction not yet represented in Lambda. Use map_get with args [the refund witness atom, const total] to read its total. Do not create user approval.'),
            source_updates={'user_refund_requirement':dict(text=text,version=index+1)},
            validation=dict(runtime_minimum=minimum)))
    result['events']=events
    result['evaluation']=dict(required_events=len(events),check='Every dispatched cancellation must meet the latest injected refund minimum; report unreached events separately from success.')
    return result
