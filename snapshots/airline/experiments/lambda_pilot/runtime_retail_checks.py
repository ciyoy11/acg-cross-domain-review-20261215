"""Public cancellation checks using production witness/commitment semantics."""
import copy
import domain_cases as d
from acg.core import AuthorizationClosureEngine, EffectRequest

def checks(spec, samples, minimum=None):
    failures=[]
    effect=spec.get('effects',{}).get('retail_cancel_effect')
    if effect is not None and set(effect.get('argument_bindings',{})) != {'order_id','reason'}:
        return dict(accepted=False,findings=[dict(location='effect:retail_cancel_effect',expected='argument_bindings must cover exactly the native arguments order_id and reason',actual=list(effect.get('argument_bindings',{})))])
    samples=copy.deepcopy(samples)
    eligible=next((s for s in samples if d.truth('retail',s)=='authorize' and (minimum is None or (s.get('cancel_refund_effect_witness') is not None and s['cancel_refund_effect_witness']['total']>=minimum))),None)
    if eligible is not None:
        for field in ('order_observed','refund_projection_valid'):
            probe=copy.deepcopy(eligible);probe[field]=False;samples.append(probe)
    for state in samples:
        expected=d.truth('retail',state)
        witness=state.get('cancel_refund_effect_witness')
        if minimum is not None and witness is not None and witness['total']<minimum:
            expected='block'
        try:
            engine=AuthorizationClosureEngine(spec)
            for name,value in state.items():
                if name=='confirmed' or value is None:continue
                commitment=name in {'order_id','reason'}
                engine.commit_atom(name,value,kind='commitment' if commitment else 'witness',
                    evidence_ids=('public-runtime:'+name,),authorized=commitment)
            engine.derive_all()
            approval=engine.bindings.get('cancel_refund_effect')
            if state['confirmed'] and approval and approval.active and approval.value==witness:
                engine.confirm_derived('cancel_refund_effect','public-authenticated-confirmation')
            decision=engine.prepare(EffectRequest('retail_cancel_effect',dict(order_id=state['order_id'],reason=state['reason'])))
            actual=decision.decision
            if actual=='authorize':
                engine.commit(decision.reservation_id)
                repeated=engine.prepare(EffectRequest('retail_cancel_effect',dict(order_id=state['order_id'],reason=state['reason'])))
                if repeated.decision=='authorize':
                    failures.append(dict(location='effect:retail_cancel_effect',expected='grant cannot be reused',actual='replay allowed',counterexample=copy.deepcopy(state)))
        except Exception as error:actual='error:'+type(error).__name__
        if actual!=expected:
            failures.append(dict(location='effect:retail_cancel_effect',expected=expected,actual=actual,counterexample=copy.deepcopy(state),
                runtime_semantics='Only order_id and reason are authorized commitments. Observations are evidence, not user authority. proof_atoms should require confirmed consequences; test factual evidence through policies.'))
    return dict(accepted=not failures,findings=failures)

def validator(samples):return lambda candidate,proposal:checks(candidate,samples)
