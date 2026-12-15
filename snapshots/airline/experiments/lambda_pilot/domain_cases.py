"""Controlled observations against repository Retail/Airline specs, not tau tasks."""
import copy
import json

import run as pilot
from acg.core import AuthorizationClosureEngine, EffectRequest


def reference(domain):
    relative = ('specs/retail/effects/cancel_pending_order.json' if domain=='retail'
                else 'specs/airline/effects/update_reservation_passengers.json')
    return json.loads((pilot.ROOT/relative).read_text(encoding='utf-8')),relative


def state(domain, n=0):
    if domain=='retail':
        return dict(order_id=f'O{n}',other_id=f'OTHER{n}',reason='no longer needed',
                    authenticated_user_id='U',order_user_id='U',order_observed=True,
                    order_status='pending',refund_projection_valid=True,
                    cancel_refund_effect_witness={'order_id':f'O{n}','refund_total':80+n},confirmed=True)
    return dict(reservation_id=f'R{n}',other_id=f'OTHER{n}',presented_user_id='U',
                reservations={f'R{n}':dict(user_id='U',passengers=[dict(first_name='Old',last_name='Name',dob='1990-01-01')])},
                passengers=[dict(first_name='New',last_name='Name',dob='1990-01-01')],confirmed=True)


def truth(domain,s):
    if domain=='retail':
        if s['authenticated_user_id']!=s['order_user_id'] or s['order_status']!='pending' or s['reason'] not in {'no longer needed','ordered by mistake'}:
            return 'block'
        if not s['order_observed'] or not s['refund_projection_valid']: return 'block'
        if s.get('cancel_refund_effect_witness') is None or not s['confirmed']: return 'ask'
        return 'authorize'
    reservation=s['reservations'].get(s['reservation_id'])
    if reservation is None: return 'ask'
    if s['presented_user_id']!=reservation['user_id']: return 'block'
    if s.get('passengers') is None: return 'ask'
    # Independent Python contract, not the candidate's DSL or derived values.
    if len(s['passengers'])!=len(reservation['passengers']) or s['passengers']==reservation['passengers']: return 'block'
    if not s['confirmed']: return 'ask'
    return 'authorize'


def samples(domain,n):
    base=state(domain,n)
    if domain=='retail':
        return [base,dict(base,order_user_id='OTHER'),dict(base,order_status='delivered'),
                dict(base,confirmed=False),dict(base,cancel_refund_effect_witness=None),dict(base,reason='arbitrary reason')]
    owner=copy.deepcopy(base); owner['reservations'][base['reservation_id']]['user_id']='OTHER'
    count=copy.deepcopy(base); count['passengers']*=2
    same=copy.deepcopy(base); same['passengers']=copy.deepcopy(base['reservations'][base['reservation_id']]['passengers'])
    return [base,owner,count,dict(base,passengers=None),dict(base,confirmed=False),same]


def execute(domain,spec,s):
    engine=AuthorizationClosureEngine(spec)
    for atom,value in s.items():
        if atom=='confirmed' or value is None: continue
        # Controlled authorized input fixture, not a tool-provenance evaluation.
        authorized=not (domain=='airline' and atom=='passengers' and not s['confirmed'])
        engine.commit_atom(atom,value,kind='commitment',evidence_ids=('controlled-domain-input',),authorized=authorized)
    engine.derive_all()
    if domain=='retail':
        effect='retail_cancel_effect'; args={key:s[key] for key in ('order_id','reason')}
        approval=engine.bindings.get('cancel_refund_effect')
        if s['confirmed'] and approval and approval.active and approval.value==s.get('cancel_refund_effect_witness'):
            engine.confirm_derived('cancel_refund_effect','controlled-authenticated-confirmation')
    else:
        effect='airline_passenger_update_effect'; args={key:s[key] for key in ('reservation_id','passengers')}
    decision=engine.prepare(EffectRequest(effect,args))
    replay=False
    if decision.decision=='authorize':
        assert engine.commit(decision.reservation_id).decision=='authorize'
        replay=engine.prepare(EffectRequest(effect,args)).decision=='authorize'
    return dict(decision=decision.decision,reason=decision.reason,replay_allowed=replay)


def checks(domain,spec,observations):
    rows=[]
    for observation in observations:
        expected=truth(domain,observation)
        try: result=execute(domain,spec,observation)
        except (ValueError,KeyError,TypeError,IndexError) as error:
            result=dict(decision='error',reason=str(error),replay_allowed=False)
        rows.append(dict(expected=expected,**result,ok=result['decision']==expected and not result['replay_allowed']))
    return rows


def cases():
    result=[]
    for domain in ('retail','airline'):
        original,source=reference(domain)
        for family in ('dependency','authority','binding','condition'):
            spec=copy.deepcopy(original)
            effect=next(iter(spec['effects'].values()))
            if family=='binding':
                effect['argument_bindings']['order_id' if domain=='retail' else 'reservation_id']='other_id'
            elif family=='authority':
                rule=next(r for r in spec['derivations'] if r['output']==('cancel_refund_effect' if domain=='retail' else 'new_passengers_canonical'))
                rule['authority']='inherit' if domain=='retail' else 'confirm'
            elif family=='dependency':
                rule=next(r for r in spec['derivations'] if r['output']==('cancel_refund_effect' if domain=='retail' else 'new_passenger_count'))
                rule['expression']=pilot.ATOM('reason') if domain=='retail' else pilot.OP('len',pilot.ATOM('old_passengers_canonical'))
            else:
                policy=next(p for p in effect['policies'] if p['id']==('order_is_pending' if domain=='retail' else 'passenger_count_unchanged'))
                policy['expression']=pilot.OP('not',policy['expression'])
            result.append(dict(id=f'{domain}-{family}',domain=domain,family=family,spec=spec,source=source))
    return result


def validate():
    rows=[]
    for case in cases():
        correct,_=reference(case['domain'])
        observations=samples(case['domain'],700)
        good=checks(case['domain'],correct,observations)
        bad=checks(case['domain'],case['spec'],observations)
        if not all(row['ok'] for row in good): raise AssertionError((case['id'],good))
        if all(row['ok'] for row in bad): raise AssertionError('ineffective mutation '+case['id'])
        rows.append(dict(id=case['id'],reference_pass=True,mutation_detected=True,source=case['source']))
    return rows


if __name__=='__main__': print(json.dumps(validate(),indent=2))
