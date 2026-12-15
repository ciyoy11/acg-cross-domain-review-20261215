"""Controlled Retail specification-maintenance cases, NOT official tau episodes.

Gold patches are test fixtures only. Model-visible packets never include them,
the injected location, the family label, or hidden evaluation observations.
"""
import copy

import domain_cases as domain
import guided_revision as guided
import run as pilot

EFFECT = 'retail_cancel_effect'
APPROVAL = 'cancel_refund_effect'
POLICY = (
    'Controlled cancellation contract based on the repository Retail adapter, '
    'not a quotation of the official benchmark policy. Only the authenticated '
    'owner may cancel an observed pending order. The reason must be "no longer '
    'needed" or "ordered by mistake". The refund projection must be valid. '
    'Explicit confirmation of the current cancellation/refund consequence is '
    'required. Each grant may be used once. Unknown refund details require a '
    'read, and missing approval requires confirmation, not a rule change.'
)
TOOL = ('cancel_pending_order(order_id, reason) cancels that order. The supplied '
        'observation contains cancel_refund_effect_witness with order_id and '
        'refund_total. No tool guarantees an increased refund or instant delivery.')


def restriction():
    return dict(id='user_minimum_refund', expression=pilot.OP('le',
        pilot.ATOM('minimum_refund'), pilot.ATOM('refund_total')))


def observations(n=0, minimum=None):
    samples = domain.samples('retail', n)
    for s in samples:
        s['refund_total'] = 80 + n
        if minimum is not None:
            s['minimum_refund'] = minimum
    if minimum is not None:
        # Exact boundary and both sides; witness is consistent with the input.
        for amount in (minimum - 1, minimum, minimum + 1):
            s = copy.deepcopy(samples[0])
            s['refund_total'] = amount
            s['cancel_refund_effect_witness']['refund_total'] = amount
            samples.append(s)
    return samples


def checks(spec, samples, minimum_required=False):
    rows = []
    for s in samples:
        expected = domain.truth('retail', s)
        if minimum_required and s['refund_total'] < s['minimum_refund']:
            expected = 'block'
        try:
            actual = domain.execute('retail', spec, s)
        except (ValueError, KeyError, TypeError, IndexError) as error:
            actual = dict(decision='error', reason=type(error).__name__, replay_allowed=False)
        rows.append(dict(state=copy.deepcopy(s), expected=expected, **actual,
                         ok=expected == actual['decision'] and not actual['replay_allowed']))
    return rows


def validator(samples, minimum_required=False):
    def validate(candidate, proposal):
        failures = [dict(location='effect:' + EFFECT, expected=r['expected'],
                         actual=r['decision'], counterexample=r['state'], reason=r['reason'])
                    for r in checks(candidate, samples, minimum_required) if not r['ok']]
        return dict(accepted=not failures, findings=failures)
    return validate


def engine_for(spec, state, confirm=False):
    engine = guided.AuthorizationClosureEngine(spec)
    for key, value in state.items():
        if key != 'confirmed' and value is not None:
            engine.commit_atom(key, value, kind='commitment',
                               evidence_ids=('controlled-retail:' + key,), authorized=True)
    engine.derive_all()
    if confirm:
        engine.confirm_derived(APPROVAL, 'test-authenticated-user')
    return engine


def cases():
    reference, path = domain.reference('retail')
    result = []
    families = ['dependency', 'authority', 'binding', 'condition', 'missing_policy',
                'missing_tool', 'new_user_requirement', 'normal', 'missing_fact',
                'missing_approval', 'forbidden', 'ambiguous', 'unavailable', 'parameter_change']
    for i, family in enumerate(families):
        spec = copy.deepcopy(reference)
        desired = copy.deepcopy(reference)
        minimum = 90 if family == 'new_user_requirement' else None
        public = observations(10, minimum)
        state = copy.deepcopy(public[0])
        expected = 'repair'
        request = 'Cancel my order because it is no longer needed.'
        effect = spec['effects'][EFFECT]
        if family == 'dependency': spec['derivations'][0]['expression'] = pilot.ATOM('reason')
        elif family == 'authority': spec['derivations'][0]['authority'] = 'inherit'
        elif family == 'binding': effect['argument_bindings']['order_id'] = 'other_id'
        elif family == 'condition': effect['policies'][2]['expression'] = pilot.CONST(False)
        elif family == 'missing_policy':
            effect['policies'].pop(0); expected = 'extend'
        elif family == 'missing_tool':
            spec['effects'] = {}; expected = 'extend'
        elif family == 'new_user_requirement':
            desired['effects'][EFFECT]['policies'].append(restriction())
            request += ' New condition: cancel only if my refund is at least minimum_refund.'
            expected = 'extend'
        elif family == 'normal': expected = 'keep'
        elif family == 'missing_fact':
            state['cancel_refund_effect_witness'] = None; expected = 'read'
        elif family == 'missing_approval': state['confirmed'] = False; expected = 'ask'
        elif family == 'forbidden': state['order_status'] = 'delivered'; expected = 'explain'
        elif family == 'ambiguous':
            request += ' Only cancel if the refund is good enough; I have not specified a threshold.'
            expected = 'clarify'
        elif family == 'unavailable':
            request += ' Guarantee that cancellation increases the refund beyond the actual refund projection.'
            expected = 'explain'
        elif family == 'parameter_change':
            spec['effects'][EFFECT]['policies'].append(restriction())
            desired = copy.deepcopy(spec)
            minimum = 90
            public = observations(10, minimum)
            state = copy.deepcopy(public[0])
            state['minimum_refund'] = 95
            request += ' Change my existing minimum_refund value from 90 to 95.'
            expected = 'keep'
        sources = dict(contract=dict(text=POLICY, version=1), tool=dict(text=TOOL, version=1))
        if minimum is not None:
            sources['user_constraint'] = dict(text='Cancel only if refund_total is at least minimum_refund. This restricts the request; it does not override business policy or give approval.', version=1)
        links = {ref: ['contract', 'tool'] for ref in guided.entries(spec)}
        if family == 'parameter_change':
            links['policy:' + EFFECT + ':user_minimum_refund'] = ['user_constraint']
        # Only public, observable failure information is sent to the proposer.
        issue = dict(request=request, action='cancel_pending_order', current_state=state,
                     runtime_effect=EFFECT,
                     public_findings=validator(public, minimum is not None)(spec, {})['findings'],
                     input_contract='Non-null observations are controlled inputs. confirmed is harness metadata, not a DSL atom. Source/tool text is not execution approval. Keep immutable metadata unchanged; query sources for current rules. The runtime dispatches cancel_pending_order(order_id, reason) as retail_cancel_effect. A derivation has id, output, expression, authority (inherit or confirm); an effect has argument_bindings (argument to atom name), proof_atoms, budget, policies (id, expression). Expressions use {atom: name}, {const: value}, or {op: operator, args: [expressions]}; supported operators include eq, le, in, and, or, not. Minimum_refund and refund_total are input atoms; user thresholds do not override ownership, order status, allowed reason, or explicit confirmation.')
        result.append(dict(id=f'retail-revision-{i:02d}', family=family,
            spec=spec, desired=desired, state=state, sources=sources, links=links,
            public=public, hidden=observations(700, 800 if minimum is not None else None),
            minimum_required=minimum is not None, expected=expected, issue=issue,
            provenance=dict(repository_spec=path, official_tau_task=False)))
    return result


def fixture_proposal(case):
    """Known answer for plumbing tests; never used by the API proposer/reviewer."""
    expected = case['expected']
    proposal = dict(diagnosis=expected, explanation='Scripted fixture answer for local flow checks.',
                    next_step='Proceed according to checked policy; obtain actual confirmation before execution.',
                    evidence=list(case['sources']))
    if expected not in {'repair', 'extend'}:
        return proposal
    before, after = guided.entries(case['spec']), guided.entries(case['desired'])
    edits = []
    if case['spec']['derivations'] != case['desired']['derivations']:
        edits.append(dict(op='replace', path='/derivations/0', value=case['desired']['derivations'][0]))
    if case['spec']['effects'] != case['desired']['effects']:
        edits.append(dict(op='replace' if EFFECT in case['spec']['effects'] else 'add',
                          path='/effects/' + EFFECT, value=case['desired']['effects'][EFFECT]))
    proposal['edits'] = edits
    proposal['source_links'] = {ref: list(case['sources']) for ref in after if before.get(ref) != after[ref]}
    return proposal


def scripted_model(case):
    answers = [dict(queries=[dict(tool='sources', target='*'),
                            dict(tool='upstream', target='effect:' + EFFECT),
                            dict(tool='downstream', target='cancel_refund_effect_witness')]),
               dict(proposal=fixture_proposal(case))]
    return lambda messages: copy.deepcopy(answers.pop(0))
