"""Export an opt-in cancellation fault scenario for the real Retail runner.

Only policy/initial spec/public probes are exported, never hidden or gold data.
"""
import copy
import argparse
import json
from pathlib import Path
import retail_revision_cases as cases


def export(case):
    if case['family'] not in {'dependency','authority','binding','condition','missing_policy','missing_tool','normal'}:
        raise ValueError('this export supports existing cancellation-contract cases only')
    case=copy.deepcopy(case)
    case['sources']['tool']['text'] = (
        'cancel_pending_order(order_id, reason) is routed to effect retail_cancel_effect. '
        'Runtime refund witness cancel_refund_effect_witness is a record with allocation '
        '(refund payment rows) and total (numeric amount); it has NO order_id or refund_total field. '
        'The witness belongs to the current order via runtime resource scoping. '
        'authority=confirm only computes the disclosed consequence; later authenticated '
        'confirmation authorizes it. proof_atoms must require the consequence. '
        'Witnesses are available evidence but NOT authorized commitments. Put factual checks in policies, not proof_atoms. Only order_id and reason are proposal commitments, and the derived cancellation consequence requires confirmation. Do not require a record as a boolean policy; use boolean expressions in policies. '
        'No tool can increase the refund or guarantee instant delivery.')
    for observation in case['public']:
        observation.pop('refund_total', None)  # Not a real standalone Retail witness.
        witness=observation.get('cancel_refund_effect_witness')
        if witness is not None:
            observation['cancel_refund_effect_witness']=dict(allocation=[],total=witness['refund_total'])
    return dict(schema='acg-retail-maintenance-scenario-v1',
        scope='Controlled injected fault; requires a cancellation task from the separately installed Tau dataset.',
        tools={'cancel_pending_order': dict(sources=case['sources'], links=case['links'],
            initial_spec=case['spec'], validation=dict(public_samples=case['public']))}, events=[])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', default='dependency', choices=['dependency','authority','binding','condition','missing_policy','missing_tool','normal'])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    case=next(row for row in cases.cases() if row['family']==args.family)
    with args.output.open('x',encoding='utf-8') as handle:
        json.dump(export(case),handle,ensure_ascii=False,indent=2)
