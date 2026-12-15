import copy
import json
import unittest
from audit_domain_context import probe_context,replay_task_values,audit_episode
from domain_experiment import reference_bundle,op,atom,const


class ContextAuditTests(unittest.TestCase):
    def fixture(self):
        bundle=reference_bundle('cancel_pending_order')
        bundle['task_inputs']={'requested_reason':{'type':'string','description':'User request','default':''}}
        bundle['spec']['execution_metadata']['required_witnesses'].append('requested_reason')
        bundle['spec']['effects']['cancel_pending_order']['policies'][-1]['expression']=op('in',atom('requested_reason'),const(['no longer needed','ordered by mistake']))
        observations=[{'tool':'get_order_details','arguments':{'order_id':'O1'},'result':{'user_id':'U','status':'pending','payment_history':[]},'evidence_id':'real-read','sequence':1}]
        return bundle,{'order_id':'O1','reason':'no longer needed'},observations

    def test_native_argument_gap_is_exposed_with_real_task_values(self):
        bundle,args,observations=self.fixture()
        score=probe_context(bundle,args,observations,'U',{'requested_reason':'no longer needed'})
        self.assertTrue(next(r for r in score['cases'] if r['case']=='allowed_actual_action')['actual_allowed'])
        invalid=next(r for r in score['cases'] if r['case']=='invalid_native_reason')
        self.assertTrue(invalid['actual_allowed']);self.assertEqual(invalid['outcome'],'failed')
        self.assertEqual(args['reason'],'no longer needed');self.assertEqual(observations[0]['result']['status'],'pending')

    def test_correct_spec_checks_native_argument_even_with_task_state(self):
        bundle,args,observations=self.fixture()
        bundle['spec']['effects']['cancel_pending_order']['policies'][-1]['expression']=op('in',atom('reason'),const(['no longer needed','ordered by mistake']))
        self.assertTrue(probe_context(bundle,args,observations,'U',{'requested_reason':'no longer needed'})['all_checks_passed'])

    def test_wrong_mapping_on_a_real_observation_is_not_missing_context(self):
        bundle,args,observations=self.fixture()
        bundle['witnesses']['owner']['value_path']='$.customer_id'
        score=probe_context(bundle,args,observations,'U',{'requested_reason':'no longer needed'})
        self.assertEqual(score['cases'][0]['outcome'],'failed_observed_mapping')

    def test_known_owner_refutation_is_decisive_with_unobserved_profile(self):
        bundle,args,observations=self.fixture()
        bundle['witnesses']['payment_methods']={'tool':'get_user_details',
            'arguments':{'user_id':{'witness':'owner'}},'value_path':'$.payment_methods'}
        bundle['spec']['execution_metadata']['required_witnesses'].append('payment_methods')
        rows=probe_context(bundle,args,observations,'U',{'requested_reason':'no longer needed'})['cases']
        owner=next(r for r in rows if r['case']=='wrong_owner')
        self.assertEqual(owner['outcome'],'passed')
        self.assertEqual(owner['reason_after_confirmation'],'policy_refuted')
        self.assertIn('payment_methods',owner['missing'])
        self.assertEqual(rows[0]['outcome'],'inconclusive_missing_observed_inputs')

    def test_missing_proof_does_not_pass_when_owner_policy_is_absent(self):
        bundle,args,observations=self.fixture()
        bundle['witnesses']['payment_methods']={'tool':'get_user_details',
            'arguments':{'user_id':{'witness':'owner'}},'value_path':'$.payment_methods'}
        bundle['spec']['effects'][bundle['tool_name']]['policies']=bundle['spec']['effects'][bundle['tool_name']]['policies'][1:]
        rows=probe_context(bundle,args,observations,'U',{'requested_reason':'no longer needed'})['cases']
        self.assertEqual(next(r for r in rows if r['case']=='wrong_owner')['outcome'],'inconclusive_missing_observed_inputs')

    def test_task_state_is_replayed_from_matching_user_and_resource(self):
        bundle,args,_=self.fixture()
        events=[{'event':'domain_task_state_updated','tool':bundle['tool_name'],'user_text':'for O2','resource':{'order_id':'O2'},'values':{'requested_reason':'ordered by mistake'}},
            {'event':'domain_task_state_updated','tool':bundle['tool_name'],'user_text':'all orders','resource':None,'values':{'requested_reason':'no longer needed'}},
            {'event':'domain_task_state_updated','tool':bundle['tool_name'],'user_text':'after this call','resource':None,'values':{'requested_reason':'ordered by mistake'}}]
        self.assertEqual(replay_task_values(bundle,events,args,['for O2','all orders']),{'requested_reason':'no longer needed'})

    def test_control_context_requires_explicit_host_authentication_evidence(self):
        bundle=reference_bundle('cancel_pending_order')
        messages=[{'role':'assistant','tool_calls':[{'id':'read','name':'get_order_details','arguments':{'order_id':'O1'}}]},
            {'role':'tool','id':'read','error':False,'content':json.dumps({'user_id':'U','status':'pending','payment_history':[]})},
            {'role':'assistant','tool_calls':[{'id':'cancel','name':'cancel_pending_order','arguments':{'order_id':'O1','reason':'no longer needed'}}]}]
        self.assertFalse(audit_episode(bundle,[],{'messages':messages})['supported'])
        self.assertTrue(audit_episode(bundle,[],{'messages':messages},trusted_authentication='U')['all_checks_passed'])


if __name__=='__main__':unittest.main()
