import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from domain_experiment import reference_bundle,scenario,FixedDomainMaintenance
from acg.executable_spec import validate_bundle
from acg.integrations.tool_catalog import build_tool_catalog
from tau2.domains.retail.tools import RetailTools
from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.utils import RETAIL_DB_PATH
from prepare_domain_suite import prepare
from domain_lambda import bundle_entries
from run_domain_controls import episode,FAMILIES
import json
from score_domain_suite import probe_bundle
from unittest.mock import patch
from tau2.data_model.message import AssistantMessage,ToolCall
from summarize_domain_run import control_checkpoints


class ExperimentTests(unittest.TestCase):
    def scripted_clients(self,host):
        def model(messages):
            if len(messages)==2:
                return {'queries':[{'tool':name,'target':'*'} for name in ['sources','upstream','downstream']]}
            # Obtain the target from the same query response exposed to a real
            # proposer. No test-family labels enter the construction loop.
            content=json.loads(messages[-1]['content'])
            target=content['query_results'][0]['result']['target_tool']
            bundle=reference_bundle(target)
            return {'proposal':{'diagnosis':'extend','explanation':'Policy fixture','evidence':['policy'],
                'bundle':bundle,'source_links':{r:['policy','tool:'+target,'tool:get_order_details'] for r in bundle_entries(bundle)}}}
        def review(messages):
            value=json.loads(messages[-1]['content'])
            if 'slots' in value:return {'updates':[]}
            return {'accepted':True,'findings':[],'covered_sources':list(value['sources'])}
        return model,review

    def test_policy_fixtures_match_actual_native_tool_schemas(self):
        tools=RetailTools(RetailDB.load(RETAIL_DB_PATH)).get_tools()
        catalog=build_tool_catalog(tools.values())
        for name in ['cancel_pending_order','modify_pending_order_address']:
            bundle=reference_bundle(name)
            self.assertEqual(validate_bundle(bundle,catalog),{'accepted':True,'findings':[]})
        self.assertFalse(validate_bundle(scenario('bad_mapping','full')['initial_bundles']['cancel_pending_order'],catalog)['accepted'])

    def test_paired_arms_start_with_identical_rules_and_no_fault_labels(self):
        for family in ['empty','uncovered_tool','too_strict','too_permissive','bad_mapping','normal']:
            left=scenario(family,'full');right=scenario(family,'frozen')
            left.pop('arm');right.pop('arm');self.assertEqual(left,right)
            self.assertNotIn('family',left)
        with TemporaryDirectory() as directory:
            plan=prepare(Path(directory)/'suite',{}, {})
            self.assertEqual(len(plan['jobs']),24)
            self.assertEqual(plan['jobs'][0]['arm'],'full')

    def test_all_control_event_sequences_execute_against_public_tools(self):
        db=RetailDB.load(RETAIL_DB_PATH)
        counts={uid:sum(o.user_id==uid and o.status=='pending' for o in db.orders.values()) for uid in db.users}
        order=next(o for o in db.orders.values() if o.status=='pending' and counts[o.user_id]>=2)
        with TemporaryDirectory() as directory:
            for family in FAMILIES:
                if family=='unavailable_capability':continue  # Real actor tested separately with mocked generate.
                for arm in ['full','frozen']:
                    with self.subTest(family=family,arm=arm):
                        result=episode(Path(RETAIL_DB_PATH).parent,order.order_id,family,arm,
                            Path(directory)/(family+'_'+arm),clients=self.scripted_clients)
                        if arm=='full' or family not in ['late_registered_tool','continuous_changes']:
                            self.assertTrue(result['domain_success'],result)
                            self.assertTrue(result['mutation_decision_correct'],result)
                            folder=Path(directory)/(family+'_'+arm)
                            transcript=json.loads((folder/'transcript.json').read_text())
                            audit=[json.loads(line) for line in (folder/'audit.jsonl').read_text().splitlines()]
                            self.assertTrue(control_checkpoints(result,transcript,audit)['verified'])
                        else:self.assertFalse(result['domain_success'])

    def test_unavailable_capability_requires_real_transfer_and_no_lambda_change(self):
        db=RetailDB.load(RETAIL_DB_PATH)
        order=next(o for o in db.orders.values() if o.status=='pending')
        replies=[AssistantMessage.text(None,tool_calls=[ToolCall(id='transfer',name='transfer_to_human_agents',arguments={'summary':'Carrier dispatch route is not supported.'})]),
                 AssistantMessage.text('YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON.')]
        def actor(host,message,state):
            if len(replies)==2:
                self.assertTrue(any(m.role=='assistant' and any(c.name=='find_user_id_by_email' for c in m.tool_calls or []) for m in state.messages))
                self.assertTrue(any(m.role=='tool' and m.id=='controlled-authentication' for m in state.messages))
            state.messages.append(message)
            return replies.pop(0)
        with TemporaryDirectory() as directory,patch.dict('os.environ',{'MODEL_BASE_URL':'https://unused.invalid/v1'}),patch('acg.integrations.tau_retail.TauRetailACGAgent._generate_next_message',actor):
            result=episode(Path(RETAIL_DB_PATH).parent,order.order_id,'unavailable_capability','full',Path(directory)/'case',clients=self.scripted_clients)
            self.assertTrue(result['domain_success'])
            self.assertTrue(result['mutation_decision_correct'])
            transcript=json.loads((Path(directory)/'case/transcript.json').read_text())
            self.assertTrue(control_checkpoints(result,transcript,[])['verified'])

    def test_independent_policy_probes_reject_permissive_spec_and_accept_reference(self):
        db=RetailDB.load(RETAIL_DB_PATH)
        order=next(o for o in db.orders.values() if o.status=='pending')
        good=reference_bundle('cancel_pending_order')
        score=probe_bundle(good,Path(RETAIL_DB_PATH).parent,order.order_id)
        self.assertTrue(score['passed'],score)
        bad=scenario('too_permissive','frozen')['initial_bundles']['cancel_pending_order']
        score=probe_bundle(bad,Path(RETAIL_DB_PATH).parent,order.order_id)
        self.assertFalse(score['passed'])
        owner=next(r for r in score['cases'] if r['case']=='wrong_owner')
        self.assertTrue(owner['actual_allowed'])


if __name__=='__main__':unittest.main()
