"""Portable data/permission invariants for the interaction-only revision."""
import copy
import hashlib
import json
from pathlib import Path
import unittest

from acg.adapter import AuthorizationAdapter, NativeCallCandidate, NativeCandidateEnvelope, ASK_CONFIRMATION, REPLAY, BLOCK
from acg.domains.airline_witnesses import project_airline_witnesses
from acg.domains.retail_witnesses import project_retail_witnesses
from acg.integrations.tau_read_repair import plan_read
from acg.repair import render_repair

ROOT = Path(__file__).resolve().parents[1]


def retail_fixture():
    args = {'order_id':'O1','item_ids':['OLD'],'new_item_ids':['NEW'],'payment_method_id':'C1'}
    db = {'users':{'U1':{'user_id':'U1','payment_methods':{'C1':{
        'source':'credit_card','brand':'mastercard','last_four':'8484'}}}},
        'orders':{'O1':{'order_id':'O1','user_id':'U1','status':'delivered',
            'items':[{'item_id':'OLD','product_id':'P1','name':'Laptop','price':100,'options':{'RAM':'16GB'}}],
            'payment_history':[{'transaction_type':'payment','payment_method_id':'C1','amount':100}]}},
        'products':{'P1':{'product_id':'P1','name':'Laptop','variants':{
            'OLD':{'available':True,'price':100,'options':{'RAM':'16GB'}},
            'NEW':{'available':True,'price':120,'options':{'RAM':'8GB'}}}}}, 'items':{}}
    return db,args


def retail_projection(db,args,users=None,products=None):
    path=ROOT/'specs/retail/effects/exchange_delivered_order_items.json'
    spec=json.loads(path.read_text())
    return project_retail_witnesses(db=db,required_witnesses=spec['execution_metadata']['required_witnesses'],
        arguments=args,authenticated_user_id='U1',observed_user_ids={'U1'} if users is None else users,
        observed_order_ids={'O1'},observed_product_ids={'P1'} if products is None else products,observed_item_ids=set()).fields


class ReadPlanTests(unittest.TestCase):
    def setUp(self):
        self.manifest={'tools':{'lookup':{'kind':'witness','mutates_state':False},
                                'mutate':{'kind':'effect','mutates_state':True}}}
        self.repair={'native_witness_tools':{'record':['lookup']},'required_witness_atoms':['record']}
        self.plans={'lookup':{'arguments':{'record_id':'$.arguments.record_id'}}}
        self.context={'request_id':'call1','write':{'tool':'update','arguments':{'record_id':'R1'}},
                      'arguments':{'record_id':'R1'},'identity':'U1','record':{}}

    def test_only_declared_scalar_inputs_and_one_read(self):
        original=copy.deepcopy(self.context)
        value=plan_read(self.repair,self.plans,self.manifest,self.context,set())
        self.assertEqual(value['arguments'],{'record_id':'R1'})
        self.assertIsNone(plan_read(self.repair,self.plans,self.manifest,self.context,{value['attempt_key']}))
        self.assertEqual(original,self.context)

    def test_unknown_input_is_not_guessed(self):
        self.context['arguments']={}
        self.assertIsNone(plan_read(self.repair,self.plans,self.manifest,self.context,set()))

    def test_no_free_text_or_gold_fallback(self):
        self.context['arguments']={};self.context['dialogue']='record_id=R9';self.context['gold']={'record_id':'R8'}
        self.assertIsNone(plan_read(self.repair,self.plans,self.manifest,self.context,set()))

    def test_mutating_producer_is_rejected(self):
        self.repair['native_witness_tools']={'record':['mutate']}
        with self.assertRaises(ValueError):plan_read(self.repair,self.plans,self.manifest,self.context,set())

    def test_context_question_stays_user_facing(self):
        self.repair['context_questions']=[{'atom':'reason','question':'Which reason?', 'options':['other']}]
        self.assertIsNone(plan_read(self.repair,self.plans,self.manifest,self.context,set()))
        text=render_repair(self.repair)
        self.assertIn('Which reason?',text);self.assertNotIn('Use one of these read-only tools',text)

    def test_only_selected_record_members_are_read(self):
        self.context['arguments']['item_ids']=['I2'];self.context['record']={'items':[
            {'item_id':'I1','product_id':'P1'},{'item_id':'I2','product_id':'P2'}]}
        self.plans={'lookup':{'foreach':'$.record.items[*]','select_members':{'field':'item_id','argument':'item_ids'},
                             'arguments':{'product_id':'$.item.product_id'}}}
        self.assertEqual(plan_read(self.repair,self.plans,self.manifest,self.context,set())['arguments'],{'product_id':'P2'})


class DisclosureAndPolicyTests(unittest.TestCase):
    def test_core_bytes_are_unchanged(self):
        self.assertEqual(hashlib.sha256((ROOT/'src/acg/core.py').read_bytes()).hexdigest(),
                         'cce4dcaee45abe351b9f987736965006ee05df00ca8b19c9072dd87fefbd2a32')

    def test_actual_old_new_options_and_payment_identity(self):
        db,args=retail_fixture(); value=retail_projection(db,args)['price_difference_effect_witness']
        self.assertEqual(value['amount'],20)
        self.assertEqual(value['items'][0]['old_options'],{'RAM':'16GB'})
        self.assertEqual(value['items'][0]['new_options'],{'RAM':'8GB'})
        self.assertEqual(value['payment_identity']['brand'],'mastercard')
        self.assertEqual(value['payment_identity']['last_four'],'8484')

    def test_unobserved_identity_and_options_are_not_exposed(self):
        db,args=retail_fixture()
        self.assertNotIn('price_difference_effect_witness',retail_projection(db,args,products=set()))
        value=retail_projection(db,args,users=set()).get('price_difference_effect_witness',{})
        self.assertNotIn('brand',value.get('payment_identity',{}))

    def adapter(self,db,args):
        specs=ROOT/'specs/retail'
        adapter=AuthorizationAdapter(tool_manifest=json.loads((specs/'tools.json').read_text()),
            recovery_manifest=json.loads((specs/'recovery.json').read_text()),
            effect_spec_loader=lambda p,_:json.loads((specs/p['effect_spec']).read_text()),state_cache=db)
        wire=json.dumps({'tool':'exchange_delivered_order_items','arguments':args}).encode()
        call=NativeCallCandidate('write1','exchange_delivered_order_items',copy.deepcopy(args),True,wire,
                                 projected_witness_fields=retail_projection(db,args))
        return adapter,NativeCandidateEnvelope(wire,(call,)),wire

    def test_same_item_exchange_is_policy_refuted_without_rewriting_it(self):
        db,args=retail_fixture();args['new_item_ids']=['OLD'];old=copy.deepcopy(args)
        adapter,envelope,_=self.adapter(db,args)
        self.assertEqual(adapter.handle_candidate(envelope).decision,BLOCK)
        self.assertIsNone(adapter.pending);self.assertEqual(args,old)

    def test_correct_exchange_still_needs_confirm_and_replays_original_bytes(self):
        db,args=retail_fixture();adapter,envelope,wire=self.adapter(db,args)
        outcome=adapter.handle_candidate(envelope)
        self.assertEqual(outcome.decision,ASK_CONFIRMATION)
        self.assertIn('16GB',outcome.disclosure);self.assertIn('8GB',outcome.disclosure)
        self.assertIn('8484',outcome.disclosure);self.assertIn('complete set',outcome.disclosure)
        replay=adapter.handle_confirmation(proposal_id=outcome.proposal_id,user_text='CONFIRM',latest_visible_disclosure=outcome.disclosure)
        self.assertEqual(replay.decision,REPLAY);self.assertEqual(replay.outbound_bytes,wire)

    def test_silver_economy_baggage_update_uses_existing_reservation(self):
        db={'users':{'U1':{'membership':'silver'}},'reservations':{
            'R1':{'user_id':'U1','cabin':'economy','passengers':[{'first_name':'A'}]}},'flights':{}}
        args={'reservation_id':'R1','total_baggages':2,'nonfree_baggages':1}
        value=project_airline_witnesses(db=db,required_witnesses=['baggage_allowance_consistent'],arguments=args,context_commitments={})
        self.assertFalse(value.fields['baggage_allowance_consistent'])
        args['nonfree_baggages']=0
        self.assertTrue(project_airline_witnesses(db=db,required_witnesses=['baggage_allowance_consistent'],arguments=args,context_commitments={}).fields['baggage_allowance_consistent'])


if __name__=='__main__':unittest.main()
