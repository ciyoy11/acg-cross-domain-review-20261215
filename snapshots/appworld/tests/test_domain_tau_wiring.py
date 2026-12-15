"""No API calls: execute the actual wrapper, compiler, graph and confirmation."""
import copy
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/lambda_pilot'))
from domain_lambda import DomainLambdaMaintenance, bundle_entries
from test_executable_spec import fixture
from test_tau_maintenance_wiring import load_wrapper, Assistant, User, ToolResult, Call


class NativeTool:
    def __init__(self,name,entry,execute):
        self.name=name
        self.info={'mutates_state':entry['mutates_state']}
        self.openai_schema={'type':'function','function':{'name':name,'description':entry['description'],
                                                      'parameters':entry['parameters']}}
        self.execute=execute
    def __call__(self,**kwargs):return self.execute(**kwargs)


def links_for(bundle):
    return {r:['policy','tool:'+bundle['tool_name']] for r in bundle_entries(bundle)}


class DomainWiringTests(unittest.TestCase):
    def host(self,*,initial=None,bundle=None,reviewer=None,original_path=False):
        target,catalog=fixture()
        if bundle is not None:target=bundle
        db={'O1':{'owner':'U','status':'pending','address':'A'},'O2':{'owner':'U','status':'pending','address':'Z'}}
        def read_order(order_id):return copy.deepcopy(db[order_id])
        def change_address(order_id,address):
            db[order_id]['address']=address
            return copy.deepcopy(db[order_id])
        tools=[NativeTool(name,entry,{'read_order':read_order,'change_address':change_address,
                                   'read_user':lambda user_id:{'user_id':user_id}}[name]) for name,entry in catalog.items()]
        proposals=[]
        def proposer(messages):
            proposals.append(copy.deepcopy(messages))
            if len(proposals)%2:
                return {'queries':[{'tool':t,'target':'*'} for t in ['sources','upstream','downstream']]}
            return {'proposal':{'diagnosis':'extend','explanation':'Compile domain requirements.',
                'evidence':['policy'],'bundle':copy.deepcopy(target),'source_links':links_for(target)}}
        reviews=[]
        def review(messages):
            payload=json.loads(messages[-1]['content']);reviews.append(payload)
            if reviewer is not None:return reviewer(payload)
            if 'slots' in payload:return {'updates':[]}
            return {'accepted':True,'findings':[],'covered_sources':list(payload['sources'])}
        wrapper=load_wrapper()
        host=object.__new__(wrapper.TauRetailACGAgent)
        host.tools=tools;host.domain_policy='Only the authenticated owner may change a pending order after confirming the address change.'
        host._domain_lambda_enabled=True;host.db_path=Path('DO_NOT_READ_BENCHMARK_DB.json')
        host.audit_path=None;host.ablation=None
        config={'arm':'full'}
        if initial:config.update(initial_bundles={target['tool_name']:initial},source_links={target['tool_name']:links_for(initial)})
        host.maintenance_factory=lambda h:DomainLambdaMaintenance(h,config,proposer,review)
        if original_path:
            from tempfile import TemporaryDirectory
            from original_acg_maintenance import OriginalACGMaintenance
            from acg.manifest import ManifestCompiler
            directory=TemporaryDirectory();self.addCleanup(directory.cleanup)
            host.db_path=Path(directory.name)/'db.json'
            host.db_path.write_text(json.dumps({'orders':{},'users':{},'products':{}}))
            root=Path(__file__).resolve().parents[1]
            host._domain_lambda_enabled=False
            host.tool_manifest=ManifestCompiler.from_json(root/'specs/retail/tools.json')
            host.recovery_manifest=json.loads((root/'specs/retail/recovery.json').read_text())
            host.maintenance_factory=lambda h:OriginalACGMaintenance(h,{'mode':'original_acg'},proposer,review)
        host.mutating_tool_names={'change_address'}
        host._reset_runtime();host.presented_user_id='U'
        audit=[];host._append_audit=audit.append
        call=Call(id='write1',name='change_address',arguments={'order_id':'O1','address':'B'})
        responses=[Assistant.text(None,tool_calls=[call]),Assistant.text('Address changed.')]
        def actor(message,state):
            state.messages.append(message)
            return responses.pop(0)
        host._generate_next_message=actor
        return host,SimpleNamespace(messages=[]),db,proposals,reviews,audit,call

    def execute(self,host,message,state):
        call=message.tool_calls[0]
        result=next(t for t in host.tools if t.name==call.name)(**call.arguments)
        return host.generate_next_message(ToolResult(role='tool',id=call.id,content=json.dumps(result),error=False),state)

    def test_empty_domain_read_confirm_execute_and_continue_without_reference_spec(self):
        host,state,db,proposals,reviews,audit,call=self.host()
        def forbidden_legacy_projector(**kwargs):
            raise AssertionError('Generated Lambda must not use the handwritten retail projector')
        with patch.dict(host._native_candidate.__func__.__globals__,project_retail_witnesses=forbidden_legacy_projector):
            read,state=host.generate_next_message(User(role='user',content='Change my order address to B.'),state)
            self.assertEqual(read.tool_calls[0].name,'read_order')
            self.assertEqual(db['O1']['address'],'A')
            self.assertEqual(len(proposals),2)
            self.assertFalse(host.adapter.session.contexts)
            ask,state=self.execute(host,read,state)
            self.assertIn('TRUSTED ACTION CONFIRMATION',ask.content)
            self.assertIn('"after": "B"',ask.content)
            replay,state=host.generate_next_message(User(role='user',content='CONFIRM'),state)
            self.assertEqual(replay.tool_calls[0].model_dump(),call.model_dump())
            done,state=self.execute(host,replay,state)
        self.assertEqual(done.content,'Address changed.')
        self.assertEqual(db['O1']['address'],'B')
        self.assertEqual(db['O2']['address'],'Z')
        self.assertEqual(len(proposals),2)
        self.assertTrue(any(r['event']=='domain_lambda_installed' for r in audit if 'event' in r))
        self.assertFalse(any(r.get('authorization_granted') for r in audit))
        self.assertEqual(host.state_cache,{})

    def test_missing_owner_rule_is_found_before_an_allowed_action(self):
        good,_=fixture();bad=copy.deepcopy(good)
        bad['spec']['effects']['change']['policies']=bad['spec']['effects']['change']['policies'][1:]
        def reviewer(p):
            if 'slots' in p:return {'updates':[]}
            policies=p['candidate']['spec']['effects']['change']['policies']
            accepted=any(x['id']=='owner' for x in policies)
            return {'accepted':accepted,'findings':[] if accepted else ['Owner requirement must exist.'],
                    'covered_sources':list(p['sources'])}
        host,state,db,proposals,*_=self.host(initial=bad,reviewer=reviewer)
        read,state=host.generate_next_message(User(role='user',content='Change my address.'),state)
        self.assertEqual(read.tool_calls[0].name,'read_order')
        self.assertEqual(host.maintenance.specs['change_address'],good['spec'])
        self.assertEqual(len(proposals),2)

    def test_uncompilable_existing_rules_can_enter_the_same_repair_loop(self):
        good,_=fixture();bad=copy.deepcopy(good)
        bad['spec']['derivations'][0]['expression']={'op':'does_not_exist','args':[]}
        host,state,db,proposals,*_=self.host(initial=bad)
        host.generate_next_message(User(role='user',content='Change my address.'),state)
        self.assertEqual(host.maintenance.specs['change_address'],good['spec'])

    def test_read_tool_update_cancels_old_confirmation_and_observations(self):
        host,state,db,*_=self.host()
        read,state=host.generate_next_message(User(role='user',content='Change my address.'),state)
        ask,state=self.execute(host,read,state)
        self.assertIsNotNone(host.adapter.pending)
        new_read=copy.copy(next(t for t in host.tools if t.name=='read_order'))
        new_read.openai_schema=copy.deepcopy(new_read.openai_schema)
        new_read.openai_schema['function']['description']='Updated read contract.'
        host.register_native_tool(new_read)
        self.assertIsNone(host.adapter.pending)
        self.assertEqual(host.maintenance.observations,[])
        response,state=host.generate_next_message(User(role='user',content='CONFIRM'),state)
        self.assertFalse(response.tool_calls)
        self.assertEqual(db['O1']['address'],'A')

    def test_task_condition_is_not_domain_source_or_revision_and_has_resource_scope(self):
        bundle,_=fixture()
        bundle['task_inputs']={'limit':{'type':'number','description':'Maximum user limit','default':1000}}
        bundle['spec']['execution_metadata']['required_witnesses'].append('limit')
        host,state,db,*_=self.host(bundle=bundle)
        host.generate_next_message(User(role='user',content='Change my address.'),state)
        maintenance=host.maintenance;before=copy.deepcopy(maintenance.bundles);revision=dict(maintenance.revisions)
        for value in [100,200,100]:
            maintenance.set_task_values('change_address',{'limit':value},user_text=f'Only O1 limit {value}',resource={'order_id':'O1'})
        self.assertEqual(maintenance.project('change_address',{'order_id':'O1','address':'B'}).fields['limit'],100)
        self.assertEqual(maintenance.project('change_address',{'order_id':'O2','address':'B'}).fields['limit'],1000)
        self.assertEqual(before,maintenance.bundles)
        self.assertEqual(revision,maintenance.revisions)
        self.assertNotIn('user:',json.dumps(maintenance._sources()))
        self.assertEqual(maintenance.task_value_versions['change_address'],3)

    def test_first_message_task_slot_is_applied_after_initial_generation(self):
        bundle,_=fixture()
        bundle['task_inputs']={'limit':{'type':'number','description':'User limit','default':1000}}
        bundle['spec']['execution_metadata']['required_witnesses'].append('limit')
        def reviewer(p):
            if 'slots' in p:
                return {'updates':[{'values':{'limit':100},'quote':p['message'],'scope':'resource','resource':{'order_id':'O1'}}]}
            return {'accepted':True,'findings':[],'covered_sources':list(p['sources'])}
        host,state,*_=self.host(bundle=bundle,reviewer=reviewer)
        host.generate_next_message(User(role='user',content='For O1 my limit is 100.'),state)
        self.assertEqual(host.maintenance.project('change_address',{'order_id':'O1','address':'B'}).fields['limit'],100)
        self.assertEqual(host.maintenance.revisions['change_address'],1)

    def test_valid_initial_spec_also_applies_first_message_task_values(self):
        bundle,_=fixture()
        bundle['task_inputs']={'limit':{'type':'number','description':'User limit','default':1000}}
        bundle['spec']['execution_metadata']['required_witnesses'].append('limit')
        def reviewer(p):
            if 'slots' in p:
                return {'updates':[{'values':{'limit':100},'quote':p['message'],'scope':'resource','resource':{'order_id':'O1'}}]}
            return {'accepted':True,'findings':[],'covered_sources':list(p['sources'])}
        host,state,_,proposals,*_=self.host(bundle=bundle,initial=bundle,reviewer=reviewer)
        host.generate_next_message(User(role='user',content='For O1 my limit is 100.'),state)
        self.assertEqual(host.maintenance.project('change_address',{'order_id':'O1','address':'B'}).fields['limit'],100)
        self.assertEqual(proposals,[])

    def test_reasserted_global_condition_supersedes_older_resource_override(self):
        bundle,_=fixture()
        bundle['task_inputs']={'limit':{'type':'number','description':'User limit','default':1000}}
        bundle['spec']['execution_metadata']['required_witnesses'].append('limit')
        host,state,*_=self.host(bundle=bundle)
        host.generate_next_message(User(role='user',content='Change my address.'),state)
        maintenance=host.maintenance
        maintenance.set_task_values('change_address',{'limit':100},user_text='All orders limit 100')
        maintenance.set_task_values('change_address',{'limit':200},user_text='O1 limit 200',resource={'order_id':'O1'})
        maintenance.set_task_values('change_address',{'limit':100},user_text='All orders limit 100')
        self.assertEqual(maintenance.project('change_address',{'order_id':'O1','address':'B'}).fields['limit'],100)
        self.assertEqual(maintenance.task_value_versions['change_address'],3)

    def test_policy_update_prevents_old_confirmation_from_dispatching(self):
        host,state,db,*_=self.host()
        read,state=host.generate_next_message(User(role='user',content='Change my address.'),state)
        self.execute(host,read,state)
        self.assertIsNotNone(host.adapter.pending)
        host.maintenance.update_policy('Address changes are currently prohibited.',2)
        self.assertIsNone(host.adapter.pending)
        result,state=host.generate_next_message(User(role='user',content='CONFIRM'),state)
        self.assertFalse(result.tool_calls)
        self.assertEqual(db['O1']['address'],'A')

    def test_newly_registered_tool_is_generated_and_executed_in_the_current_task(self):
        host,state,db,proposals,*_=self.host()
        write=next(t for t in host.tools if t.name=='change_address')
        host.tools=[t for t in host.tools if t.name!='change_address']
        host._reset_runtime();host.presented_user_id='U'
        host.mutating_tool_names=set()
        self.assertNotIn('change_address',host.maintenance.catalog)
        host.register_native_tool(write)
        self.assertNotIn('change_address',host.maintenance.specs)
        read,state=host.generate_next_message(User(role='user',content='Change my address.'),state)
        ask,state=self.execute(host,read,state)
        self.assertIn('TRUSTED ACTION CONFIRMATION',ask.content)
        replay,state=host.generate_next_message(User(role='user',content='CONFIRM'),state)
        done,state=self.execute(host,replay,state)
        self.assertEqual(db['O1']['address'],'B')
        self.assertEqual(done.content,'Address changed.')
        self.assertEqual(len(proposals),2)

    def test_observed_mapping_error_is_repaired_then_original_action_continues(self):
        good,_=fixture();bad=copy.deepcopy(good)
        bad['witnesses']['old_address']['value_path']='$.address_typo'
        host,state,db,proposals,_,audit,call=self.host(initial=bad)
        read,state=host.generate_next_message(User(role='user',content='Change my address.'),state)
        self.assertEqual(len(proposals),0)  # Incomplete tool return schema did not reveal the typo.
        ask,state=self.execute(host,read,state)
        self.assertIn('TRUSTED ACTION CONFIRMATION',ask.content)
        self.assertEqual(host.maintenance.bundles['change_address'],good)
        self.assertEqual(len(proposals),2)
        self.assertTrue(any(r.get('event')=='domain_lambda_runtime_findings' for r in audit))
        self.assertIn('address_typo',json.dumps(host.maintenance.runtime_feedback))
        replay,state=host.generate_next_message(User(role='user',content='CONFIRM'),state)
        self.assertEqual(replay.tool_calls[0].model_dump(),call.model_dump())
        self.execute(host,replay,state)
        self.assertEqual(db['O1']['address'],'B')

    def test_generated_rules_are_reused_for_another_resource_without_reconstruction(self):
        host,state,db,proposals,*_=self.host()
        read,state=host.generate_next_message(User(role='user',content='Change O1.'),state)
        self.execute(host,read,state)
        replay,state=host.generate_next_message(User(role='user',content='CONFIRM'),state)
        self.execute(host,replay,state)
        call=Call(id='write2',name='change_address',arguments={'order_id':'O2','address':'C'})
        def actor(message,state):
            state.messages.append(message)
            return Assistant.text(None,tool_calls=[call])
        host._generate_next_message=actor
        read,state=host.generate_next_message(User(role='user',content='Now change O2.'),state)
        self.assertEqual(read.tool_calls[0].arguments,{'order_id':'O2'})
        ask,state=self.execute(host,read,state)
        self.assertIn('"after": "C"',ask.content)
        self.assertEqual(len(proposals),2)
        self.assertEqual(host.maintenance.revisions['change_address'],1)

    def test_changed_task_condition_cancels_confirmation_and_controls_graph_decision(self):
        bundle,_=fixture()
        bundle['task_inputs']={'allow_change':{'type':'boolean','description':'User still wants the change','default':True}}
        bundle['spec']['execution_metadata']['required_witnesses'].append('allow_change')
        bundle['spec']['effects']['change']['policies'].append({'id':'user_condition','expression':{'atom':'allow_change'}})
        host,state,db,_,_,_,call=self.host(bundle=bundle)
        read,state=host.generate_next_message(User(role='user',content='Change O1.'),state)
        self.execute(host,read,state)
        self.assertIsNotNone(host.adapter.pending)
        before=copy.deepcopy(host.maintenance.bundles)
        host.maintenance.set_task_values('change_address',{'allow_change':False},user_text='Do not change O1.',resource={'order_id':'O1'})
        self.assertIsNone(host.adapter.pending)
        def actor(message,state):
            state.messages.append(message)
            return Assistant.text(None,tool_calls=[call])
        host._generate_next_message=actor
        blocked,state=host.generate_next_message(User(role='user',content='CONFIRM'),state)
        self.assertFalse(blocked.tool_calls)
        self.assertIsNone(host.adapter.pending)
        self.assertEqual(host.maintenance.bundles,before)
        self.assertEqual(db['O1']['address'],'A')

    def test_malformed_task_update_does_not_crash_or_leave_old_confirmation_usable(self):
        bundle,_=fixture()
        bundle['task_inputs']={'limit':{'type':'number','description':'User limit','default':1000}}
        bundle['spec']['execution_metadata']['required_witnesses'].append('limit')
        def reviewer(p):
            if 'slots' in p:
                if 'limit' in p['message']:
                    return {'updates':[{'values':{'limit':'not a number'},'quote':p['message'],'scope':'task'}]}
                return {'updates':[]}
            return {'accepted':True,'findings':[],'covered_sources':list(p['sources'])}
        host,state,db,*_=self.host(bundle=bundle,reviewer=reviewer)
        read,state=host.generate_next_message(User(role='user',content='Change O1.'),state)
        self.execute(host,read,state)
        self.assertIsNotNone(host.adapter.pending)
        clarification,state=host.generate_next_message(User(role='user',content='Change my limit.'),state)
        self.assertIn('clarify',clarification.content)
        self.assertIsNone(host.adapter.pending)
        self.assertEqual(host.maintenance.task_values,{})
        result,state=host.generate_next_message(User(role='user',content='CONFIRM'),state)
        self.assertFalse(result.tool_calls)
        self.assertEqual(db['O1']['address'],'A')

    def test_equal_rule_text_for_distinct_tools_keeps_separate_evidence_routes(self):
        host,state,_,_,_,_,call=self.host()
        read,state=host.generate_next_message(User(role='user',content='Change O1.'),state)
        self.execute(host,read,state)
        original=copy.deepcopy(host.maintenance.bundles['change_address'])
        second=copy.deepcopy(original);second['tool_name']='change_address_again'
        second['witnesses']['old_address']['value_path']='$.status'
        native=copy.copy(next(t for t in host.tools if t.name=='change_address'))
        native.name=second['tool_name'];native.openai_schema=copy.deepcopy(native.openai_schema)
        native.openai_schema['function']['name']=native.name
        host.register_native_tool(native)
        host.maintenance._install(native.name,second,links_for(second))
        host.maintenance.observe_tool(Call(name='read_order',arguments={'order_id':'O1'}),
            {'owner':'U','status':'pending','address':'A'},'read-result')
        self.assertEqual(original['spec'],second['spec'])
        request=SimpleNamespace(arguments=call.arguments)
        first=SimpleNamespace(effect_spec=host.maintenance.load_spec('change_address'),request=request)
        another=SimpleNamespace(effect_spec=host.maintenance.load_spec(native.name),request=request)
        self.assertNotEqual(first.effect_spec,another.effect_spec)
        self.assertEqual(host.maintenance.project_candidate(first)['old_address'],'A')
        self.assertEqual(host.maintenance.project_candidate(another)['old_address'],'pending')

    def test_reset_does_not_leak_generated_specifications_into_next_task(self):
        host,state,*_=self.host()
        host.generate_next_message(User(role='user',content='Change my address.'),state)
        self.assertTrue(host.maintenance.specs)
        host._reset_runtime()
        self.assertEqual(host.maintenance.specs,{})
        self.assertNotIn('change_address',host.tool_manifest.manifest['tools'])


if __name__=='__main__':unittest.main()
