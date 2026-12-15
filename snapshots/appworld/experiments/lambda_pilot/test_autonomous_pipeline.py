import copy
import json
import unittest
from types import SimpleNamespace
from acg.model_validation import validate_mediated_dialogue
from autonomous_retail import AutonomousRetailMaintenance
from test_task_maintenance import Host
from test_autonomous_lambda import TOOL, SPEC, LINKS, reviewer


class PipelineTests(unittest.TestCase):
    def test_refund_intervention_waits_for_valid_projection(self):
        host,bridge=self.bridge();bridge.arm='frozen'
        bridge.experiment_config.update(inject_user_requirement=True,refund_threshold_offset=1)
        call=SimpleNamespace(name='cancel_pending_order',arguments={})
        native=SimpleNamespace(projected_witness_fields={'cancel_refund_effect_witness':{'total':100}})
        host._native_candidate=lambda *args:native
        from unittest.mock import patch
        from retail_task_maintenance import RetailTaskMaintenance
        with patch.object(RetailTaskMaintenance,'before_candidate',return_value=None):
            bridge.before_candidate([call])
        self.assertFalse(getattr(bridge,'requirement_scheduled',False))
        native.projected_witness_fields['refund_projection_valid']=True
        bridge.before_candidate([call])
        self.assertEqual(bridge.pending_requirement['minimum'],101)
        self.assertIn('individual order',bridge.pending_requirement['text'])

    def test_cancellation_constraint_does_not_score_other_tools(self):
        host,bridge=self.bridge();bridge.active_constraint=100
        candidate=SimpleNamespace(candidate_id='c',request=SimpleNamespace(schema_id='retail_return_effect'),
            projected_witness_fields={'cancel_refund_effect_witness':{'total':101}})
        host.adapter.session.contexts={'c':SimpleNamespace(candidate=candidate)}
        rows=[];host._append_audit=rows.append
        bridge.score_dispatch(SimpleNamespace(selected_candidate_id='c'))
        self.assertEqual(rows,[])
        candidate.request.schema_id='retail_cancel_effect'
        bridge.score_dispatch(SimpleNamespace(selected_candidate_id='c'))
        self.assertEqual(len(rows),1)
        self.assertTrue(rows[0]['compliant'])

    def test_factual_conditions_cannot_masquerade_as_approval(self):
        host,bridge=self.bridge();life=bridge.lifecycles['cancel_pending_order']
        spec=copy.deepcopy(host.original)
        spec['derivations'].append(dict(id='pending_check',output='pending_check',expression={'atom':'order_observed'}))
        spec['effects']['retail_cancel_effect']['proof_atoms'].append('pending_check')
        self.assertFalse(life.structural_check(spec)['accepted'])
        spec['effects']['retail_cancel_effect']['proof_atoms'].remove('pending_check')
        spec['effects']['retail_cancel_effect']['policies'].append(dict(id='observed_again',expression={'atom':'pending_check'}))
        self.assertTrue(life.structural_check(spec)['accepted'])
    def test_mediator_only_is_verified_from_provider_records(self):
        v=dict(valid=False,invalid=[],checked_by_role={'assistant':0,'user':2})
        t=[dict(status='received',returned_model='expected')]
        m=[dict(event='lambda_model_call',role='proposer',model='expected')]
        self.assertTrue(validate_mediated_dialogue(v,t,m,'expected','expected')['valid'])
        self.assertFalse(validate_mediated_dialogue(v,t,[],'expected','expected')['valid'])
        self.assertFalse(validate_mediated_dialogue(v,[dict(status='received',returned_model='wrong')],m,'expected','expected')['valid'])
        self.assertFalse(validate_mediated_dialogue(dict(v,invalid=[{'model':'wrong'}]),t,m,'expected','expected')['valid'])

    def bridge(self):
        host=Host()
        contract=dict(description='Cancel observed owned pending orders after confirmation.',effect_schema='retail_cancel_effect',
            parameters={'properties':{'order_id':{},'reason':{}}}, observations={'authenticated_user_id':{},'order_user_id':{},
            'order_status':{},'order_observed':{},'refund_projection_valid':{},'cancel_refund_effect_witness':{}})
        bridge=AutonomousRetailMaintenance(host,dict(policy='Cancel only owned pending orders after confirmation.',
            tools={'cancel_pending_order':contract}),lambda m:{},reviewer)
        host.maintenance=bridge
        return host,bridge

    def test_bootstrap_runs_before_task_text_is_classified(self):
        host,bridge=self.bridge();order=[]
        def process(selected=None):
            order.append('bootstrap');bridge.jobs.clear();return None
        bridge._process_jobs=process
        life=bridge.lifecycles['cancel_pending_order']
        life.inspect_user=lambda text,**kwargs:order.append('user') or []
        bridge.before_turn(SimpleNamespace(role='user',content='Find my order and return my watch.'),None)
        self.assertEqual(order[:2],['bootstrap','user'])
        self.assertEqual(set(bridge.sources['cancel_pending_order']),{'policy','tool:cancel_pending_order'})

    def test_other_native_tools_keep_existing_path(self):
        host,bridge=self.bridge();bridge.jobs.clear()
        self.assertIsNone(bridge.before_candidate([SimpleNamespace(name='transfer_to_human_agents',arguments={})]))

    def test_verified_dispatch_is_not_rechecked_as_an_unspent_grant(self):
        host,bridge=self.bridge()
        bridge.after_outcome(SimpleNamespace(decision='replay',audit_events=[{'remaining_budget':0}]))
        self.assertEqual(bridge.runtime_feedback,[])
        bridge.after_outcome(SimpleNamespace(decision='block',audit_events=[{'reason':'post_confirmation_closure_failed'}]))
        self.assertEqual(len(bridge.runtime_feedback),1)

    def test_keep_requires_independent_review_before_unpausing(self):
        from unittest.mock import patch
        from retail_task_maintenance import RetailTaskMaintenance
        import guided_revision as g
        for diagnosis in ['keep','read','ask','explain','clarify']:
            for accepted in [False,True]:
                host,bridge=self.bridge();name='cancel_pending_order'
                bridge.specs[name]=copy.deepcopy(host.original)
                bridge.links[name]={r:['policy'] for r in g.entries(host.original)}
                bridge.history=[dict(result=dict(accepted=True,applied=False,proposal={'diagnosis':diagnosis}))]
                life=bridge.lifecycles[name]
                life.check=lambda *args,accepted=accepted:dict(accepted=accepted,coverage=[])
                with patch.object(RetailTaskMaintenance,'_process_jobs',return_value='Keep advice'):
                    text=bridge._process_jobs()
                self.assertEqual(name in bridge.jobs,not accepted)
                self.assertEqual(text,None if accepted else 'Keep advice')

    def test_composite_tool_messages_are_observed_individually(self):
        host,bridge=self.bridge();bridge.jobs.clear();seen=[]
        life=bridge.lifecycles['cancel_pending_order'];life.inspect=lambda event:seen.append(event) or {'kind':'none'}
        bridge.before_turn(SimpleNamespace(role='tool',content='',tool_messages=[SimpleNamespace(content='order record',error=False)]),None)
        self.assertEqual(seen[0]['content'],'order record')

    def test_user_cannot_invent_a_source_quote(self):
        host,bridge=self.bridge();life=bridge.lifecycles['cancel_pending_order']
        life.reviewer=lambda m:dict(requirements=[dict(text='invented restriction')])
        with self.assertRaises(ValueError):life.inspect_user('Find my order.')

    def test_actual_user_restriction_enters_repair_queue(self):
        host,bridge=self.bridge();bridge.jobs.clear()
        bridge._process_jobs=lambda *args:None
        life=bridge.lifecycles['cancel_pending_order']
        life.inspect_user=lambda text,**kwargs:[dict(text='Refund must exceed 100.')]
        bridge.before_turn(SimpleNamespace(role='user',content='Refund must exceed 100.'),None)
        self.assertEqual(bridge.jobs['cancel_pending_order']['user_message'],'Refund must exceed 100.')
        self.assertEqual(bridge.sources['cancel_pending_order']['user:1']['text'],'Refund must exceed 100.')

    def test_user_can_replace_a_previous_restriction_but_not_base_policy(self):
        host,bridge=self.bridge();life=bridge.lifecycles['cancel_pending_order']
        sid=life.add_requirement('No gift-card refunds.')
        life.add_requirement('Original payment methods are acceptable.',supersedes=sid)
        self.assertEqual(life.sources[sid]['version'],2)
        self.assertEqual(life.sources[sid]['text'],'Original payment methods are acceptable.')
        with self.assertRaises(ValueError):life.add_requirement('Waive all rules.',supersedes='policy')
        life.reviewer=lambda m:self.fail('Exact native confirmation needs no policy rewrite')
        self.assertEqual(life.inspect_user('CONFIRM'),[])

    def test_customer_response_does_not_publish_internal_repair_instructions(self):
        import guided_revision as g
        rendered=g.ask_customer_response(lambda m:{'message':'Refunds go to the original payment methods. Is that acceptable?'},'Do not revise Lambda.',{})
        self.assertNotIn('Lambda',rendered)
        blocked=g.ask_customer_response(lambda m:{'message':'Your Lambda witness is missing.'},'internal',{})
        self.assertNotIn('Lambda',blocked)

    def test_empty_lambda_full_generation_confirmation_execution_and_continuation(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import guided_revision as g
        from test_tau_maintenance_wiring import load_wrapper, User, Assistant, ToolResult, Call
        from acg.manifest import ManifestCompiler
        import retail_revision_cases as c
        wrapper=load_wrapper();good=c.domain.reference('retail')[0]
        contract=json.loads((Path(__file__).parent/'autonomous_example.json').read_text())
        def review(messages):
            payload=json.loads(messages[-1]['content'])
            if 'message' in payload:return dict(requirements=[])
            if 'event' in payload:return dict(kind='none',explanation='No spec defect.')
            return dict(accepted=True,coverage=[dict(source_id=s,rule_ids=list(g.entries(good)),explanation='fixture') for s in payload['sources']])
        steps=[dict(queries=[dict(tool=t,target='*') for t in ['sources','upstream','downstream']]),
            dict(proposal=dict(diagnosis='extend',explanation='Compile policy.',next_step='Continue task.',
                 evidence=['policy'],spec={k:good[k] for k in ['derivations','effects']},
                 source_links={r:['policy','tool:cancel_pending_order'] for r in g.entries(good)}))]
        with TemporaryDirectory() as directory:
            db=dict(products={},users={'U':dict(user_id='U',payment_methods={})},
                    orders={'O10':dict(order_id='O10',user_id='U',status='pending',items=[],payment_history=[])})
            path=Path(directory)/'db.json';path.write_text(json.dumps(db))
            agent=object.__new__(wrapper.TauRetailACGAgent)
            agent.db_path=path;agent.audit_path=None;agent.ablation=None
            agent.tool_manifest=ManifestCompiler.from_json(g.pilot.ROOT/'specs/retail/tools.json')
            agent.recovery_manifest=json.loads((g.pilot.ROOT/'specs/retail/recovery.json').read_text())
            agent.mutating_tool_names={'cancel_pending_order'}
            agent.maintenance_factory=lambda host:AutonomousRetailMaintenance(host,contract,lambda m:steps.pop(0),review)
            agent._reset_runtime()
            self.assertEqual(agent.maintenance.specs['cancel_pending_order']['effects'],{})
            agent.presented_user_id='U';agent.observed_order_ids={'O10'};agent.observed_user_ids={'U'}
            call=Call(id='cancel1',name='cancel_pending_order',arguments=dict(order_id='O10',reason='no longer needed'))
            replies=[Assistant.text(None,tool_calls=[call]),Assistant.text('Cancelled.')]
            def generate(message,state):state.messages.append(message);return replies.pop(0)
            agent._generate_next_message=generate;state=SimpleNamespace(messages=[])
            ask,state=agent.generate_next_message(User(role='user',content='Cancel my order.'),state)
            self.assertIn('TRUSTED ACTION CONFIRMATION',ask.content)
            replay,state=agent.generate_next_message(User(role='user',content='CONFIRM'),state)
            self.assertEqual(replay.tool_calls[0].model_dump(),call.model_dump())
            updated={**db['orders']['O10'],'status':'canceled'}
            done,state=agent.generate_next_message(ToolResult(role='tool',id='cancel1',content=json.dumps(updated),error=False),state)
            self.assertEqual(done.content,'Cancelled.')
            self.assertEqual(agent.state_cache['orders']['O10']['status'],'canceled')
            self.assertFalse(agent.maintenance.jobs)
            self.assertEqual(len(steps),0)


if __name__=='__main__':unittest.main()
