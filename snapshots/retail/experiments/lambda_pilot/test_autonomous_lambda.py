import copy
import unittest
from autonomous_lambda import LambdaLifecycle

TOOL = dict(description='Submit an item only after explicit approval.', effect_schema='submit',
            parameters={'properties':{'item':{'type':'string'}}}, observations={})
SPEC = dict(derivations=[dict(id='consequence',output='approved_item',expression={'atom':'item'},authority='confirm')],
            effects={'submit':dict(argument_bindings={'item':'item'},proof_atoms=['approved_item'],policies=[],budget=1)})
LINKS = {'rule:consequence':['policy'],'effect:submit':['policy','tool:submit']}

def reviewer(messages):
    import json
    data=json.loads(messages[-1]['content'])
    return dict(accepted=True,coverage=[dict(source_id=s,rule_ids=list(LINKS),explanation='fixture') for s in data['sources']])

def model_steps(spec=SPEC, links=LINKS):
    steps=[dict(queries=[dict(tool=t,target='*') for t in ['sources','upstream','downstream']]),
           dict(proposal=dict(diagnosis='extend',explanation='Compile the supplied policy.',next_step='Request approval.',
                evidence=['policy'],edits=[dict(op='replace',path='/'+k,value=v) for k,v in spec.items()],source_links=links))]
    return lambda messages:copy.deepcopy(steps.pop(0))

class LifecycleTests(unittest.TestCase):
    def test_bootstrap_no_initial_rules_or_handwritten_examples(self):
        life=LambdaLifecycle('Require approval.',{'submit':TOOL},model_steps(),reviewer)
        self.assertEqual(life.spec['effects'],{})
        self.assertTrue(life.bootstrap()['result']['applied'])
        self.assertEqual(life.spec,SPEC)
        self.assertFalse(life.pending)

    def test_unknown_evidence_is_rejected(self):
        life=LambdaLifecycle('Require approval.',{'submit':TOOL},lambda m:{},reviewer)
        bad=copy.deepcopy(SPEC);bad['derivations'][0]['expression']={'atom':'invented'}
        self.assertFalse(life.structural_check(bad)['accepted'])

    def test_reviewer_must_cover_every_source(self):
        life=LambdaLifecycle('Require approval.',{'submit':TOOL},lambda m:{},lambda m:dict(accepted=True,coverage=[]))
        self.assertFalse(life.check(SPEC,LINKS)['accepted'])

    def test_rejected_generation_is_not_published(self):
        life=LambdaLifecycle('Require approval.',{'submit':TOOL},model_steps(),lambda m:dict(accepted=False,coverage=[]))
        life.bootstrap()
        self.assertEqual(life.spec['effects'],{})
        self.assertTrue(life.pending)

    def test_runtime_diagnosis_triggers_repair_without_labelled_case(self):
        life=LambdaLifecycle('Require approval.',{'submit':TOOL},model_steps(),reviewer)
        life.pending=False
        life.inspect=lambda event:dict(kind='specification_error',explanation='Confirmation cannot reach the required consequence.')
        self.assertTrue(life.on_event({'reason':'post_confirmation_closure_failed'})['result']['applied'])

    def test_missing_approval_does_not_weaken_rules(self):
        life=LambdaLifecycle('Require approval.',{'submit':TOOL},lambda m:self.fail('unexpected revision'),reviewer)
        life.pending=False
        life.inspect=lambda e:dict(kind='ask',next_step='Request approval.')
        self.assertFalse(life.on_event({'decision':'ask'})['result']['applied'])

    def test_new_tool_and_user_requirement_invalidate_coverage(self):
        life=LambdaLifecycle('Require approval.',{'submit':TOOL},model_steps(),reviewer)
        life.bootstrap()
        life.add_requirement('Only submit blue items.')
        self.assertTrue(life.pending)
        other=copy.deepcopy(TOOL);other['effect_schema']='archive'
        life.add_tool('archive',other)
        self.assertFalse(life.structural_check(SPEC)['accepted'])

    def test_retail_outcome_is_forwarded_to_repair_queue(self):
        from autonomous_retail import AutonomousRetailMaintenance
        from test_task_maintenance import Host
        from types import SimpleNamespace
        host=Host()
        contract=dict(description='Cancel an owned pending order with explicit confirmation.',
                      effect_schema='retail_cancel_effect',parameters={'properties':{'order_id':{},'reason':{}}},
                      observations={'cancel_refund_effect_witness':{},'order_status':{},'order_user_id':{},
                                    'authenticated_user_id':{},'order_observed':{},'refund_projection_valid':{}})
        bridge=AutonomousRetailMaintenance(host,dict(policy='Only cancel owned pending orders after approval.',
                  tools={'cancel_pending_order':contract}),lambda m:{},reviewer)
        host.maintenance=bridge
        bridge.jobs.clear()
        life=bridge.lifecycles['cancel_pending_order']
        life.inspect=lambda event:dict(kind='specification_error',explanation='Confirmation propagation failed.')
        bridge._process_jobs=lambda *a:None
        bridge.after_outcome(SimpleNamespace(decision='block',audit_events=[dict(reason='post_confirmation_closure_failed')]))
        bridge.before_turn(SimpleNamespace(role='assistant',content=''),None)
        self.assertIn('cancel_pending_order',bridge.jobs)
        self.assertEqual(bridge.jobs['cancel_pending_order']['runtime_event']['decision'],'block')

    def test_extension_publishes_new_tool_without_losing_old_effect(self):
        life=LambdaLifecycle('Require approval.',{'submit':TOOL},model_steps(),reviewer)
        life.bootstrap()
        new=copy.deepcopy(TOOL);new['effect_schema']='archive'
        life.add_tool('archive',new)
        expanded=copy.deepcopy(SPEC)
        expanded['effects']['archive']=copy.deepcopy(expanded['effects']['submit'])
        links={**LINKS,'effect:archive':['policy','tool:archive']}
        life.model=model_steps(expanded,links)
        life.inspect=lambda event:dict(kind='coverage_gap',explanation='New registered effect has no specification.')
        self.assertTrue(life.on_event({'type':'tool_registered','name':'archive'})['result']['applied'])
        self.assertEqual(set(life.spec['effects']),{'submit','archive'})

    def test_requirement_is_installed_as_policy_without_minting_approval(self):
        from acg.core import AuthorizationClosureEngine,EffectRequest
        life=LambdaLifecycle('Require approval.',{'submit':TOOL},model_steps(),reviewer)
        life.bootstrap();sid=life.add_requirement('Only submit blue.')
        updated=copy.deepcopy(SPEC)
        updated['effects']['submit']['policies']=[dict(id='blue',expression={'op':'eq','args':[{'atom':'item'},{'const':'blue'}]})]
        links={**LINKS,'effect:submit':['policy',sid],'policy:submit:blue':[sid]}
        life.model=model_steps(updated,links)
        life.inspect=lambda event:dict(kind='coverage_gap',explanation='New restriction is not enforced.')
        self.assertTrue(life.on_event({'type':'user_requirement'})['result']['applied'])
        engine=AuthorizationClosureEngine(life.spec)
        engine.commit_atom('item','blue',kind='commitment',evidence_ids=('user',),authorized=True)
        engine.derive_all()
        self.assertEqual(engine.prepare(EffectRequest('submit',{'item':'blue'})).decision,'ask')

if __name__=='__main__':unittest.main()
