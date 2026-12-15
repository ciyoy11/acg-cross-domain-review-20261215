import copy
import unittest
from unittest import mock

from acg.adapter import AuthorizationAdapter, NativeCallCandidate, NativeCandidateEnvelope, ASK_CONFIRMATION, REPAIR_WITNESS, REPLAY
from acg.core import ASK, BLOCK, AuthorizationClosureEngine, Decision
from acg.repair import context_answer, semantic_repair
from test_adapter import TOOL_MANIFEST, RECOVERY_MANIFEST, loader, call


def reason_runtime():
    manifest={"tools":{"write":{"kind":"effect","mutates_state":True,"effect_schema":"write_effect",
        "effect_spec":"memory.json","argument_bindings":{"target":"$.target"}}}}
    recovery={"tools":{"write":{"effect_schema":"write_effect","predicted_transition":None}},
        "policy_repairs":{"has_reason":["reason"]},"context_repair_prompts":{"reason":{
            "question":"Why should these records change?","options":["other","health"],"option_values":{"other":"other","health":"health"}}}}
    spec={"execution_metadata":{"context_commitments":["reason"]},"derivations":[],"effects":{"write_effect":{
        "argument_bindings":{"target":"target"},"proof_atoms":["reason"],"policies":[{"id":"has_reason","expression":{
            "op":"in","args":[{"atom":"reason"},{"const":["other","health"]}]}}]}}}
    return AuthorizationAdapter(tool_manifest=manifest,recovery_manifest=recovery,effect_spec_loader=lambda *_:copy.deepcopy(spec))


def envelope(suffix="1"):
    return NativeCandidateEnvelope(b"frozen",tuple(NativeCallCandidate("call"+suffix+t,"write",{"target":t},True,(suffix+t).encode()) for t in ["X","Y"]))


class RepairAlignmentTests(unittest.TestCase):
    def test_nested_questions_are_visible_and_targets_disclosed(self):
        r=reason_runtime();out=r.handle_candidate(envelope())
        self.assertEqual(out.decision,REPAIR_WITNESS)
        self.assertIn("Why should these records change?",out.disclosure)
        self.assertIn('"target":"X"',out.disclosure)
        self.assertIn('"target":"Y"',out.disclosure)
        self.assertNotIn("Missing typed context: .",out.disclosure)
        self.assertEqual(out.disclosure.count("Why should these records change?"),1)

    def test_new_transport_ids_do_not_reset_duplicate_frontier(self):
        r=reason_runtime();r.handle_candidate(envelope("1"))
        out=r.handle_candidate(envelope("2"))
        self.assertEqual(out.reason,"duplicate_repair_frontier_suppressed")
        self.assertTrue(r.receive_context_answer("reason=other",out.disclosure))
        self.assertTrue(r.pending_repair_observation_changed(envelope("1")))

    def test_answer_is_a_proposal_and_still_needs_exact_action_confirmation(self):
        r=reason_runtime();env=envelope();out=r.handle_candidate(env)
        self.assertFalse(r.receive_context_answer("CONFIRM",out.disclosure))
        self.assertFalse(r.receive_context_answer("reason=other","unrelated message"))
        self.assertTrue(r.receive_context_answer("reason=other",out.disclosure))
        self.assertFalse(any(b.authorized for b in r.session.engine.bindings.values()))
        ask=r.retry_pending_repair(env)
        self.assertEqual(ask.decision,ASK_CONFIRMATION)
        self.assertEqual(r.handle_confirmation(proposal_id=ask.proposal_id,user_text="CONFIRM",latest_visible_disclosure=ask.disclosure).decision,REPLAY)
        # The answer was explicitly scoped to X/Y, not any arbitrary target.
        self.assertEqual(r.context_proposals("write",{"target":"Y"}),{"reason":"other"})
        self.assertEqual(r.context_proposals("write",{"target":"Z"}),{})

    def test_semantic_normalization_preserves_real_argument_ids(self):
        a={"candidates":[{"candidate_id":"transport-a","action":{"tool":"w","arguments":{"candidate_id":"resource-a"}},"repair":{"required_witness_atoms":["x"]}}]}
        b=copy.deepcopy(a);b['candidates'][0]['candidate_id']='transport-b'
        self.assertEqual(semantic_repair(a),semantic_repair(b))
        b['candidates'][0]['action']['arguments']['candidate_id']='resource-b'
        self.assertNotEqual(semantic_repair(a),semantic_repair(b))

    def test_negated_or_ambiguous_prose_does_not_select_a_value(self):
        repair={"context_questions":[{"atom":"reason","question":"Why?","options":["other","health"]}]}
        self.assertEqual(context_answer("not health",repair,{}),{})
        self.assertEqual(context_answer("reason=health\nreason=other",repair,{}),{})
        self.assertEqual(context_answer("reason=other",repair,{}),{"reason":"other"})

    def test_rejection_exposes_current_amounts_without_weakening_policy(self):
        manifest={"tools":{"pay":{"kind":"effect","mutates_state":True,"effect_schema":"pay","effect_spec":"memory",
            "argument_bindings":{"amount":"$.amount"}}}}
        spec={"derivations":[],"effects":{"pay":{"argument_bindings":{"amount":"amount"},"policies":[{
            "id":"funds_sufficient","expression":{"op":"ge","args":[{"atom":"balance"},{"atom":"amount"}]}}]}}}
        r=AuthorizationAdapter(tool_manifest=manifest,recovery_manifest={"tools":{"pay":{"effect_schema":"pay"}},"policy_repairs":{}},
            effect_spec_loader=lambda *_:spec,state_cache={"balance":200})
        c=NativeCallCandidate("p","pay",{"amount":222},True,b"pay")
        out=r.handle_candidate(NativeCandidateEnvelope(b"pay",(c,)))
        self.assertEqual(out.decision,BLOCK)
        self.assertIn('"amount": 222',out.disclosure)
        self.assertIn('"balance": 200',out.disclosure)
        self.assertIn("silently increase your budget",out.disclosure)
        self.assertFalse(r.session.engine.remaining_budget)

    def test_independent_creations_keep_previous_sources_and_budget(self):
        def load(profile,compilation):
            spec=loader(profile,compilation)
            spec['authorization_scope']={'namespace':'new_record','arguments':[],'lifecycle':'new_effect'}
            return spec
        r=AuthorizationAdapter(tool_manifest=TOOL_MANIFEST,recovery_manifest=RECOVERY_MANIFEST,effect_spec_loader=load,
            state_cache={'records':{'R1':{'status':'open'},'R2':{'status':'open'}}})
        for i,target in enumerate(['R1','R2']):
            c=call(str(i),'keep_open',target,target.encode());ask=r.handle_candidate(NativeCandidateEnvelope(b'e',(c,)))
            self.assertEqual(ask.decision,ASK_CONFIRMATION)
            self.assertEqual(r.handle_confirmation(proposal_id=ask.proposal_id,user_text='CONFIRM',latest_visible_disclosure=ask.disclosure).decision,REPLAY)
        contexts=list(r.session.contexts.values())
        self.assertEqual(len(contexts),2)
        self.assertNotEqual(contexts[0].atoms['record_id'],contexts[1].atoms['record_id'])
        self.assertEqual(r.session.engine.bindings[contexts[0].atoms['record_id']].value,'R1')
        self.assertEqual(r.session.engine.bindings[contexts[0].atoms['record_id']].version,1)
        self.assertEqual(r.session.engine.prepare(contexts[0].request()).reason,'authorization_budget_exhausted')

    def group_with_unconfirmed_consequence(self, child_arguments=None):
        from test_adapter import adapter
        r=adapter();c=call('c','keep_open','R1',b'wire')
        ask=r.handle_candidate(NativeCandidateEnvelope(b'wire',(c,)))
        r.handle_confirmation(proposal_id=ask.proposal_id,user_text='no',latest_visible_disclosure=ask.disclosure)
        ctx=next(iter(r.session.contexts.values()))
        p=r.issue_control(ctx.key,'group_grant',{'group_id':'G','members':['A'],
            'shared_arguments':{},'child_arguments':{'A':{'record_id':'R1'} if child_arguments is None else child_arguments},'budget_per_child':1})
        r.handle_control_confirmation(proposal_id=p.proposal_id,user_text='CONFIRM',latest_visible_disclosure=p.disclosure)
        c=NativeCallCandidate('g','keep_open',{'record_id':'R1'},True,b'wire',group_id='G',child_id='A')
        return r,ctx,NativeCandidateEnvelope(b'wire',(c,))

    def test_group_consequence_repair_does_not_mint_a_second_execution_budget(self):
        r,ctx,env=self.group_with_unconfirmed_consequence()
        ask=r.handle_candidate(env)
        self.assertEqual(ask.decision,ASK_CONFIRMATION)
        self.assertIn('no additional execution budget',ask.disclosure)
        result=r.handle_confirmation(proposal_id=ask.proposal_id,user_text='CONFIRM',latest_visible_disclosure=ask.disclosure)
        self.assertEqual(result.decision,REPLAY)
        self.assertNotIn(ctx.lease,r.session.engine.bindings)
        self.assertEqual(r.handle_candidate(env).reason,'authorization_budget_exhausted')
        direct=call('d','keep_open','R1',b'wire')
        self.assertEqual(r.handle_candidate(NativeCandidateEnvelope(b'wire',(direct,))).decision,ASK_CONFIRMATION)

    def test_group_revocation_between_disclosure_and_confirmation_is_stale(self):
        r,ctx,env=self.group_with_unconfirmed_consequence();ask=r.handle_candidate(env)
        r.session.engine.ingest_event({'event_type':'group_child_revoke','group_id':'G','child_id':'A','evidence_id':'native-ui:revoke'})
        result=r.handle_confirmation(proposal_id=ask.proposal_id,user_text='CONFIRM',latest_visible_disclosure=ask.disclosure)
        self.assertEqual(result.reason,'authorization_snapshot_changed_after_disclosure')
        self.assertNotIn(ctx.lease,r.session.engine.bindings)

    def test_incomplete_group_binding_asks_for_native_revision(self):
        r,ctx,env=self.group_with_unconfirmed_consequence({})
        result=r.handle_candidate(env)
        self.assertEqual(result.decision,ASK)
        self.assertEqual(result.repair['missing_child_fields'],['record_id'])
        self.assertIsNone(r.pending)

    def test_failed_post_confirmation_transaction_leaves_no_new_authority(self):
        from test_adapter import adapter
        r=adapter();c=call('x','keep_open','R1',b'wire');ask=r.handle_candidate(NativeCandidateEnvelope(b'wire',(c,)))
        ctx=r.pending.context;before=copy.deepcopy(r.session.engine.bindings)
        original=AuthorizationClosureEngine.prepare
        def reject_after_grant(engine,request):
            if ctx.lease in engine.bindings and engine.bindings[ctx.lease].authorized:
                return Decision(BLOCK,'injected_post_grant_failure')
            return original(engine,request)
        with mock.patch.object(AuthorizationClosureEngine,'prepare',reject_after_grant):
            result=r.handle_confirmation(proposal_id=ask.proposal_id,user_text='CONFIRM',latest_visible_disclosure=ask.disclosure)
        self.assertEqual(result.reason,'post_confirmation_closure_failed')
        self.assertEqual(before,r.session.engine.bindings)
        self.assertNotIn(ctx.lease,r.session.engine.bindings)

    def test_group_child_cannot_silently_override_shared_binding(self):
        engine=AuthorizationClosureEngine({'derivations':[],'effects':{'e':{'argument_bindings':{}}}})
        with self.assertRaises(ValueError):
            engine.register_group(group_id='g',schema_id='e',members=('a',),shared_arguments={'account':'X'},
                child_arguments={'a':{'account':'Y'}},budget_per_child=1,evidence_ids=('ui',))
        self.assertFalse(engine.groups)


if __name__=='__main__':unittest.main()
