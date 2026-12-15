"""Regression tests through the actual adapter, not only isolated core graphs."""
import copy
import unittest

from acg.adapter import AuthorizationAdapter, NativeCallCandidate, NativeCandidateEnvelope, REPLAY, ASK_CONFIRMATION
from acg.core import AuthorizationClosureEngine, EffectRequest, AUTHORIZE, BLOCK
from test_adapter import TOOL_MANIFEST, RECOVERY_MANIFEST, adapter, loader


def envelope(tool="keep_open", target="R1", context=None):
    return NativeCandidateEnvelope(b"message", (NativeCallCandidate(
        "candidate", tool, {"record_id": target}, True, (tool + target).encode(), context or {}),))


def confirm(runtime, ask):
    return runtime.handle_confirmation(proposal_id=ask.proposal_id, user_text="CONFIRM",
                                       latest_visible_disclosure=ask.disclosure)


class SessionLifecycleTests(unittest.TestCase):
    def test_engine_identity_versions_and_consumption_survive_calls(self):
        runtime = adapter()
        ask = runtime.handle_candidate(envelope())
        engine = runtime.session.engine
        self.assertEqual(confirm(runtime, ask).decision, REPLAY)
        context = next(iter(runtime.session.contexts.values()))
        atom = context.atoms["record_id"]
        version = engine.bindings[atom].version
        self.assertEqual(engine.prepare(context.request()).reason, "authorization_budget_exhausted")
        ask2 = runtime.handle_candidate(envelope())
        self.assertEqual(ask2.decision, ASK_CONFIRMATION)
        self.assertIs(runtime.pending.engine, engine)
        self.assertEqual(engine.bindings[atom].version, version)
        self.assertTrue(any(v == 0 for v in engine.remaining_budget.values()))
        self.assertEqual(confirm(runtime, ask2).decision, REPLAY)
        self.assertEqual(engine.bindings[atom].version, version)
        self.assertEqual(engine.prepare(context.request()).reason, "authorization_budget_exhausted")

    def test_rejected_revision_does_not_change_live_graph(self):
        runtime = adapter()
        ask = runtime.handle_candidate(envelope("contextual_write", context={"reason": "weather"}))
        # Use the fixture's exact allowed reason.
        if ask.decision != ASK_CONFIRMATION:
            return self.fail(ask)
        self.assertEqual(confirm(runtime, ask).decision, REPLAY)
        before = copy.deepcopy(runtime.session.engine.bindings)
        request = envelope("contextual_write", context={"reason": " weather "})
        ask = runtime.handle_candidate(request)
        self.assertEqual(ask.decision, ASK_CONFIRMATION)
        outcome = runtime.handle_confirmation(proposal_id=ask.proposal_id, user_text="no",
                                              latest_visible_disclosure=ask.disclosure)
        self.assertEqual(outcome.decision, BLOCK)
        self.assertEqual(before, runtime.session.engine.bindings)

    def test_new_adapter_is_a_new_session(self):
        one, two = adapter(), adapter()
        confirm(one, one.handle_candidate(envelope()))
        self.assertFalse(two.session.engine.bindings)
        self.assertFalse(two.session.engine.remaining_budget)

    def test_targets_with_same_atom_name_are_isolated(self):
        runtime = adapter({"records": {"R1": {"status": "open"}, "R2": {"status": "open"}}})
        confirm(runtime, runtime.handle_candidate(envelope(target="R1")))
        first = next(iter(runtime.session.contexts.values()))
        before = copy.deepcopy(runtime.session.engine.bindings[first.atoms["record_id"]])
        confirm(runtime, runtime.handle_candidate(envelope(target="R2")))
        self.assertEqual(before, runtime.session.engine.bindings[first.atoms["record_id"]])
        self.assertEqual(len(runtime.session.contexts), 2)

    def test_policy_change_between_disclosure_and_confirm_blocks(self):
        runtime = adapter()
        ask = runtime.handle_candidate(envelope())
        runtime.update_witness_state(state_cache={"records": {"R1": {"status": "closed"}}})
        result = confirm(runtime, ask)
        self.assertEqual(result.reason, "authorization_snapshot_changed_after_disclosure")
        self.assertFalse(runtime.session.engine.remaining_budget)

    def test_identical_observation_is_not_a_new_version(self):
        runtime = adapter()
        ask = runtime.handle_candidate(envelope())
        versions = dict(runtime.session.engine.atom_versions)
        runtime.update_witness_state(state_cache=copy.deepcopy(runtime.state_cache))
        self.assertEqual(versions, runtime.session.engine.atom_versions)
        self.assertEqual(confirm(runtime, ask).decision, REPLAY)

    def test_projector_refresh_replaces_frozen_candidate_without_losing_grant(self):
        runtime = adapter()
        runtime.witness_projector = lambda candidate: {}
        ask = runtime.handle_candidate(envelope())
        runtime.update_witness_state(state_cache=copy.deepcopy(runtime.state_cache))
        self.assertEqual(confirm(runtime, ask).decision, REPLAY)

    def test_no_free_text_authority_or_duplicate_confirmation(self):
        runtime = adapter()
        ask = runtime.handle_candidate(envelope())
        self.assertEqual(confirm(runtime, ask).decision, REPLAY)
        budgets = dict(runtime.session.engine.remaining_budget)
        self.assertEqual(confirm(runtime, ask).decision, BLOCK)
        self.assertEqual(budgets, runtime.session.engine.remaining_budget)

    def test_proof_includes_policy_ancestors(self):
        runtime = adapter()
        result = confirm(runtime, runtime.handle_candidate(envelope()))
        proof = result.audit_events[0]["proof"]
        names = {atom.rsplit(":", 1)[-1] for atom in proof["binding_versions"]}
        self.assertTrue({"records", "record", "record_status", "record_id"}.issubset(names))
        self.assertTrue(result.audit_events[0]["authorization_events"])

    def test_shared_resource_sources_across_schemas(self):
        def shared_loader(profile, compilation):
            spec = loader(profile, compilation)
            spec["authorization_scope"] = {"namespace": "record", "arguments": ["record_id"]}
            return spec
        runtime = AuthorizationAdapter(tool_manifest=TOOL_MANIFEST, recovery_manifest=RECOVERY_MANIFEST,
            effect_spec_loader=shared_loader, state_cache={"records": {"R1": {"status": "open"}}})
        confirm(runtime, runtime.handle_candidate(envelope()))
        one = next(iter(runtime.session.contexts.values()))
        runtime.handle_candidate(envelope("close_record"))
        two = list(runtime.session.contexts.values())[1]
        self.assertEqual(one.atoms["record_id"], two.atoms["record_id"])
        self.assertNotEqual(one.atoms["post_status"], two.atoms["post_status"])


def control(runtime, context, kind, payload):
    proposal = runtime.issue_control(context.key, kind, payload)
    return runtime.handle_control_confirmation(proposal_id=proposal.proposal_id, user_text="CONFIRM",
                                               latest_visible_disclosure=proposal.disclosure)


class NativeControlTests(unittest.TestCase):
    def test_argument_revision_cannot_reuse_or_refill_an_old_execution_lease(self):
        def simple_loader(profile, compilation):
            spec = loader(profile, compilation)
            spec["derivations"] = []
            effect = spec["effects"][compilation.request.schema_id]
            effect.update(policies=[], proof_atoms=[], budget=5)
            spec["authorization_scope"] = {"namespace": "explicit-session-operation", "arguments": []}
            return spec
        runtime = AuthorizationAdapter(tool_manifest=TOOL_MANIFEST, recovery_manifest=RECOVERY_MANIFEST,
                                       effect_spec_loader=simple_loader)
        confirm(runtime, runtime.handle_candidate(envelope(target="R1")))
        context = next(iter(runtime.session.contexts.values()))
        self.assertEqual(runtime.session.engine.prepare(context.request()).reason, "authorization_budget_exhausted")
        control(runtime, context, "revision", {"fields": {"record_id": "R2"}})
        changed_request = EffectRequest(context.schema, {"record_id": "R2"})
        self.assertNotEqual(runtime.session.engine.prepare(changed_request).decision, AUTHORIZE)
        ask = runtime.handle_candidate(envelope(target="R2"))
        self.assertEqual(ask.decision, ASK_CONFIRMATION)
        self.assertEqual(confirm(runtime, ask).decision, REPLAY)
        self.assertTrue(all(v == 0 for v in runtime.session.engine.remaining_budget.values()))

    def test_child_reference_without_group_is_blocked_before_confirmation(self):
        runtime = adapter()
        candidate = NativeCallCandidate("g", "keep_open", {"record_id": "R1"}, True, b"wire", child_id="A")
        result = runtime.handle_candidate(NativeCandidateEnvelope(b"m", (candidate,)))
        self.assertEqual(result.reason, "incomplete_group_reference")
        self.assertIsNone(runtime.pending)

    def test_revision_invalidates_descendants_and_preserves_other_target(self):
        runtime = adapter({"records": {"R1": {"status": "open"}, "R2": {"status": "open"}}})
        confirm(runtime, runtime.handle_candidate(envelope("contextual_write", "R1", {"reason": "weather"})))
        first = next(iter(runtime.session.contexts.values()))
        confirm(runtime, runtime.handle_candidate(envelope("contextual_write", "R2", {"reason": "weather"})))
        second = list(runtime.session.contexts.values())[1]
        preserved = copy.deepcopy(runtime.session.engine.bindings[second.atoms["reason_normalized"]])
        version = runtime.session.engine.bindings[first.atoms["reason"]].version
        result = control(runtime, first, "revision", {"fields": {"reason": "health"}})
        self.assertEqual(result.decision, AUTHORIZE)
        event = result.audit_events[0]["authorization_events"][0]
        self.assertIn(first.atoms["reason_normalized"], event["invalidated_atoms"])
        self.assertEqual(runtime.session.engine.bindings[first.atoms["reason"]].version, version + 1)
        self.assertEqual(preserved, runtime.session.engine.bindings[second.atoms["reason_normalized"]])
        result = control(runtime, first, "revoke", {"atoms": ["reason"]})
        self.assertFalse(runtime.session.engine.bindings[first.atoms["reason_normalized"]].active)

    def test_control_needs_its_exact_disclosure(self):
        runtime = adapter()
        confirm(runtime, runtime.handle_candidate(envelope()))
        context = next(iter(runtime.session.contexts.values()))
        before = copy.deepcopy(runtime.session.engine.bindings)
        proposal = runtime.issue_control(context.key, "revoke", {"atoms": ["record_id"]})
        result = runtime.handle_control_confirmation(proposal_id=proposal.proposal_id, user_text="CONFIRM",
                                                     latest_visible_disclosure="approved")
        self.assertEqual(result.decision, BLOCK)
        self.assertEqual(before, runtime.session.engine.bindings)

    def group_runtime(self):
        def simple_loader(profile, compilation):
            spec = loader(profile, compilation)
            spec["derivations"] = []
            effect = spec["effects"][compilation.request.schema_id]
            effect["policies"] = []
            effect["proof_atoms"] = []
            spec["authorization_scope"] = {"namespace": "record", "arguments": ["record_id"]}
            return spec
        runtime = AuthorizationAdapter(tool_manifest=TOOL_MANIFEST, recovery_manifest=RECOVERY_MANIFEST,
                                       effect_spec_loader=simple_loader)
        confirm(runtime, runtime.handle_candidate(envelope()))
        context = next(iter(runtime.session.contexts.values()))
        result = control(runtime, context, "group_grant", {"group_id": "G", "members": ["A", "B"],
            "child_arguments": {"A": {"record_id": "R1"}, "B": {"record_id": "R2"}}, "budget_per_child": 1})
        self.assertEqual(result.decision, AUTHORIZE)
        return runtime, context

    def group_call(self, runtime, child, target):
        candidate = NativeCallCandidate("g", "keep_open", {"record_id": target}, True, target.encode(),
                                        group_id="G", child_id=child)
        return runtime.handle_candidate(NativeCandidateEnvelope(b"g", (candidate,)))

    def test_group_cross_call_consumption_membership_and_target_binding(self):
        runtime, context = self.group_runtime()
        self.assertEqual(self.group_call(runtime, "A", "R2").reason, "group_child_binding_mismatch")
        self.assertEqual(self.group_call(runtime, "C", "R3").reason, "child_not_in_group")
        self.assertEqual(self.group_call(runtime, "A", "R1").decision, REPLAY)
        self.assertEqual(self.group_call(runtime, "A", "R1").reason, "authorization_budget_exhausted")
        self.assertEqual(self.group_call(runtime, "B", "R2").decision, REPLAY)
        self.assertEqual(runtime.session.engine.groups["G"].remaining_budget, {"A": 0, "B": 0})

    def test_group_child_revoke_preserves_sibling(self):
        runtime, context = self.group_runtime()
        result = control(runtime, context, "group_child_revoke", {"group_id": "G", "child_id": "A"})
        self.assertEqual(result.decision, AUTHORIZE)
        self.assertEqual(self.group_call(runtime, "A", "R1").reason, "child_authorization_revoked")
        self.assertEqual(self.group_call(runtime, "B", "R2").decision, REPLAY)
        self.assertTrue(runtime.session.engine.groups["G"].revoked_children)

    def test_shared_revision_does_not_reset_consumed_child(self):
        runtime, context = self.group_runtime()
        self.group_call(runtime, "A", "R1")
        control(runtime, context, "group_shared_revision", {"group_id": "G", "shared_arguments": {}})
        self.assertEqual(self.group_call(runtime, "A", "R1").reason, "authorization_budget_exhausted")
        self.assertEqual(self.group_call(runtime, "B", "R2").decision, REPLAY)


class CoreCommitFreshnessTests(unittest.TestCase):
    def engine(self):
        spec = {"derivations": [{"id": "cost", "output": "cost", "expression": {"atom": "price"},
                "authority": {"mode": "bounded", "predicate": {"op": "le", "args": [{"local": "derived"}, {"atom": "limit"}]}}}],
                "effects": {"pay": {"argument_bindings": {"amount": "cost"},
                           "policies": [{"expression": {"atom": "open"}}]}}}
        engine = AuthorizationClosureEngine(spec)
        engine.ingest_event({"event_type": "commitment", "fields": {"price": 10, "limit": 20}, "evidence_ids": ["user"]})
        engine.ingest_event({"event_type": "witness", "fields": {"open": True}, "evidence_ids": ["db"]})
        return engine

    def test_bound_predicate_is_dependency_even_when_value_unchanged(self):
        engine = self.engine()
        prepared = engine.prepare(EffectRequest("pay", {"amount": 10}))
        self.assertEqual(prepared.decision, AUTHORIZE)
        event = engine.ingest_event({"event_type": "revision", "fields": {"limit": 5}, "evidence_ids": ["user2"]})
        self.assertIn("cost", event["invalidated_atoms"])
        self.assertFalse(engine.bindings["cost"].authorized)
        self.assertEqual(engine.commit(prepared.reservation_id).decision, BLOCK)

    def test_policy_only_change_invalidates_prepared_execution(self):
        engine = self.engine()
        prepared = engine.prepare(EffectRequest("pay", {"amount": 10}))
        engine.ingest_event({"event_type": "witness", "fields": {"open": False}, "evidence_ids": ["db2"]})
        self.assertEqual(engine.commit(prepared.reservation_id).decision, BLOCK)

    def test_bounded_predicate_forward_reference_rejected(self):
        spec = self.engine().spec
        spec["derivations"].append({"id": "limit", "output": "limit", "expression": {"const": 5}})
        with self.assertRaises(ValueError):
            AuthorizationClosureEngine(spec)
