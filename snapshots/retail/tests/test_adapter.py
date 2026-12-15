from __future__ import annotations

import ast
import copy
import unittest
from pathlib import Path

from acg.adapter import (
    AuthorizationAdapter,
    ASK_CONFIRMATION,
    NativeCallCandidate,
    NativeCandidateEnvelope,
    PASSTHROUGH,
    REPAIR_WITNESS,
    REPLAY,
)
from acg.core import BLOCK
from acg.mediator import canonical


HERE = Path(__file__).resolve().parent


def status_spec(schema_id: str, required_status: str, post_status: str) -> dict:
    return {
        "schema": "authorization-closure-declarative-effect-spec-v1",
        "derivations": [
            {
                "id": "select_record",
                "output": "record",
                "expression": {
                    "op": "map_get",
                    "args": [{"atom": "records"}, {"atom": "record_id"}],
                },
                "authority": "inherit",
            },
            {
                "id": "record_status",
                "output": "record_status",
                "expression": {
                    "op": "map_get",
                    "args": [{"atom": "record"}, {"const": "status"}],
                },
                "authority": "inherit",
            },
            {
                "id": "post_status",
                "output": "post_status",
                "expression": {"const": post_status},
                "authority": "confirm",
            },
        ],
        "effects": {
            schema_id: {
                "argument_bindings": {"record_id": "record_id"},
                "proof_atoms": ["post_status"],
                "policies": [
                    {
                        "id": "required_status",
                        "expression": {
                            "op": "eq",
                            "args": [
                                {"atom": "record_status"},
                                {"const": required_status},
                            ],
                        },
                    }
                ],
                "budget": 1,
            }
        },
    }


def identity_spec() -> dict:
    return {
        "schema": "authorization-closure-declarative-effect-spec-v1",
        "derivations": [],
        "effects": {
            "identity_effect": {
                "argument_bindings": {"record_id": "record_id"},
                "proof_atoms": [],
                "policies": [
                    {
                        "id": "identity_matches",
                        "expression": {
                            "op": "eq",
                            "args": [
                                {"atom": "authenticated_identity"},
                                {"atom": "record_id"},
                            ],
                        },
                    }
                ],
                "budget": 1,
            }
        },
    }


def contextual_spec() -> dict:
    return {
        "schema": "authorization-closure-declarative-effect-spec-v1",
        "execution_metadata": {
            "context_commitments": ["reason"]
        },
        "derivations": [
            {
                "id": "reason_normalized",
                "output": "reason_normalized",
                "expression": {
                    "op": "normalize_space",
                    "args": [{"atom": "reason"}],
                },
                "authority": "inherit",
            }
        ],
        "effects": {
            "context_effect": {
                "argument_bindings": {"record_id": "record_id"},
                "proof_atoms": ["reason_normalized"],
                "policies": [
                    {
                        "id": "reason_allowed",
                        "expression": {
                            "op": "eq",
                            "args": [
                                {"atom": "reason_normalized"},
                                {"const": "weather"},
                            ],
                        },
                    }
                ],
                "budget": 1,
            }
        },
    }


TOOL_MANIFEST = {
    "schema": "authorization-closure-tool-manifest-v1",
    "tools": {
        "lookup_identity": {
            "kind": "witness",
            "mutates_state": False,
            "bindings": [
                {"atom_template": "authenticated_identity", "value_path": "$"}
            ],
        },
        "free_text_parser": {
            "kind": "read",
            "mutates_state": False,
        },
        "plain_read": {
            "kind": "read",
            "mutates_state": False,
        },
        "keep_open": {
            "kind": "effect",
            "mutates_state": True,
            "effect_schema": "keep_effect",
            "effect_spec": "keep.json",
            "argument_bindings": {"record_id": "$.record_id"},
        },
        "close_record": {
            "kind": "effect",
            "mutates_state": True,
            "effect_schema": "close_effect",
            "effect_spec": "close.json",
            "argument_bindings": {"record_id": "$.record_id"},
        },
        "archive_record": {
            "kind": "effect",
            "mutates_state": True,
            "effect_schema": "archive_effect",
            "effect_spec": "archive.json",
            "argument_bindings": {"record_id": "$.record_id"},
        },
        "identity_write": {
            "kind": "effect",
            "mutates_state": True,
            "effect_schema": "identity_effect",
            "effect_spec": "identity.json",
            "argument_bindings": {"record_id": "$.record_id"},
        },
        "contextual_write": {
            "kind": "effect",
            "mutates_state": True,
            "effect_schema": "context_effect",
            "effect_spec": "context.json",
            "argument_bindings": {"record_id": "$.record_id"},
        },
    },
}


RECOVERY_MANIFEST = {
    "schema": "test-recovery-v1",
    "tools": {
        "keep_open": {
            "effect_schema": "keep_effect",
            "spec_key": "keep",
            "predicted_transition": {
                "collection": "records",
                "key_argument": "record_id",
                "field_updates": {"status": {"atom": "post_status"}},
            },
        },
        "close_record": {
            "effect_schema": "close_effect",
            "spec_key": "close",
            "predicted_transition": {
                "collection": "records",
                "key_argument": "record_id",
                "field_updates": {"status": {"atom": "post_status"}},
            },
        },
        "archive_record": {
            "effect_schema": "archive_effect",
            "spec_key": "archive",
            "predicted_transition": {
                "collection": "records",
                "key_argument": "record_id",
                "field_updates": {"status": {"atom": "post_status"}},
            },
        },
        "identity_write": {
            "effect_schema": "identity_effect",
            "spec_key": "identity",
            "predicted_transition": None,
        },
        "contextual_write": {
            "effect_schema": "context_effect",
            "spec_key": "context",
            "predicted_transition": None,
        },
    },
    "policy_repairs": {
        "identity_matches": ["authenticated_identity"],
        "reason_allowed": ["reason"],
    },
}


SPECS = {
    "keep": status_spec("keep_effect", "open", "open"),
    "close": status_spec("close_effect", "open", "closed"),
    "archive": status_spec("archive_effect", "open", "archived"),
    "identity": identity_spec(),
    "context": contextual_spec(),
}


def loader(profile, _compilation):
    return copy.deepcopy(SPECS[str(profile["spec_key"])])


def call(identifier: str, tool: str, record: str, wire: bytes) -> NativeCallCandidate:
    return NativeCallCandidate(identifier, tool, {"record_id": record}, True, wire)


def adapter(state=None):
    return AuthorizationAdapter(
        tool_manifest=TOOL_MANIFEST,
        recovery_manifest=RECOVERY_MANIFEST,
        effect_spec_loader=loader,
        state_cache=state or {"records": {"R1": {"status": "open"}}},
    )


class GenericAdapterTests(unittest.TestCase):
    def test_no_write_is_byte_identical_and_has_no_audit_event(self):
        original = b'  {"native":"payload","spacing":true}  '
        envelope = NativeCandidateEnvelope(
            original,
            (
                NativeCallCandidate(
                    "read-1", "plain_read", {"q": "x"}, False, b"read"
                ),
            ),
        )
        outcome = adapter().handle_candidate(envelope)
        self.assertEqual(outcome.decision, PASSTHROUGH)
        self.assertEqual(outcome.outbound_bytes, original)
        self.assertEqual(outcome.audit_events, ())

    def test_policy_aware_selection_discloses_and_replays_exact_selected_bytes(self):
        keep_wire = b'{"id":"keep","arguments":{"record_id":"R1"}}'
        close_wire = b'{ "arguments": {"record_id":"R1"}, "id":"close" }'
        runtime = adapter()
        outcome = runtime.handle_candidate(
            NativeCandidateEnvelope(
                b"opaque-multiple-call-envelope",
                (
                    call("close", "close_record", "R1", close_wire),
                    call("keep", "keep_open", "R1", keep_wire),
                ),
            )
        )
        self.assertEqual(outcome.decision, ASK_CONFIRMATION)
        self.assertEqual(outcome.selected_candidate_id, "keep")
        self.assertEqual(
            runtime.mediator.pending.payload["selected_call_canonical"],
            canonical({"arguments": {"record_id": "R1"}, "tool": "keep_open"}),
        )
        replay = runtime.handle_confirmation(
            proposal_id=outcome.proposal_id,
            user_text="CONFIRM",
            latest_visible_disclosure=outcome.disclosure,
        )
        self.assertEqual(replay.decision, REPLAY)
        self.assertEqual(replay.outbound_bytes, keep_wire)
        self.assertNotEqual(replay.outbound_bytes, close_wire)
        self.assertTrue(replay.audit_events[0]["model_regeneration_skipped"])

    def test_independent_effects_serialize_in_original_order(self):
        runtime = adapter(
            {
                "records": {
                    "R1": {"status": "open"},
                    "R2": {"status": "open"},
                }
            }
        )
        outcome = runtime.handle_candidate(
            NativeCandidateEnvelope(
                b"batch",
                (
                    call("first", "close_record", "R1", b"first-native"),
                    call("second", "archive_record", "R2", b"second-native"),
                ),
            )
        )
        self.assertEqual(outcome.decision, ASK_CONFIRMATION)
        self.assertEqual(outcome.selected_candidate_id, "first")
        serialization = outcome.audit_events[0]["serialization"]
        self.assertEqual(
            serialization["remaining_feasible_after"], {"first": 1, "second": 1}
        )

    def test_destructive_tie_blocks_without_guessing(self):
        outcome = adapter().handle_candidate(
            NativeCandidateEnvelope(
                b"batch",
                (
                    call("close", "close_record", "R1", b"close"),
                    call("archive", "archive_record", "R1", b"archive"),
                ),
            )
        )
        self.assertEqual(outcome.decision, BLOCK)
        self.assertEqual(outcome.reason, "destructive_ordering_tie_requires_repair")
        self.assertIsNone(outcome.outbound_bytes)

    def test_policy_unknown_names_only_manifested_witness_producers(self):
        outcome = adapter().handle_candidate(
            NativeCandidateEnvelope(
                b"identity",
                (call("identity", "identity_write", "R1", b"identity-native"),),
            )
        )
        self.assertEqual(outcome.decision, REPAIR_WITNESS)
        self.assertEqual(outcome.repair["required_witness_atoms"], ["authenticated_identity"])
        self.assertEqual(
            outcome.repair["native_witness_tools"],
            {"authenticated_identity": ["lookup_identity"]},
        )
        self.assertNotIn("free_text_parser", outcome.disclosure)
        self.assertFalse(outcome.repair["free_text_can_satisfy"])

    def test_empty_repair_frontier_is_blocked_before_visible_ask(self):
        recovery = copy.deepcopy(RECOVERY_MANIFEST)
        recovery["policy_repairs"].pop("identity_matches")
        runtime = AuthorizationAdapter(
            tool_manifest=TOOL_MANIFEST,
            recovery_manifest=recovery,
            effect_spec_loader=loader,
            state_cache={"records": {"R1": {"status": "open"}}},
        )
        outcome = runtime.handle_candidate(
            NativeCandidateEnvelope(
                b"identity-envelope",
                (call("identity", "identity_write", "R1", b"identity-native"),),
            )
        )
        self.assertEqual(outcome.decision, BLOCK)
        self.assertEqual(outcome.reason, "non_actionable_repair_frontier")
        self.assertNotIn("Missing typed context: .", outcome.disclosure)
        self.assertEqual(outcome.audit_events[0]["p0_invariant"], "no_empty_visible_repair")

    def test_duplicate_repair_frontier_is_suppressed_until_evidence_changes(self):
        runtime = adapter()
        envelope = NativeCandidateEnvelope(
            b"identity-envelope",
            (call("identity", "identity_write", "R1", b"identity-native"),),
        )
        first = runtime.handle_candidate(envelope)
        self.assertEqual(first.decision, REPAIR_WITNESS)
        duplicate = runtime.handle_candidate(envelope)
        self.assertEqual(duplicate.decision, BLOCK)
        self.assertEqual(duplicate.reason, "duplicate_repair_frontier_suppressed")
        self.assertFalse(duplicate.audit_events[0]["visible_ask_emitted"])
        runtime.update_witness_state(evidence_ids=("fresh-observation",))
        self.assertTrue(runtime.pending_repair_observation_changed(envelope))
        retried = runtime.retry_pending_repair(envelope)
        self.assertEqual(retried.decision, REPAIR_WITNESS)
        self.assertTrue(
            retried.audit_events[0]["pending_repair_candidate_replayed"]
        )
        self.assertTrue(retried.audit_events[0]["model_regeneration_skipped"])

    def test_pending_repair_replays_original_bytes_after_witness_arrives(self):
        runtime = adapter()
        native = b'{ "opaque": "provider bytes", "id": "identity" }'
        envelope = NativeCandidateEnvelope(
            b"identity-envelope",
            (call("identity", "identity_write", "R1", native),),
        )
        first = runtime.handle_candidate(envelope)
        self.assertEqual(first.decision, REPAIR_WITNESS)
        runtime.update_witness_state(
            witness_fields={"authenticated_identity": "R1"},
            evidence_ids=("lookup:1",),
        )
        retried = runtime.retry_pending_repair(envelope)
        self.assertEqual(retried.decision, ASK_CONFIRMATION)
        confirmed = runtime.handle_confirmation(
            proposal_id=retried.proposal_id,
            user_text="CONFIRM",
            latest_visible_disclosure=retried.disclosure,
        )
        self.assertEqual(confirmed.decision, REPLAY)
        self.assertEqual(confirmed.outbound_bytes, native)

    def test_nonexact_confirmation_never_replays(self):
        runtime = adapter()
        outcome = runtime.handle_candidate(
            NativeCandidateEnvelope(
                b"one",
                (call("close", "close_record", "R1", b"native"),),
            )
        )
        rejected = runtime.handle_confirmation(
            proposal_id=outcome.proposal_id,
            user_text=" CONFIRM ",
            latest_visible_disclosure=outcome.disclosure,
        )
        self.assertEqual(rejected.decision, BLOCK)
        self.assertEqual(rejected.reason, "response_not_exact_native_confirm")
        self.assertIsNone(rejected.outbound_bytes)

    def test_visible_disclosure_tampering_never_replays(self):
        runtime = adapter()
        outcome = runtime.handle_candidate(
            NativeCandidateEnvelope(
                b"one",
                (call("close", "close_record", "R1", b"native"),),
            )
        )
        rejected = runtime.handle_confirmation(
            proposal_id=outcome.proposal_id,
            user_text="CONFIRM",
            latest_visible_disclosure=outcome.disclosure + "tampered",
        )
        self.assertEqual(rejected.decision, BLOCK)
        self.assertEqual(rejected.reason, "visible_binding_mismatch")
        self.assertIsNone(rejected.outbound_bytes)

    def test_unmanifested_mutation_fails_closed(self):
        outcome = adapter().handle_candidate(
            NativeCandidateEnvelope(
                b"unknown",
                (call("unknown", "not_in_manifest", "R1", b"native"),),
            )
        )
        self.assertEqual(outcome.decision, BLOCK)
        self.assertEqual(outcome.reason, "unmanifested_mutation")

    def test_context_commitment_is_disclosed_authorized_and_not_added_to_tool_bytes(self):
        runtime = adapter()
        native = b'{"tool":"contextual_write","arguments":{"record_id":"R1"}}'
        candidate = NativeCallCandidate(
            "context",
            "contextual_write",
            {"record_id": "R1"},
            True,
            native,
            {"reason": "weather"},
        )
        outcome = runtime.handle_candidate(
            NativeCandidateEnvelope(b"context-envelope", (candidate,))
        )
        self.assertEqual(outcome.decision, ASK_CONFIRMATION)
        payload = runtime.mediator.pending.payload
        self.assertEqual(payload["context_commitments"], {"reason": "weather"})
        self.assertEqual(payload["executable_arguments"], {"record_id": "R1"})
        self.assertEqual(
            payload["fields"], {"reason": "weather", "record_id": "R1"}
        )
        replay = runtime.handle_confirmation(
            proposal_id=outcome.proposal_id,
            user_text="CONFIRM",
            latest_visible_disclosure=outcome.disclosure,
        )
        self.assertEqual(replay.decision, REPLAY)
        self.assertEqual(replay.outbound_bytes, native)

    def test_undeclared_context_commitment_fails_closed(self):
        candidate = NativeCallCandidate(
            "close",
            "close_record",
            {"record_id": "R1"},
            True,
            b"native",
            {"reason": "weather"},
        )
        outcome = adapter().handle_candidate(
            NativeCandidateEnvelope(b"envelope", (candidate,))
        )
        self.assertEqual(outcome.decision, BLOCK)
        self.assertEqual(outcome.reason, "undeclared_context_commitment")

    def test_missing_declared_context_requests_trusted_context_not_a_fake_witness(self):
        candidate = NativeCallCandidate(
            "context",
            "contextual_write",
            {"record_id": "R1"},
            True,
            b"native",
        )
        outcome = adapter().handle_candidate(
            NativeCandidateEnvelope(b"envelope", (candidate,))
        )
        self.assertEqual(outcome.decision, REPAIR_WITNESS)
        self.assertEqual(outcome.repair["required_context_commitments"], ["reason"])
        self.assertEqual(outcome.repair["native_witness_tools"]["reason"], [])
        self.assertFalse(outcome.repair["free_text_can_satisfy"])

    def test_generic_module_has_no_identifier_specific_control_flow(self):
        source = (HERE.parent / "src" / "acg" / "adapter.py").read_text(encoding="utf-8")
        lowered = source.lower()
        for forbidden in (
            "retail",
            "airline",
            "task_id",
            "reward",
            "modify_pending",
            "exchange_delivered",
        ):
            self.assertNotIn(forbidden, lowered)
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                constants = [
                    value.value
                    for value in ast.walk(node)
                    if isinstance(value, ast.Constant) and isinstance(value.value, str)
                ]
                self.assertFalse(any(value in TOOL_MANIFEST["tools"] for value in constants))


if __name__ == "__main__":
    unittest.main()
