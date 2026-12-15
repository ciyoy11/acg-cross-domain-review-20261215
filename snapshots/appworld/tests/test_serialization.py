from __future__ import annotations

import copy
import unittest

from acg.serialization import (
    SerializationCandidate,
    actionable_witness_repair,
    choose_serialization_candidate,
)

from acg.core import AuthorizationClosureEngine, EffectRequest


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
                "authority": "inherit",
            },
        ],
        "effects": {
            schema_id: {
                "argument_bindings": {"record_id": "record_id"},
                "proof_atoms": ["post_status"],
                "policies": [
                    {
                        "id": f"status_is_{required_status}",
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


def candidate(
    candidate_id: str,
    index: int,
    record_id: str,
    schema_id: str,
    required_status: str,
    post_status: str,
) -> SerializationCandidate:
    return SerializationCandidate(
        candidate_id=candidate_id,
        request=EffectRequest(schema_id, {"record_id": record_id}),
        effect_spec=status_spec(schema_id, required_status, post_status),
        predicted_transition={
            "collection": "records",
            "key_argument": "record_id",
            "field_updates": {"status": {"atom": "post_status"}},
        },
        original_index=index,
    )


class PolicyAwareSerializationTests(unittest.TestCase):
    def test_selects_address_like_effect_before_state_consuming_item_effect(self):
        state = {"records": {"O1": {"status": "pending"}}}
        address = candidate("address", 1, "O1", "address_effect", "pending", "pending")
        item = candidate("item", 0, "O1", "item_effect", "pending", "pending_modified")
        choice = choose_serialization_candidate(
            [item, address], state_cache=state, witness_fields={}
        )
        self.assertEqual(choice.decision, "select")
        self.assertEqual(choice.selected_candidate_id, "address")
        self.assertEqual(choice.remaining_feasible_after, {"item": 0, "address": 1})

    def test_destructive_exchange_return_tie_fails_closed(self):
        state = {"records": {"O1": {"status": "delivered"}}}
        exchange = candidate(
            "exchange", 0, "O1", "exchange_effect", "delivered", "exchange_requested"
        )
        returned = candidate(
            "return", 1, "O1", "return_effect", "delivered", "return_requested"
        )
        choice = choose_serialization_candidate(
            [exchange, returned], state_cache=state, witness_fields={}
        )
        self.assertEqual(choice.decision, "block")
        self.assertEqual(choice.reason, "destructive_ordering_tie_requires_repair")

    def test_independent_records_preserve_every_effect_and_use_original_order(self):
        state = {
            "records": {
                "O1": {"status": "pending"},
                "O2": {"status": "pending"},
            }
        }
        first = candidate("first", 0, "O1", "cancel_1", "pending", "cancelled")
        second = candidate("second", 1, "O2", "cancel_2", "pending", "cancelled")
        choice = choose_serialization_candidate(
            [first, second], state_cache=state, witness_fields={}
        )
        self.assertEqual(choice.decision, "select")
        self.assertEqual(choice.selected_candidate_id, "first")
        self.assertEqual(choice.remaining_feasible_after, {"first": 1, "second": 1})

    def test_actionable_identity_repair_lists_only_native_witness_producers(self):
        proof = {
            "policy_results": [
                {
                    "policy_id": "authenticated_user_matches_target",
                    "state": "unknown",
                }
            ]
        }
        spec = {
            "policy_repairs": {
                "authenticated_user_matches_target": ["authenticated_user_id"]
            }
        }
        manifest = {
            "tools": {
                "find_identity": {
                    "kind": "witness",
                    "bindings": [
                        {
                            "atom_template": "authenticated_user_id",
                            "value_path": "$",
                        }
                    ],
                },
                "get_record": {
                    "kind": "witness",
                    "bindings": [
                        {"atom_template": "observed_user_id", "value_path": "$.id"}
                    ],
                },
            }
        }
        repair = actionable_witness_repair(
            policy_decision_proof=proof,
            effect_spec=spec,
            tool_manifest=manifest,
        )
        self.assertEqual(repair["required_witness_atoms"], ["authenticated_user_id"])
        self.assertEqual(
            repair["native_witness_tools"],
            {"authenticated_user_id": ["find_identity"]},
        )
        self.assertFalse(repair["free_text_can_satisfy"])

    def test_pairwise_inequality_blocks_any_noop_member(self):
        spec = {
            "schema": "authorization-closure-declarative-effect-spec-v1",
            "derivations": [
                {
                    "id": "pairs",
                    "output": "pairs",
                    "expression": {
                        "op": "zip_records",
                        "args": [
                            {"atom": "old_ids"},
                            {"atom": "new_ids"},
                            {"const": "old"},
                            {"const": "new"},
                        ],
                    },
                    "authority": "inherit",
                },
                {
                    "id": "pair_changes",
                    "output": "pair_changes",
                    "expression": {
                        "op": "map_records",
                        "rows": {"atom": "pairs"},
                        "var": "pair",
                        "template": {
                            "op": "not",
                            "args": [
                                {
                                    "op": "eq",
                                    "args": [
                                        {
                                            "op": "map_get",
                                            "args": [
                                                {"local": "pair"},
                                                {"const": "old"},
                                            ],
                                        },
                                        {
                                            "op": "map_get",
                                            "args": [
                                                {"local": "pair"},
                                                {"const": "new"},
                                            ],
                                        },
                                    ],
                                }
                            ],
                        },
                    },
                    "authority": "inherit",
                },
            ],
            "effects": {
                "replace": {
                    "argument_bindings": {"old_ids": "old_ids", "new_ids": "new_ids"},
                    "proof_atoms": ["pairs"],
                    "policies": [
                        {
                            "id": "every_member_changes",
                            "expression": {
                                "op": "all",
                                "args": [{"atom": "pair_changes"}],
                            },
                        }
                    ],
                    "budget": 1,
                }
            },
        }
        engine = AuthorizationClosureEngine(copy.deepcopy(spec))
        engine.ingest_event(
            {
                "event_type": "commitment",
                "fields": {"old_ids": ["A", "B"], "new_ids": ["A", "C"]},
                "evidence_ids": ["confirm"],
            }
        )
        decision = engine.prepare(
            EffectRequest("replace", {"old_ids": ["A", "B"], "new_ids": ["A", "C"]})
        )
        self.assertEqual(decision.decision, "block")
        self.assertEqual(decision.reason, "policy_refuted")


if __name__ == "__main__":
    unittest.main()
