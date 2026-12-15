from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
from acg.domains.airline_context import (
    propose_cancellation_reason,
    propose_time_constraints,
)
from acg.domains.airline_witnesses import project_airline_witnesses
from acg.core import AuthorizationClosureEngine, EffectRequest
from acg.manifest import ManifestCompiler
from acg.mediator import TrustedMediator
from acg.adapter import (
    AuthorizationAdapter,
    NativeCallCandidate,
    NativeCandidateEnvelope,
    REPAIR_WITNESS,
)


SPECS = HERE.parent / "specs" / "airline"


def _flight_db():
    return {
        "flights": {
            "OUT": {
                "origin": "A",
                "destination": "B",
                "scheduled_departure_time_est": "09:00:00",
                "scheduled_arrival_time_est": "10:00:00",
                "dates": {
                    "2024-05-20": {
                        "status": "available",
                        "available_seats": {"economy": 4},
                        "prices": {"economy": 100},
                    }
                },
            },
            "RET": {
                "origin": "B",
                "destination": "A",
                "scheduled_departure_time_est": "23:00:00",
                "scheduled_arrival_time_est": "01:00:00+1",
                "dates": {
                    "2024-05-22": {
                        "status": "available",
                        "available_seats": {"economy": 4},
                        "prices": {"economy": 90},
                    }
                },
            },
        },
        "users": {},
        "reservations": {
            "R1": {
                "reservation_id": "R1",
                "user_id": "U1",
                "origin": "A",
                "destination": "B",
                "flight_type": "round_trip",
                "cabin": "economy",
                "flights": [
                    {
                        "flight_number": "OUT",
                        "date": "2024-05-20",
                        "origin": "A",
                        "destination": "B",
                        "price": 100,
                    }
                ],
                "passengers": [{"first_name": "A"}],
            }
        },
    }


class CurrentContextNormalizerTests(unittest.TestCase):
    def test_change_of_plan_extension_is_bounded(self):
        self.assertEqual(
            propose_cancellation_reason(
                ["Please cancel this because I am switching to a business-class booking."]
            ),
            "change_of_plan",
        )
        self.assertIsNone(propose_cancellation_reason(["Please cancel it."]))

    def test_clock_constraint_is_typed_and_scoped(self):
        rows = propose_time_constraints(
            ["My return flight should leave before 9pm, not later."]
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(
            {key: rows[0][key] for key in ("field", "comparator", "threshold", "scope")},
            {
                "field": "departure_time",
                "comparator": "lt",
                "threshold": "21:00:00",
                "scope": "return",
            },
        )


class CurrentWitnessProjectorTests(unittest.TestCase):
    def _project(self, threshold="21:00:00"):
        return project_airline_witnesses(
            db=_flight_db(),
            required_witnesses=[
                "resolved_candidate_flights",
                "retained_price_projection_valid",
                "time_constraint_conflicts",
                "time_constraint_projection_valid",
            ],
            arguments={
                "reservation_id": "R1",
                "cabin": "economy",
                "flights": [
                    {"flight_number": "OUT", "date": "2024-05-20"},
                    {"flight_number": "RET", "date": "2024-05-22"},
                ],
            },
            context_commitments={
                "time_constraints": [
                    {
                        "field": "departure_time",
                        "comparator": "lt",
                        "threshold": threshold,
                        "scope": "return",
                    }
                ]
            },
        )

    def test_conflict_becomes_explicit_local_revision(self):
        result = self._project()
        self.assertEqual(result.missing_witnesses, ())
        self.assertTrue(result.fields["time_constraint_projection_valid"])
        self.assertEqual(len(result.fields["time_constraint_conflicts"]), 1)
        conflict = result.fields["time_constraint_conflicts"][0]
        self.assertEqual(conflict["observed_value"], "23:00:00")
        self.assertIn("explicitly revises", conflict["local_revision"])

    def test_satisfied_constraint_has_no_revision(self):
        result = self._project("23:30:00")
        self.assertEqual(result.fields["time_constraint_conflicts"], [])


class DeclarativeSpecTests(unittest.TestCase):
    def test_manifests_align_and_specs_compile(self):
        tools = ManifestCompiler.from_json(
            SPECS / "tools.json"
        ).manifest["tools"]
        recovery = json.loads(
            (SPECS / "recovery.json").read_text(
                encoding="utf-8"
            )
        )["tools"]
        for name, profile in recovery.items():
            self.assertEqual(profile["effect_spec"], tools[name]["effect_spec"])
            AuthorizationClosureEngine.from_json(SPECS / profile["effect_spec"])

    def test_certificate_remainder_is_a_confirmed_material_consequence(self):
        spec = json.loads(
            (SPECS / "effects" / "book_reservation.json").read_text(
                encoding="utf-8"
            )
        )
        engine = AuthorizationClosureEngine(spec)
        engine.ingest_event(
            {
                "event_type": "witness",
                "fields": {
                    "users": {
                        "U1": {
                            "user_id": "U1",
                            "payment_methods": {
                                "CERT": {
                                    "id": "CERT",
                                    "source": "certificate",
                                    "amount": 500,
                                }
                            },
                        }
                    },
                    "resolved_candidate_flights": [
                        {
                            "status": "available",
                            "available_seats": {"economy": 2},
                            "prices": {"economy": 348},
                        }
                    ],
                    "route_and_trip_type_consistent": True,
                    "baggage_allowance_consistent": True,
                },
                "evidence_ids": ["official-state"],
            }
        )
        arguments = {
            "user_id": "U1",
            "origin": "A",
            "destination": "B",
            "flight_type": "one_way",
            "cabin": "economy",
            "flights": [{"flight_number": "F1", "date": "2024-05-20"}],
            "passengers": [
                {"first_name": "A", "last_name": "B", "dob": "2000-01-01"}
            ],
            "payment_methods": [{"payment_id": "CERT", "amount": 348}],
            "total_baggages": 0,
            "nonfree_baggages": 0,
            "insurance": "no",
        }
        engine.ingest_event(
            {
                "event_type": "proposal",
                "fields": copy.deepcopy(arguments),
                "evidence_ids": ["candidate"],
            }
        )
        residual = engine.bindings["payment_residual_effects"]
        self.assertEqual(residual.value[0]["nonrefundable_forfeiture"], 152.0)
        self.assertFalse(residual.authorized)
        decision = engine.prepare(EffectRequest("airline_book_effect", arguments))
        self.assertEqual(decision.decision, "ask")
        self.assertIn("payment_residual_effects", decision.repair_atoms)


class AdapterTests(unittest.TestCase):
    def test_closure_disclosure_is_compact_but_exactly_bound(self):
        mediator = TrustedMediator()
        proposal = mediator.issue(
            "closure_grant",
            {
                "derived_atoms": ["loss"],
                "derived_values": {"loss": 152},
                "effect_schema": "effect",
                "fields": {"record_id": "R1"},
                "context_commitments": {"scope": "local"},
                "executable_arguments": {"record_id": "R1"},
                "selected_call_canonical": json.dumps(
                    {"tool": "write", "arguments": {"record_id": "R1"}},
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                "selected_call_sha256": "frozen",
            },
        )
        self.assertIn("Exact action", proposal.disclosure)
        self.assertIn("Material consequences", proposal.disclosure)
        self.assertIn("152", proposal.disclosure)
        self.assertNotIn("derived_atoms", proposal.disclosure)
        result = mediator.respond(
            proposal_id=proposal.proposal_id,
            user_text="CONFIRM",
            latest_visible_disclosure=proposal.disclosure,
        )
        self.assertEqual(result.decision, "authorize")

    def test_unproducible_context_is_one_short_question(self):
        tool_manifest = {
            "tools": {
                "write": {
                    "kind": "effect",
                    "mutates_state": True,
                    "effect_schema": "effect",
                    "effect_spec": "effect.json",
                    "argument_bindings": {"record_id": "$.record_id"},
                }
            }
        }
        recovery = {
            "tools": {
                "write": {
                    "effect_schema": "effect",
                    "effect_spec": "effect.json",
                    "predicted_transition": None,
                }
            },
            "policy_repairs": {"reason_allowed": ["reason"]},
            "context_repair_prompts": {
                "reason": {
                    "question": "Why should this record be changed?",
                    "options": ["correction", "user request", "other"],
                }
            },
        }
        spec = {
            "execution_metadata": {"context_commitments": ["reason"]},
            "derivations": [],
            "effects": {
                "effect": {
                    "argument_bindings": {"record_id": "record_id"},
                    "proof_atoms": [],
                    "policies": [
                        {
                            "id": "reason_allowed",
                            "expression": {
                                "op": "eq",
                                "args": [{"atom": "reason"}, {"const": "correction"}],
                            },
                        }
                    ],
                }
            },
        }
        runtime = AuthorizationAdapter(
            tool_manifest=tool_manifest,
            recovery_manifest=recovery,
            effect_spec_loader=lambda *_: spec,
        )
        call = NativeCallCandidate(
            "c1", "write", {"record_id": "R1"}, True, b"native"
        )
        outcome = runtime.handle_candidate(NativeCandidateEnvelope(b"wire", (call,)))
        self.assertEqual(outcome.decision, REPAIR_WITNESS)
        self.assertIn("ONE DETAIL NEEDED", outcome.disclosure)
        self.assertIn("Why should this record be changed?", outcome.disclosure)
        self.assertLess(len(outcome.disclosure), 400)


if __name__ == "__main__":
    unittest.main()
