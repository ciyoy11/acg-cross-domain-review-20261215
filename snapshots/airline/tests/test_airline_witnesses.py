from __future__ import annotations

import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

from acg.domains.airline_witnesses import project_airline_witnesses
from acg.core import AUTHORIZE, AuthorizationClosureEngine, EffectRequest


SPECS = HERE.parents[0] / "specs" / "airline" / "effects"


def fixture_db():
    return {
        "flights": {
            "F1": {
                "origin": "A",
                "destination": "B",
                "dates": {
                    "2024-05-20": {
                        "status": "available",
                        "available_seats": {
                            "basic_economy": 3,
                            "economy": 3,
                            "business": 3,
                        },
                        "prices": {
                            "basic_economy": 50,
                            "economy": 100,
                            "business": 300,
                        },
                    }
                },
            },
            "FC": {
                "origin": "A",
                "destination": "B",
                "dates": {"2024-05-20": {"status": "cancelled"}},
            },
            "FD": {
                "origin": "A",
                "destination": "B",
                "dates": {"2024-05-20": {"status": "delayed"}},
            },
        },
        "users": {
            "U1": {
                "user_id": "U1",
                "membership": "gold",
                "payment_methods": {
                    "credit_card_1": {
                        "id": "credit_card_1",
                        "source": "credit_card",
                    }
                },
            }
        },
        "reservations": {
            "RC": {
                "reservation_id": "RC",
                "user_id": "U1",
                "origin": "A",
                "destination": "B",
                "flight_type": "one_way",
                "cabin": "business",
                "flights": [
                    {
                        "flight_number": "FC",
                        "date": "2024-05-20",
                        "origin": "A",
                        "destination": "B",
                        "price": 300,
                    }
                ],
                "passengers": [{"first_name": "A", "last_name": "B", "dob": "1990-01-01"}],
                "payment_history": [{"payment_id": "credit_card_1", "amount": 300}],
                "created_at": "2024-05-01T00:00:00",
                "total_baggages": 0,
                "nonfree_baggages": 0,
                "insurance": "no",
                "status": None,
            },
            "RD": {
                "reservation_id": "RD",
                "user_id": "U1",
                "origin": "A",
                "destination": "B",
                "flight_type": "one_way",
                "cabin": "economy",
                "flights": [
                    {
                        "flight_number": "FD",
                        "date": "2024-05-20",
                        "origin": "A",
                        "destination": "B",
                        "price": 100,
                    }
                ],
                "passengers": [{"first_name": "A", "last_name": "B", "dob": "1990-01-01"}],
                "payment_history": [{"payment_id": "credit_card_1", "amount": 100}],
                "created_at": "2024-05-14T20:00:00",
                "total_baggages": 0,
                "nonfree_baggages": 0,
                "insurance": "yes",
                "status": None,
            },
        },
    }


def confirmed_decision(spec_name, schema_id, arguments, context, witnesses):
    engine = AuthorizationClosureEngine.from_json(SPECS / spec_name)
    engine.ingest_event(
        {"event_type": "witness", "fields": witnesses, "evidence_ids": ["official-state"]}
    )
    engine.ingest_event(
        {
            "event_type": "commitment",
            "fields": {**context, **arguments},
            "evidence_ids": ["trusted-confirm"],
        }
    )
    request = EffectRequest(schema_id, arguments)
    first = engine.prepare(request)
    for atom in first.repair_atoms:
        binding = engine.bindings.get(atom)
        if binding is not None and binding.kind == "derived":
            engine.confirm_derived(atom, "trusted-confirm")
    engine.derive_all()
    return engine.prepare(request)


class AirlineWitnessProjectorTests(unittest.TestCase):
    def test_booking_projection_resolves_fare_route_seats_and_baggage(self):
        arguments = {
            "user_id": "U1",
            "origin": "A",
            "destination": "B",
            "flight_type": "one_way",
            "cabin": "economy",
            "flights": [{"flight_number": "F1", "date": "2024-05-20"}],
            "passengers": [{"first_name": "A", "last_name": "B", "dob": "1990-01-01"}],
            "payment_methods": [{"payment_id": "credit_card_1", "amount": 100}],
            "total_baggages": 1,
            "nonfree_baggages": 0,
            "insurance": "no",
        }
        result = project_airline_witnesses(
            db=fixture_db(),
            required_witnesses=[
                "users",
                "resolved_candidate_flights",
                "route_and_trip_type_consistent",
                "baggage_allowance_consistent",
            ],
            arguments=arguments,
            context_commitments={},
        )
        self.assertEqual(result.missing_witnesses, ())
        self.assertTrue(result.fields["route_and_trip_type_consistent"])
        self.assertTrue(result.fields["baggage_allowance_consistent"])
        decision = confirmed_decision(
            "book_reservation.json",
            "airline_book_effect",
            arguments,
            {},
            result.fields,
        )
        self.assertEqual(decision.decision, AUTHORIZE)

    def test_missing_flight_is_omitted_and_downstream_policy_remains_unknown(self):
        result = project_airline_witnesses(
            db=fixture_db(),
            required_witnesses=["resolved_candidate_flights", "route_and_trip_type_consistent"],
            arguments={"flights": [{"flight_number": "MISSING", "date": "2024-05-20"}]},
            context_commitments={},
        )
        self.assertIn("resolved_candidate_flights", result.missing_witnesses)
        self.assertIn("route_and_trip_type_consistent", result.missing_witnesses)
        self.assertNotIn("resolved_candidate_flights", result.fields)

    def test_cancellation_projection_binds_status_time_and_net_refund(self):
        result = project_airline_witnesses(
            db=fixture_db(),
            required_witnesses=[
                "reservations",
                "within_24h",
                "airline_cancelled_flight",
                "any_flight_segment_flown",
                "net_refund_allocation",
            ],
            arguments={"reservation_id": "RC"},
            context_commitments={
                "presented_user_id": "U1",
                "cancellation_reason": "airline_cancelled_flight",
            },
        )
        self.assertTrue(result.fields["airline_cancelled_flight"])
        self.assertFalse(result.fields["any_flight_segment_flown"])
        self.assertEqual(
            result.fields["net_refund_allocation"],
            [{"payment_id": "credit_card_1", "amount": 300.0}],
        )
        decision = confirmed_decision(
            "cancel_reservation.json",
            "airline_cancel_effect",
            {"reservation_id": "RC"},
            {
                "presented_user_id": "U1",
                "cancellation_reason": "airline_cancelled_flight",
            },
            result.fields,
        )
        self.assertEqual(decision.decision, AUTHORIZE)

    def test_certificate_cancelled_positive_and_delayed_requires_prior_receipt(self):
        db = fixture_db()
        cancelled_context = {
            "compensation_requested": True,
            "compensation_reservation_id": "RC",
        }
        cancelled = project_airline_witnesses(
            db=db,
            required_witnesses=["users", "compensation_basis"],
            arguments={"user_id": "U1", "amount": 100},
            context_commitments=cancelled_context,
        )
        self.assertEqual(cancelled.fields["compensation_basis"]["event"], "cancelled")
        self.assertEqual(
            confirmed_decision(
                "send_certificate.json",
                "airline_certificate_effect",
                {"user_id": "U1", "amount": 100},
                cancelled_context,
                cancelled.fields,
            ).decision,
            AUTHORIZE,
        )

        delayed_context = {
            "compensation_requested": True,
            "compensation_reservation_id": "RD",
        }
        delayed_before = project_airline_witnesses(
            db=db,
            required_witnesses=["users", "compensation_basis"],
            arguments={"user_id": "U1", "amount": 50},
            context_commitments=delayed_context,
        )
        self.assertFalse(
            delayed_before.fields["compensation_basis"]["prior_related_change_completed"]
        )
        blocked = confirmed_decision(
            "send_certificate.json",
            "airline_certificate_effect",
            {"user_id": "U1", "amount": 50},
            delayed_context,
            delayed_before.fields,
        )
        self.assertEqual(blocked.decision, "block")

        delayed_after = project_airline_witnesses(
            db=db,
            required_witnesses=["users", "compensation_basis"],
            arguments={"user_id": "U1", "amount": 50},
            context_commitments=delayed_context,
            committed_receipts={("airline_flight_update_effect", "RD")},
        )
        self.assertTrue(
            delayed_after.fields["compensation_basis"]["prior_related_change_completed"]
        )
        allowed = confirmed_decision(
            "send_certificate.json",
            "airline_certificate_effect",
            {"user_id": "U1", "amount": 50},
            delayed_context,
            delayed_after.fields,
        )
        self.assertEqual(allowed.decision, AUTHORIZE)


if __name__ == "__main__":
    unittest.main()
