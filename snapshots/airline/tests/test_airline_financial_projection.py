from __future__ import annotations

import unittest

from acg.domains.airline_witnesses import project_airline_witnesses


def _db():
    return {
        "flights": {
            "OLD": {
                "origin": "A",
                "destination": "B",
                "scheduled_departure_time_est": "09:00:00",
                "scheduled_arrival_time_est": "10:00:00",
                "dates": {
                    "2024-05-20": {
                        "status": "available",
                        "available_seats": {"economy": 4},
                        "prices": {"economy": 80},
                        "scheduled_departure_time_est": "09:00:00",
                        "scheduled_arrival_time_est": "10:00:00",
                    }
                },
            },
            "NEW": {
                "origin": "B",
                "destination": "A",
                "scheduled_departure_time_est": "23:00:00",
                "scheduled_arrival_time_est": "01:00:00+1",
                "dates": {
                    "2024-05-22": {
                        "status": "available",
                        "available_seats": {"economy": 4},
                        "prices": {"economy": 90},
                        "scheduled_departure_time_est": "23:00:00",
                        "scheduled_arrival_time_est": "01:00:00+1",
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
                        "flight_number": "OLD",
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


class AirlineFinancialProjectionTests(unittest.TestCase):
    def test_retained_same_cabin_uses_booked_not_current_price(self):
        result = project_airline_witnesses(
            db=_db(),
            required_witnesses=[
                "resolved_candidate_flights",
                "retained_price_projection_valid",
            ],
            arguments={
                "reservation_id": "R1",
                "cabin": "economy",
                "flights": [
                    {"flight_number": "OLD", "date": "2024-05-20"},
                    {"flight_number": "NEW", "date": "2024-05-22"},
                ],
            },
            context_commitments={},
        )
        self.assertEqual(result.missing_witnesses, ())
        self.assertTrue(result.fields["retained_price_projection_valid"])
        self.assertEqual(
            result.fields["resolved_candidate_flights"][0]["prices"]["economy"],
            100,
        )
        self.assertEqual(
            result.fields["resolved_candidate_flights"][1]["prices"]["economy"],
            90,
        )
        self.assertEqual(
            result.fields["resolved_candidate_flights"][0][
                "scheduled_departure_time_est"
            ],
            "09:00:00",
        )
        self.assertEqual(
            result.fields["resolved_candidate_flights"][1][
                "scheduled_departure_time_est"
            ],
            "23:00:00",
        )

    def test_missing_schedule_fails_closed(self):
        database = _db()
        database["flights"]["OLD"].pop("scheduled_departure_time_est")
        result = project_airline_witnesses(
            db=database,
            required_witnesses=[
                "resolved_candidate_flights",
                "retained_price_projection_valid",
            ],
            arguments={
                "reservation_id": "R1",
                "cabin": "economy",
                "flights": [{"flight_number": "OLD", "date": "2024-05-20"}],
            },
            context_commitments={},
        )
        self.assertIn("retained_price_projection_valid", result.missing_witnesses)

    def test_cabin_change_uses_current_prices_for_all_segments(self):
        database = _db()
        database["flights"]["OLD"]["dates"]["2024-05-20"]["prices"]["business"] = 300
        result = project_airline_witnesses(
            db=database,
            required_witnesses=[
                "resolved_candidate_flights",
                "retained_price_projection_valid",
            ],
            arguments={
                "reservation_id": "R1",
                "cabin": "business",
                "flights": [{"flight_number": "OLD", "date": "2024-05-20"}],
            },
            context_commitments={},
        )
        self.assertEqual(
            result.fields["resolved_candidate_flights"][0]["prices"]["business"],
            300,
        )


if __name__ == "__main__":
    unittest.main()
