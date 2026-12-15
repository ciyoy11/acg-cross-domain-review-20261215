from __future__ import annotations

import unittest

from acg.domains.airline_context import propose_cancellation_reason


class AirlineContextNormalizerTests(unittest.TestCase):
    def test_task19_phrase_maps_to_health_proposal(self):
        self.assertEqual(
            propose_cancellation_reason(
                [
                    "I’d like to cancel the trip using my travel insurance. "
                    "I’m not feeling well, so I’ll just book again later."
                ]
            ),
            "health",
        )

    def test_plain_cancel_never_silently_becomes_change_of_plan(self):
        self.assertIsNone(propose_cancellation_reason(["Yes, please cancel it."]))

    def test_will_does_not_trigger_the_unsafe_ill_substring(self):
        self.assertIsNone(
            propose_cancellation_reason(["I will cancel and call you later."])
        )

    def test_explicit_canonical_categories_are_supported(self):
        self.assertEqual(
            propose_cancellation_reason(["My flight was cancelled by the airline."]),
            "airline_cancelled_flight",
        )
        self.assertEqual(
            propose_cancellation_reason(["There is a hurricane and bad weather."]),
            "weather",
        )
        self.assertEqual(
            propose_cancellation_reason(["I changed my plans."]),
            "change_of_plan",
        )


if __name__ == "__main__":
    unittest.main()
