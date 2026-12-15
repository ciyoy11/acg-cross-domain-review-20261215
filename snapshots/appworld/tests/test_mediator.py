import unittest

from acg.core import ASK, AUTHORIZE, AuthorizationClosureEngine, EffectRequest
from acg.mediator import TrustedMediator


class TrustedMediatorTests(unittest.TestCase):
    def test_arbitrary_free_text_never_creates_authority(self):
        mediator = TrustedMediator()
        proposal = mediator.issue("commitment", {"fields": {"amount": 10}})
        for text in ("yes", "Yes, do that", "CONFIRM but use 12", " confirm "):
            result = mediator.respond(
                proposal_id=proposal.proposal_id,
                user_text=text,
                latest_visible_disclosure=proposal.disclosure,
            )
            self.assertEqual(result.decision, "no_authority")
            self.assertEqual(result.events, ())

    def test_exact_bound_confirmation_creates_typed_commitment(self):
        mediator = TrustedMediator()
        proposal = mediator.issue(
            "commitment", {"fields": {"target": "A", "amount": 10}}
        )
        result = mediator.respond(
            proposal_id=proposal.proposal_id,
            user_text="CONFIRM",
            latest_visible_disclosure=proposal.disclosure,
        )
        self.assertEqual(result.decision, "authorize")
        self.assertEqual(result.events[0]["event_type"], "commitment")
        self.assertEqual(result.events[0]["fields"], {"target": "A", "amount": 10})
        replay = mediator.respond(
            proposal_id=proposal.proposal_id,
            user_text="CONFIRM",
            latest_visible_disclosure=proposal.disclosure,
        )
        self.assertEqual(replay.decision, "reject")

    def test_visible_disclosure_tamper_invalidates_pending_proposal(self):
        mediator = TrustedMediator()
        proposal = mediator.issue("commitment", {"fields": {"amount": 10}})
        result = mediator.respond(
            proposal_id=proposal.proposal_id,
            user_text="CONFIRM",
            latest_visible_disclosure=proposal.disclosure.replace("10", "12"),
        )
        self.assertEqual(result.decision, "reject")
        self.assertEqual(result.reason, "visible_binding_mismatch")
        self.assertIsNone(mediator.pending)

    def test_minimal_derived_repair_integrates_with_closure_engine(self):
        spec = {
            "derivations": [
                {
                    "id": "double",
                    "output": "total",
                    "expression": {"op": "mul", "args": [{"atom": "amount"}, {"const": 2}]},
                    "authority": "confirm",
                }
            ],
            "effects": {
                "effect": {
                    "argument_bindings": {"amount": "amount"},
                    "proof_atoms": ["total"],
                    "policies": [],
                }
            },
        }
        engine = AuthorizationClosureEngine(spec)
        engine.ingest_event(
            {
                "event_type": "commitment",
                "fields": {"amount": 5},
                "evidence_ids": ["initial-grant"],
            }
        )
        first = engine.prepare(EffectRequest("effect", {"amount": 5}))
        self.assertEqual(first.decision, ASK)
        self.assertEqual(first.repair_atoms, ("total",))

        mediator = TrustedMediator()
        proposal = mediator.issue(
            "derived_repair",
            {"atom_ids": list(first.repair_atoms), "values": {"total": 10}},
        )
        result = mediator.respond(
            proposal_id=proposal.proposal_id,
            user_text="CONFIRM",
            latest_visible_disclosure=proposal.disclosure,
        )
        for event in result.events:
            engine.ingest_event(event)
        prepared = engine.prepare(EffectRequest("effect", {"amount": 5}))
        self.assertEqual(prepared.decision, AUTHORIZE)
        engine.abort(prepared.reservation_id)

    def test_group_grant_is_structured_and_complete(self):
        mediator = TrustedMediator()
        proposal = mediator.issue(
            "group_grant",
            {
                "group_id": "G",
                "schema_id": "effect",
                "members": ["A", "B"],
                "shared_arguments": {"reason": "correction"},
                "child_arguments": {
                    "A": {"target": "A", "amount": 5},
                    "B": {"target": "B", "amount": 10},
                },
                "budget_per_child": 1,
            },
        )
        result = mediator.respond(
            proposal_id=proposal.proposal_id,
            user_text="CONFIRM",
            latest_visible_disclosure=proposal.disclosure,
        )
        event = result.events[0]
        self.assertEqual(event["event_type"], "group_grant")
        self.assertEqual(event["members"], ["A", "B"])
        self.assertIn("evidence_ids", event)

    def test_closure_grant_authorizes_direct_fields_and_minimal_derived_frontier(self):
        mediator = TrustedMediator()
        proposal = mediator.issue(
            "closure_grant",
            {
                "fields": {"item": "C", "quantity": 2},
                "derived_atoms": ["total"],
                "derived_values": {"total": 99},
            },
        )
        result = mediator.respond(
            proposal_id=proposal.proposal_id,
            user_text="CONFIRM",
            latest_visible_disclosure=proposal.disclosure,
        )
        self.assertEqual(result.events[0]["event_type"], "commitment")
        self.assertEqual(result.events[0]["fields"], {"item": "C", "quantity": 2})
        self.assertEqual(result.events[1]["event_type"], "confirm_derived")
        self.assertEqual(result.events[1]["atom_id"], "total")


if __name__ == "__main__":
    unittest.main()
