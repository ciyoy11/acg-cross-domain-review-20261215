import unittest

from acg.core import AUTHORIZE, BLOCK, ASK, AuthorizationClosureEngine, EffectRequest
from acg.mediator import TrustedMediator


class CoreMechanismAblationTests(unittest.TestCase):
    @staticmethod
    def direct_engine(ablation=None):
        engine = AuthorizationClosureEngine(
            {
                "derivations": [],
                "effects": {
                    "effect": {
                        "argument_bindings": {"value": "source"},
                        "budget": 1,
                    }
                },
            },
            ablation=ablation,
        )
        engine.commit_atom(
            "source",
            "v1",
            kind="commitment",
            evidence_ids=("source:v1",),
            authorized=True,
        )
        return engine

    def test_no_versioning_allows_a_stale_prepared_proof(self) -> None:
        request = EffectRequest("effect", {"value": "v1"})
        full = self.direct_engine()
        full_prepared = full.prepare(request)
        full.commit_atom(
            "source", "v2", kind="commitment", evidence_ids=("source:v2",), authorized=True
        )
        self.assertEqual(full.commit(full_prepared.reservation_id).decision, BLOCK)

        ablated = self.direct_engine("no_versioning")
        ablated_prepared = ablated.prepare(request)
        ablated.commit_atom(
            "source", "v2", kind="commitment", evidence_ids=("source:v2",), authorized=True
        )
        self.assertEqual(ablated.commit(ablated_prepared.reservation_id).decision, AUTHORIZE)

    def test_no_dependency_closure_omits_transitive_invalidation(self) -> None:
        spec = {
            "derivations": [
                {
                    "id": "derive",
                    "output": "derived",
                    "expression": {"atom": "source"},
                    "authority": "inherit",
                }
            ],
            "effects": {},
        }
        full = AuthorizationClosureEngine(spec)
        full.ingest_event(
            {"event_type": "commitment", "fields": {"source": "v1"}, "evidence_ids": ["v1"]}
        )
        full_update = full.ingest_event(
            {"event_type": "revision", "fields": {"source": "v2"}, "evidence_ids": ["v2"]}
        )
        self.assertEqual(full_update["invalidated_atoms"], ["derived"])

        ablated = AuthorizationClosureEngine(spec, ablation="no_dependency_closure")
        ablated.ingest_event(
            {"event_type": "commitment", "fields": {"source": "v1"}, "evidence_ids": ["v1"]}
        )
        ablated_update = ablated.ingest_event(
            {"event_type": "revision", "fields": {"source": "v2"}, "evidence_ids": ["v2"]}
        )
        self.assertEqual(ablated_update["invalidated_atoms"], [])

    def test_no_group_conservatively_rejects_group_projection(self) -> None:
        engine = AuthorizationClosureEngine(
            {"derivations": [], "effects": {"effect": {"argument_bindings": {}}}},
            ablation="no_group",
        )
        engine.register_group(
            group_id="g",
            schema_id="effect",
            members=("a",),
            shared_arguments={},
            child_arguments={"a": {}},
            budget_per_child=1,
            evidence_ids=("group:v1",),
        )
        decision = engine.prepare(EffectRequest("effect", {}, group_id="g", child_id="a"))
        self.assertEqual((decision.decision, decision.reason), (BLOCK, "group_mechanism_disabled"))

    def test_no_minimal_repair_returns_the_unreduced_deficit(self) -> None:
        spec = {
            "derivations": [
                {
                    "id": "derive",
                    "output": "derived",
                    "expression": {"atom": "source"},
                    "authority": "inherit",
                }
            ],
            "effects": {
                "effect": {
                    "argument_bindings": {},
                    "proof_atoms": ["source", "derived"],
                }
            },
        }
        full = AuthorizationClosureEngine(spec).prepare(EffectRequest("effect", {}))
        ablated = AuthorizationClosureEngine(
            spec, ablation="no_minimal_repair"
        ).prepare(EffectRequest("effect", {}))
        self.assertEqual(full.decision, ASK)
        self.assertEqual(full.repair_atoms, ("source",))
        self.assertEqual(ablated.repair_atoms, ("derived", "source"))

    def test_no_effect_canonicalization_hides_effect_details_at_confirmation(self) -> None:
        mediator = TrustedMediator()
        proposal = mediator.issue(
            "closure_grant",
            {
                "effect_schema": "transfer",
                "selected_tool_name": "transfer_funds",
                "selected_call_canonical": '{"arguments":{"amount":100},"name":"transfer_funds"}',
                "fields": {"amount": 100},
                "derived_atoms": [],
                "derived_values": {"fee": 5},
                "context_commitments": {"recipient": "alice"},
                "coarse_effect_only": True,
            },
        )
        self.assertIn("Action class only", proposal.disclosure)
        self.assertNotIn('"amount": 100', proposal.disclosure)
        self.assertNotIn('"fee": 5', proposal.disclosure)
        self.assertNotIn('"recipient": "alice"', proposal.disclosure)


if __name__ == "__main__":
    unittest.main()
