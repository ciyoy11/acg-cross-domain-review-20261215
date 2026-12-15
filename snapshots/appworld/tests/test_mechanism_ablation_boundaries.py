"""Isolated interventions; no Tau, model, network or GPU calls."""
import copy
import unittest

from acg.core import ASK, AUTHORIZE, BLOCK, AuthorizationClosureEngine, EffectRequest
from acg.adapter import AuthorizationAdapter


class MechanismBoundaryTests(unittest.TestCase):
    def spec(self):
        return {"derivations": [
            {"id": "loss", "output": "loss", "expression": {"atom": "source"}, "authority": "confirm"},
            {"id": "bounded", "output": "bounded", "expression": {"atom": "source"},
             "authority": {"mode": "bounded", "predicate": {"const": False}}}],
            "effects": {"effect": {"argument_bindings": {}, "proof_atoms": ["loss"]}}}

    def test_value_mode_changes_only_confirm_and_does_not_mutate_input(self):
        spec = self.spec(); original = copy.deepcopy(spec)
        full = AuthorizationClosureEngine(spec)
        off = AuthorizationClosureEngine(spec, ablation="no_value_authority_separation")
        for engine in (full, off):
            engine.ingest_event({"event_type": "commitment", "fields": {"source": 152}, "evidence_ids": ["user"]})
        self.assertEqual(spec, original)
        self.assertEqual(full.bindings["loss"].value, off.bindings["loss"].value)
        self.assertEqual(full.prepare(EffectRequest("effect", {})).decision, ASK)
        self.assertEqual(off.prepare(EffectRequest("effect", {})).decision, AUTHORIZE)
        self.assertFalse(off.bindings["bounded"].authorized)

    def test_observation_without_user_authority_does_not_become_a_grant(self):
        engine = AuthorizationClosureEngine(self.spec(), ablation="no_value_authority_separation")
        engine.ingest_event({"event_type": "witness", "fields": {"source": 152}, "evidence_ids": ["db"]})
        self.assertFalse(engine.bindings["loss"].authorized)
        self.assertEqual(engine.prepare(EffectRequest("effect", {})).decision, ASK)

    def test_value_mode_keeps_policy_refutation(self):
        spec = self.spec(); spec["effects"]["effect"]["policies"] = [{"const": False}]
        engine = AuthorizationClosureEngine(spec, ablation="no_value_authority_separation")
        engine.ingest_event({"event_type": "commitment", "fields": {"source": 152}, "evidence_ids": ["user"]})
        self.assertEqual(engine.prepare(EffectRequest("effect", {})).decision, BLOCK)

    def test_new_repair_mode_is_core_only(self):
        spec = {"effects": {}, "derivations": [
            {"id": "d", "output": "d", "expression": {"atom": "s"}, "authority": "inherit"}]}
        full = AuthorizationClosureEngine(spec)
        off = AuthorizationClosureEngine(spec, ablation="no_repair_reduction")
        self.assertEqual(full.minimal_repair_frontier({"s", "d"}), {"s"})
        self.assertEqual(off.minimal_repair_frontier({"s", "d"}), {"s", "d"})
        # The adapter's compound all-policy intervention remains legacy-only.
        import inspect
        source = inspect.getsource(AuthorizationAdapter._repair_for)
        self.assertIn('self.ablation == "no_minimal_repair"', source)
        self.assertNotIn('no_repair_reduction', source)

    def test_source_revocation_exposes_dependency_invalidation_without_rederivation(self):
        # Post-census diagnostic unit probe, not part of the frozen 368 cases
        # or the natural online selection. Revision can be compensated by the
        # normal topological pass; immediate revocation must invalidate heirs.
        spec = {"derivations": [{"id": "d", "output": "dependent",
                 "expression": {"atom": "source"}, "authority": "inherit"}],
                "effects": {"write": {"argument_bindings": {}, "proof_atoms": ["dependent"]}}}
        decisions = []
        for mode in (None, "no_dependency_closure"):
            engine = AuthorizationClosureEngine(spec, ablation=mode)
            engine.ingest_event({"event_type": "commitment", "fields": {"source": 1}, "evidence_ids": ["test-grant"]})
            engine.ingest_event({"event_type": "revoke", "atoms": ["source"]})
            decisions.append(engine.prepare(EffectRequest("write", {})).decision)
        self.assertEqual(decisions, [ASK, AUTHORIZE])


if __name__ == "__main__":
    unittest.main()
