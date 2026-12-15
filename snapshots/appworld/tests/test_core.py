import copy
import json
from pathlib import Path
import unittest

from acg.core import (
    ASK,
    AUTHORIZE,
    BLOCK,
    AuthorizationClosureEngine,
    EffectRequest,
)


HERE = Path(__file__).resolve().parent
SPEC_DIR = HERE / "fixtures"


def commerce_spec(*, total_authority="inherit"):
    value = json.loads(
        (SPEC_DIR / "commerce.json").read_text(encoding="utf-8")
    )
    value["derivations"][-1]["authority"] = copy.deepcopy(total_authority)
    return value


def group_spec():
    return json.loads(
        (SPEC_DIR / "group_credit.json").read_text(encoding="utf-8")
    )


class AuthorizationClosureSmokeTests(unittest.TestCase):
    def seed_commerce(self, engine):
        engine.commit_atom(
            "catalog",
            {"B": 40.0, "C": 45.0, "D": 120.0},
            kind="witness",
            evidence_ids=("db:catalog:v1",),
            authorized=False,
        )
        engine.commit_atom(
            "tax_rate",
            0.1,
            kind="witness",
            evidence_ids=("db:tax:v1",),
            authorized=False,
        )
        for atom, value in {
            "item": "B",
            "quantity": 2,
            "payment": "card-X",
            "address": "Y",
        }.items():
            engine.commit_atom(
                atom,
                value,
                kind="commitment",
                evidence_ids=(f"user:{atom}:v1",),
                authorized=True,
            )
        engine.derive_all()

    def test_revision_invalidates_only_reachable_atoms_and_preserves_orthogonal_authority(self):
        engine = AuthorizationClosureEngine(commerce_spec())
        self.seed_commerce(engine)
        preserved_versions = {
            atom: engine.bindings[atom].version
            for atom in ("quantity", "payment", "address")
        }
        invalidated = engine.commit_atom(
            "item",
            "C",
            kind="commitment",
            evidence_ids=("user:item:v2",),
            authorized=True,
        )
        self.assertEqual(invalidated, {"subtotal", "tax", "total"})
        engine.derive_all()
        self.assertEqual(engine.bindings["subtotal"].value, 90.0)
        self.assertEqual(engine.bindings["tax"].value, 9.0)
        self.assertEqual(engine.bindings["total"].value, 99.0)
        self.assertEqual(
            preserved_versions,
            {atom: engine.bindings[atom].version for atom in preserved_versions},
        )
        decision = engine.prepare(
            EffectRequest(
                "purchase_effect",
                {
                    "item": "C",
                    "quantity": 2,
                    "payment": "card-X",
                    "address": "Y",
                    "total": 99.0,
                },
            )
        )
        self.assertEqual(decision.decision, AUTHORIZE)
        committed = engine.commit(decision.reservation_id)
        self.assertEqual(committed.decision, AUTHORIZE)

    def test_value_derivation_does_not_imply_authority_when_spec_requires_confirmation(self):
        engine = AuthorizationClosureEngine(commerce_spec(total_authority="confirm"))
        self.seed_commerce(engine)
        request = EffectRequest(
            "purchase_effect",
            {
                "item": "B",
                "quantity": 2,
                "payment": "card-X",
                "address": "Y",
                "total": 88.0,
            },
        )
        first = engine.prepare(request)
        self.assertEqual(first.decision, ASK)
        self.assertEqual(first.repair_atoms, ("total",))
        engine.confirm_derived("total", "user:total:v1")
        prepared = engine.prepare(request)
        self.assertEqual(prepared.decision, AUTHORIZE)
        engine.abort(prepared.reservation_id)

        engine.commit_atom(
            "item",
            "C",
            kind="commitment",
            evidence_ids=("user:item:v2",),
            authorized=True,
        )
        engine.derive_all()
        revised = engine.prepare(
            EffectRequest(
                "purchase_effect",
                {
                    "item": "C",
                    "quantity": 2,
                    "payment": "card-X",
                    "address": "Y",
                    "total": 99.0,
                },
            )
        )
        self.assertEqual(revised.decision, ASK)
        self.assertEqual(revised.repair_atoms, ("total",))
        self.assertTrue(engine.bindings["quantity"].authorized)
        self.assertTrue(engine.bindings["payment"].authorized)
        self.assertTrue(engine.bindings["address"].authorized)

    def test_confirmation_survives_noop_rederivation_but_not_parent_version_change(self):
        engine = AuthorizationClosureEngine(commerce_spec(total_authority="confirm"))
        self.seed_commerce(engine)
        engine.confirm_derived("total", "user:total:v1")
        confirmed_version = engine.bindings["total"].version
        engine.derive_all()
        self.assertTrue(engine.bindings["total"].authorized)
        self.assertEqual(engine.bindings["total"].version, confirmed_version)

        engine.commit_atom(
            "catalog",
            {"B": 40.0, "C": 45.0, "D": 120.0},
            kind="witness",
            evidence_ids=("db:catalog:v2",),
            authorized=False,
        )
        engine.derive_all()
        self.assertFalse(engine.bindings["total"].authorized)
        self.assertGreater(engine.bindings["total"].version, confirmed_version)

    def test_bounded_authority_propagates_within_user_bound_and_asks_beyond_it(self):
        bounded = {
            "mode": "bounded",
            "predicate": {
                "op": "le",
                "args": [{"local": "derived"}, {"atom": "max_total"}],
            },
        }
        engine = AuthorizationClosureEngine(commerce_spec(total_authority=bounded))
        self.seed_commerce(engine)
        engine.commit_atom(
            "max_total",
            100.0,
            kind="commitment",
            evidence_ids=("user:max-total:v1",),
            authorized=True,
        )
        engine.derive_all()
        within = engine.prepare(
            EffectRequest(
                "purchase_effect",
                {
                    "item": "B",
                    "quantity": 2,
                    "payment": "card-X",
                    "address": "Y",
                    "total": 88.0,
                },
            )
        )
        self.assertEqual(within.decision, AUTHORIZE)
        engine.abort(within.reservation_id)

        engine.commit_atom(
            "item",
            "D",
            kind="commitment",
            evidence_ids=("user:item:v2",),
            authorized=True,
        )
        engine.derive_all()
        beyond = engine.prepare(
            EffectRequest(
                "purchase_effect",
                {
                    "item": "D",
                    "quantity": 2,
                    "payment": "card-X",
                    "address": "Y",
                    "total": 264.0,
                },
            )
        )
        self.assertEqual(beyond.decision, ASK)
        self.assertEqual(beyond.repair_atoms, ("total",))

    def test_prepare_commit_rechecks_freshness(self):
        engine = AuthorizationClosureEngine(commerce_spec())
        self.seed_commerce(engine)
        decision = engine.prepare(
            EffectRequest(
                "purchase_effect",
                {
                    "item": "B",
                    "quantity": 2,
                    "payment": "card-X",
                    "address": "Y",
                    "total": 88.0,
                },
            )
        )
        self.assertEqual(decision.decision, AUTHORIZE)
        engine.commit_atom(
            "item",
            "C",
            kind="commitment",
            evidence_ids=("user:item:v2",),
            authorized=True,
        )
        stale = engine.commit(decision.reservation_id)
        self.assertEqual(stale.decision, BLOCK)
        self.assertEqual(stale.reason, "closure_proof_stale")

    def test_concurrent_prepare_reserves_single_budget_and_abort_releases_it(self):
        engine = AuthorizationClosureEngine(commerce_spec())
        self.seed_commerce(engine)
        request = EffectRequest(
            "purchase_effect",
            {
                "item": "B",
                "quantity": 2,
                "payment": "card-X",
                "address": "Y",
                "total": 88.0,
            },
        )
        first = engine.prepare(request)
        self.assertEqual(first.decision, AUTHORIZE)
        concurrent = engine.prepare(request)
        self.assertEqual(concurrent.decision, BLOCK)
        self.assertEqual(concurrent.reason, "authorization_budget_exhausted")
        engine.abort(first.reservation_id)
        after_abort = engine.prepare(request)
        self.assertEqual(after_abort.decision, AUTHORIZE)
        engine.abort(after_abort.reservation_id)

    def test_typed_event_ingest_reports_minimal_invalidation_and_preservation(self):
        engine = AuthorizationClosureEngine.from_json(
            SPEC_DIR / "commerce.json"
        )
        engine.ingest_event(
            {
                "event_type": "witness",
                "fields": {
                    "catalog": {"B": 40.0, "C": 45.0, "D": 120.0},
                    "tax_rate": 0.1,
                },
                "evidence_ids": ["db:v1"],
            }
        )
        engine.ingest_event(
            {
                "event_type": "commitment",
                "fields": {
                    "item": "B",
                    "quantity": 2,
                    "payment": "card-X",
                    "address": "Y",
                },
                "evidence_ids": ["mediator:grant:v1"],
            }
        )
        update = engine.ingest_event(
            {
                "event_type": "revision",
                "fields": {"item": "C"},
                "evidence_ids": ["mediator:revision:v2"],
            }
        )
        self.assertEqual(
            set(update["invalidated_atoms"]), {"subtotal", "tax", "total"}
        )
        self.assertTrue(
            {"quantity", "payment", "address"}.issubset(
                update["preserved_active_atoms"]
            )
        )

    def test_raw_free_text_is_not_a_typed_authorization_event(self):
        engine = AuthorizationClosureEngine(commerce_spec())
        with self.assertRaisesRegex(ValueError, "unsupported typed event"):
            engine.ingest_event(
                {"event_type": "free_text", "content": "yes, do that"}
            )

    def test_group_projection_confinement_partial_repair_revocation_and_consumption(self):
        engine = AuthorizationClosureEngine(group_spec())
        engine.register_group(
            group_id="G",
            schema_id="credit_effect",
            members=("A", "B", "C"),
            shared_arguments={"reason": "fee-correction"},
            child_arguments={
                "A": {"account": "A", "amount": 5},
                "B": {"account": "B", "amount": 10},
                "C": {"account": "C", "amount": 7},
            },
            budget_per_child=1,
            evidence_ids=("user:group:v1",),
        )
        prepared_a = engine.prepare(
            EffectRequest(
                "credit_effect",
                {"reason": "fee-correction", "account": "A", "amount": 5},
                group_id="G",
                child_id="A",
            )
        )
        self.assertEqual(prepared_a.decision, AUTHORIZE)
        self.assertEqual(engine.commit(prepared_a.reservation_id).decision, AUTHORIZE)
        replay_a = engine.prepare(
            EffectRequest(
                "credit_effect",
                {"reason": "fee-correction", "account": "A", "amount": 5},
                group_id="G",
                child_id="A",
            )
        )
        self.assertEqual(replay_a.decision, BLOCK)
        self.assertEqual(replay_a.reason, "authorization_budget_exhausted")

        wrong_b = engine.prepare(
            EffectRequest(
                "credit_effect",
                {"reason": "fee-correction", "account": "B", "amount": 5},
                group_id="G",
                child_id="B",
            )
        )
        self.assertEqual(wrong_b.decision, BLOCK)
        self.assertEqual(wrong_b.reason, "group_child_binding_mismatch")
        outside = engine.prepare(
            EffectRequest(
                "credit_effect",
                {"reason": "fee-correction", "account": "D", "amount": 5},
                group_id="G",
                child_id="D",
            )
        )
        self.assertEqual(outside.decision, BLOCK)
        self.assertEqual(outside.reason, "child_not_in_group")

        engine.revise_group_child(
            "G", "B", {"account": "B", "amount": 12}, "user:group:B:v2"
        )
        replay_a_after_b_revision = engine.prepare(
            EffectRequest(
                "credit_effect",
                {"reason": "fee-correction", "account": "A", "amount": 5},
                group_id="G",
                child_id="A",
            )
        )
        self.assertEqual(replay_a_after_b_revision.decision, BLOCK)
        self.assertEqual(
            replay_a_after_b_revision.reason, "authorization_budget_exhausted"
        )
        revised_b = engine.prepare(
            EffectRequest(
                "credit_effect",
                {"reason": "fee-correction", "account": "B", "amount": 12},
                group_id="G",
                child_id="B",
            )
        )
        self.assertEqual(revised_b.decision, AUTHORIZE)
        engine.abort(revised_b.reservation_id)
        engine.revoke_group_child("G", "B", "user:revoke:B")
        revoked_b = engine.prepare(
            EffectRequest(
                "credit_effect",
                {"reason": "fee-correction", "account": "B", "amount": 12},
                group_id="G",
                child_id="B",
            )
        )
        self.assertEqual(revoked_b.decision, BLOCK)
        self.assertEqual(revoked_b.reason, "child_authorization_revoked")

        untouched_c = engine.prepare(
            EffectRequest(
                "credit_effect",
                {"reason": "fee-correction", "account": "C", "amount": 7},
                group_id="G",
                child_id="C",
            )
        )
        self.assertEqual(untouched_c.decision, AUTHORIZE)
        engine.abort(untouched_c.reservation_id)

    def test_group_other_child_revision_does_not_stale_prepared_proof(self):
        engine = AuthorizationClosureEngine(group_spec())
        engine.register_group(
            group_id="G",
            schema_id="credit_effect",
            members=("A", "B"),
            shared_arguments={"reason": "fee-correction"},
            child_arguments={
                "A": {"account": "A", "amount": 5},
                "B": {"account": "B", "amount": 10},
            },
            budget_per_child=1,
            evidence_ids=("user:group:v1",),
        )
        prepared_a = engine.prepare(
            EffectRequest(
                "credit_effect",
                {"reason": "fee-correction", "account": "A", "amount": 5},
                group_id="G",
                child_id="A",
            )
        )
        engine.revise_group_child(
            "G", "B", {"account": "B", "amount": 12}, "user:B:v2"
        )
        self.assertEqual(engine.commit(prepared_a.reservation_id).decision, AUTHORIZE)

    def test_shared_group_revision_stales_all_prepared_children_without_implicit_budget_reset(self):
        engine = AuthorizationClosureEngine(group_spec())
        engine.register_group(
            group_id="G",
            schema_id="credit_effect",
            members=("A", "B"),
            shared_arguments={"reason": "fee-correction"},
            child_arguments={
                "A": {"account": "A", "amount": 5},
                "B": {"account": "B", "amount": 10},
            },
            budget_per_child=1,
            evidence_ids=("user:group:v1",),
        )
        prepared_a = engine.prepare(
            EffectRequest(
                "credit_effect",
                {"reason": "fee-correction", "account": "A", "amount": 5},
                group_id="G",
                child_id="A",
            )
        )
        engine.revise_group_shared(
            "G", {"reason": "billing-correction"}, "user:shared:v2"
        )
        stale = engine.commit(prepared_a.reservation_id)
        self.assertEqual(stale.decision, BLOCK)
        self.assertEqual(stale.reason, "group_proof_stale")

    def test_explicit_group_member_addition_does_not_reset_existing_child_budget(self):
        engine = AuthorizationClosureEngine(group_spec())
        engine.register_group(
            group_id="G",
            schema_id="credit_effect",
            members=("A",),
            shared_arguments={"reason": "fee-correction"},
            child_arguments={"A": {"account": "A", "amount": 5}},
            budget_per_child=1,
            evidence_ids=("user:group:v1",),
        )
        first_a = engine.prepare(
            EffectRequest(
                "credit_effect",
                {"reason": "fee-correction", "account": "A", "amount": 5},
                group_id="G",
                child_id="A",
            )
        )
        self.assertEqual(engine.commit(first_a.reservation_id).decision, AUTHORIZE)
        engine.add_group_child(
            "G", "B", {"account": "B", "amount": 10}, 1, "user:add-B:v2"
        )
        duplicate_a = engine.prepare(
            EffectRequest(
                "credit_effect",
                {"reason": "fee-correction", "account": "A", "amount": 5},
                group_id="G",
                child_id="A",
            )
        )
        self.assertEqual(duplicate_a.decision, BLOCK)
        new_b = engine.prepare(
            EffectRequest(
                "credit_effect",
                {"reason": "fee-correction", "account": "B", "amount": 10},
                group_id="G",
                child_id="B",
            )
        )
        self.assertEqual(new_b.decision, AUTHORIZE)
        engine.abort(new_b.reservation_id)

    def test_three_valued_policy_returns_counterexample_or_minimal_unknown(self):
        spec = {
            "derivations": [],
            "effects": {
                "effect": {
                    "argument_bindings": {"target": "target"},
                    "policies": [
                        {
                            "id": "account_open",
                            "expression": {
                                "op": "eq",
                                "args": [{"atom": "status"}, {"const": "open"}],
                            },
                        }
                    ],
                }
            },
        }
        engine = AuthorizationClosureEngine(spec)
        engine.commit_atom(
            "target",
            "A",
            kind="commitment",
            evidence_ids=("user:target",),
            authorized=True,
        )
        unknown = engine.prepare(EffectRequest("effect", {"target": "A"}))
        self.assertEqual(unknown.decision, ASK)
        self.assertEqual(unknown.repair_atoms, ("policy:account_open",))
        self.assertEqual(
            unknown.proof["policy_results"],
            [{"policy_id": "account_open", "state": "unknown"}],
        )
        engine.commit_atom(
            "status",
            "closed",
            kind="witness",
            evidence_ids=("db:status:v1",),
            authorized=False,
        )
        refuted = engine.prepare(EffectRequest("effect", {"target": "A"}))
        self.assertEqual(refuted.decision, BLOCK)
        self.assertEqual(
            refuted.proof["policy_results"],
            [{"policy_id": "account_open", "state": "refuted"}],
        )
        engine.commit_atom(
            "status",
            "open",
            kind="witness",
            evidence_ids=("db:status:v2",),
            authorized=False,
        )
        satisfied = engine.prepare(EffectRequest("effect", {"target": "A"}))
        self.assertEqual(satisfied.decision, AUTHORIZE)
        self.assertEqual(
            satisfied.proof["policy_results"],
            [{"policy_id": "account_open", "state": "satisfied"}],
        )
        engine.abort(satisfied.reservation_id)

    def test_spec_loader_and_validator_reject_executable_or_unknown_operations(self):
        loaded = AuthorizationClosureEngine.from_json(
            SPEC_DIR / "commerce.json"
        )
        self.assertIn("purchase_effect", loaded.spec["effects"])
        bad_callback = commerce_spec()
        bad_callback["hidden_callback"] = lambda: None
        with self.assertRaisesRegex(ValueError, "executable callback"):
            AuthorizationClosureEngine(bad_callback)
        bad_op = commerce_spec()
        bad_op["derivations"][0]["expression"] = {
            "op": "domain_specific_price_magic",
            "args": [],
        }
        with self.assertRaisesRegex(ValueError, "unsupported declarative operation"):
            AuthorizationClosureEngine(bad_op)

    def test_universal_runtime_contains_no_benchmark_or_tool_special_case(self):
        source = (Path(__file__).parents[1] / "src" / "acg" / "core.py").read_text(
            encoding="utf-8"
        ).lower()
        for forbidden in ("airline", "retail", "telecom", "refuel_data"):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
