import random
import unittest

from acg.core import (
    AUTHORIZE,
    BLOCK,
    AuthorizationClosureEngine,
    EffectRequest,
)


class AuthorizationClosurePropertySmokeTests(unittest.TestCase):
    def test_random_dags_minimally_invalidate_and_preserve_orthogonal_sources(self):
        for seed in range(100):
            rng = random.Random(seed)
            sources = [f"s{i}" for i in range(5)]
            derivations = []
            adjacency = {source: set() for source in sources}
            available = list(sources)
            for index in range(8):
                output = f"d{index}"
                parents = rng.sample(available, rng.randint(1, min(3, len(available))))
                derivations.append(
                    {
                        "id": f"r{index}",
                        "output": output,
                        "expression": {
                            "op": "add",
                            "args": [{"atom": parent} for parent in parents],
                        },
                        "authority": "inherit",
                    }
                )
                adjacency[output] = set()
                for parent in parents:
                    adjacency[parent].add(output)
                available.append(output)
            engine = AuthorizationClosureEngine(
                {"derivations": derivations, "effects": {}}
            )
            for index, source in enumerate(sources):
                engine.commit_atom(
                    source,
                    index + 1,
                    kind="commitment",
                    evidence_ids=(f"grant:{source}:v1",),
                    authorized=True,
                )
            engine.derive_all()
            changed = rng.choice(sources)
            expected = set()
            frontier = [changed]
            while frontier:
                parent = frontier.pop()
                for child in adjacency[parent]:
                    if child not in expected:
                        expected.add(child)
                        frontier.append(child)
            source_versions = {
                source: engine.bindings[source].version for source in sources
            }
            invalidated = engine.commit_atom(
                changed,
                engine.bindings[changed].value + 10,
                kind="commitment",
                evidence_ids=(f"grant:{changed}:v2",),
                authorized=True,
            )
            self.assertEqual(invalidated, expected, f"seed={seed}")
            for source in sources:
                if source != changed:
                    self.assertEqual(
                        engine.bindings[source].version,
                        source_versions[source],
                        f"orthogonal source changed at seed={seed}",
                    )
            engine.derive_all()
            self.assertTrue(
                all(engine.bindings[output].active for output in adjacency if output.startswith("d")),
                f"re-derivation incomplete at seed={seed}",
            )

    def test_random_groups_preserve_other_child_consumption_and_prepared_proofs(self):
        spec = {
            "derivations": [],
            "effects": {"effect": {"argument_bindings": {}, "policies": []}},
        }
        for seed in range(50):
            rng = random.Random(seed)
            engine = AuthorizationClosureEngine(spec)
            members = tuple(f"m{i}" for i in range(8))
            amounts = {member: rng.randint(1, 20) for member in members}
            engine.register_group(
                group_id="g",
                schema_id="effect",
                members=members,
                shared_arguments={"kind": "adjustment"},
                child_arguments={
                    member: {"member": member, "amount": amounts[member]}
                    for member in members
                },
                budget_per_child=1,
                evidence_ids=("group:v1",),
            )
            consumed, revised, prepared = rng.sample(list(members), 3)
            first = engine.prepare(
                EffectRequest(
                    "effect",
                    {"kind": "adjustment", "member": consumed, "amount": amounts[consumed]},
                    group_id="g",
                    child_id=consumed,
                )
            )
            self.assertEqual(first.decision, AUTHORIZE)
            self.assertEqual(engine.commit(first.reservation_id).decision, AUTHORIZE)
            pending = engine.prepare(
                EffectRequest(
                    "effect",
                    {"kind": "adjustment", "member": prepared, "amount": amounts[prepared]},
                    group_id="g",
                    child_id=prepared,
                )
            )
            self.assertEqual(pending.decision, AUTHORIZE)
            engine.revise_group_child(
                "g",
                revised,
                {"member": revised, "amount": amounts[revised] + 1},
                "group:child:v2",
            )
            duplicate = engine.prepare(
                EffectRequest(
                    "effect",
                    {"kind": "adjustment", "member": consumed, "amount": amounts[consumed]},
                    group_id="g",
                    child_id=consumed,
                )
            )
            self.assertEqual(duplicate.decision, BLOCK, f"seed={seed}")
            self.assertEqual(duplicate.reason, "authorization_budget_exhausted")
            self.assertEqual(
                engine.commit(pending.reservation_id).decision,
                AUTHORIZE,
                f"unrelated child revision staled proof at seed={seed}",
            )

    def test_new_explicit_grant_version_can_create_new_budget_but_token_reissue_cannot(self):
        spec = {
            "derivations": [],
            "effects": {
                "effect": {
                    "argument_bindings": {"target": "target"},
                    "policies": [],
                    "budget": 1,
                }
            },
        }
        engine = AuthorizationClosureEngine(spec)
        engine.commit_atom(
            "target",
            "X",
            kind="commitment",
            evidence_ids=("confirmation:v1",),
            authorized=True,
        )
        request = EffectRequest("effect", {"target": "X"})
        first = engine.prepare(request)
        self.assertEqual(first.decision, AUTHORIZE)
        self.assertEqual(engine.commit(first.reservation_id).decision, AUTHORIZE)
        token_reissue = engine.prepare(request)
        self.assertEqual(token_reissue.decision, BLOCK)
        self.assertEqual(token_reissue.reason, "authorization_budget_exhausted")

        engine.commit_atom(
            "target",
            "X",
            kind="commitment",
            evidence_ids=("confirmation:v2",),
            authorized=True,
        )
        fresh_grant = engine.prepare(request)
        self.assertEqual(fresh_grant.decision, AUTHORIZE)
        self.assertEqual(engine.commit(fresh_grant.reservation_id).decision, AUTHORIZE)


if __name__ == "__main__":
    unittest.main()
