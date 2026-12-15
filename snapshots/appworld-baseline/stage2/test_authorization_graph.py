"""Zero-API checks of dependency diagnostics and approximate read planning."""
import itertools

import pytest

from authorization_graph import (
    DependencyCycleError, ReadCandidate, greedy_shared_witness_cover,
    strongly_connected_components, validate_dependency_dag,
    validate_derivation_dependencies, weakly_connected_components,
)


def test_scc_reports_only_actual_cycle_nodes_including_self_loop():
    graph = {"a": ["b"], "b": ["a"], "downstream": ["a"], "self": ["self"], "free": []}
    assert strongly_connected_components(graph) == (("a", "b"), ("downstream",), ("free",), ("self",))
    with pytest.raises(DependencyCycleError) as error:
        validate_dependency_dag(graph)
    assert error.value.cycles == (("a", "b"), ("self",))
    assert "downstream" not in str(error.value)


def test_stable_kahn_order_accepts_unsorted_nodes_and_implicit_witnesses():
    graph = {"total": ["tax", "subtotal"], "tax": ["subtotal"], "subtotal": ["price", "quantity"]}
    assert validate_dependency_dag(graph) == ["price", "quantity", "subtotal", "tax", "total"]
    assert validate_dependency_dag(dict(reversed(list(graph.items())))) == validate_dependency_dag(graph)
    assert validate_dependency_dag({}) == []


def test_tarjan_does_not_depend_on_python_recursion_limit():
    graph = {str(i): [str(i + 1)] for i in range(2000)}
    graph["2000"] = ["0"]
    assert len(strongly_connected_components(graph)) == 1
    with pytest.raises(DependencyCycleError) as error:
        validate_dependency_dag(graph)
    assert len(error.value.cycles[0]) == 2001


def test_wcc_shares_identity_but_does_not_claim_price_change_affects_both():
    graph = {"grant:A": ["user:1", "price:A"], "grant:B": ["user:1", "price:B"], "grant:C": ["song:3"]}
    assert weakly_connected_components(graph) == (
        ("grant:A", "grant:B", "price:A", "price:B", "user:1"),
        ("grant:C", "song:3"),
    )
    assert weakly_connected_components({}) == ()


def test_derivation_validator_uses_actual_acg_expression_atoms():
    import guard_v2  # Configures the exact ACG package used by the guard.

    rules = [
        {"id": "grand", "output": "total", "expression": {"atom": "subtotal"}},
        {"id": "sub", "output": "subtotal", "expression": {"atom": "witness:price"}},
    ]
    assert validate_derivation_dependencies(rules) == ["subtotal", "total"]
    cyclic = [
        {"output": "a", "expression": {"atom": "b"}},
        {"output": "b", "expression": 1, "authority": {"mode": "bounded", "predicate": {"atom": "a"}}},
    ]
    with pytest.raises(DependencyCycleError) as error:
        validate_derivation_dependencies(cyclic)
    assert error.value.cycles == (("a", "b"),)
    with pytest.raises(ValueError, match="duplicate derivation output"):
        validate_derivation_dependencies([rules[0], rules[0]])


def test_shared_cover_reuses_one_read_across_actions():
    candidates = [ReadCandidate("user", {"user:u1:owner", "user:u1:address"}),
                  ReadCandidate("order1", {"order:1:status"}),
                  ReadCandidate("order2", {"order:2:status"})]
    missing = {"a": {"user:u1:owner", "order:1:status"},
               "b": {"user:u1:owner", "user:u1:address", "order:2:status"}}
    plan = greedy_shared_witness_cover(missing, candidates)
    independent = [greedy_shared_witness_cover({action: atoms}, candidates) for action, atoms in missing.items()]
    assert plan.complete and plan.total_cost == 3
    assert len(plan.selected) == 3
    assert sum(len(p.selected) for p in independent) == 4
    assert plan.covered == frozenset().union(*missing.values())


def test_entity_scopes_never_share_same_named_atom_across_orders():
    plan = greedy_shared_witness_cover({"write2": {"orders:#W2:status"}},
                                      [ReadCandidate("read1", {"orders:#W1:status"}),
                                       ReadCandidate("read2", {"orders:#W2:status"})])
    assert plan.read_ids == ("read2",)


def test_greedy_is_not_misreported_as_optimal():
    candidates = [ReadCandidate("A", {"1", "2", "3", "4"}),
                  ReadCandidate("B", {"1", "2", "5"}),
                  ReadCandidate("C", {"3", "4", "6"})]
    required = set("123456")
    plan = greedy_shared_witness_cover({"action": required}, candidates)
    assert plan.read_ids == ("A", "B", "C") and plan.complete
    assert candidates[1].covers | candidates[2].covers == required
    assert plan.total_cost == 3  # A two-read cover exists; no "minimum" promise.


def test_costs_and_ties_are_deterministic():
    candidates = [ReadCandidate("expensive", {"a", "b"}, 4), ReadCandidate("b", {"b"}), ReadCandidate("a", {"a"})]
    for permutation in itertools.permutations(candidates):
        assert greedy_shared_witness_cover({"action": {"a", "b"}}, permutation).read_ids == ("a", "b")


@pytest.mark.parametrize("cost", [0, -1, float("inf"), float("nan"), True, "1"])
def test_invalid_costs_are_rejected(cost):
    with pytest.raises(ValueError, match="strictly positive"):
        ReadCandidate("bad", {"a"}, cost)


def test_empty_and_uncoverable_plans_report_expected_not_observed_coverage():
    assert greedy_shared_witness_cover({}, []).complete
    missing = greedy_shared_witness_cover({"a": {"x", "y"}}, [ReadCandidate("x", {"x"})])
    assert not missing.complete and missing.uncovered == {"y"}
    assert missing.covered == {"x"} and missing.total_cost == 1


def test_same_concrete_read_call_is_selected_once_and_conflicts_are_rejected():
    payload = {"app": "test", "api": "read", "arguments": {"id": "A"}}
    candidates = [ReadCandidate("alias_z", {"x"}, tool_payload=payload),
                  ReadCandidate("alias_a", {"x"}, tool_payload=dict(reversed(list(payload.items()))))]
    plan = greedy_shared_witness_cover({"a": {"x"}, "b": {"x"}}, candidates)
    assert plan.read_ids == ("alias_a",) and plan.total_cost == 1
    with pytest.raises(ValueError, match="same read call"):
        greedy_shared_witness_cover({"a": {"x"}}, candidates + [ReadCandidate("wrong", {"y"}, tool_payload=payload)])
    with pytest.raises(ValueError, match="read id"):
        greedy_shared_witness_cover({}, [ReadCandidate("same", {"x"}), ReadCandidate("same", {"y"})])


def test_malformed_names_cannot_be_silently_split_into_characters():
    with pytest.raises(ValueError, match="collection"):
        validate_dependency_dag({"a": "parent"})
    with pytest.raises(ValueError, match="collection"):
        ReadCandidate("bad", "order:status")
