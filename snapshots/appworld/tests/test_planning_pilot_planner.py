"""Meaningful mechanism tests; these are not natural-task success scores."""

from dataclasses import replace
import copy
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.planning_pilot.planner import PlanningOption, PlanningState, choose_action


def ordering_problem():
    # Both goals are required.  Finishing the cheap item change first makes the
    # address change unavailable; address first preserves both goals.
    state = PlanningState(
        goals=("address", "items"),
        options=(
            PlanningOption("items", goal_ids=("items",), cost=1),
            PlanningOption("address", goal_ids=("address",), cost=2),
        ),
        payload={"events": []},
    )

    def successor(current, option):
        completed = current.completed | set(option.goal_ids)
        remaining = tuple(o for o in current.options if o.option_id != option.option_id)
        if option.option_id == "items":
            remaining = tuple(replace(o, viable=False) for o in remaining)
        # Deliberate mutation verifies that the planner passed a private copy.
        current.payload["events"].append(option.option_id)
        return replace(current, completed=frozenset(completed), options=remaining)

    return state, successor


@pytest.mark.parametrize("representation", ["flat", "graph"])
def test_lookahead_preserves_both_goals_while_greedy_prefers_cheap_immediate_action(representation):
    state, successor = ordering_problem()
    before = copy.deepcopy(state)
    greedy = choose_action(state, representation=representation, strategy="greedy", successor=successor)
    search = choose_action(state, representation=representation, strategy="lookahead", successor=successor, timeout_ms=5000)
    assert greedy.selected_id == "items"
    assert search.path == ("address", "items")
    assert search.score[1] == 2
    assert state == before
    assert search.audit["authorization_granted"] is False


def test_alternatives_fulfill_one_goal_without_requiring_both_actions():
    state = PlanningState(goals=("travel",), options=(
        PlanningOption("expensive", goal_ids=("travel",), cost=5),
        PlanningOption("cheap", goal_ids=("travel",), cost=1),
    ))
    def successor(current, option):
        return replace(current, completed=frozenset(option.goal_ids))
    choice = choose_action(state, strategy="lookahead", successor=successor, timeout_ms=5000)
    assert choice.path == ("cheap",)


def shared_read_problem():
    return PlanningState(goals=("a", "b"), options=(
        PlanningOption("read_one", kind="read", provides=("one",)),
        PlanningOption("read_shared", kind="read", provides=("shared",)),
        PlanningOption("a", goal_ids=("a",), requires=("one", "shared"), executable=False),
        PlanningOption("b", goal_ids=("b",), requires=("shared",), executable=False),
    ))


@pytest.mark.parametrize("strategy", ["greedy", "lookahead"])
def test_graph_and_flat_choose_same_shared_read(strategy):
    state = shared_read_problem()
    flat = choose_action(state, representation="flat", strategy=strategy, timeout_ms=5000)
    graph = choose_action(state, representation="graph", strategy=strategy, timeout_ms=5000)
    assert flat.selected_id == graph.selected_id == "read_shared"
    assert flat.score == graph.score
    assert flat.audit["flat_candidate_scans"] > 0
    assert flat.audit["flat_cache_hits"] > 0
    assert graph.audit["graph_index_builds"] > 0
    assert graph.audit["graph_lookups"] > 0
    assert graph.audit["flat_candidate_scans"] == 0


def test_unknown_read_or_question_never_calls_transition_or_completes_goals():
    def forbidden(*args):
        raise AssertionError("unknown observation must not be simulated as true")
    for kind in ("read", "ask"):
        state = PlanningState(goals=("g",), options=(
            PlanningOption("info", kind=kind, goal_ids=("g",), provides=("receipt",)),
            PlanningOption("write", goal_ids=("g",), requires=("receipt",), executable=False),
        ))
        result = choose_action(state, strategy="lookahead", successor=forbidden, timeout_ms=5000)
        assert result.path == ("info",)
        assert result.score[1] == 0
        assert state.facts == frozenset()
        assert result.audit["successor_calls"] == 0


@pytest.mark.parametrize("budget", [{"timeout_ms": 0}, {"max_states": 1}])
def test_budget_exhaustion_uses_audited_greedy_fallback(budget):
    state, successor = ordering_problem()
    result = choose_action(state, strategy="lookahead", successor=successor, **budget)
    assert result.selected_id == "items"
    assert result.audit["fallback_reason"] in {"time_budget", "state_budget"}
    assert result.audit["global_optimum_claimed"] is False


def test_refuted_option_and_missing_real_prerequisite_cannot_be_selected():
    state = PlanningState(goals=("g",), options=(
        PlanningOption("forbidden", goal_ids=("g",), cost=0, viable=False),
        PlanningOption("not_observed", goal_ids=("g",), requires=("unseen",)),
        PlanningOption("ask", kind="ask", goal_ids=("g",)),
    ))
    assert choose_action(state).selected_id == "ask"


def test_successor_cannot_silently_drop_a_user_goal():
    state, _ = ordering_problem()
    with pytest.raises(ValueError, match="remove or add"):
        choose_action(state, strategy="lookahead", timeout_ms=5000,
                      successor=lambda s, o: replace(s, goals=("items",)))


def test_no_action_when_all_goals_complete_and_malformed_cost_rejected():
    assert choose_action(PlanningState(goals=("g",), completed=frozenset({"g"}))).selected_id is None
    with pytest.raises(ValueError, match="cost"):
        choose_action(PlanningState(goals=("g",), options=(PlanningOption("x", cost=float("nan")),)))


def test_duplicate_alternatives_do_not_inflate_shared_repair_value():
    state = shared_read_problem()
    state = replace(state, options=state.options + (
        PlanningOption("a_alternative", goal_ids=("a",), requires=("one",), executable=False),
    ))
    for mode in ("flat", "graph"):
        assert choose_action(state, representation=mode).selected_id == "read_shared"


@pytest.mark.parametrize("kind", ["read", "ask"])
@pytest.mark.parametrize("representation", ["flat", "graph"])
def test_leftover_information_candidate_does_not_hide_policy_refuted_goal(kind, representation):
    state, base_successor = ordering_problem()
    state = replace(state, options=state.options + (
        PlanningOption("address_information", kind=kind, goal_ids=("address",), cost=0),
    ))
    def successor(current, option):
        projected = base_successor(current, option)
        # The bridge may retain an explicitly proposed read/question even when
        # an earlier write has made the corresponding effect policy-refuted.
        return replace(projected, options=tuple(
            replace(o, viable=True) if o.option_id == "address_information" else o
            for o in projected.options
        ))
    choice = choose_action(state, strategy="lookahead", representation=representation,
                           successor=successor, horizon=1, timeout_ms=5000)
    # At depth one both writes complete one goal. A leftover read must not make
    # the cheaper, destructive write appear to preserve the other effect goal.
    assert choice.path == ("address",)
    assert choice.score[:2] == (2.0, 1.0)
    assert choice.audit["global_optimum_claimed"] is False


@pytest.mark.parametrize("representation", ["flat", "graph"])
def test_unknown_effect_remains_covered_pending_its_read(representation):
    state = PlanningState(goals=("g",), options=(
        PlanningOption("effect", goal_ids=("g",), executable=False, requires=("fresh",)),
        PlanningOption("read", kind="read", goal_ids=("g",), provides=("fresh",)),
    ))
    choice = choose_action(state, strategy="lookahead", representation=representation, timeout_ms=5000)
    assert choice.selected_id == "read"
    assert choice.score[:2] == (1.0, 0.0)
    assert choice.audit["unknown_values_deferred"] is True


def test_pure_information_goal_remains_covered_without_an_effect_candidate():
    state = PlanningState(goals=("information",), options=(
        PlanningOption("lookup", kind="read", goal_ids=("information",)),
    ))
    choice = choose_action(state, strategy="lookahead", timeout_ms=5000)
    assert choice.selected_id == "lookup"
    assert choice.score[:2] == (1.0, 0.0)
