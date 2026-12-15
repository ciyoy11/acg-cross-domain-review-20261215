"""Round-1 verification tests for incremental derivation and cross-obligation graph analysis."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from acg.core import AuthorizationClosureEngine
from acg.dependency_planner import (
    IMPACT_HARD_CLOSURE,
    IMPACT_RECOVERABLE_REPAIR,
    IMPACT_UNCERTAIN_THREAT,
    DomainTransitionModel,
    FullRecomputeDependencyPlanner,
    Obligation,
    ObligationOption,
    PersistentIncrementalDependencyPlanner,
    ReadCandidate,
)
from acg.domains.retail_witnesses import project_retail_witnesses

REPO_ROOT = Path(__file__).resolve().parents[1]
RETAIL_SPEC_DIR = REPO_ROOT / "specs" / "retail"
AIRLINE_SPEC_DIR = REPO_ROOT / "specs" / "airline"


def _load_retail_bundle():
    recovery = json.loads((RETAIL_SPEC_DIR / "recovery.json").read_text(encoding="utf-8"))
    specs = {}
    for tool, entry in recovery["tools"].items():
        specs[tool] = json.loads((RETAIL_SPEC_DIR / entry["effect_spec"]).read_text(encoding="utf-8"))
    return recovery, specs


def _retail_projector(user_id: str | None, observed_orders: set[str], observed_users: set[str]):
    def project(option: ObligationOption, state_cache):
        required = list(option.effect_spec.get("execution_metadata", {}).get("required_witnesses", []))
        return project_retail_witnesses(
            db=state_cache,
            required_witnesses=required,
            arguments=option.known_arguments,
            authenticated_user_id=user_id,
            observed_user_ids=set(observed_users),
            observed_order_ids=set(observed_orders),
            observed_product_ids=set((state_cache.get("products") or {}).keys()),
            observed_item_ids=set((state_cache.get("items") or {}).keys()),
            committed_receipts=set(),
        ).fields

    return project


def _make_retail_db():
    return {
        "users": {
            "u1": {
                "user_id": "u1",
                "address": {"address1": "Old St", "city": "NYC", "state": "NY", "country": "USA", "zip": "10001"},
                "payment_methods": {
                    "card_1": {"id": "card_1", "source": "credit_card"},
                    "card_2": {"id": "card_2", "source": "credit_card"},
                },
            }
        },
        "orders": {
            "#W1": {
                "order_id": "#W1",
                "user_id": "u1",
                "status": "pending",
                "address": {"address1": "Old St", "city": "NYC", "state": "NY", "country": "USA", "zip": "10001"},
                "items": [{"item_id": "i1", "product_id": "p1", "price": 50.0}],
                "payment_history": [{"transaction_type": "payment", "amount": 50.0, "payment_method_id": "card_1"}],
            },
            "#W2": {
                "order_id": "#W2",
                "user_id": "u1",
                "status": "pending",
                "address": {"address1": "Old St", "city": "NYC", "state": "NY", "country": "USA", "zip": "10001"},
                "items": [{"item_id": "i2", "product_id": "p1", "price": 50.0}],
                "payment_history": [{"transaction_type": "payment", "amount": 50.0, "payment_method_id": "card_1"}],
            },
        },
        "products": {
            "p1": {
                "product_id": "p1",
                "variants": {
                    "i1": {"item_id": "i1", "available": True, "price": 50.0},
                    "i1_new": {"item_id": "i1_new", "available": True, "price": 50.0},
                    "i2": {"item_id": "i2", "available": True, "price": 50.0},
                },
            }
        },
        "items": {},
    }


def _make_option(
    option_id: str,
    tool_name: str,
    known_args: dict,
    recovery: dict,
    specs: dict,
    *,
    missing_args: tuple[str, ...] = (),
    has_valid_approval: bool = False,
    fulfills_goal_kind: str | None = None,
    predicted_transition: dict | None = ...,
    no_state_mutation: bool = False,
    extra_write_entities: tuple[tuple[str, str], ...] = (),
) -> ObligationOption:
    entry = recovery["tools"][tool_name]
    trans = entry.get("predicted_transition") if predicted_transition is ... else predicted_transition
    return ObligationOption(
        option_id=option_id,
        tool_name=tool_name,
        schema_id=entry["effect_schema"],
        effect_spec=specs[tool_name],
        known_arguments=known_args,
        missing_arguments=missing_args,
        predicted_transition=trans,
        no_state_mutation=no_state_mutation,
        fulfills_goal_kind=fulfills_goal_kind,
        extra_write_entities=extra_write_entities,
        has_valid_approval=has_valid_approval,
    )


def test_incremental_derivation_matches_derive_all_and_saves_evals():
    """Algorithm 2: incremental topological derivation is strictly equivalent to derive_all."""
    spec = json.loads(
        (AIRLINE_SPEC_DIR / "effects" / "update_reservation_flights.json").read_text(encoding="utf-8")
    )
    full_engine = AuthorizationClosureEngine(spec, incremental_derivation=False)
    inc_engine = AuthorizationClosureEngine(spec, incremental_derivation=True)

    events = [
        {"event_type": "commitment", "fields": {"reservation_id": "R1", "cabin": "economy"}, "evidence_ids": ["e1"]},
        {"event_type": "witness", "fields": {"presented_user_id": "u1"}, "evidence_ids": ["e2"]},
        {"event_type": "revision", "fields": {"cabin": "business"}, "evidence_ids": ["e3"]},
    ]
    for ev in events:
        full_engine.ingest_event(ev)
        inc_engine.ingest_event(ev)

    assert set(full_engine.bindings.keys()) == set(inc_engine.bindings.keys())
    for atom_id in full_engine.bindings:
        fb, ib = full_engine.bindings[atom_id], inc_engine.bindings[atom_id]
        assert (fb.value, fb.active, fb.authorized, fb.version, fb.parents) == (
            ib.value, ib.active, ib.authorized, ib.version, ib.parents
        )
    assert inc_engine.derivation_eval_count < full_engine.derivation_eval_count


def test_task41_partial_goal_order_and_unrelated_not_blocked():
    """Missing-arg address change blocks item change on #W1, NOT #W2 or user."""
    recovery, specs = _load_retail_bundle()
    db = _make_retail_db()
    proj = _retail_projector("u1", {"#W1", "#W2"}, {"u1"})

    g_addr_w1 = Obligation(
        "g_addr_w1",
        (
            _make_option(
                "opt_addr_w1",
                "modify_pending_order_address",
                {"order_id": "#W1"},
                recovery,
                specs,
                missing_args=("address1", "address2", "city", "country", "state", "zip"),
            ),
        ),
        conditional=False,
    )
    g_items_w1 = Obligation(
        "g_items_w1",
        (
            _make_option(
                "opt_items_w1",
                "modify_pending_order_items",
                {"order_id": "#W1", "item_ids": ["i1"], "new_item_ids": ["i1_new"], "payment_method_id": "card_1"},
                recovery,
                specs,
            ),
        ),
    )
    g_addr_w2 = Obligation(
        "g_addr_w2",
        (_make_option("opt_addr_w2", "modify_pending_order_address", {"order_id": "#W2"}, recovery, specs),),
    )
    g_user_addr = Obligation(
        "g_user_addr",
        (_make_option("opt_user_addr", "modify_user_address", {"user_id": "u1"}, recovery, specs),),
    )

    obligations = [g_addr_w1, g_items_w1, g_addr_w2, g_user_addr]
    full_p = FullRecomputeDependencyPlanner(recovery, proj, specs)
    inc_p = PersistentIncrementalDependencyPlanner(recovery, proj, specs)

    r_full = full_p.set_state(db, obligations)
    r_inc = inc_p.set_state(db, obligations)
    assert r_full == r_inc

    assert ("g_addr_w1", "g_items_w1") in r_inc.hard_precedence_edges
    assert "g_items_w1" in r_inc.deferred_by_hard_order
    assert "g_items_w1" not in r_inc.ordering_unblocked_frontier
    assert r_inc.cyclic_sccs == ()
    assert set(r_inc.ordering_unblocked_frontier) == {"g_addr_w1", "g_addr_w2", "g_user_addr"}
    assert ("g_addr_w1", "g_items_w1") in r_inc.wcc_components
    assert ("g_addr_w2",) in r_inc.wcc_components
    assert ("g_user_addr",) in r_inc.wcc_components

    db_after = copy.deepcopy(db)
    db_after["orders"]["#W1"]["address"]["address1"] = "New St"
    r_full2 = full_p.apply_update(
        state_patches={("orders", "#W1"): db_after["orders"]["#W1"]},
        remove_obligation_ids=["g_addr_w1"],
    )
    r_inc2 = inc_p.apply_update(
        state_patches={("orders", "#W1"): db_after["orders"]["#W1"]},
        remove_obligation_ids=["g_addr_w1"],
    )
    assert r_full2 == r_inc2
    assert "g_items_w1" in r_inc2.ordering_unblocked_frontier


def test_conditional_obligation_holds_uncertainty_and_releases_when_unneeded():
    """Conditional target holds item change until verified; releases when dropped."""
    recovery, specs = _load_retail_bundle()
    db = _make_retail_db()
    proj = _retail_projector("u1", {"#W1"}, {"u1"})

    g_check_addr = Obligation(
        "g_check_addr",
        (_make_option("opt_addr", "modify_pending_order_address", {"order_id": "#W1"}, recovery, specs),),
        conditional=True,
    )
    g_items = Obligation(
        "g_items",
        (
            _make_option(
                "opt_items",
                "modify_pending_order_items",
                {"order_id": "#W1", "item_ids": ["i1"], "new_item_ids": ["i1_new"], "payment_method_id": "card_1"},
                recovery,
                specs,
            ),
        ),
    )
    full_p = FullRecomputeDependencyPlanner(recovery, proj, specs)
    inc_p = PersistentIncrementalDependencyPlanner(recovery, proj, specs)

    r1_f = full_p.set_state(db, [g_check_addr, g_items])
    r1_i = inc_p.set_state(db, [g_check_addr, g_items])
    assert r1_f == r1_i
    assert r1_i.hard_precedence_edges == ()
    assert r1_i.deferred_by_uncertainty == {"g_items": ("g_check_addr",)}
    assert "g_items" not in r1_i.ordering_unblocked_frontier
    assert any(e.impact_type == IMPACT_UNCERTAIN_THREAT for e in r1_i.impact_edges)

    r2_f = full_p.apply_update(remove_obligation_ids=["g_check_addr"])
    r2_i = inc_p.apply_update(remove_obligation_ids=["g_check_addr"])
    assert r2_f == r2_i
    assert r2_i.ordering_unblocked_frontier == ("g_items",)


def test_recoverable_invalidation_not_misclassified_as_deadlock():
    """Recoverable approval/evidence invalidation is soft cost, NOT hard cycle."""
    recovery, specs = _load_retail_bundle()
    db = _make_retail_db()
    proj = _retail_projector("u1", {"#W1"}, {"u1"})

    g_addr = Obligation(
        "g_addr",
        (
            _make_option(
                "opt_addr",
                "modify_pending_order_address",
                {
                    "order_id": "#W1",
                    "address1": "New St",
                    "address2": "",
                    "city": "NYC",
                    "state": "NY",
                    "country": "USA",
                    "zip": "10001",
                },
                recovery,
                specs,
                has_valid_approval=False,
            ),
        ),
    )
    g_pay = Obligation(
        "g_pay",
        (
            _make_option(
                "opt_pay",
                "modify_pending_order_payment",
                {"order_id": "#W1", "payment_method_id": "card_2"},
                recovery,
                specs,
                has_valid_approval=True,
            ),
        ),
    )

    full_p = FullRecomputeDependencyPlanner(recovery, proj, specs)
    inc_p = PersistentIncrementalDependencyPlanner(recovery, proj, specs)
    rf = full_p.set_state(db, [g_addr, g_pay])
    ri = inc_p.set_state(db, [g_addr, g_pay])
    assert rf == ri
    assert ri.hard_precedence_edges == ()
    assert ri.cyclic_sccs == ()
    assert any(e.impact_type == IMPACT_RECOVERABLE_REPAIR for e in ri.impact_edges)
    assert ri.ordering_unblocked_frontier[0] == "g_pay"
    assert set(ri.ordering_unblocked_frontier) == {"g_addr", "g_pay"}


def test_entity_scoped_evidence_prevents_cross_order_false_sharing():
    """Fix 1: Reading Order #W1 must NEVER count as covering Order #W2's missing status."""
    recovery, specs = _load_retail_bundle()
    db = _make_retail_db()
    # Order #W1 is ALREADY observed; only Order #W2 is unobserved!
    proj = _retail_projector("u1", {"#W1"}, {"u1"})

    obligations = [
        Obligation("g1", (_make_option("o1", "modify_pending_order_address", {"order_id": "#W1"}, recovery, specs),)),
        Obligation("g2", (_make_option("o2", "modify_pending_order_address", {"order_id": "#W2"}, recovery, specs),)),
    ]
    # Read for #W1 provides ONLY #W1 scoped atoms; read for #W2 provides #W2 scoped atoms.
    reads = [
        ReadCandidate(
            "read_w1",
            "get_order_details",
            {"order_id": "#W1"},
            ("orders:#W1:order_observed", "orders:#W1:order_status", "orders:#W1:order_user_id"),
            cost=1.0,
        ),
        ReadCandidate(
            "read_w2",
            "get_order_details",
            {"order_id": "#W2"},
            ("orders:#W2:order_observed", "orders:#W2:order_status", "orders:#W2:order_user_id"),
            cost=1.0,
        ),
    ]
    full_p = FullRecomputeDependencyPlanner(recovery, proj, specs)
    inc_p = PersistentIncrementalDependencyPlanner(recovery, proj, specs)
    rf = full_p.set_state(db, obligations, reads)
    ri = inc_p.set_state(db, obligations, reads)
    assert rf == ri
    # Must select read_w2, NOT read_w1 (even though read_w1 sorts earlier alphabetically!)
    assert ri.recommended_read is not None
    assert ri.recommended_read.read_id == "read_w2"
    assert set(ri.recommended_read_covered) == {
        "orders:#W2:order_observed",
        "orders:#W2:order_status",
        "orders:#W2:order_user_id",
    }


def test_unspecified_mutating_transition_is_uncertain_not_none():
    """Fix 2a: Mutating tool with predicted_transition=None is NOT treated as IMPACT_NONE."""
    recovery, specs = _load_retail_bundle()
    db = _make_retail_db()
    proj = _retail_projector("u1", {"#W1"}, {"u1"})

    g_unspec = Obligation(
        "g_unspec",
        (
            _make_option(
                "opt_unspec",
                "modify_pending_order_items",
                {"order_id": "#W1", "item_ids": ["i1"], "new_item_ids": ["i1_new"], "payment_method_id": "card_1"},
                recovery,
                specs,
                predicted_transition=None,
                no_state_mutation=False,
            ),
        ),
    )
    g_addr = Obligation(
        "g_addr",
        (_make_option("opt_addr", "modify_pending_order_address", {"order_id": "#W1"}, recovery, specs),),
    )
    full_p = FullRecomputeDependencyPlanner(recovery, proj, specs)
    inc_p = PersistentIncrementalDependencyPlanner(recovery, proj, specs)
    rf = full_p.set_state(db, [g_unspec, g_addr])
    ri = inc_p.set_state(db, [g_unspec, g_addr])
    assert rf == ri
    assert "g_unspec" in ri.deferred_by_uncertainty
    assert "g_unspec" not in ri.ordering_unblocked_frontier


def test_strict_recoverability_rejects_unrelated_const_writer():
    """Fix 2c: Writer setting status='archived' does NOT restore a policy requiring 'pending'."""
    manifest = {
        "tools": {
            "cancel_order": {
                "predicted_transition": {
                    "collection": "orders",
                    "key_argument": "order_id",
                    "field_updates": {"status": {"const": "cancelled"}},
                }
            },
            "archive_order": {
                "predicted_transition": {
                    "collection": "orders",
                    "key_argument": "order_id",
                    "field_updates": {"status": {"const": "archived"}},
                }
            },
        }
    }
    model = DomainTransitionModel(manifest)
    # Transitioning cancelled -> archived does NOT restore required status == "pending"!
    assert (
        model.recoverability_status(
            "orders", "status", "cancelled", required_const_values={'"pending"'}
        )
        == "non_restorable"
    )
    # Whereas if a tool explicitly restores "pending", it IS restorable_const.
    manifest["tools"]["reopen_order"] = {
        "predicted_transition": {
            "collection": "orders",
            "key_argument": "order_id",
            "field_updates": {"status": {"const": "pending"}},
        }
    }
    model2 = DomainTransitionModel(manifest)
    assert (
        model2.recoverability_status(
            "orders", "status", "cancelled", required_const_values={'"pending"'}
        )
        == "restorable_const"
    )


def test_different_goal_kind_alternative_is_rejected_at_construction():
    """Fix 3a: Cannot disguise modify_payment as an alternative for cancel_order."""
    recovery, specs = _load_retail_bundle()
    opt_cancel = _make_option(
        "opt_cancel",
        "cancel_pending_order",
        {"order_id": "#W1", "reason": "no longer needed"},
        recovery,
        specs,
        fulfills_goal_kind="cancel_order",
    )
    opt_pay = _make_option(
        "opt_pay",
        "modify_pending_order_payment",
        {"order_id": "#W1", "payment_method_id": "card_2"},
        recovery,
        specs,
        fulfills_goal_kind="modify_payment",
    )
    with pytest.raises(ValueError, match="goal_kind"):
        Obligation("g_cancel", (opt_cancel, opt_pay), goal_kind="cancel_order")


def test_scc_simultaneous_two_option_backtracking_and_budget_reporting():
    """Fix 3b: Simultaneous 2-obligation same-goal alternative switch resolves cycle; cap reported."""
    # Two obligations gA ("reserve_slot_A") and gB ("reserve_slot_B") share exclusive slots S1, S2.
    # Default options BOTH use slot S1 -> mutually hard-close each other (size-2 SCC!).
    # Switching ONLY gA to S2 still leaves gA(S2) vs gB(S1)? Wait: to test simultaneous 2-switch,
    # suppose default gA uses S1, default gB uses S1; gA alt uses S2, gB alt uses S3,
    # while S2 is blocked if gB stays on S1 (shared lock L12) -> ONLY switching BOTH (gA->S2, gB->S3) breaks cycle!
    def make_slot_spec(required_flag: str):
        return {
            "derivations": [],
            "effects": {
                "slot_effect": {
                    "argument_bindings": {"res_id": "res_id"},
                    "budget": 1,
                    "policies": [
                        {
                            "id": f"{required_flag}_available",
                            "expression": {"op": "eq", "args": [{"atom": required_flag}, {"const": True}]},
                        }
                    ],
                    "proof_atoms": [],
                }
            },
        }

    recovery = {
        "tools": {
            "take_ab_default": {
                "predicted_transition": {
                    "collection": "slots",
                    "key_argument": "res_id",
                    "field_updates": {"flag_a": {"const": False}, "flag_b": {"const": False}},
                }
            },
            "take_a_alt": {
                "predicted_transition": {
                    "collection": "slots",
                    "key_argument": "res_id",
                    "field_updates": {"flag_b": {"const": False}},
                }
            },
            "take_b_alt": {
                "predicted_transition": {
                    "collection": "slots",
                    "key_argument": "res_id",
                    "field_updates": {"flag_a": {"const": False}},
                }
            },
            "take_a_clean": {
                "predicted_transition": {
                    "collection": "slots",
                    "key_argument": "res_id",
                    "field_updates": {"flag_a2": {"const": False}},
                }
            },
            "take_b_clean": {
                "predicted_transition": {
                    "collection": "slots",
                    "key_argument": "res_id",
                    "field_updates": {"flag_b2": {"const": False}},
                }
            },
        }
    }
    db = {
        "slots": {
            "pool": {
                "flag_a": True,
                "flag_b": True,
                "flag_a2": True,
                "flag_b2": True,
            }
        }
    }

    def proj(opt: ObligationOption, sc):
        rec = (sc.get("slots") or {}).get(opt.known_arguments["res_id"], {})
        return dict(rec)

    # gA options all fulfill "book_flight_A"; gB options all fulfill "book_flight_B".
    # (0,0): take_ab_default vs take_ab_default -> mutual cycle (closes flag_a & flag_b)
    # (1,0): take_a_clean (needs flag_a2, writes flag_a2) vs take_ab_default (needs flag_b, writes flag_a & flag_b)?
    # Better: make (1,0) and (0,1) STILL cycle so ONLY (1,1) resolves!
    # gA opt0: needs flag_a, closes flag_b & flag_b2
    # gA opt1: needs flag_a2, closes flag_b (does NOT close flag_b2)
    # gB opt0: needs flag_b, closes flag_a & flag_a2
    # gB opt1: needs flag_b2, closes flag_a (does NOT close flag_a2)
    # Check all 4 pairs:
    #   (0,0): gA0 closes gB0(flag_b), gB0 closes gA0(flag_a) -> CYCLE!
    #   (1,0): gA1 closes gB0(flag_b), gB0 closes gA1(flag_a2) -> CYCLE!
    #   (0,1): gA0 closes gB1(flag_b2), gB1 closes gA0(flag_a) -> CYCLE!
    #   (1,1): gA1 closes flag_b (gB1 needs flag_b2 -> OK!), gB1 closes flag_a (gA1 needs flag_a2 -> OK!) -> NO CYCLE!
    g_a = Obligation(
        "gA",
        (
            ObligationOption(
                "gA_opt0",
                "book_a_path0",
                "slot_effect",
                make_slot_spec("flag_a"),
                {"res_id": "pool"},
                predicted_transition={
                    "collection": "slots",
                    "key_argument": "res_id",
                    "field_updates": {"flag_b": {"const": False}, "flag_b2": {"const": False}},
                },
                fulfills_goal_kind="book_flight_A",
            ),
            ObligationOption(
                "gA_opt1",
                "book_a_path1",
                "slot_effect",
                make_slot_spec("flag_a2"),
                {"res_id": "pool"},
                predicted_transition={
                    "collection": "slots",
                    "key_argument": "res_id",
                    "field_updates": {"flag_b": {"const": False}},
                },
                fulfills_goal_kind="book_flight_A",
            ),
        ),
        goal_kind="book_flight_A",
    )
    g_b = Obligation(
        "gB",
        (
            ObligationOption(
                "gB_opt0",
                "book_b_path0",
                "slot_effect",
                make_slot_spec("flag_b"),
                {"res_id": "pool"},
                predicted_transition={
                    "collection": "slots",
                    "key_argument": "res_id",
                    "field_updates": {"flag_a": {"const": False}, "flag_a2": {"const": False}},
                },
                fulfills_goal_kind="book_flight_B",
            ),
            ObligationOption(
                "gB_opt1",
                "book_b_path1",
                "slot_effect",
                make_slot_spec("flag_b2"),
                {"res_id": "pool"},
                predicted_transition={
                    "collection": "slots",
                    "key_argument": "res_id",
                    "field_updates": {"flag_a": {"const": False}},
                },
                fulfills_goal_kind="book_flight_B",
            ),
        ),
        goal_kind="book_flight_B",
    )

    # With sufficient budget (32), simultaneous switch (1,1) is found by BOTH Arm 2 and Arm 3!
    full_p = FullRecomputeDependencyPlanner(recovery, proj, max_cycle_combinations=32)
    inc_p = PersistentIncrementalDependencyPlanner(recovery, proj, max_cycle_combinations=32)
    rf = full_p.set_state(db, [g_a, g_b])
    ri = inc_p.set_state(db, [g_a, g_b])
    assert rf == ri
    assert ri.cyclic_sccs == ()
    assert ri.selected_options == {"gA": "gA_opt1", "gB": "gB_opt1"}
    assert ri.cycle_combinations_tried == 3  # tried (1,0), (0,1), then (1,1) succeeded!
    assert ri.cycle_search_exhausted is True
    assert set(ri.ordering_unblocked_frontier) == {"gA", "gB"}

    # With tight budget (2), only single switches (1,0) and (0,1) are tried -> reports NOT exhausted
    # and keeps both cyclic nodes OUT of ordering_unblocked_frontier!
    full_cap = FullRecomputeDependencyPlanner(recovery, proj, max_cycle_combinations=2)
    inc_cap = PersistentIncrementalDependencyPlanner(recovery, proj, max_cycle_combinations=2)
    rf_cap = full_cap.set_state(db, [g_a, g_b])
    ri_cap = inc_cap.set_state(db, [g_a, g_b])
    assert rf_cap == ri_cap
    assert ri_cap.cyclic_sccs == (("gA", "gB"),)
    assert ri_cap.ordering_unblocked_frontier == ()
    assert ri_cap.cycle_combinations_tried == 2
    assert ri_cap.cycle_search_exhausted is False
