"""Offline end-to-end integration tests for TauRetailACGAgent + RetailGraphController."""

from __future__ import annotations

import json
from pathlib import Path

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.domains.retail.environment import get_environment
from tau2.utils.llm_utils import to_litellm_messages

from acg.integrations.tau_retail import TauRetailACGAgent
from acg.integrations.tau_retail_graph_controller import (
    STATUS_CANCELLED_BY_USER,
    STATUS_COMPLETED,
    STATUS_NOT_NEEDED,
    STATUS_PENDING,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RETAIL_DB = REPO_ROOT / "repos" / "public-download" / "tau2-bench-main" / "data" / "tau2" / "domains" / "retail" / "db.json"


def _make_stub_retail_db(tmp_path: Path) -> Path:
    db = {
        "users": {
            "u1": {
                "user_id": "u1",
                "name": {"first_name": "Yusuf", "last_name": "Rossi"},
                "address": {
                    "address1": "100 Old St",
                    "address2": "",
                    "city": "NYC",
                    "state": "NY",
                    "country": "USA",
                    "zip": "10001",
                },
                "email": "yusuf@example.com",
                "payment_methods": {
                    "card_1": {"id": "card_1", "source": "credit_card", "brand": "visa", "last_four": "1234"}
                },
                "orders": ["#W1", "#W2"],
            }
        },
        "orders": {
            "#W1": {
                "order_id": "#W1",
                "user_id": "u1",
                "status": "pending",
                "address": {
                    "address1": "100 Old St",
                    "address2": "",
                    "city": "NYC",
                    "state": "NY",
                    "country": "USA",
                    "zip": "10001",
                },
                "items": [{"item_id": "i1", "product_id": "p1", "price": 50.0, "name": "Puzzle", "options": {}}],
                "fulfillments": [],
                "payment_history": [{"transaction_type": "payment", "amount": 50.0, "payment_method_id": "card_1"}],
            },
            "#W2": {
                "order_id": "#W2",
                "user_id": "u1",
                "status": "pending",
                "address": {
                    "address1": "100 Old St",
                    "address2": "",
                    "city": "NYC",
                    "state": "NY",
                    "country": "USA",
                    "zip": "10001",
                },
                "items": [{"item_id": "i2", "product_id": "p1", "price": 50.0, "name": "Puzzle", "options": {}}],
                "fulfillments": [],
                "payment_history": [{"transaction_type": "payment", "amount": 50.0, "payment_method_id": "card_1"}],
            },
        },
        "products": {
            "p1": {
                "product_id": "p1",
                "name": "Puzzle",
                "variants": {
                    "i1": {"item_id": "i1", "available": True, "price": 50.0, "options": {"pieces": "500"}},
                    "i1_new": {"item_id": "i1_new", "available": True, "price": 50.0, "options": {"pieces": "1000"}},
                    "i2": {"item_id": "i2", "available": True, "price": 50.0, "options": {"pieces": "500"}},
                },
            }
        },
    }
    p = tmp_path / "db.json"
    p.write_text(json.dumps(db), encoding="utf-8")
    return p


def _goal_delta(turn, **changes):
    return dict(through_turn=turn, add=[], confirm_needed=[], mark_not_needed=[], mark_cancelled=[]) | changes


def _retail_tools():
    env = get_environment()
    return env.get_tools(), env.get_policy()


def test_pre_confirmation_blocks_conflicting_write_and_tracks_all_statuses(tmp_path, monkeypatch):
    """Full 6-step flow verified offline for BOTH Arm 2 (full) and Arm 3 (incremental)."""
    db_path = _make_stub_retail_db(tmp_path)
    tools, policy = _retail_tools()
    db = json.loads(db_path.read_text(encoding="utf-8"))

    results_by_mode = {}
    for mode in ("full", "incremental"):
        audit_path = tmp_path / f"audit_{mode}.jsonl"

        initial_delta = _goal_delta(1, add=[
            dict(tool="modify_pending_order_address", scope_mode="all_pending_orders", conditional=False,
                 note="update address on all pending orders"),
            dict(tool="modify_pending_order_items", scope_mode="explicit", order_id="#W1", conditional=False,
                 note="swap puzzle in #W1"),
            dict(tool="modify_user_address", scope_mode="current_user", conditional=False,
                 note="update default user address"),
        ])

        scripted = [
            # Turn 1: agent identifies user
            AssistantMessage.text(
                None,
                tool_calls=[ToolCall(id="c_find", name="find_user_id_by_email", arguments={"email": "yusuf@example.com", "_acg_goals": json.dumps(initial_delta)})],
            ),
            # Turn 2: agent reads user details
            AssistantMessage.text(
                None,
                tool_calls=[ToolCall(id="c_user", name="get_user_details", arguments={"user_id": "u1"})],
            ),
            # Turn 3: agent reads #W1
            AssistantMessage.text(
                None,
                tool_calls=[ToolCall(id="c_o1", name="get_order_details", arguments={"order_id": "#W1"})],
            ),
            # Turn 4: agent reads #W2
            AssistantMessage.text(
                None,
                tool_calls=[ToolCall(id="c_o2", name="get_order_details", arguments={"order_id": "#W2"})],
            ),
            # Turn 5: agent PREMATURELY tries modify_pending_order_items(#W1) BEFORE address!
            AssistantMessage.text(
                None,
                tool_calls=[
                    ToolCall(
                        id="c_bad_items",
                        name="modify_pending_order_items",
                        arguments={
                            "order_id": "#W1",
                            "item_ids": ["i1"],
                            "new_item_ids": ["i1_new"],
                            "payment_method_id": "card_1",
                        },
                    )
                ],
            ),
            # Turn 5 (after internal redirect!): agent asks user for new address instead of confirming items!
            AssistantMessage.text("Before I swap the puzzle in #W1, what is the new shipping address you want?"),
            # Turn 6: after user gives address + drops #W2 / cancels default address, agent calls modify_pending_order_address(#W1)
            AssistantMessage.text(
                None,
                tool_calls=[
                    ToolCall(
                        id="c_addr1",
                        name="modify_pending_order_address",
                        arguments={
                            "order_id": "#W1",
                            "address1": "200 New Ave",
                            "address2": "",
                            "city": "NYC",
                            "state": "NY",
                            "country": "USA",
                            "zip": "10002",
                        },
                    )
                ],
            ),
            # Turn 7: after address #W1 succeeds, agent now calls modify_pending_order_items(#W1) -> allowed!
            AssistantMessage.text(
                None,
                tool_calls=[
                    ToolCall(
                        id="c_good_items",
                        name="modify_pending_order_items",
                        arguments={
                            "order_id": "#W1",
                            "item_ids": ["i1"],
                            "new_item_ids": ["i1_new"],
                            "payment_method_id": "card_1",
                        },
                    )
                ],
            ),
        ]

        model_calls = []

        def generate(**kwargs):
            model_calls.append(kwargs)
            assert scripted, "Ran out of scripted provider replies"
            response = scripted.pop(0)
            if response.tool_calls and response.tool_calls[0].id == "c_addr1":
                ledger = list(agent.graph_controller.goals.values())
                response.tool_calls[0].arguments["_acg_goals"] = _goal_delta(
                    2,
                    mark_not_needed=[dict(id=g.goal_id, source_turn=2, quote="W2 address is already fine")
                                     for g in ledger if g.order_id == "#W2"],
                    mark_cancelled=[dict(id=g.goal_id, source_turn=2, quote="cancel changing my default address")
                                    for g in ledger if g.tool_name == "modify_user_address"],
                )
            return response

        monkeypatch.setattr("tau2.agent.llm_agent.generate", generate)
        agent = TauRetailACGAgent(
            tools=tools,
            domain_policy=policy,
            llm="stub",
            llm_args={},
            db_path=db_path,
            audit_path=audit_path,
            graph_mode=mode,
        )
        state = agent.get_init_state()

        # Turn 1: User states multi-goal request WITHOUT giving new address yet
        reply1, state = agent.generate_next_message(
            UserMessage(
                role="user",
                content="Hi, update address on all my pending orders, update my default address, and swap the puzzle in #W1.",
            ),
            state,
        )
        assert reply1.tool_calls[0].name == "find_user_id_by_email"
        # The normal provider reply registers goals; there is no extractor call.
        assert agent.graph_controller.extractor_calls == 0

        # Turn 2..4: Observe find_user, get_user, get_order(#W1), get_order(#W2)
        reply2, state = agent.generate_next_message(
            ToolMessage(id="c_find", role="tool", content="u1", requestor="assistant", error=False),
            state,
        )
        assert reply2.tool_calls[0].name == "get_user_details"

        reply3, state = agent.generate_next_message(
            ToolMessage(id="c_user", role="tool", content=json.dumps(db["users"]["u1"]), requestor="assistant", error=False),
            state,
        )
        assert reply3.tool_calls[0].name == "get_order_details"

        reply4, state = agent.generate_next_message(
            ToolMessage(id="c_o1", role="tool", content=json.dumps(db["orders"]["#W1"]), requestor="assistant", error=False),
            state,
        )
        assert reply4.tool_calls[0].name == "get_order_details"
        assert agent.graph_controller.extractor_calls == 0

        # Turn 5: Existing inline goals let the graph intercept the premature write.
        reply5, state = agent.generate_next_message(
            ToolMessage(id="c_o2", role="tool", content=json.dumps(db["orders"]["#W2"]), requestor="assistant", error=False),
            state,
        )
        assert agent.graph_controller.extractor_calls == 0
        assert agent.graph_controller.inline_updates == 1
        # Must NOT have asked user to CONFIRM modify_pending_order_items!
        assert agent.adapter.pending is None
        assert "Before I swap the puzzle" in (reply5.content or "")
        assert agent.graph_controller.conflict_redirects == 1
        # Verify agent message history remains valid OpenAI/LiteLLM tool-call pairing!
        converted = to_litellm_messages(state.messages)
        assert any(m.get("role") == "tool" and "[ACG_DEPENDENCY_ORDER]" in str(m.get("content", "")) for m in converted)

        # Turn 6: User provides new address, marks #W2 not needed, cancels default address change
        reply6, state = agent.generate_next_message(
            UserMessage(
                role="user",
                content="New address is 200 New Ave, NYC NY 10002. Actually W2 address is already fine, and cancel changing my default address.",
            ),
            state,
        )
        # The second user delta is applied before native ACG requests confirmation.
        assert agent.graph_controller.extractor_calls == 0
        assert agent.graph_controller.inline_updates == 2
        assert agent.adapter.pending is not None
        assert "CONFIRM" in (reply6.content or "")

        # User confirms address update -> replay -> tool succeeds! (CONFIRM triggers 0 extractor calls)
        reply6_exec, state = agent.generate_next_message(UserMessage(role="user", content="CONFIRM"), state)
        assert reply6_exec.tool_calls[0].name == "modify_pending_order_address"
        assert agent.graph_controller.extractor_calls == 0
        assert agent.graph_controller.inline_updates == 2

        # Approval alone is not completion; only the successful tool receipt completes it.
        address_goal = next(g for g in agent.graph_controller.goals.values()
                            if g.tool_name == "modify_pending_order_address" and g.order_id == "#W1")
        assert address_goal.status == STATUS_PENDING
        assert "_acg_goals" not in reply6_exec.tool_calls[0].arguments

        updated_w1 = dict(db["orders"]["#W1"])
        updated_w1["address"] = {
            "address1": "200 New Ave",
            "address2": "",
            "city": "NYC",
            "state": "NY",
            "country": "USA",
            "zip": "10002",
        }
        # Turn 7: Observe address completion -> now agent calls modify_pending_order_items(#W1) -> ALLOWED to Native ACG!
        # Observe product p1 so witness check passes directly to CONFIRM
        agent.observed_product_ids.add("p1")
        reply7, state = agent.generate_next_message(
            ToolMessage(id="c_addr1", role="tool", content=json.dumps(updated_w1), requestor="assistant", error=False),
            state,
        )
        # Two inline user updates total; no extraction or hidden registration generation.
        assert agent.graph_controller.extractor_calls == 0
        assert agent.graph_controller.inline_updates == 2
        # Allowed past graph gate directly to native ACG confirmation (no second redirect!)
        assert agent.graph_controller.conflict_redirects == 1
        assert agent.adapter.pending is not None
        assert "CONFIRM" in (reply7.content or "")

        # Verify distinct status tracking: completed vs not_needed vs cancelled_by_user vs pending
        statuses = {
            (g.tool_name, g.order_id or g.scope_mode): g.status
            for g in agent.graph_controller.goals.values()
            if g.parent_template_id is not None or g.scope_mode != "all_pending_orders"
        }
        assert statuses[("modify_pending_order_address", "#W1")] == STATUS_COMPLETED
        assert statuses[("modify_pending_order_address", "#W2")] == STATUS_NOT_NEEDED
        assert statuses[("modify_user_address", "current_user")] == STATUS_CANCELLED_BY_USER
        assert statuses[("modify_pending_order_items", "#W1")] == STATUS_PENDING

        assert len(model_calls) == 8 and not scripted
        assert agent.graph_controller.inline_errors == 0
        results_by_mode[mode] = {
            "statuses": statuses,
            "redirects": agent.graph_controller.conflict_redirects,
            "reply5": reply5.content,
            "reply7_pending": agent.adapter.pending.native.tool_name,
        }

    # Arm 2 (full) and Arm 3 (incremental) must produce identical decisions and ledger states
    assert results_by_mode["full"] == results_by_mode["incremental"]


def test_original_acg_untouched_when_graph_mode_disabled(tmp_path):
    """Arm 1 (orig_acg): graph_controller is None when graph_mode is omitted."""
    db_path = _make_stub_retail_db(tmp_path)
    tools, policy = _retail_tools()
    agent = TauRetailACGAgent(
        tools=tools,
        domain_policy=policy,
        llm="stub",
        llm_args={},
        db_path=db_path,
        audit_path=None,
    )
    assert agent.graph_controller is None


def test_unspecified_order_placeholder_absorbed_by_explicit_order(tmp_path):
    """When a concrete order_id arrives for the same tool, no ghost unspecified_order remains."""
    db_path = _make_stub_retail_db(tmp_path)
    tools, policy = _retail_tools()
    agent = TauRetailACGAgent(
        tools=tools,
        domain_policy=policy,
        llm="stub",
        llm_args={},
        db_path=db_path,
        audit_path=None,
        graph_mode="incremental",
    )
    ctrl = agent.graph_controller
    ctrl.on_user_message("Fix my order address", "")
    first_delta = _goal_delta(1, add=[dict(tool="modify_pending_order_address",
        scope_mode="unspecified_order", conditional=False, note="fix order address")])
    ctrl.consume_inline(AssistantMessage.text(
        '<acg_goals>' + json.dumps(first_delta) + '</acg_goals>Which order?'))
    assert ctrl.extractor_calls == 0 and ctrl.inline_updates == 1
    assert len(ctrl.goals) == 1
    assert next(iter(ctrl.goals.values())).scope_mode == "unspecified_order"

    ctrl.on_user_message("It is order #W1", "")
    second_delta = _goal_delta(2, add=[dict(tool="modify_pending_order_address",
        scope_mode="explicit", order_id="#W1", conditional=False, note="fix #W1 address")])
    ctrl.consume_inline(AssistantMessage.text(None, tool_calls=[ToolCall(
        id="read_w1", name="get_order_details",
        arguments={"order_id": "#W1", "_acg_goals": json.dumps(second_delta)})]))
    assert ctrl.extractor_calls == 0 and ctrl.inline_updates == 2
    assert not ctrl._pending_user_turns and ctrl.inline_errors == 0
    # Absorbed in place: still 1 goal, now explicit #W1, zero ghost placeholders!
    assert len(ctrl.goals) == 1
    g = next(iter(ctrl.goals.values()))
    assert g.scope_mode == "explicit"
    assert g.order_id == "#W1"
    assert g.known_arguments.get("order_id") == "#W1"
