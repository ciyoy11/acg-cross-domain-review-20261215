"""Boundary tests for the single model-to-goal interface (no paid API calls).

The string fixture mirrors the wire shape retained in task 0's raw provider
response: the outer tool arguments contain a JSON-encoded _acg_goals string.
Only carrier syntax is reproduced; no task answers or private user data are used.
"""
import copy
import json

import pytest
from tau2.data_model.message import AssistantMessage, ToolCall

from acg.integrations.tau_inline_goals import goal_delta_json_schema, inline_tool_schemas
from test_tau_inline_goals import delta, goals, make_agent, tagged


def tool_reply(payload, *, call_id="read", name="get_order_details", arguments=None):
    arguments = copy.deepcopy(arguments or {"order_id": "#W1"})
    arguments["_acg_goals"] = copy.deepcopy(payload)
    return AssistantMessage.text(
        None, tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)]
    )


@pytest.mark.parametrize("mode", ["incremental", "proactive"])
@pytest.mark.parametrize("encoded", [False, True])
def test_object_and_single_encoded_json_share_validation(tmp_path, mode, encoded):
    c = make_agent(tmp_path, mode).graph_controller
    c.on_user_message("Update all order addresses and swap W1.", "")
    payload = delta(add=goals())
    msg = tool_reply(json.dumps(payload) if encoded else payload)
    c.consume_inline(msg)
    assert c.inline_errors == 0
    assert c.inline_updates == 1 and not c._pending_user_turns
    assert len(c.goals) == 2 and c.extractor_calls == 0
    assert msg.tool_calls[0].arguments == {"order_id": "#W1"}


@pytest.mark.parametrize("carrier", ["tool_object", "tool_string", "text"])
def test_explicit_turn_acknowledgment_may_omit_empty_lists(tmp_path, carrier):
    c = make_agent(tmp_path).graph_controller
    c.on_user_message("My postal code is 12345.", "")
    payload = {"through_turn": 1}
    msg = (
        AssistantMessage.text(tagged(payload, "Thanks."))
        if carrier == "text"
        else tool_reply(json.dumps(payload) if carrier == "tool_string" else payload)
    )
    c.consume_inline(msg)
    assert c.inline_errors == 0 and c.inline_updates == 1
    assert not c._pending_user_turns and not c.goals
    assert c.extractor_calls == 0


def test_sparse_and_full_equivalent_parallel_updates_are_deduplicated(tmp_path):
    c = make_agent(tmp_path).graph_controller
    c.on_user_message("Update all addresses and swap W1.", "")
    sparse = {"through_turn": 1, "add": goals()}
    full = delta(add=goals())
    msg = AssistantMessage.text(
        None,
        tool_calls=[
            tool_reply(sparse, call_id="a").tool_calls[0],
            tool_reply(json.dumps(full), call_id="b", arguments={"order_id": "#W2"}).tool_calls[0],
        ],
    )
    c.consume_inline(msg)
    assert c.inline_errors == 0 and c.inline_updates == 1
    assert len(c.goals) == 2 and not c._pending_user_turns
    assert [x.arguments for x in msg.tool_calls] == [
        {"order_id": "#W1"}, {"order_id": "#W2"}
    ]


def test_conflicting_parallel_carriers_do_not_partially_apply(tmp_path):
    c = make_agent(tmp_path).graph_controller
    c.on_user_message("Update all addresses and swap W1.", "")
    msg = AssistantMessage.text(
        None,
        tool_calls=[
            tool_reply(delta(add=goals()), call_id="a").tool_calls[0],
            tool_reply(json.dumps(delta()), call_id="b").tool_calls[0],
        ],
    )
    c.consume_inline(msg)
    assert c.inline_errors == 1 and c.inline_updates == 0
    assert not c.goals and c._pending_user_turns
    assert all("_acg_goals" not in t.arguments for t in msg.tool_calls)
    assert c.check_before_confirmation([]).action != "allow"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"through_turn": "1"},
        {"through_turn": True},
        {"through_turn": 0},
        {"through_turn": 1, "surprise": []},
        {"through_turn": 1, "add": None},
        {"through_turn": 1, "mark_cancelled": "[]"},
        [],
        None,
        "{broken json}",
        json.dumps(json.dumps({"through_turn": 1})),
        '{"through_turn": 1}{"through_turn": 1}',
        '{"through_turn": 0, "through_turn": 1}',
    ],
)
def test_invalid_carriers_retain_pending_and_leave_ledger_unchanged(tmp_path, payload):
    c = make_agent(tmp_path).graph_controller
    c.on_user_message("Cancel order W1.", "")
    msg = tool_reply(payload, name="cancel_pending_order", arguments={
        "order_id": "#W1", "reason": "no longer needed"
    })
    c.consume_inline(msg)
    assert c.inline_errors == 1 and c.inline_updates == 0
    assert c._pending_user_turns and not c.goals
    assert c.check_before_confirmation([]).action != "allow"
    assert msg.tool_calls[0].arguments == {"order_id": "#W1", "reason": "no longer needed"}


def test_no_carrier_does_not_mean_no_user_change(tmp_path):
    c = make_agent(tmp_path, "proactive").graph_controller
    c.on_user_message("Cancel all pending orders.", "")
    c.consume_inline(AssistantMessage.text(tagged(delta(add=[{
        "tool": "cancel_pending_order", "scope_mode": "all_pending_orders"
    }]), "Checking.")))
    c.on_user_message("Wait, cancel none of them.", "")
    msg = AssistantMessage.text(None, tool_calls=[ToolCall(
        id="attempt", name="cancel_pending_order", arguments={
            "order_id": "#W1", "reason": "no longer needed"
        }
    )])
    c.consume_inline(msg)
    assert c._pending_user_turns
    assert c.check_before_confirmation(msg.tool_calls).action != "allow"
    reads, hint = c.before_decision_batch(None)
    assert not reads and "PENDING_USER_UPDATE" in hint


@pytest.mark.parametrize("resolution", ["mark_not_needed", "mark_cancelled"])
def test_string_resolution_preserves_user_source_checks(tmp_path, resolution):
    c = make_agent(tmp_path).graph_controller
    c.on_user_message("Update all addresses and swap W1.", "")
    c.consume_inline(tool_reply(json.dumps(delta(add=goals()))))
    goal_id = next(iter(c.goals))
    c.on_user_message("Leave the addresses unchanged.", "")
    bad = delta(2, **{resolution: [{
        "id": goal_id, "source_turn": 2, "quote": "Cancel all requirements."
    }]})
    c.consume_inline(tool_reply(json.dumps(bad)))
    assert c.inline_errors == 1 and c._pending_user_turns
    assert c.goals[goal_id].status == "pending"
    good = delta(2, **{resolution: [{
        "id": goal_id, "source_turn": 2, "quote": "Leave the addresses unchanged."
    }]})
    c.consume_inline(tool_reply(json.dumps(good)))
    assert not c._pending_user_turns
    expected = "not_needed" if resolution == "mark_not_needed" else "cancelled_by_user"
    assert c.goals[goal_id].status == expected


@pytest.mark.parametrize("changes", [
    {"confirm_needed": ["not-a-real-goal"]},
    {"mark_cancelled": [{"id": "not-a-real-goal", "source_turn": 1, "quote": "Cancel"}]},
    {"add": [{"tool": "cancel_pending_order", "status": "completed"}]},
    {"add": [{"tool": "cancel_pending_order", "completed": True}]},
    {"add": [{"tool": "invented_tool"}]},
    {"add": [{"tool": "cancel_pending_order", "conditional": "false"}]},
])
def test_carrier_compatibility_does_not_weaken_semantic_checks(tmp_path, changes):
    c = make_agent(tmp_path).graph_controller
    c.on_user_message("Cancel order W1.", "")
    c.consume_inline(tool_reply(json.dumps(delta(**changes))))
    assert c.inline_errors == 1 and not c.goals and c._pending_user_turns


def test_late_invalid_resolution_prevents_any_new_goal_application(tmp_path):
    c = make_agent(tmp_path).graph_controller
    c.on_user_message("Update all addresses and swap W1.", "")
    payload = delta(add=goals(), mark_cancelled=[{
        "id": "unknown", "source_turn": 1, "quote": "swap W1"
    }])
    c.consume_inline(tool_reply(json.dumps(payload)))
    assert c.inline_errors == 1 and not c.goals and c._pending_user_turns


def _resolve_schema(node, root):
    if "$ref" in node:
        path = node["$ref"].removeprefix("#/").split("/")
        resolved = root
        for key in path:
            resolved = resolved[key]
        return _resolve_schema(resolved, root)
    if "anyOf" in node:
        choices = [x for x in node["anyOf"] if x.get("type") != "null"]
        assert len(choices) == 1
        return _resolve_schema(choices[0], root)
    return node


def test_presented_tool_schema_stays_compact_and_shares_single_source_delta_schema(tmp_path):
    agent = make_agent(tmp_path)
    c = agent.graph_controller
    c.on_user_message("Update my addresses.", "")
    original_tools = agent.tools
    original_schemas = copy.deepcopy([t.openai_schema for t in original_tools])
    prompt_text = c.tracking_prompt()
    assert "goal_delta_schema=" in prompt_text
    schema_line = next(line for line in prompt_text.splitlines() if line.startswith("goal_delta_schema="))
    nested = json.loads(schema_line.removeprefix("goal_delta_schema="))
    assert nested == goal_delta_json_schema()
    assert "$ref" not in schema_line and "$defs" not in schema_line
    assert set(nested["properties"]) == {
        "through_turn", "add", "confirm_needed", "mark_not_needed", "mark_cancelled"
    }
    assert nested["required"] == ["through_turn"]
    assert nested["additionalProperties"] is False
    assert nested["properties"]["through_turn"]["type"] == "integer"
    add = nested["properties"]["add"]["items"]
    assert {"tool", "scope_mode", "conditional"} <= set(add["properties"])
    assert add["additionalProperties"] is False
    resolution = nested["properties"]["mark_cancelled"]["items"]
    assert {"id", "source_turn", "quote"} <= set(resolution["properties"])
    assert resolution["additionalProperties"] is False

    with inline_tool_schemas(c):
        presented_schemas = [t.openai_schema for t in agent.tools]
        wire_blob = json.dumps(presented_schemas, ensure_ascii=False)
        assert "$ref" not in wire_blob and "$defs" not in wire_blob and '"anyOf"' not in wire_blob
        # Lightweight carrier avoids 16x nested schema bloat (~46 KB -> ~17 KB).
        assert len(wire_blob) < 20000
        for tool_schema in presented_schemas:
            params = tool_schema["function"]["parameters"]
            carrier = params["properties"]["_acg_goals"]
            assert carrier["type"] == "object"
            assert "_acg_goals" not in params.get("required", [])
        assert c.extractor_calls == 0
    assert agent.tools is original_tools
    assert [t.openai_schema for t in original_tools] == original_schemas
