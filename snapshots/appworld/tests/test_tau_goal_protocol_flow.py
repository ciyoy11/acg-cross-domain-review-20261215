"""Offline protocol flows using the real agent wrapper and scripted provider replies.

These tests exercise dispatch boundaries, not the language model's task ability.
No model API calls are made.
"""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.utils.llm_utils import to_litellm_messages

from test_tau_inline_goals import delta, goals, make_agent, tagged


def _read(call_id, payload=None):
    arguments = {"email": "yusuf@example.com"}
    if payload is not None:
        arguments["_acg_goals"] = payload
    return AssistantMessage.text(None, tool_calls=[
        ToolCall(id=call_id, name="find_user_id_by_email", arguments=arguments),
    ])


def _install_provider(monkeypatch, replies):
    """Patch both ordinary and completion-review provider entry points."""
    remaining = list(replies)
    calls = []

    def generate(**kwargs):
        calls.append(copy.deepcopy(kwargs["messages"]))
        assert remaining, "Unexpected extra model generation"
        return remaining.pop(0)

    monkeypatch.setattr("tau2.agent.llm_agent.generate", generate)
    monkeypatch.setattr("tau2.utils.llm_utils.generate", generate)
    return calls, remaining


@pytest.mark.parametrize("mode", ["incremental", "proactive"])
@pytest.mark.parametrize("carrier", ["tool", "text"])
def test_valid_first_response_needs_one_generation_and_no_extractor(tmp_path, monkeypatch, mode, carrier):
    agent = make_agent(tmp_path, mode)
    state = agent.get_init_state()
    payload = delta(add=goals())
    response = (_read("identify", json.dumps(payload)) if carrier == "tool"
                else AssistantMessage.text(tagged(payload, "What is your email address?")))
    calls, remaining = _install_provider(monkeypatch, [response])
    reply, state = agent.generate_next_message(
        UserMessage(role="user", content="Update my order addresses and swap W1."), state)

    assert len(calls) == 1 and not remaining
    assert not agent.graph_controller._pending_user_turns
    assert len(agent.graph_controller.goals) == 2
    assert agent.graph_controller.extractor_calls == 0
    if reply.tool_calls:
        assert reply.tool_calls[0].arguments == {"email": "yusuf@example.com"}
    else:
        assert reply.content == "What is your email address?"
    to_litellm_messages(state.messages)


@pytest.mark.parametrize("mode", ["incremental", "proactive"])
def test_missing_parallel_delta_is_repaired_internally_and_all_calls_are_paired(tmp_path, monkeypatch, mode):
    agent = make_agent(tmp_path, mode)
    state = agent.get_init_state()
    bad = AssistantMessage.text(None, tool_calls=[
        ToolCall(id="rejected_order_1", name="get_order_details", arguments={"order_id": "#W1"}),
        ToolCall(id="rejected_order_2", name="get_order_details", arguments={"order_id": "#W2"}),
    ], usage={"prompt_tokens": 10, "completion_tokens": 4}, cost=0.25,
        generation_time_seconds=0.5)
    good = _read("identify_after_repair", json.dumps(delta(add=goals())))
    good.usage = {"prompt_tokens": 20, "completion_tokens": 6}
    good.cost = 0.75
    good.generation_time_seconds = 1.5
    calls, _ = _install_provider(monkeypatch, [bad, good])
    reply, state = agent.generate_next_message(
        UserMessage(role="user", content="Update all my order addresses and swap W1."), state)

    assert len(calls) == 2
    assert [t.id for t in reply.tool_calls] == ["identify_after_repair"]
    # Rejected reads were internal feedback, never observed as successful queries.
    assert not agent.observed_order_ids and not agent.observed_user_ids
    assert not agent.graph_controller._pending_user_turns
    assert agent.graph_controller.extractor_calls == 0
    assert reply.usage["prompt_tokens"] == 30
    assert reply.usage["completion_tokens"] == 10
    assert reply.cost == pytest.approx(1.0)
    assert reply.generation_time_seconds == pytest.approx(2.0)
    retry_messages = calls[1]
    feedback = {m.id: m for m in retry_messages if isinstance(m, ToolMessage)}
    assert set(feedback) >= {"rejected_order_1", "rejected_order_2"}
    assert feedback["rejected_order_1"].error and feedback["rejected_order_2"].error
    assert sum(isinstance(m, UserMessage) for m in retry_messages) == 1
    to_litellm_messages(state.messages)


@pytest.mark.parametrize("mode", ["incremental", "proactive"])
def test_text_format_failure_is_recovered_before_customer_delivery(tmp_path, monkeypatch, mode):
    agent = make_agent(tmp_path, mode)
    state = agent.get_init_state()
    calls, _ = _install_provider(monkeypatch, [
        AssistantMessage.text("This unsent draft is missing its required update."),
        AssistantMessage.text(tagged(delta(add=goals()), "What is your email address?")),
    ])
    reply, state = agent.generate_next_message(
        UserMessage(role="user", content="Update my order addresses and swap W1."), state)

    assert len(calls) == 2
    assert reply.content == "What is your email address?"
    assert not agent.graph_controller._pending_user_turns
    assert agent.graph_controller.extractor_calls == 0
    assert sum(isinstance(m, UserMessage) for m in state.messages) == 1
    to_litellm_messages(state.messages)


@pytest.mark.parametrize("mode", ["incremental", "proactive"])
def test_metadata_only_draft_is_repaired_without_applying_delta_twice(tmp_path, monkeypatch, mode):
    agent = make_agent(tmp_path, mode)
    state = agent.get_init_state()
    controller = agent.graph_controller
    payload = delta(add=goals())
    applied = []
    original_apply = controller._apply_goal_delta

    def apply(*args, **kwargs):
        applied.append(copy.deepcopy(args[0]))
        return original_apply(*args, **kwargs)

    monkeypatch.setattr(controller, "_apply_goal_delta", apply)
    calls, remaining = _install_provider(monkeypatch, [
        AssistantMessage.text(tagged(payload)),
        AssistantMessage.text(tagged(payload, "What is your email address?")),
    ])
    reply, state = agent.generate_next_message(
        UserMessage(role="user", content="Update my order addresses and swap W1."), state)

    assert len(calls) == 2 and not remaining
    assert reply.content == "What is your email address?" and not reply.tool_calls
    assert len(applied) == 1 and controller.inline_updates == 1
    assert controller.inline_errors == 1 and not controller._pending_user_turns
    assert controller.extractor_calls == 0
    # The invalid registration-only draft never becomes an empty assistant turn.
    delivered = [m for m in state.messages if isinstance(m, AssistantMessage)]
    assert len(delivered) == 1 and delivered[0].content == reply.content
    audit = [json.loads(line) for line in agent.audit_path.read_text(encoding="utf-8").splitlines()]
    assert any(row.get("code") == "empty_response" for row in audit)
    to_litellm_messages(state.messages)


@pytest.mark.parametrize("mode", ["incremental", "proactive"])
@pytest.mark.parametrize("response_kind", ["text", "read", "write"])
def test_exhausted_protocol_repair_is_latched_and_does_not_restart_on_user_reply(
        tmp_path, monkeypatch, mode, response_kind):
    agent = make_agent(tmp_path, mode)
    state = agent.get_init_state()

    def bad_reply(number):
        if response_kind == "text":
            return AssistantMessage.text("I need your email address.")
        if response_kind == "read":
            return _read(f"bad_{number}")
        return AssistantMessage.text(None, tool_calls=[ToolCall(
            id=f"bad_{number}", name="cancel_pending_order",
            arguments={"order_id": "#W1", "reason": "no longer needed"})])

    calls, remaining = _install_provider(monkeypatch, [bad_reply(1), bad_reply(2)])
    reply, state = agent.generate_next_message(
        UserMessage(role="user", content="Cancel order W1."), state)
    assert len(calls) == 2 and not remaining
    assert not reply.tool_calls
    assert agent.graph_controller.inline_protocol_failed
    assert agent.graph_controller._pending_user_turns
    assert (reply.raw_data or {}).get("goal_protocol", {}).get("failure") is True
    assert "remaining requirements" not in (reply.content or "")
    assert agent.adapter.pending is None
    assert agent.graph_controller.extractor_calls == 0
    assert not agent.observed_order_ids

    # Additional user confirmation must not buy another retry budget or bypass it.
    second_reply, state = agent.generate_next_message(
        UserMessage(role="user", content="I already confirmed. Please do it."), state)
    assert len(calls) == 2
    assert not second_reply.tool_calls and agent.adapter.pending is None
    assert agent.graph_controller.inline_protocol_failed
    to_litellm_messages(state.messages)


def test_same_response_goal_update_precedes_original_confirmation_and_exact_replay(tmp_path, monkeypatch):
    agent = make_agent(tmp_path, "incremental")
    state = agent.get_init_state()
    controller = agent.graph_controller
    agent.presented_user_id = "u1"
    agent.observed_user_ids.add("u1")
    agent.observed_order_ids.add("#W1")
    address_args = {"order_id": "#W1", "address1": "200 New Ave", "address2": "",
                    "city": "NYC", "state": "NY", "country": "USA", "zip": "10002"}
    update = delta(add=[dict(tool="modify_pending_order_address", scope_mode="explicit",
                            order_id="#W1", conditional=False)])
    response = AssistantMessage.text(None, tool_calls=[ToolCall(
        id="change_address", name="modify_pending_order_address",
        arguments={**address_args, "_acg_goals": json.dumps(update)})])
    calls, _ = _install_provider(monkeypatch, [response, AssistantMessage.text("The address was updated.")])
    observed_goals = []
    original_check = controller.check_before_confirmation

    def check(proposals):
        observed_goals.append(list(controller.goals))
        return original_check(proposals)

    monkeypatch.setattr(controller, "check_before_confirmation", check)
    reply, state = agent.generate_next_message(UserMessage(
        role="user", content="Change W1 to 200 New Ave, NYC NY 10002 USA."), state)
    assert len(calls) == 1
    assert observed_goals and observed_goals[0]
    assert "CONFIRM" in (reply.content or "") and agent.adapter.pending is not None
    assert not reply.tool_calls

    replay, state = agent.generate_next_message(UserMessage(role="user", content="CONFIRM"), state)
    assert len(calls) == 1  # Trusted confirmation never calls the model or extractor.
    assert replay.tool_calls[0].name == "modify_pending_order_address"
    assert replay.tool_calls[0].arguments == address_args
    assert controller.extractor_calls == 0

    updated = copy.deepcopy(agent.state_cache["orders"]["#W1"])
    updated["address"] = {k: v for k, v in address_args.items() if k != "order_id"}
    reply, state = agent.generate_next_message(ToolMessage(
        id="change_address", role="tool", content=json.dumps(updated), error=False), state)
    assert len(calls) == 2
    assert next(iter(controller.goals.values())).status == "completed"
    to_litellm_messages(state.messages)


def test_completion_review_cannot_bypass_common_protocol_recovery(tmp_path, monkeypatch):
    """Simulate a new requirement reaching the review boundary before regeneration."""
    agent = make_agent(tmp_path, "proactive")
    state = agent.get_init_state()
    controller = agent.graph_controller
    checks = []

    def needs_review(candidate):
        checks.append(candidate.content)
        if len(checks) == 1:
            # This stands for a pending update at the secondary generation entry;
            # it deliberately tests that entry's contract, not goal extraction.
            controller.on_user_message("Also cancel order W2.", "")
            return True
        return False

    monkeypatch.setattr(controller, "needs_completion_review", needs_review)
    responses = [
        AssistantMessage.text(tagged(delta(add=goals()), "All done.")),
        AssistantMessage.text("Unsent review without pending-user metadata."),
        AssistantMessage.text(tagged(delta(2, add=[dict(tool="cancel_pending_order",
            scope_mode="explicit", order_id="#W2", conditional=False)]), "I will check W2 first.")),
    ]
    calls, remaining = _install_provider(monkeypatch, responses)
    reply, state = agent.generate_next_message(UserMessage(
        role="user", content="Update my order addresses and swap W1."), state)
    assert len(calls) == 3 and not remaining
    assert reply.content == "I will check W2 first."
    assert not controller._pending_user_turns
    assert not controller.inline_protocol_failed
    assert controller.extractor_calls == 0
    to_litellm_messages(state.messages)


@pytest.mark.parametrize("mode", ["incremental", "proactive"])
def test_new_user_instruction_is_parsed_before_old_witness_repair_can_resume(tmp_path, monkeypatch, mode):
    agent = make_agent(tmp_path, mode)
    state = agent.get_init_state()
    controller = agent.graph_controller
    controller.on_user_message("Cancel order W1.", "")
    controller.consume_inline(AssistantMessage.text(tagged(delta(add=[dict(
        tool="cancel_pending_order", scope_mode="explicit", order_id="#W1", conditional=False)]),
        "I will check the order before cancelling it.")))
    gid = next(iter(controller.goals))
    old_call = ToolCall(id="old_cancel", name="cancel_pending_order",
                       arguments={"order_id": "#W1", "reason": "no longer needed"})
    agent.pending_repair_candidate = AssistantMessage.text(None, tool_calls=[old_call])
    agent.pending_repair_calls = {"old_cancel": old_call}
    # Only the presence/disclosure is relevant: no old repair may be evaluated
    # before the newly arrived instruction crosses the goal-update boundary.
    agent.adapter.pending_repair = SimpleNamespace(disclosure="Waiting for order evidence")

    def unexpected_old_repair(*args, **kwargs):
        pytest.fail("Old witness repair was evaluated before the new instruction was parsed")

    monkeypatch.setattr(agent.adapter, "pending_repair_observation_changed", unexpected_old_repair)
    withdrawal = "Wait, do not cancel order W1."
    response = AssistantMessage.text(tagged(delta(2, mark_cancelled=[dict(
        id=gid, source_turn=2, quote=withdrawal)]), "Understood; I will not cancel it."))
    calls, remaining = _install_provider(monkeypatch, [response])
    reply, state = agent.generate_next_message(UserMessage(role="user", content=withdrawal), state)
    assert len(calls) == 1 and not remaining
    assert not reply.tool_calls and "CONFIRM" not in (reply.content or "")
    assert controller.goals[gid].status == "cancelled_by_user"
    assert not controller._pending_user_turns
    assert agent.adapter.pending is None
    assert agent.pending_repair_candidate is None
    assert not agent.pending_repair_calls
    assert agent.adapter.pending_repair is None
    assert controller.extractor_calls == 0
    to_litellm_messages(state.messages)


def test_redirect_agent_accumulates_intercepted_draft_usage_cost_and_time(tmp_path, monkeypatch):
    agent = make_agent(tmp_path, "incremental")
    state = agent.get_init_state()
    agent.presented_user_id = "u1"
    agent.observed_user_ids.add("u1")
    agent.observed_order_ids.add("#W1")

    blocked_write = AssistantMessage.text(
        None,
        tool_calls=[
            ToolCall(
                id="early_swap",
                name="modify_pending_order_items",
                arguments={
                    "order_id": "#W1",
                    "item_ids": ["i1"],
                    "new_item_ids": ["i1_new"],
                    "payment_method_id": "card_1",
                    "_acg_goals": delta(add=goals()),
                },
            )
        ],
        usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        cost=0.10,
        generation_time_seconds=1.2,
    )
    redirected_reply = AssistantMessage.text(
        "Let me update the order address before modifying the item.",
        usage={"prompt_tokens": 140, "completion_tokens": 15, "total_tokens": 155},
        cost=0.15,
        generation_time_seconds=0.8,
    )
    calls, remaining = _install_provider(monkeypatch, [blocked_write, redirected_reply])
    reply, state = agent.generate_next_message(
        UserMessage(role="user", content="Update all pending order addresses and swap W1."),
        state,
    )
    assert len(calls) == 2 and not remaining
    assert not reply.tool_calls
    assert reply.usage == {"prompt_tokens": 240, "completion_tokens": 35, "total_tokens": 275}
    assert reply.cost == pytest.approx(0.25)
    assert reply.generation_time_seconds == pytest.approx(2.0)
    assert agent.adapter.pending is None
    to_litellm_messages(state.messages)
