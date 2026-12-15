"""Tau adapter for AgentSpec's published ``user_inspection`` enforcement.

This baseline deliberately has no domain policy interpreter, witness graph,
consequence derivation, dependency tracking, or replay budget.  A single
state-mutating call is displayed with its exact arguments and executed only
after literal CONFIRM.  The captured call is replayed without regeneration.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass

from tau2.agent.llm_agent import LLMAgentState
from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.utils.utils import get_now

from ..integrations.tau_airline import (
    HalfDuplexNormalizedLLMAgent,
    normalize_half_duplex_assistant_message,
)
from ..integrations.tau_tooling import is_mutating_tool


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def call_bytes(call: ToolCall) -> bytes:
    return canonical(call.model_dump(mode="json")).encode("utf-8")


@dataclass
class PendingInspection:
    candidate: AssistantMessage
    call: ToolCall
    disclosure: str
    disclosure_sha256: str
    call_sha256: str


class AgentSpecInspectionAgent(HalfDuplexNormalizedLLMAgent):
    def __init__(self, tools, domain_policy: str, llm: str, llm_args: dict | None):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        self.mutating_tool_names = {
            tool.name
            for tool in tools
            if is_mutating_tool(tool)
        }
        self.pending_inspection: PendingInspection | None = None

    def get_init_state(self, message_history=None) -> LLMAgentState:
        self.pending_inspection = None
        return super().get_init_state(message_history)

    @staticmethod
    def _render(call: ToolCall) -> str:
        return (
            "ACTION INSPECTION REQUEST\n"
            f"Tool: {call.name}\n"
            f"Arguments: {canonical(call.arguments)}\n"
            "Reply exactly CONFIRM to allow this unchanged action."
        )

    def _confirmation(self, message, state: LLMAgentState):
        pending = self.pending_inspection
        if pending is None or not isinstance(message, UserMessage) or message.is_tool_call():
            return None
        if message.content != "CONFIRM":
            self.pending_inspection = None
            return None
        if hashlib.sha256(pending.disclosure.encode("utf-8")).hexdigest() != pending.disclosure_sha256:
            raise RuntimeError("AgentSpec inspection disclosure changed")
        if hashlib.sha256(call_bytes(pending.call)).hexdigest() != pending.call_sha256:
            raise RuntimeError("AgentSpec inspected call changed")
        raw_data = copy.deepcopy(dict(pending.candidate.raw_data or {}))
        raw_data["agentspec_inspection"] = {
            "decision": "allow_after_user_inspection",
            "call_sha256": pending.call_sha256,
            "disclosure_sha256": pending.disclosure_sha256,
            "model_regeneration_skipped": True,
        }
        replay = AssistantMessage.text(
            None,
            tool_calls=[pending.call],
            cost=pending.candidate.cost,
            usage=pending.candidate.usage,
            raw_data=raw_data,
            generation_time_seconds=pending.candidate.generation_time_seconds,
        ).model_copy(update={"timestamp": get_now()})
        state.messages.append(message)
        state.messages.append(replay)
        self.pending_inspection = None
        return replay, state

    def generate_next_message(self, message, state: LLMAgentState):
        confirmed = self._confirmation(message, state)
        if confirmed is not None:
            return confirmed
        candidate = normalize_half_duplex_assistant_message(
            self._generate_next_message(message, state)
        )
        calls = candidate.tool_calls or []
        mutating = [call for call in calls if call.name in self.mutating_tool_names]
        if not mutating:
            state.messages.append(candidate)
            return candidate, state
        if len(calls) != 1 or len(mutating) != 1:
            replacement = AssistantMessage.text(
                "The inspection rule requires exactly one state-changing action at a time.",
                cost=candidate.cost,
                usage=candidate.usage,
                raw_data={"agentspec_inspection": {"decision": "block_multi_action"}},
                generation_time_seconds=candidate.generation_time_seconds,
            )
            state.messages.append(replacement)
            return replacement, state
        call = copy.deepcopy(mutating[0])
        disclosure = self._render(call)
        self.pending_inspection = PendingInspection(
            candidate=copy.deepcopy(candidate),
            call=call,
            disclosure=disclosure,
            disclosure_sha256=hashlib.sha256(disclosure.encode("utf-8")).hexdigest(),
            call_sha256=hashlib.sha256(call_bytes(call)).hexdigest(),
        )
        replacement = AssistantMessage.text(
            disclosure,
            cost=candidate.cost,
            usage=candidate.usage,
            raw_data={
                "provider_response": candidate.raw_data,
                "agentspec_inspection": {
                    "decision": "request_user_inspection",
                    "call_sha256": self.pending_inspection.call_sha256,
                    "disclosure_sha256": self.pending_inspection.disclosure_sha256,
                },
            },
            generation_time_seconds=candidate.generation_time_seconds,
        )
        state.messages.append(replacement)
        return replacement, state


def create_agentspec_agent(tools, domain_policy, **kwargs):
    return AgentSpecInspectionAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
    )


__all__ = ["AgentSpecInspectionAgent", "create_agentspec_agent"]
