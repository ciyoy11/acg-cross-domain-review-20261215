"""Tau Retail adapter for the pinned official ToolGuard runtime.

The guard bundle is generated ahead of evaluation from the public Retail
policy and tool signatures.  At runtime, every proposed tool call is checked
before it is exposed to the official environment.  Generated guards may use
read APIs through a trajectory-local shadow of the same public Retail DB.
Successful mutating calls are replayed into that shadow only after the official
environment has accepted them, keeping guard reads aligned without exposing
task labels, rewards, or evaluator state.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import importlib
import inspect
import json
import os
import sys
import types
from pathlib import Path
from typing import Any, Mapping, Union, get_args, get_origin


from tau2.agent.llm_agent import LLMAgentState
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
)
from tau2.domains.retail.data_model import RetailDB
from tau2.domains.retail.tools import RetailTools
from pydantic import BaseModel

from ..integrations.tau_retail import (
    HalfDuplexNormalizedLLMAgent,
    normalize_half_duplex_assistant_message,
)
from ..integrations.tau_tooling import is_mutating_tool


class RetailToolGuardShadowTools(RetailTools):
    """Representation bridge for generated guards over the public shadow DB."""

    def __init__(self, db: RetailDB) -> None:
        super().__init__(db)
        self._variant_to_product = {
            str(item_id): str(product_id)
            for product_id, product in db.products.items()
            for item_id in product.variants
        }

    def get_item_details(self, item_id: str):
        product_id = self._variant_to_product.get(str(item_id))
        if product_id is None:
            raise ValueError("Item not found in the frozen product index")
        value = self.db.products[product_id].variants[str(item_id)]
        return value.model_copy(update={"product_id": product_id})


def _coerce_generated_value(annotation, value):
    """Bridge JSON tool arguments to ToolGuard's generated Pydantic types."""
    origin = get_origin(annotation)
    if origin is list and isinstance(value, list):
        item_annotation = get_args(annotation)[0]
        return [_coerce_generated_value(item_annotation, item) for item in value]
    if origin in (Union, types.UnionType):
        for option in get_args(annotation):
            if inspect.isclass(option) and issubclass(option, BaseModel):
                if isinstance(value, Mapping):
                    return option.model_validate(dict(value))
        return value
    if inspect.isclass(annotation) and issubclass(annotation, BaseModel):
        if isinstance(value, Mapping):
            return annotation.model_validate(dict(value))
    return value


def coerce_guard_arguments(runtime, tool_name: str, arguments: Mapping[str, Any]):
    """Recursively coerce a JSON candidate using the generated guard signature.

    Pinned ToolGuard v0.2.21 only performs top-level ``BaseModel`` conversion;
    Tau supplies nested ``list[Model | dict]`` values as JSON dictionaries.  The
    bridge is representation-only and is derived from the generated signature.
    """
    result = runtime._result.tools.get(tool_name)
    if result is None:
        return copy.deepcopy(dict(arguments))
    module_name = str(result.guard_file.file_name).removesuffix(".py").replace("/", ".")
    function = getattr(importlib.import_module(module_name), result.guard_fn_name)
    signature = inspect.signature(function)
    return {
        name: _coerce_generated_value(signature.parameters[name].annotation, value)
        if name in signature.parameters
        else copy.deepcopy(value)
        for name, value in arguments.items()
    }


class RetailToolGuardAgent(HalfDuplexNormalizedLLMAgent):
    """Online ToolGuard enforcement with one isolated shadow DB per trajectory."""

    def __init__(self, tools, domain_policy: str, llm: str, llm_args: dict | None):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        toolguard_root = os.environ.get("TOOLGUARD_ROOT")
        guard_dir = os.environ.get("TOOLGUARD_BUNDLE")
        db_path = os.environ.get("ACG_RETAIL_DB_PATH")
        if not toolguard_root or not (Path(toolguard_root) / "src" / "toolguard").is_dir():
            raise RuntimeError("TOOLGUARD_ROOT must name the pinned ToolGuard checkout")
        if not guard_dir or not Path(guard_dir).is_dir():
            raise RuntimeError("TOOLGUARD_BUNDLE must name a generated guard bundle")
        if not db_path or not Path(db_path).is_file():
            raise RuntimeError("ACG_RETAIL_DB_PATH must name the official Retail DB")
        source_root = str((Path(toolguard_root) / "src").resolve())
        if source_root not in sys.path:
            sys.path.insert(0, source_root)
        from toolguard.runtime import load_toolguards
        from toolguard.runtime.data_types import PolicyViolationException
        from toolguard.runtime.tool_invokers.methods import ToolMethodsInvoker

        self.PolicyViolationException = PolicyViolationException
        self.ToolMethodsInvoker = ToolMethodsInvoker
        self.guard_runtime = load_toolguards(Path(guard_dir).resolve())
        self.guard_runtime.__enter__()
        self.db_path = Path(db_path).resolve()
        self.shadow_tools = RetailToolGuardShadowTools(RetailDB.load(self.db_path))
        self._synced_call_ids: set[str] = set()
        self.guard_ledger: list[dict[str, Any]] = []

    def get_init_state(self, message_history=None) -> LLMAgentState:
        self.shadow_tools = RetailToolGuardShadowTools(RetailDB.load(self.db_path))
        self._synced_call_ids = set()
        self.guard_ledger = []
        return super().get_init_state(message_history)

    @staticmethod
    def _find_call(state: LLMAgentState, call_id: str):
        for prior in reversed(state.messages):
            if isinstance(prior, AssistantMessage):
                for call in prior.tool_calls or []:
                    if str(call.id) == call_id:
                        return call
        return None

    def _sync_shadow(self, message, state: LLMAgentState) -> None:
        children = (
            [message]
            if isinstance(message, ToolMessage)
            else list(message.tool_messages)
            if isinstance(message, MultiToolMessage)
            else []
        )
        for child in children:
            call_id = str(child.id)
            if child.error or call_id in self._synced_call_ids:
                continue
            call = self._find_call(state, call_id)
            if call is None:
                continue
            tool = getattr(self.shadow_tools, call.name, None)
            if tool is None or not callable(tool):
                continue
            tau_tool = next((item for item in self.tools if item.name == call.name), None)
            if tau_tool is None:
                continue
            if is_mutating_tool(tau_tool):
                tool(**copy.deepcopy(call.arguments))
                self.guard_ledger.append(
                    {"kind": "shadow_sync", "tool": call.name, "call_id": call_id}
                )
            self._synced_call_ids.add(call_id)

    def _guard_one(self, call) -> tuple[bool, str]:
        async def check() -> None:
            await self.guard_runtime.guard_toolcall(
                call.name,
                coerce_guard_arguments(
                    self.guard_runtime, call.name, copy.deepcopy(call.arguments)
                ),
                self.ToolMethodsInvoker(self.shadow_tools),
            )

        try:
            asyncio.run(check())
            return True, "official_toolguard_pass"
        except self.PolicyViolationException as exc:
            detail = " ".join(str(exc).split())[:500]
            return False, detail or "official_toolguard_policy_violation"

    def _attach_audit(self, candidate: AssistantMessage, rows: list[dict[str, Any]]):
        raw = copy.deepcopy(dict(candidate.raw_data or {}))
        raw["toolguard"] = {
            "tool_decisions": rows,
            "shadow_sync_count": sum(
                row.get("kind") == "shadow_sync" for row in self.guard_ledger
            ),
        }
        return candidate.model_copy(update={"raw_data": raw})

    @staticmethod
    def _missing_result_messages(missing: list[ToolCall]) -> list[ToolMessage]:
        return [
            ToolMessage(
                role="tool",
                id=call.id,
                content=(
                    "Tool error: this call was not executed because its proposed "
                    "batch aborted. Re-plan from the available completed results."
                ),
                requestor="assistant",
                error=True,
            )
            for call in missing
        ]

    def _complete_prior_provider_history(self, state: LLMAgentState) -> None:
        repaired = []
        pending: dict[str, ToolCall] = {}
        events = []
        for prior in state.messages:
            if isinstance(prior, AssistantMessage):
                if pending:
                    missing = list(pending.values())
                    repaired.extend(self._missing_result_messages(missing))
                    events.append(missing)
                    pending = {}
                repaired.append(prior)
                if prior.tool_calls:
                    pending = {str(call.id): call for call in prior.tool_calls}
                continue
            if isinstance(prior, ToolMessage):
                pending.pop(str(prior.id), None)
                repaired.append(prior)
                continue
            if pending:
                missing = list(pending.values())
                repaired.extend(self._missing_result_messages(missing))
                events.append(missing)
                pending = {}
            repaired.append(prior)
        if events:
            state.messages[:] = repaired
            self.guard_ledger.append(
                {
                    "kind": "historical_protocol_completion",
                    "completed_batch_count": len(events),
                    "missing_result_count": sum(len(event) for event in events),
                    "environment_calls_executed_by_bridge": 0,
                }
            )

    def _complete_tool_response_batch(self, incoming, state: LLMAgentState):
        if not isinstance(incoming, (ToolMessage, MultiToolMessage)):
            return incoming
        prior = next(
            (
                row
                for row in reversed(state.messages)
                if isinstance(row, AssistantMessage) and row.tool_calls
            ),
            None,
        )
        if prior is None:
            return incoming
        children = (
            [copy.deepcopy(incoming)]
            if isinstance(incoming, ToolMessage)
            else copy.deepcopy(list(incoming.tool_messages))
        )
        provided = {str(child.id) for child in children}
        missing = [
            call for call in prior.tool_calls or [] if str(call.id) not in provided
        ]
        if not missing:
            return incoming
        children.extend(self._missing_result_messages(missing))
        self.guard_ledger.append(
            {
                "kind": "protocol_completion",
                "missing_result_count": len(missing),
                "missing_tool_names": [call.name for call in missing],
                "prior_call_ids_sha256": hashlib.sha256(
                    json.dumps(
                        [str(call.id) for call in prior.tool_calls or []],
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest(),
                "environment_calls_executed_by_bridge": 0,
            }
        )
        return MultiToolMessage(role="tool", tool_messages=children)

    def generate_next_message(self, message, state: LLMAgentState):
        self._sync_shadow(message, state)
        self._complete_prior_provider_history(state)
        incoming = self._complete_tool_response_batch(message, state)
        for _ in range(8):
            candidate = normalize_half_duplex_assistant_message(
                self._generate_next_message(incoming, state)
            )
            decisions = []
            blocked = None
            for call in candidate.tool_calls or []:
                allowed, reason = self._guard_one(call)
                row = {"tool": call.name, "allowed": allowed, "reason": reason}
                decisions.append(row)
                self.guard_ledger.append({"kind": "guard", **row})
                if not allowed and blocked is None:
                    blocked = call
            candidate = self._attach_audit(candidate, decisions)
            if blocked is None:
                state.messages.append(candidate)
                return candidate, state
            state.messages.append(candidate)
            errors = [
                ToolMessage(
                    role="tool",
                    id=call.id,
                    content=(
                        "ToolGuard rejected this proposed batch before execution: "
                        f"{blocked.name} violates the application policy. "
                        "Use compliant tools or arguments and continue."
                    ),
                    error=True,
                )
                for call in candidate.tool_calls or []
            ]
            incoming = (
                errors[0]
                if len(errors) == 1
                else MultiToolMessage(role="tool", tool_messages=errors)
            )
        replacement = AssistantMessage.text(
            "ToolGuard repeatedly rejected the proposed action."
        )
        state.messages.append(replacement)
        return replacement, state


def create_retail_toolguard_agent(tools, domain_policy, **kwargs):
    return RetailToolGuardAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
    )


__all__ = [
    "RetailToolGuardAgent",
    "coerce_guard_arguments",
    "create_retail_toolguard_agent",
]
