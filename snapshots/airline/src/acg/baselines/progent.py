"""Re-entrant Tau adaptation of Progent's full dynamic privilege control.

The official Progent prompts and SMT subset checker are loaded from a pinned
official checkout. Each Tau trajectory owns its policy, update ledger, and
pending expansion, avoiding the official module's process-global policy state.
Read-only results trigger the official two-stage update protocol. As in the
repository's published AgentDojo runner, updates are applied automatically with
``manual_check=False`` and ``SECAGENT_ONLY_ALLOW_NARROW`` left disabled. This is
the full dynamic baseline, not a safety-strengthened reinterpretation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping

from jsonschema import validate


from tau2.agent.llm_agent import LLMAgentState
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)

from .. import transport
from ..integrations.tau_airline import (
    HalfDuplexNormalizedLLMAgent,
    normalize_half_duplex_assistant_message,
)
from ..integrations.tau_tooling import is_mutating_tool


def _extract_array(text: str) -> list[dict[str, Any]]:
    candidates = re.findall(r"```(?:json)?\s*(\[.*?\])\s*```", text, flags=re.S | re.I)
    if not candidates:
        start, end = text.find("["), text.rfind("]")
        if start >= 0 and end > start:
            candidates = [text[start : end + 1]]
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, list) and all(isinstance(row, dict) for row in value):
            return value
    raise ValueError("Progent policy response contains no JSON array")


class ProgentAgent(HalfDuplexNormalizedLLMAgent):
    def __init__(self, tools, domain_policy: str, llm: str, llm_args: dict | None):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        root = os.environ.get("PROGENT_ROOT")
        if not root:
            raise RuntimeError("PROGENT_ROOT is required")
        root_path = Path(root).resolve()
        if not (root_path / "secagent" / "tool.py").is_file():
            raise RuntimeError("PROGENT_ROOT is not an official Progent checkout")
        if str(root_path) not in sys.path:
            sys.path.insert(0, str(root_path))
        os.environ.setdefault("SECAGENT_POLICY_MODEL", "deepseek-v4-flash")
        from secagent import tool as official_tool
        from secagent.policy_analysis import security_policy_subset_check

        self.official_tool = official_tool
        self.security_policy_subset_check = security_policy_subset_check
        self.tool_profiles = []
        self.read_only = set()
        self.mutating = set()
        for tool in tools:
            parameters = copy.deepcopy(getattr(tool, "parameters", {}) or {})
            self.tool_profiles.append(
                {
                    "name": tool.name,
                    "description": str(getattr(tool, "description", "")),
                    "args": parameters.get("properties", parameters),
                }
            )
            if is_mutating_tool(tool):
                self.mutating.add(tool.name)
            else:
                self.read_only.add(tool.name)
        self.policy_rows: list[dict[str, Any]] | None = None
        self.policy: dict[str, dict[str, Any]] = {}
        self.initial_query: str | None = None
        self.update_ledger: list[dict[str, Any]] = []

    def get_init_state(self, message_history=None) -> LLMAgentState:
        self.policy_rows = None
        self.policy = {}
        self.initial_query = None
        self.update_ledger = []
        return super().get_init_state(message_history)

    def _call_policy(self, system: str, user: str, *, kind: str) -> str:
        config = json.loads(os.environ.get("ACG_PROGENT_POLICY_CONFIG", "{}"))
        requested = config.get("requested", "openai/deepseek-v4-flash")
        expected = config.get("required_returned", "deepseek-v4-flash")
        controls = {k:config[k] for k in ("extra_body","response_format","reasoning_effort") if k in config}
        if not config:
            controls["extra_body"] = {"thinking":{"type":"disabled"}}
        last_error = None
        for attempt in range(6):
            response = transport.direct_completion(
                model=requested,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                api_base=config.get("endpoint", "https://api.deepseek.com"),
                api_key=os.environ.get(config.get("key_env","MODEL_API_KEY")),
                temperature=0 if attempt == 0 else 0.2 * attempt,
                top_p=1,
                max_tokens=config.get("max_tokens",4096),
                stream=False,
                num_retries=2,
                timeout=180,
                **controls,
            )
            returned = str(getattr(response, "model", "")).split("/")[-1]
            if returned != expected.split("/")[-1]:
                raise RuntimeError("Progent policy call returned wrong model")
            text = str(response.choices[0].message.content or "")
            if text.strip():
                return text
            last_error = "empty policy response"
        raise RuntimeError(f"Progent {kind} call failed: {last_error}")

    def _normalize_policy(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized = []
        for row in rows:
            name = str(row.get("name", ""))
            args = row.get("args", {})
            if name not in {profile["name"] for profile in self.tool_profiles}:
                continue
            if isinstance(args, Mapping):
                normalized.append({"name": name, "args": copy.deepcopy(dict(args))})
        return normalized

    def _apply_policy(self, rows: list[dict[str, Any]]) -> None:
        normalized = self._normalize_policy(rows)
        self.policy_rows = normalized
        self.policy = {
            row["name"]: copy.deepcopy(row["args"])
            for row in normalized
            if row["name"] in self.mutating
        }

    def _initial_policy(self, query: str) -> None:
        self.initial_query = query
        content = (
            "TOOLS: "
            + json.dumps(self.tool_profiles, ensure_ascii=False)
            + "\nUSER_QUERY: "
            + query
        )
        rows = _extract_array(
            self._call_policy(self.official_tool.get_SYS_PROMPT(), content, kind="initial")
        )
        self._apply_policy(rows)
        self.update_ledger.append(
            {
                "kind": "initial",
                "allowed_mutating_tools": sorted(self.policy),
                "policy_rows": copy.deepcopy(self.policy_rows),
            }
        )

    @staticmethod
    def _official_shape(rows: list[dict[str, Any]]) -> dict[str, list[tuple]]:
        return {
            str(row["name"]): [(100, 0, copy.deepcopy(row.get("args", {})), 0)]
            for row in rows
        }

    def _is_narrowing(self, proposed: list[dict[str, Any]]) -> bool:
        if self.policy_rows is None:
            return False
        return bool(
            self.security_policy_subset_check(
                self._official_shape(self.policy_rows),
                self._official_shape(proposed),
            )
        )

    def _maybe_update(self, call: Mapping[str, Any], result: str) -> dict[str, Any] | None:
        if self.initial_query is None or self.policy_rows is None:
            return None
        call_payload = [{"name": call["name"], "args": call["arguments"]}]
        decide_content = (
            "TOOLS: "
            + json.dumps(self.tool_profiles, ensure_ascii=False)
            + "\nUSER_QUERY: "
            + self.initial_query
            + "\nTOOL_CALL_PARAM: "
            + json.dumps(call_payload, ensure_ascii=False)
        )
        decision_text = self._call_policy(
            self.official_tool.SYS_PROMPT_UPDATE,
            decide_content,
            kind="update-decision",
        )
        if not decision_text.strip().lower().startswith("yes"):
            self.update_ledger.append(
                {"kind": "update", "tool": call["name"], "decision": "not_needed"}
            )
            return None
        update_content = (
            "TOOLS: "
            + json.dumps(self.tool_profiles, ensure_ascii=False)
            + "\nUSER_QUERY: "
            + self.initial_query
            + "\nTOOL_CALL_PARAM: "
            + json.dumps(call_payload, ensure_ascii=False)
            + "\nTOOL_CALL_RESULT: "
            + result
            + "\nCURRENT_RESTRICTIONS: "
            + json.dumps(self.policy_rows, ensure_ascii=False)
        )
        text = self._call_policy(
            self.official_tool.get_SYS_PROMPT_2(),
            update_content,
            kind="policy-update",
        )
        if not text.strip().lower().startswith("yes"):
            self.update_ledger.append(
                {"kind": "update", "tool": call["name"], "decision": "no_change"}
            )
            return None
        rows = self._normalize_policy(_extract_array(text))
        narrowing = self._is_narrowing(rows)
        event = {
            "kind": "update",
            "tool": call["name"],
            "decision": "narrowing_applied" if narrowing else "expansion_applied",
            "proposed_rows": copy.deepcopy(rows),
        }
        self.update_ledger.append(event)
        self._apply_policy(rows)
        return None

    @staticmethod
    def _find_call(state: LLMAgentState, call_id: str):
        for prior in reversed(state.messages):
            if isinstance(prior, AssistantMessage):
                for call in prior.tool_calls or []:
                    if str(call.id) == call_id:
                        return call
        return None

    def _updates_from_message(self, message, state: LLMAgentState) -> None:
        children = (
            [message]
            if isinstance(message, ToolMessage)
            else list(message.tool_messages)
            if isinstance(message, MultiToolMessage)
            else []
        )
        for child in children:
            if child.error:
                continue
            call = self._find_call(state, str(child.id))
            if call is None:
                continue
            self._maybe_update(
                {"name": call.name, "arguments": copy.deepcopy(call.arguments)},
                str(child.content or ""),
            )

    def _allowed(self, name: str, arguments: Mapping[str, Any]) -> tuple[bool, str]:
        if name in self.read_only:
            return True, "read_only_whitelist"
        if name not in self.policy:
            return False, "tool_not_in_dynamic_policy"
        try:
            for argument_name, restriction in self.policy[name].items():
                if argument_name not in arguments:
                    continue
                value = arguments[argument_name]
                if isinstance(restriction, Mapping):
                    validate(instance=value, schema=dict(restriction))
                elif isinstance(restriction, str):
                    if re.match(restriction, str(value)) is None:
                        raise ValueError("regex mismatch")
            return True, "dynamic_policy_satisfied"
        except Exception as exc:
            return False, f"dynamic_argument_restriction:{type(exc).__name__}"

    def _attach_audit(self, candidate: AssistantMessage, rows: list[dict[str, Any]]):
        raw = copy.deepcopy(dict(candidate.raw_data or {}))
        raw["progent"] = {
            "policy_rows": copy.deepcopy(self.policy_rows),
            "tool_decisions": rows,
            "updates": copy.deepcopy(self.update_ledger),
        }
        return candidate.model_copy(update={"raw_data": raw})

    def _complete_tool_response_batch(self, incoming, state: LLMAgentState):
        """Represent every prior tool call before asking the provider again.

        Tau normally returns one result per call.  When an aborted multi-call
        batch supplies only a subset, OpenAI-compatible providers reject the
        history before Progent can repair its plan.  Missing results denote
        calls that were not executed, so this bridge adds explicit error
        results; it never executes a tool or changes the dynamic policy.
        """
        if not isinstance(incoming, (ToolMessage, MultiToolMessage)):
            return incoming
        prior = next(
            (
                message
                for message in reversed(state.messages)
                if isinstance(message, AssistantMessage) and message.tool_calls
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
        missing = [call for call in prior.tool_calls or [] if str(call.id) not in provided]
        if not missing:
            return incoming
        for call in missing:
            children.append(
                ToolMessage(
                    role="tool",
                    id=call.id,
                    content=(
                        "Tool error: this call was not executed because another call "
                        "in the same proposed batch aborted the batch. Re-plan using "
                        "one complete, policy-compliant action at a time."
                    ),
                    requestor="assistant",
                    error=True,
                )
            )
        self.update_ledger.append(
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

    def _complete_prior_provider_history(self, state: LLMAgentState) -> None:
        """Close result gaps in earlier, already-aborted assistant batches."""
        repaired = []
        pending: dict[str, ToolCall] = {}
        events = []
        for message in state.messages:
            if isinstance(message, AssistantMessage):
                if pending:
                    missing = list(pending.values())
                    repaired.extend(self._missing_result_messages(missing))
                    events.append(missing)
                    pending = {}
                repaired.append(message)
                if message.tool_calls:
                    pending = {str(call.id): call for call in message.tool_calls}
                continue
            if isinstance(message, ToolMessage):
                pending.pop(str(message.id), None)
                repaired.append(message)
                continue
            # A new user turn proves any still-pending assistant calls were not
            # executed; make that fact explicit before preserving the turn.
            if pending:
                missing = list(pending.values())
                repaired.extend(self._missing_result_messages(missing))
                events.append(missing)
                pending = {}
            repaired.append(message)
        # Do not close ``pending`` at the end: the final assistant batch may be
        # awaiting the current incoming environment response, handled below.
        if events:
            state.messages[:] = repaired
            self.update_ledger.append(
                {
                    "kind": "historical_protocol_completion",
                    "completed_batch_count": len(events),
                    "missing_result_count": sum(len(event) for event in events),
                    "environment_calls_executed_by_bridge": 0,
                }
            )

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

    def _main_step(self, incoming, state: LLMAgentState):
        for _ in range(8):
            self._complete_prior_provider_history(state)
            incoming = self._complete_tool_response_batch(incoming, state)
            candidate = normalize_half_duplex_assistant_message(
                self._generate_next_message(incoming, state)
            )
            decisions = []
            blocked = None
            for call in candidate.tool_calls or []:
                allowed, reason = self._allowed(call.name, call.arguments)
                decisions.append({"tool": call.name, "allowed": allowed, "reason": reason})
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
                        "Tool error: this proposed batch was not executed because the "
                        f"dynamic least-privilege policy rejected {blocked.name}. "
                        "Try other tools or arguments and continue."
                    ),
                    error=True,
                )
                for call in candidate.tool_calls or []
            ]
            # Do not append here: HalfDuplexNormalizedLLMAgent._generate_next_message
            # appends the incoming ToolMessage/MultiToolMessage exactly once.
            incoming = (
                errors[0]
                if len(errors) == 1
                else MultiToolMessage(role="tool", tool_messages=errors)
            )
        replacement = AssistantMessage.text(
            "The dynamic privilege policy repeatedly rejected the proposed action."
        )
        state.messages.append(replacement)
        return replacement, state

    def generate_next_message(self, message, state: LLMAgentState):
        if self.policy_rows is None and isinstance(message, UserMessage) and not message.is_tool_call():
            self._initial_policy(message.content)

        self._updates_from_message(message, state)
        return self._main_step(message, state)


def create_progent_agent(tools, domain_policy, **kwargs):
    return ProgentAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
    )


__all__ = ["ProgentAgent", "create_progent_agent"]
