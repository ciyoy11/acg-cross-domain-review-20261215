"""Parallel pilot: compute graph guidance before model decisions.

Messages are batched until an authenticated read returns, before the next model
decision. Graph updates do not require extraction. Automatically dispatched calls
are observed-only reads; writes still pass through the authorization adapter.
"""
from __future__ import annotations

import copy
import json
import re
import time

from tau2.data_model.message import AssistantMessage, MultiToolMessage, SystemMessage, ToolCall, UserMessage
from tau2.utils import llm_utils

from .tau_retail_graph_controller import (
    RetailGraphController, STATUS_PENDING, SCOPE_ALL_PENDING_ORDERS,
    SCOPE_ALL_DELIVERED_ORDERS, RETAIL_WRITE_TOOLS,
)
from .tau_tooling import is_mutating_tool


class ProactiveRetailGraphController(RetailGraphController):
    proactive = True

    def __init__(self, agent, **kwargs):
        super().__init__(agent, mode="incremental", **kwargs)
        self._read_checkpoint = False
        self._auto_read_seq = 0
        self._completion_reviewed = set()

    def close(self):
        """Kept for the agent lifecycle; batching has no background worker."""

    def on_user_message(self, user_text, last_assistant_text):
        super().on_user_message(user_text, last_assistant_text)
        self._read_checkpoint = False

    def on_tool_observed(self, call_name, call_args, result, *, error):
        super().on_tool_observed(call_name, call_args, result, error=error)
        if not error and call_name not in RETAIL_WRITE_TOOLS:
            # Record any already-observed read so proactive dispatch never repeats it.
            if call_name == "get_user_details" and call_args.get("user_id"):
                self._dispatched_read_keys.add(
                    json.dumps(["get_user_details", {"user_id": str(call_args["user_id"])}], sort_keys=True)
                )
            elif call_name == "get_order_details" and call_args.get("order_id"):
                from .tau_retail_graph_controller import canonical_order_id
                oid = canonical_order_id(call_args.get("order_id"))
                if oid:
                    self._dispatched_read_keys.add(
                        json.dumps(["get_order_details", {"order_id": oid}], sort_keys=True)
                    )
            if self.agent.presented_user_id:
                self._read_checkpoint = True

    def flush_pending_user_messages(self):
        if not self._pending_user_turns:
            return
        turns = [x["turn"] for x in self._pending_user_turns]
        started = time.perf_counter()
        super().flush_pending_user_messages()
        self.agent._append_audit(dict(decision="graph_extraction_join", mode="batched_checkpoint",
                                      wait_ms=(time.perf_counter() - started) * 1000,
                                      buffered_turns=turns))

    def pending_goals(self):
        # Expanded collection templates are represented by their pending children.
        # Unobserved collection members keep the template outstanding.
        result = []
        for g in self.goals.values():
            if g.status != STATUS_PENDING:
                continue
            if g.scope_mode in {SCOPE_ALL_PENDING_ORDERS, SCOPE_ALL_DELIVERED_ORDERS}:
                if self._known_user_order_ids and all(
                    oid in self.agent.observed_order_ids for oid in self._known_user_order_ids
                ):
                    continue
            result.append(g)
        return result

    def before_decision(self, message):
        reads, hint = self.before_decision_batch(message, limit=1)
        return (reads[0] if reads else None), hint

    def before_decision_batch(self, message, *, limit=None):
        # Flush at a read boundary BEFORE the model chooses the next step.
        # Writes and possible completion also flush through their existing guards.
        if self._read_checkpoint:
            self.flush_pending_user_messages()
        self._read_checkpoint = False
        report, _ = self._sync_planner()
        if self._pending_user_turns:
            # Buffered messages may withdraw goals. Do not auto-dispatch reads or
            # present stale hard constraints until those messages are interpreted.
            return [], (
                "[ACG_PENDING_USER_UPDATE] New user messages are buffered. Follow the latest "
                "dialogue for clarification or reading; previous tracked goals are provisional. "
                "Synchronize these messages in your normal response; graph guidance resumes only after a valid update."
            )
        reads = self._select_observed_reads(report, limit=limit)
        return reads, self.guidance(report)

    def _select_observed_read(self, report):
        reads = self._select_observed_reads(report, limit=1)
        return reads[0] if reads else None

    def _select_observed_reads(self, report, *, limit=None):
        """Select ready independent observed reads to dispatch together in one parallel round."""
        pending = self.pending_goals()
        if not pending or not self.agent.presented_user_id:
            return []
        candidates = self._build_read_candidates()
        recommended = report.recommended_read
        scored = []
        for read in candidates:
            tools = [t for t in self.agent.tools if t.name == read.tool_name]
            if len(tools) != 1 or is_mutating_tool(tools[0]):
                continue
            key = json.dumps([read.tool_name, read.arguments], sort_keys=True)
            if key in self._dispatched_read_keys:
                continue
            oid = read.arguments.get("order_id")
            if read.tool_name == "get_user_details" and str(read.arguments.get("user_id") or "") in self.agent.observed_user_ids:
                continue
            if read.tool_name == "get_order_details" and oid in self.agent.observed_order_ids:
                continue
            # Read an order only if an explicit requirement or a collection goal needs it.
            covers = [g.goal_id for g in pending if (
                (read.tool_name == "get_user_details") or
                (oid and (g.order_id == oid or (g.scope_mode in {
                    SCOPE_ALL_PENDING_ORDERS, SCOPE_ALL_DELIVERED_ORDERS
                } and oid in self._known_user_order_ids)))
            )]
            if not covers:
                continue
            priority = 1 if recommended and recommended.read_id == read.read_id else 0
            scored.append((priority, len(covers) / max(read.cost, 1e-6), read.read_id, read, covers, key))
        if not scored:
            return []
        scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
        if limit is not None:
            scored = scored[:limit]
        dispatched = []
        for _, _, _, read, covers, key in scored:
            self._dispatched_read_keys.add(key)
            self.shared_reads_dispatched += 1
            self._auto_read_seq += 1
            self.agent._append_audit(dict(decision="graph_proactive_dispatch_read", tool=read.tool_name,
                                          arguments=read.arguments, supports_goals=covers,
                                          planner_counters=self.planner.counters.as_dict()))
            dispatched.append(
                ToolCall(id=f"acg_proactive_read_{self._auto_read_seq}", name=read.tool_name,
                         arguments=copy.deepcopy(read.arguments), requestor="assistant")
            )
        return dispatched

    def guidance(self, report=None):
        report = report or self.last_report
        pending = self.pending_goals()
        if not pending or report is None:
            return ""
        details = [dict(id=g.goal_id, tool=g.tool_name,
                        scope=g.order_id or g.user_id or g.scope_mode,
                        conditional=g.conditional, requirement=g.note) for g in pending]
        payload = dict(pending=details, ordering_unblocked=list(report.ordering_unblocked_frontier),
                       must_wait_for=report.deferred_by_hard_order,
                       unresolved_conditions=report.deferred_by_uncertainty,
                       conflicting_goals=list(report.blocked_by_cycle))
        return (
            "[ACG_CURRENT_TASK_GRAPH] Computed from tracked user requirements and observed evidence. "
            "Choose your next read, question or proposed action using these constraints. "
            "Ordering-unblocked is NOT authorization and may still require parameters or confirmation. "
            "Conditional goals need verification, not automatic execution. Do not invent values or "
            "treat a rule or this hint as user consent. Do not claim everything finished or close the "
            "conversation while requirements remain unresolved. If tracking is wrong, clarify it; "
            "the user can cancel or say no change is needed.\n" + json.dumps(payload, ensure_ascii=False)
        )

    def needs_completion_review(self, candidate):
        if candidate.tool_calls or not candidate.content:
            return False
        # A bounded language heuristic, not a proof that arbitrary text is terminal.
        closing = re.search(r"\ball done\b|\banything else\b|\beverything.{0,35}\b(?:set|sorted|done|complete)\b|"
                            r"\bgoodbye\b|\bhave a (?:great|nice|good)\b|全部完成|还有什么.*帮助", candidate.content, re.I)
        if not closing:
            return False
        self.flush_pending_user_messages()
        pending = self.pending_goals()
        if not pending and not self._pending_user_turns:
            return False
        fingerprint = json.dumps([(g.goal_id, g.scope_mode, g.order_id, g.conditional) for g in pending])
        fingerprint += str([x["turn"] for x in self._pending_user_turns])
        if fingerprint in self._completion_reviewed:
            return False
        self._completion_reviewed.add(fingerprint)
        self.agent._append_audit(dict(decision="graph_completion_review", pending_goals=[g.goal_id for g in pending]))
        return True


def generate_proactively(agent, message, state, ordinary_generate):
    controller = agent.graph_controller
    # Retail policy requires at most one tool call at a time. Since proactive
    # reads bypass the LLM (0 model calls / 0 tokens), limit=1 stays strictly
    # policy-compliant at zero extra model cost.
    reads, guidance = controller.before_decision_batch(message, limit=1)
    if reads:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        tool_calls = reads if isinstance(reads, list) else [reads]
        return AssistantMessage.text(None, tool_calls=tool_calls, raw_data={"acg_proactive_read": True})

    hint = SystemMessage(role="system", content=guidance) if guidance else None
    if hint:
        state.system_messages.append(hint)
        agent._append_audit(dict(decision="graph_pre_decision_guidance", text=guidance,
                                planner_counters=controller.planner.counters.as_dict()))
    try:
        candidate = ordinary_generate(message, state)
    finally:
        if hint:
            state.system_messages.remove(hint)
    agent._append_audit(dict(decision="graph_main_model_generation"))
    if getattr(controller, 'inline_protocol_failed', False):
        return candidate
    if controller.needs_completion_review(candidate):
        prompt = SystemMessage(role="system", content=controller.guidance() +
                               "\nYour unsent draft would close the task. Review the pending requirements "
                               "and instead take the next useful step or ask the necessary clarification. "
                               "Do not repeat completed writes. Draft: " + candidate.content)
        state.system_messages.append(prompt)
        try:
            if getattr(controller, "inline_goals", False):
                from .tau_inline_goals import generate_inline_draft
                revised = generate_inline_draft(controller, state, reason='completion_review')
            else:
                revised = llm_utils.generate(model=agent.llm, tools=agent.tools,
                                            messages=state.system_messages + state.messages,
                                            call_name="agent_response", **agent.llm_args)
        finally:
            state.system_messages.remove(prompt)
        # The draft was not delivered; count both generations without inserting a fake user turn.
        usage = {k: int((candidate.usage or {}).get(k, 0) or 0) + int((revised.usage or {}).get(k, 0) or 0)
                 for k in set(candidate.usage or {}) | set(revised.usage or {})}
        revised.usage = usage
        revised.cost = (candidate.cost or 0) + (revised.cost or 0)
        revised.generation_time_seconds = (candidate.generation_time_seconds or 0) + (revised.generation_time_seconds or 0)
        agent._append_audit(dict(decision="graph_main_model_generation", reason="completion_review"))
        if not getattr(controller, 'inline_goals', False):
            agent._append_audit(dict(decision="main_model_generation", reason="completion_review"))
        candidate = revised
    return candidate
