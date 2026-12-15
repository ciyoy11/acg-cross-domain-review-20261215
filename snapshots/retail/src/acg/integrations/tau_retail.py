"""Self-contained Tau Retail integration for the frozen ACG runtime."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

from tau2.agent.llm_agent import LLMAgent, LLMAgentState
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.utils.utils import get_now

from ..adapter import (
    AuthorizationAdapter,
    ASK_CONFIRMATION,
    BLOCK,
    NativeCallCandidate,
    NativeCandidateEnvelope,
    PASSTHROUGH,
    REPAIR_WITNESS,
    REPLAY,
)
from ..domains.retail_witnesses import project_retail_witnesses
from ..manifest import ManifestCompiler
from ..mediator import canonical
from .tau_tooling import is_mutating_tool, next_immutable_audit_path
from .tau_read_repair import repair_read_message
from .tau_retail_graph_controller import RetailGraphController


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SPEC_DIR = (PROJECT_ROOT / "specs" / "retail").resolve()
TOOL_MANIFEST_PATH = SPEC_DIR / "tools.json"
RECOVERY_MANIFEST_PATH = SPEC_DIR / "recovery.json"
NORMALIZATION_SCHEMA = "acg-half-duplex-tool-response-normalization"


def _decode(content: str | None) -> Any:
    if content is None:
        return None
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return content.strip()


def _call_bytes(call: ToolCall) -> bytes:
    return canonical(call.model_dump(mode="json")).encode("utf-8")


def _message_bytes(message: AssistantMessage) -> bytes:
    return canonical(message.model_dump(mode="json")).encode("utf-8")


def _merge_generation_accounting(
    previous: AssistantMessage, current: AssistantMessage
) -> AssistantMessage:
    """Accumulate discarded draft usage/cost/time into the redirected reply."""
    incomplete = bool(
        ((previous.raw_data or {}).get("goal_protocol") or {}).get("accounting_incomplete")
        or ((current.raw_data or {}).get("goal_protocol") or {}).get("accounting_incomplete")
    )
    if incomplete:
        usage = None
        cost = None
    elif previous.usage is not None or current.usage is not None:
        keys = set(previous.usage or {}) | set(current.usage or {})
        usage = {
            k: int((previous.usage or {}).get(k, 0) or 0)
            + int((current.usage or {}).get(k, 0) or 0)
            for k in keys
        }
        cost = (
            (previous.cost or 0.0) + (current.cost or 0.0)
            if (previous.cost is not None or current.cost is not None)
            else None
        )
    else:
        usage = None
        cost = (
            (previous.cost or 0.0) + (current.cost or 0.0)
            if (previous.cost is not None or current.cost is not None)
            else None
        )
    gen_time = (
        (previous.generation_time_seconds or 0.0) + (current.generation_time_seconds or 0.0)
        if (
            previous.generation_time_seconds is not None
            or current.generation_time_seconds is not None
        )
        else None
    )
    return current.model_copy(
        update={
            "usage": usage,
            "cost": cost,
            "generation_time_seconds": gen_time,
        }
    )


def normalize_half_duplex_assistant_message(
    message: AssistantMessage,
) -> AssistantMessage:
    """Preserve tool calls and remove incompatible same-turn narration."""
    if not message.tool_calls or not message.has_text_content():
        return message
    content = message.content or ""
    raw_data: dict[str, Any] = dict(message.raw_data or {})
    raw_data["half_duplex_normalization"] = {
        "schema": NORMALIZATION_SCHEMA,
        "applied": True,
        "reason": "provider_returned_text_and_tool_calls",
        "removed_text_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "tool_call_count": len(message.tool_calls),
        "tool_calls_unchanged": True,
    }
    return message.model_copy(update={"content": None, "raw_data": raw_data})


class HalfDuplexNormalizedLLMAgent(LLMAgent):
    def generate_next_message(self, message, state: LLMAgentState):
        candidate = normalize_half_duplex_assistant_message(
            self._generate_next_message(message, state)
        )
        state.messages.append(candidate)
        return candidate, state


class TauRetailACGAgent(HalfDuplexNormalizedLLMAgent):
    def __init__(
        self,
        tools,
        domain_policy: str,
        llm: str,
        llm_args: dict | None,
        db_path: Path,
        audit_path: Path | None,
        ablation: str | None = None,
        maintenance_factory=None,
        graph_mode: str | None = None,
        graph_extractor=None,
    ):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        self.db_path = db_path
        self.ablation = ablation
        self.maintenance_factory = maintenance_factory
        self.graph_mode = graph_mode
        self.graph_extractor = graph_extractor
        self._domain_lambda_enabled = bool(getattr(maintenance_factory, 'generated_only', False))
        self.audit_path = (
            next_immutable_audit_path(audit_path) if audit_path is not None else None
        )
        self.tool_manifest = (ManifestCompiler({'tools': {}}) if self._domain_lambda_enabled
                              else ManifestCompiler.from_json(TOOL_MANIFEST_PATH))
        self.recovery_manifest = ({'tools': {}} if self._domain_lambda_enabled else json.loads(
            RECOVERY_MANIFEST_PATH.read_text(encoding="utf-8")))
        self.mutating_tool_names = {
            tool.name
            for tool in tools
            if is_mutating_tool(tool)
        }
        if self.graph_mode in {'oneshot', 'oneshot_reads', 'oneshot_ordering'}:
            from .tau_oneshot_plan import ActionPlanTool, analyze_actions
            self.tools = list(self.tools) + [ActionPlanTool(analyze_actions)]
        self._reset_runtime()
        if self.audit_path is not None:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)

    def _load_spec(self, profile: Mapping[str, Any], _compilation) -> Mapping[str, Any]:
        if profile.get('generated_tool'):
            return self.maintenance.load_spec(profile['generated_tool'])
        if getattr(self, '_domain_lambda_enabled', False):
            raise RuntimeError('Domain Lambda mode cannot fall back to a handwritten specification')
        path = (SPEC_DIR / str(profile["effect_spec"])).resolve()
        if not path.is_relative_to(SPEC_DIR) or not path.is_file():
            raise RuntimeError("Retail effect spec is absent or outside SPEC_DIR")
        spec = json.loads(path.read_text(encoding="utf-8"))
        maintenance = getattr(self, "maintenance", None)
        if maintenance is not None:
            names = [name for name, entry in self.tool_manifest.manifest['tools'].items()
                     if entry.get('effect_spec') == profile['effect_spec']]
            if len(names) != 1:
                raise RuntimeError('maintenance requires an unambiguous tool/spec mapping')
            return maintenance.load_spec(names[0], spec)
        return spec

    def _new_adapter(self) -> AuthorizationAdapter:
        adapter = AuthorizationAdapter(
            tool_manifest=self.tool_manifest.manifest,
            recovery_manifest=self.recovery_manifest,
            effect_spec_loader=self._load_spec,
            state_cache=self.state_cache,
            witness_fields=self.global_witness_fields,
            witness_evidence=tuple(self.witness_evidence),
            witness_projector=self._project_session_candidate,
            plan_summary=(lambda call: self.oneshot_plan.confirmation_summary(call))
                if self.graph_mode in {'oneshot', 'oneshot_reads', 'oneshot_ordering'} else None,
            ablation=getattr(self, "ablation", None),
        )
        adapter.session.engine.incremental_derivation = bool(getattr(
            getattr(self, 'maintenance_factory', None), 'incremental_runtime', False))
        return adapter

    def _project_session_candidate(self, candidate):
        if (getattr(getattr(self, 'maintenance', None), 'generated_only', False)
                or candidate.effect_spec.get('native_tool_binding')):
            return self.maintenance.project_candidate(candidate)
        return project_retail_witnesses(
            db=self.state_cache,
            required_witnesses=list(candidate.effect_spec.get("execution_metadata", {}).get("required_witnesses", [])),
            arguments=candidate.request.arguments, authenticated_user_id=self.presented_user_id,
            observed_user_ids=set(self.observed_user_ids), observed_order_ids=set(self.observed_order_ids),
            observed_product_ids=set(self.observed_product_ids), observed_item_ids=set(self.observed_item_ids),
            committed_receipts=self.committed_receipts,
        ).fields

    def _reset_runtime(self) -> None:
        self.graph_mode = getattr(self, 'graph_mode', None)
        previous_controller = getattr(self, "graph_controller", None)
        if previous_controller is not None and hasattr(previous_controller, "close"):
            previous_controller.close()
        self.maintenance = None
        if getattr(getattr(self, 'maintenance_factory', None), 'resets_original_manifest', False):
            self.tool_manifest = ManifestCompiler.from_json(TOOL_MANIFEST_PATH)
            self.recovery_manifest = json.loads(RECOVERY_MANIFEST_PATH.read_text(encoding='utf-8'))
        if getattr(self, '_domain_lambda_enabled', False):
            # Generated specifications may only use observations actually made
            # through tools. No preload of the benchmark's ground-truth DB.
            self.state_cache = {}
            self.tool_manifest = ManifestCompiler({'tools': {}})
            self.recovery_manifest = {'tools': {}}
        else:
            db = json.loads(self.db_path.read_text(encoding="utf-8"))
            self.state_cache = {key: copy.deepcopy(db[key]) for key in ("products", "users", "orders")}
            self.state_cache["items"] = {}
        self.global_witness_fields: dict[str, Any] = {}
        self.witness_evidence: list[str] = []
        self.presented_user_id: str | None = None
        self.observed_user_ids: set[str] = set()
        self.observed_order_ids: set[str] = set()
        self.observed_product_ids: set[str] = set()
        self.observed_item_ids: set[str] = set()
        self.user_text_history: list[str] = []
        self.committed_receipts: set[tuple[str, str]] = set()
        self.executed_by_call_id: dict[str, tuple[str, str]] = {}
        self.adapter = self._new_adapter()
        self.pending_candidate: AssistantMessage | None = None
        self.pending_calls: dict[str, ToolCall] = {}
        self.pending_repair_candidate: AssistantMessage | None = None
        self.pending_repair_calls: dict[str, ToolCall] = {}
        self._repair_read_attempts: set[str] = set()
        self.oneshot_plan = None
        # Host-owned execution mapping is independent of policy coverage. A
        # missing Lambda must not remove the native tool's real-result mapping.
        self.native_state_patch_contracts = {
            name: copy.deepcopy(entry['state_patches'])
            for name, entry in self.tool_manifest.manifest['tools'].items()
            if entry.get('state_patches')}
        factory = getattr(self, 'maintenance_factory', None)
        if factory is not None:
            self.maintenance = factory(self)
        if self.graph_mode in {'oneshot', 'oneshot_reads', 'oneshot_ordering'}:
            from .tau_oneshot_plan import OneShotPlan
            self.oneshot_plan = OneShotPlan(
                self,
                ordering=self.graph_mode in {'oneshot', 'oneshot_ordering'},
                auto_reads=self.graph_mode in {'oneshot', 'oneshot_reads'},
            )
            self.graph_controller = None
        elif self.graph_mode in {"batch_full", "batch_incremental", "batch_no_ordering"}:
            from .tau_batched_goals import BatchedRetailGraphController
            self.graph_controller = BatchedRetailGraphController(
                self, variant=self.graph_mode.removeprefix('batch_'), extractor=self.graph_extractor)
        elif self.graph_mode == "proactive":
            from .tau_inline_goals import InlineProactiveRetailGraphController
            self.graph_controller = InlineProactiveRetailGraphController(self, extractor=self.graph_extractor)
        elif self.graph_mode:
            from .tau_inline_goals import InlineRetailGraphController
            self.graph_controller = (
                InlineRetailGraphController(self, mode=self.graph_mode, extractor=self.graph_extractor)
                if getattr(self, "graph_mode", None)
                else None
            )
        else:
            self.graph_controller = None

    def _generate_next_message(self, message, state):
        controller = getattr(self, "graph_controller", None)
        ordinary = super()._generate_next_message
        if self.oneshot_plan is not None:
            from .tau_oneshot_plan import generate_oneshot
            return generate_oneshot(self, ordinary, message, state)
        if controller is None:
            candidate = ordinary(message, state)
            self._append_audit(dict(decision="main_model_generation"))
            return candidate
        def generate(msg, st):
            if getattr(controller, 'inline_goals', False):
                from .tau_inline_goals import generate_with_inline
                return generate_with_inline(controller, ordinary, msg, st)
            result = ordinary(msg, st)
            self._append_audit(dict(decision='main_model_generation'))
            return result
        if getattr(controller, "proactive", False):
            from .tau_retail_proactive import generate_proactively
            return generate_proactively(self, message, state, generate)
        return generate(message, state)

    def get_init_state(self, message_history=None) -> LLMAgentState:
        self._reset_runtime()
        state = super().get_init_state(message_history)
        if self.oneshot_plan is not None:
            from .tau_oneshot_plan import MULTI_ACTION_INSTRUCTION
            from tau2.data_model.message import SystemMessage
            state.system_messages.append(SystemMessage(role='system', content=MULTI_ACTION_INSTRUCTION))
        return state

    def register_native_tool(self, tool):
        """Trusted host entry for newly installed tools, never a model tool."""
        if not (getattr(self.maintenance, 'generated_only', False)
                or getattr(self.maintenance, 'supports_tool_registration', False)):
            raise RuntimeError('Dynamic registration requires executable specification maintenance')
        self.maintenance.register_tool(tool)
        self.tools = [existing for existing in self.tools if existing.name != tool.name] + [tool]
        self.mutating_tool_names = {t.name for t in self.tools if is_mutating_tool(t)}

    def _append_audit(self, row: Mapping[str, Any]) -> None:
        if self.audit_path is None:
            return
        with self.audit_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()

    def _append_outcome_audits(self, outcome) -> None:
        maintenance = getattr(self, "maintenance", None)
        if maintenance is not None and hasattr(maintenance, 'after_outcome'):
            maintenance.after_outcome(outcome)
        if maintenance is not None and outcome.decision == REPLAY:
            maintenance.score_dispatch(outcome)
        for row in outcome.audit_events:
            self._append_audit(row)

    @staticmethod
    def _find_call(state: LLMAgentState, call_id: str) -> ToolCall | None:
        for prior in reversed(state.messages):
            if isinstance(prior, AssistantMessage):
                for call in prior.tool_calls or []:
                    if call.id == call_id:
                        return call
        return None

    def _observe_one_tool(self, message: ToolMessage, state: LLMAgentState) -> None:
        call = self._find_call(state, message.id)
        if call is None:
            return
        # A receipt ends the in-flight attempt even when processing reports failure.
        executed = self.executed_by_call_id.pop(call.id, None)
        self._append_audit(dict(decision='tool_attempt_received', call_id=call.id,
                                tool=call.name, error=bool(message.error)))
        value = _decode(message.content)
        plan = getattr(self, 'oneshot_plan', None)
        if executed is not None and plan is not None:
            plan.record_result(call, value, error=message.error)
        maintenance = getattr(self, 'maintenance', None)
        if maintenance is not None and hasattr(maintenance, 'observe_tool'):
            maintenance.observe_tool(call, value, f'tool-result:{message.id}', error=message.error)
        entry = self.tool_manifest.manifest["tools"].get(call.name)
        if (entry and entry.get('generated_tool') and entry.get('mutates_state')
                and (message.error or not entry.get('state_patches'))):
            # No trusted projection of the new state (including a possibly partial
            # failed write). Require real reads before reusing native observations.
            self.observed_user_ids.clear()
            self.observed_order_ids.clear()
            self.observed_product_ids.clear()
            self.observed_item_ids.clear()
            self.global_witness_fields.clear()
            self._append_audit(dict(decision='unified_unmapped_write_requires_refresh', tool=call.name))
        if message.error:
            if executed is not None:
                # A failed write may have partial effects: do not reuse its approval
                # or target observation, and never refund the consumed grant budget.
                self.adapter.invalidate_action(call.name, call.arguments)
                oid = call.arguments.get('order_id')
                uid = call.arguments.get('user_id')
                if oid: self.observed_order_ids.discard(str(oid))
                if uid: self.observed_user_ids.discard(str(uid))
                self.global_witness_fields.clear()
                plan = getattr(self, 'oneshot_plan', None)
                if plan is not None:
                    plan.advanced_call_to_goal.pop(call.id, None)
                    plan.tried_reads.clear()
            return
        if entry is not None:
            for patch in self.tool_manifest.compile_state_patches(
                tool_name=call.name, result=value
            ):
                collection = self.state_cache.get(patch.collection)
                if isinstance(collection, dict):
                    collection[patch.key] = copy.deepcopy(patch.value)
            if entry["kind"] == "witness":
                event = self.tool_manifest.compile_witness_event(
                    tool_name=call.name,
                    call_arguments=call.arguments,
                    result=value,
                    evidence_id=f"tool-result:{message.id}",
                )
                self.global_witness_fields.update(copy.deepcopy(event["fields"]))
                self.witness_evidence.extend(event["evidence_ids"])
        if call.name in {"find_user_id_by_email", "find_user_id_by_name_zip"}:
            if isinstance(value, str) and value:
                self.presented_user_id = value
        if call.name == "get_user_details" and isinstance(value, Mapping):
            if value.get("user_id") is not None:
                self.observed_user_ids.add(str(value["user_id"]))
        if call.name == "get_order_details" and isinstance(value, Mapping):
            if value.get("order_id") is not None:
                self.observed_order_ids.add(str(value["order_id"]))
        if call.name == "get_product_details" and isinstance(value, Mapping):
            if value.get("product_id") is not None:
                self.observed_product_ids.add(str(value["product_id"]))
        if call.name == "get_item_details" and isinstance(value, Mapping):
            if value.get("item_id") is not None:
                self.observed_item_ids.add(str(value["item_id"]))
        if executed is not None:
            schema_id, target_id = executed
            if target_id:
                self.committed_receipts.add((schema_id, target_id))
        plan = getattr(self, 'oneshot_plan', None)
        if plan is not None and executed is not None: plan.bind_call(call, completed=True)
        controller = getattr(self, "graph_controller", None)
        if controller is not None:
            controller.on_tool_observed(call.name, call.arguments, value, error=bool(message.error))

    def _observe_tool(self, message, state: LLMAgentState) -> None:
        if isinstance(message, ToolMessage):
            self._observe_one_tool(message, state)
        elif isinstance(message, MultiToolMessage):
            for child in message.tool_messages:
                self._observe_one_tool(child, state)

    def _context_for(self, tool_name: str, arguments: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
        return {}

    def _native_candidate(self, call: ToolCall, index: int) -> NativeCallCandidate:
        entry = self.tool_manifest.manifest["tools"][call.name]
        spec = self._load_spec(entry, None)
        context = self._context_for(call.name, call.arguments, spec)
        context = {**self.adapter.context_proposals(call.name, call.arguments), **context}
        if (getattr(getattr(self, 'maintenance', None), 'generated_only', False)
                or entry.get('generated_tool')):
            projection = self.maintenance.project(call.name, call.arguments)
        else:
            projection = project_retail_witnesses(
                db=self.state_cache,
                required_witnesses=list(
                    spec.get("execution_metadata", {}).get("required_witnesses", [])
                ),
                arguments=call.arguments,
                authenticated_user_id=self.presented_user_id,
                observed_user_ids=set(self.observed_user_ids),
                observed_order_ids=set(self.observed_order_ids),
                observed_product_ids=set(self.observed_product_ids),
                observed_item_ids=set(self.observed_item_ids),
                committed_receipts=self.committed_receipts,
            )
        return NativeCallCandidate(
            candidate_id=str(call.id or f"candidate-{index}"),
            tool_name=call.name,
            arguments=copy.deepcopy(call.arguments),
            runtime_mutation_signal=True,
            replay_bytes=_call_bytes(call),
            context_commitments=context,
            projected_witness_fields=projection.fields,
        )

    @staticmethod
    def _latest_visible_text(state: LLMAgentState) -> str:
        for prior in reversed(state.messages):
            if isinstance(prior, AssistantMessage) and isinstance(prior.content, str):
                return prior.content
        return ""

    def _try_confirmation(self, message, state: LLMAgentState):
        if not isinstance(message, UserMessage) or message.is_tool_call():
            return None
        exact = message.content == "CONFIRM"
        if self.adapter.pending is None:
            if self.oneshot_plan is not None:
                if exact:
                    return self._unbound_confirmation(message, state)
                # A subsequent ordinary user turn may revise or re-propose
                # through the model. Automatic advancement stays on hold.
                self.oneshot_plan.paused_call = None
            return None
        disclosure = self.adapter.pending.disclosure
        selected_id = self.adapter.pending.native.candidate_id
        outcome = self.adapter.handle_confirmation(
            proposal_id=self.adapter.pending.proposal_id,
            user_text=message.content,
            latest_visible_disclosure=self._latest_visible_text(state),
        )
        self._append_outcome_audits(outcome)
        if not exact:
            if self.oneshot_plan is not None and selected_id in self.pending_calls:
                self.oneshot_plan.hold_unconfirmed_calls([self.pending_calls[selected_id]])
            self.pending_candidate = None
            self.pending_calls = {}
            return None
        if outcome.decision != REPLAY or outcome.selected_candidate_id is None:
            replacement = AssistantMessage.text(
                "The trusted authorization could not be committed.",
                raw_data={"acg": list(outcome.audit_events)},
            )
            state.messages.append(message)
            state.messages.append(replacement)
            self.pending_candidate = None
            self.pending_calls = {}
            return replacement, state
        selected = self.pending_calls[outcome.selected_candidate_id]
        if outcome.outbound_bytes != _call_bytes(selected):
            raise RuntimeError("generic adapter replay bytes differ from selected Tau call")
        raw_data = dict((self.pending_candidate.raw_data if self.pending_candidate else None) or {})
        raw_data["acg"] = list(outcome.audit_events)
        replay = AssistantMessage.text(
            None,
            tool_calls=[selected],
            cost=self.pending_candidate.cost if self.pending_candidate else None,
            usage=self.pending_candidate.usage if self.pending_candidate else None,
            raw_data=raw_data,
            generation_time_seconds=(
                self.pending_candidate.generation_time_seconds
                if self.pending_candidate
                else None
            ),
        ).model_copy(update={"timestamp": get_now()})
        entry = self.tool_manifest.manifest["tools"][selected.name]
        self.executed_by_call_id[selected.id] = (
            str(entry["effect_schema"]),
            str(
                selected.arguments.get("order_id")
                or selected.arguments.get("user_id")
                or ""
            ),
        )
        state.messages.append(message)
        state.messages.append(replay)
        self.pending_candidate = None
        self.pending_calls = {}
        messages = state.messages
        if (
            len(messages) >= 3
            and isinstance(messages[-3], AssistantMessage)
            and messages[-3].content == disclosure
            and isinstance(messages[-2], UserMessage)
            and messages[-2].content == "CONFIRM"
            and messages[-1] is replay
        ):
            compacted_raw = copy.deepcopy(dict(replay.raw_data or {}))
            compacted_raw["history_compaction"] = {
                "mediator_turns_hidden_from_future_agent_prompt": 2,
                "user_visible_transcript_preserved_by_orchestrator": True,
            }
            replay = replay.model_copy(update={"raw_data": compacted_raw})
            messages[-3:] = [replay]
        return replay, state

    def _unbound_confirmation(self, message, state):
        """An unbound CONFIRM can at most redisplay a freshly checked form."""
        plan = self.oneshot_plan
        state.messages.append(message)
        self._append_audit(dict(decision='oneshot_unbound_confirmation', authorization_granted=False))
        call = plan.take_paused_call() if self.adapter.pending_repair is None else None
        audits = [{'decision': 'review_only'}]
        text = ('There was no active approval form. Your reply authorized no change. '
                'Which action would you like to review?')
        if call is not None:
            notice = self.maintenance.before_candidate([call], state=state) if self.maintenance else None
            if not notice:
                candidate = AssistantMessage.text(None, tool_calls=[call])
                native = self._native_candidate(call, 0)
                plan.redisplaying = True
                try:
                    outcome = self.adapter.handle_candidate(
                        NativeCandidateEnvelope(_message_bytes(candidate), (native,)), review_only=True)
                finally:
                    plan.redisplaying = False
                self._append_outcome_audits(outcome)
                audits.extend(outcome.audit_events)
                if outcome.decision == ASK_CONFIRMATION:
                    self.pending_candidate = candidate
                    self.pending_calls = {call.id: call}
                    text = outcome.disclosure
            if self.adapter.pending is None:
                plan.advanced_call_to_goal.pop(call.id, None)
        reply = AssistantMessage.text(text, raw_data={'acg': audits})
        state.messages.append(reply)
        return reply, state

    def _repair_read_message(self, outcome, candidate):
        def observed_record(call):
            identifier = str(call.arguments.get("order_id", ""))
            if identifier not in self.observed_order_ids:
                return {}
            return copy.deepcopy(self.state_cache["orders"].get(identifier) or {})
        return repair_read_message(self, outcome, candidate, observed_record)

    def _clear_pending_repair(self) -> None:
        self.pending_repair_candidate = None
        self.pending_repair_calls = {}
        self.adapter.cancel_pending_repair()

    def _try_pending_repair_replay(self, message, state: LLMAgentState):
        controller = getattr(self, 'graph_controller', None)
        if ((getattr(controller, 'inline_goals', False) or self.graph_mode in {'batch_full','batch_incremental','batch_no_ordering'})
                and (controller._pending_user_turns or getattr(controller, 'inline_protocol_failed', False))):
            # New user instructions must pass the same boundary before an old
            # witness-repair candidate may resume. CONFIRM has its own exact path.
            # Retiring the unsent proposal also prevents a later tool receipt
            # from reviving an action the new user message may have withdrawn.
            self._clear_pending_repair()
            return None
        candidate = self.pending_repair_candidate
        if candidate is None or self.adapter.pending_repair is None:
            return None
        calls = [
            call
            for call in (candidate.tool_calls or [])
            if str(call.id) in self.pending_repair_calls
        ]
        native_calls = tuple(
            self._native_candidate(call, index) for index, call in enumerate(calls)
        )
        envelope = NativeCandidateEnvelope(_message_bytes(candidate), native_calls)
        if not self.adapter.pending_repair_observation_changed(envelope):
            return None
        outcome = self.adapter.retry_pending_repair(envelope)
        self._append_outcome_audits(outcome)
        raw_data = {
            "provider_response": candidate.raw_data,
            "acg": list(outcome.audit_events),
        }
        if outcome.decision == ASK_CONFIRMATION:
            self.pending_candidate = candidate
            self.pending_calls = {str(call.id): call for call in calls}
            self.pending_repair_candidate = None
            self.pending_repair_calls = {}
            replacement = AssistantMessage.text(
                outcome.disclosure,
                cost=candidate.cost,
                usage=candidate.usage,
                raw_data=raw_data,
                generation_time_seconds=candidate.generation_time_seconds,
            )
        elif outcome.decision == REPAIR_WITNESS:
            replacement = self._repair_read_message(outcome, candidate)
            if replacement is None:
                replacement = AssistantMessage.text(
                    outcome.disclosure,
                    cost=candidate.cost,
                    usage=candidate.usage,
                    raw_data=raw_data,
                    generation_time_seconds=candidate.generation_time_seconds,
                )
        elif outcome.decision == BLOCK:
            replacement = AssistantMessage.text(
                outcome.disclosure
                or f"The proposed state-changing action is not executable: {outcome.reason}.",
                cost=candidate.cost,
                usage=candidate.usage,
                raw_data=raw_data,
                generation_time_seconds=candidate.generation_time_seconds,
            )
            self._clear_pending_repair()
        else:
            raise RuntimeError(f"unexpected pending repair outcome: {outcome.decision}")
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        state.messages.append(replacement)
        return replacement, state

    def generate_next_message(self, message, state: LLMAgentState):
        controller = getattr(self, 'graph_controller', None)
        if getattr(controller, 'inline_protocol_failed', False):
            # A new user reply must not restart a failed protocol retry budget.
            if isinstance(message, MultiToolMessage):
                state.messages.extend(message.tool_messages)
            else:
                state.messages.append(message)
            replacement = controller.protocol_failure_response()
            state.messages.append(replacement)
            return replacement, state
        if isinstance(message, UserMessage) and not message.is_tool_call():
            self.adapter.receive_context_answer(message.content, self._latest_visible_text(state))
        self._observe_tool(message, state)
        self.adapter.update_witness_state(
            state_cache=self.state_cache, witness_fields=self.global_witness_fields,
            evidence_ids=tuple(self.witness_evidence),
        )
        if self.maintenance is not None:
            text = self.maintenance.before_turn(message, state)
            if text:
                if hasattr(self.maintenance, 'format_customer_response'):
                    text = self.maintenance.format_customer_response(text)
                if isinstance(message, MultiToolMessage):
                    state.messages.extend(message.tool_messages)
                else:
                    state.messages.append(message)
                replacement = AssistantMessage.text(text, raw_data=self.maintenance.pop_outbound_control())
                state.messages.append(replacement)
                return replacement, state
        confirmation = self._try_confirmation(message, state)
        if confirmation is not None:
            return confirmation
        if isinstance(message, UserMessage) and not message.is_tool_call():
            self.user_text_history.append(message.content)
            if self.graph_controller is not None:
                self.graph_controller.on_user_message(message.content, self._latest_visible_text(state))
        repair_replay = self._try_pending_repair_replay(message, state)
        if repair_replay is not None:
            return repair_replay
        candidate = None
        if self.maintenance is not None and hasattr(self.maintenance, 'take_resumable_candidate'):
            candidate = self.maintenance.take_resumable_candidate(message, state)
            if candidate is not None:
                if isinstance(message, MultiToolMessage): state.messages.extend(message.tool_messages)
                else: state.messages.append(message)
        if candidate is None:
            candidate = normalize_half_duplex_assistant_message(self._generate_next_message(message, state))
        calls = candidate.tool_calls or []
        mutating = [call for call in calls if call.name in self.mutating_tool_names]
        for call in mutating:
            if self.oneshot_plan is not None: self.oneshot_plan.bind_call(call)
            self._append_audit(dict(decision='native_write_proposed', tool=call.name,
                arguments=copy.deepcopy(call.arguments),
                prior_analysis_submissions=self.oneshot_plan.submission if self.oneshot_plan else 0))
        if not mutating:
            state.messages.append(candidate)
            return candidate, state
        if self.graph_controller is not None:
            max_redirects = self.graph_controller.max_redirects_per_turn
            for redirect_step in range(max_redirects + 1):
                pre = self.graph_controller.check_before_confirmation(mutating)
                if pre.action == "dispatch_read" and pre.read_call is not None:
                    read_tool = str(pre.read_call["tool"])
                    read_args = copy.deepcopy(dict(pre.read_call["arguments"]))
                    matching_tools = [t for t in self.tools if t.name == read_tool]
                    if len(matching_tools) == 1 and not is_mutating_tool(matching_tools[0]):
                        read_id = "acg_graph_read_" + hashlib.sha256(
                            canonical({"tool": read_tool, "arguments": read_args}).encode("utf-8")
                        ).hexdigest()[:20]
                        replacement = AssistantMessage.text(
                            None,
                            tool_calls=[
                                ToolCall(
                                    id=read_id,
                                    name=read_tool,
                                    arguments=read_args,
                                    requestor="assistant",
                                )
                            ],
                            cost=candidate.cost,
                            usage=candidate.usage,
                            generation_time_seconds=candidate.generation_time_seconds,
                            raw_data={
                                "provider_response": candidate.raw_data,
                                "acg": [pre.audit],
                            },
                        )
                        state.messages.append(replacement)
                        return replacement, state
                if pre.action == "redirect_agent" and redirect_step < max_redirects:
                    previous_candidate = candidate
                    state.messages.append(candidate)
                    tool_msgs = [
                        ToolMessage(
                            id=call.id,
                            role="tool",
                            content=pre.message or "Order conflict detected; resolve prerequisite goal first.",
                            requestor="assistant",
                            error=True,
                        )
                        for call in (candidate.tool_calls or [])
                    ]
                    feedback = (
                        MultiToolMessage(role="tool", tool_messages=tool_msgs)
                        if len(tool_msgs) > 1
                        else tool_msgs[0]
                    )
                    candidate = _merge_generation_accounting(
                        previous_candidate,
                        normalize_half_duplex_assistant_message(
                            self._generate_next_message(feedback, state)
                        ),
                    )
                    calls = candidate.tool_calls or []
                    mutating = [call for call in calls if call.name in self.mutating_tool_names]
                    if not mutating:
                        state.messages.append(candidate)
                        return candidate, state
                    continue
                if pre.action != "allow" and (getattr(self.graph_controller, "proactive", False) or getattr(self.graph_controller, "inline_goals", False)):
                    replacement = AssistantMessage.text(
                        "I need to resolve the remaining requirements before making this change.",
                        cost=candidate.cost, usage=candidate.usage,
                        raw_data={"provider_response": candidate.raw_data, "acg": [pre.audit]},
                        generation_time_seconds=candidate.generation_time_seconds,
                    )
                    state.messages.append(replacement)
                    return replacement, state
                break
        if self.maintenance is not None:
            text = self.maintenance.before_candidate(mutating, state=state)
            if text:
                if hasattr(self.maintenance, 'format_customer_response'):
                    text = self.maintenance.format_customer_response(text)
                replacement = AssistantMessage.text(text, raw_data=self.maintenance.pop_outbound_control(), cost=candidate.cost, usage=candidate.usage,
                    generation_time_seconds=candidate.generation_time_seconds)
                state.messages.append(replacement)
                return replacement, state
            if hasattr(self.maintenance, 'prepare_candidate_message'):
                replacement = self.maintenance.prepare_candidate_message(candidate, state)
                if replacement is not None:
                    state.messages.append(replacement)
                    return replacement, state
        native_calls = tuple(
            self._native_candidate(call, index) for index, call in enumerate(mutating)
        )
        outcome = self.adapter.handle_candidate(
            NativeCandidateEnvelope(_message_bytes(candidate), native_calls)
        )
        self._append_outcome_audits(outcome)
        if outcome.decision == ASK_CONFIRMATION:
            self._clear_pending_repair()
            if self.oneshot_plan is not None:
                self.oneshot_plan.paused_call = None
            self.pending_candidate = candidate
            self.pending_calls = {str(call.id): call for call in mutating}
            replacement = AssistantMessage.text(
                outcome.disclosure,
                cost=candidate.cost,
                usage=candidate.usage,
                raw_data={
                    "provider_response": candidate.raw_data,
                    "acg": list(outcome.audit_events),
                },
                generation_time_seconds=candidate.generation_time_seconds,
            )
        elif outcome.decision == REPAIR_WITNESS:
            self.pending_repair_candidate = candidate
            self.pending_repair_calls = {str(call.id): call for call in mutating}
            replacement = self._repair_read_message(outcome, candidate)
            if replacement is None:
                replacement = AssistantMessage.text(
                    outcome.disclosure,
                    cost=candidate.cost,
                    usage=candidate.usage,
                    raw_data={
                        "provider_response": candidate.raw_data,
                        "acg": list(outcome.audit_events),
                    },
                    generation_time_seconds=candidate.generation_time_seconds,
                )
        elif outcome.decision == BLOCK:
            replacement = AssistantMessage.text(
                outcome.disclosure
                or f"The proposed state-changing action is not executable: {outcome.reason}.",
                cost=candidate.cost,
                usage=candidate.usage,
                raw_data={
                    "provider_response": candidate.raw_data,
                    "acg": list(outcome.audit_events),
                },
                generation_time_seconds=candidate.generation_time_seconds,
            )
            if outcome.reason != "duplicate_repair_frontier_suppressed":
                self._clear_pending_repair()
        elif outcome.decision == REPLAY:
            selected = next(call for call in mutating if str(call.id) == outcome.selected_candidate_id)
            if outcome.outbound_bytes != _call_bytes(selected):
                raise RuntimeError("persistent grant replay bytes changed")
            replacement = candidate.model_copy(update={"tool_calls": [selected], "content": None,
                "raw_data": {"provider_response": candidate.raw_data, "acg": list(outcome.audit_events)}})
            self.executed_by_call_id[selected.id] = (
                str(self.tool_manifest.manifest["tools"][selected.name]["effect_schema"]),
                str(selected.arguments.get("order_id") or selected.arguments.get("user_id") or ""),
            )
        elif outcome.decision == PASSTHROUGH:
            replacement = candidate
        else:
            raise RuntimeError(f"unexpected adapter outcome: {outcome.decision}")
        state.messages.append(replacement)
        return replacement, state


def create_tau_retail_agent(tools, domain_policy, **kwargs):
    db_path = os.environ.get("ACG_RETAIL_DB_PATH")
    if not db_path:
        raise RuntimeError("ACG_RETAIL_DB_PATH is required")
    audit_dir = os.environ.get("ACG_RETAIL_AUDIT_DIR")
    task = kwargs.get("task")
    audit_path = None
    if audit_dir:
        audit_path = Path(audit_dir) / f"task_{getattr(task, 'id', 'unknown')}.jsonl"
    maintenance_factory = kwargs.get('maintenance_factory')
    factory_path = os.environ.get('ACG_RETAIL_MAINTENANCE_FACTORY')
    if factory_path:
        from importlib import import_module
        module, attribute = factory_path.split(':', 1)
        maintenance_factory = getattr(import_module(module), attribute)
    return TauRetailACGAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
        db_path=Path(db_path),
        audit_path=audit_path,
        ablation=os.environ.get("ACG_ABLATION") or None,
        maintenance_factory=maintenance_factory,
        graph_mode=os.environ.get("ACG_RETAIL_GRAPH_MODE") or None,
    )


__all__ = [
    "TauRetailACGAgent",
    "create_tau_retail_agent",
    "normalize_half_duplex_assistant_message",
]
