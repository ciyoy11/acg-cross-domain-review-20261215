"""Self-contained Tau Airline integration for the current ACG runtime."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping

from tau2.agent.llm_agent import LLMAgent, LLMAgentState
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
    SystemMessage,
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
from ..domains.airline_context import (
    propose_cancellation_reason,
    propose_time_constraints,
)
from ..domains.airline_witnesses import project_airline_witnesses
from ..manifest import ManifestCompiler
from ..mediator import canonical
from .tau_tooling import is_mutating_tool, next_immutable_audit_path
from .tau_read_repair import repair_read_message


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SPEC_DIR = (PROJECT_ROOT / "specs" / "airline").resolve()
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


class TauAirlineACGAgent(HalfDuplexNormalizedLLMAgent):
    identity_context_key = "presented_user_id"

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
    ):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        self.maintenance_factory = maintenance_factory
        self.graph_mode = "oneshot" if maintenance_factory else None
        if maintenance_factory:
            from tau2.environment.tool import Tool
            from .airline_plan import analyze_actions, AirlinePlanTool
            self.tools = [*self.tools, AirlinePlanTool(analyze_actions)]
        self.db_path = db_path
        self.ablation = ablation
        self.audit_path = (
            next_immutable_audit_path(audit_path) if audit_path is not None else None
        )
        self.tool_manifest = ManifestCompiler.from_json(TOOL_MANIFEST_PATH)
        self.recovery_manifest = json.loads(
            RECOVERY_MANIFEST_PATH.read_text(encoding="utf-8")
        )
        self.mutating_tool_names = {
            tool.name
            for tool in tools
            if is_mutating_tool(tool)
        }
        self._reset_runtime()
        if self.audit_path is not None:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)

    def _load_spec(self, profile: Mapping[str, Any], _compilation) -> Mapping[str, Any]:
        if profile.get("generated_tool"):
            return self.maintenance.load_spec(profile["generated_tool"])
        path = (SPEC_DIR / str(profile["effect_spec"])).resolve()
        if not path.is_relative_to(SPEC_DIR) or not path.is_file():
            raise RuntimeError("Airline effect spec is absent or outside SPEC_DIR")
        spec = json.loads(path.read_text(encoding="utf-8"))
        if self.maintenance:
            name, = (n for n, e in self.tool_manifest.manifest["tools"].items()
                     if e.get("effect_spec") == profile["effect_spec"])
            return self.maintenance.load_spec(name, spec)
        return spec

    def maintenance_interface(self, name):
        import inspect
        from ..domains import airline_witnesses
        from tau2.domains.airline.tools import AirlineTools
        from tau2.domains.airline.data_model import CreditCard, GiftCard, Certificate
        profile = self.tool_manifest.manifest["tools"][name]
        spec = self._load_spec(profile, None)
        # Describe the actual evidence adapter, not opaque "projected" atoms.
        # Source code here is implementation evidence, never user authority.
        projection_contract = {}
        if "baggage_allowance_consistent" in spec["execution_metadata"].get("required_witnesses", []):
            base_source = inspect.getsource(airline_witnesses._project_base_witnesses)
            projection_contract["baggage_allowance"] = {
                "allowance_implementation": inspect.getsource(airline_witnesses._free_baggage_allowance),
                "projection_implementation": base_source.split('    if "baggage_allowance_consistent" in required:', 1)[1].split('    if "any_prior_flight_flown" in required:', 1)[0],
                "meaning": "nonfree_baggages must equal max(total_baggages minus the observed membership/cabin/passenger allowance, 0); a missing user record does not satisfy this check.",
            }
        if name == "update_reservation_flights":
            projection_contract["retained_prices"] = {
                "implementation": inspect.getsource(airline_witnesses._project_retained_prices),
                "entry_point": inspect.getsource(airline_witnesses.project_airline_witnesses),
                "meaning": "resolved_candidate_flights is a copied projection. For unchanged cabin, retained flight/date pairs use booked prices; new segments use observed current prices. A cabin change uses current prices. Missing evidence remains UNKNOWN.",
            }
        native_payment_contract = {}
        if name in {"update_reservation_flights", "update_reservation_baggages"}:
            native_payment_contract = {
                "source": "Installed official AirlineTools._payment_for_update",
                "implementation": inspect.getsource(AirlineTools._payment_for_update),
                "caller": inspect.getsource(getattr(AirlineTools, name)),
                "meaning": "Parameter examples describe identifiers, not permission. Both update tools call this helper, which rejects certificates even for zero charge. Distinguish business policy from native API feasibility; do not describe an API restriction as a policy quotation.",
            }
        return {"domain": "airline",
                "projection_contract": projection_contract,
                "native_payment_contract": native_payment_contract,
                "payment_record_types": {
                    cls.__name__: inspect.getsource(cls)
                    for cls in (CreditCard, GiftCard, Certificate)
                } if name in {"book_reservation", "update_reservation_flights", "update_reservation_baggages"} else {},
                "native_confirmable_derived": sorted(
                    {r["output"] for r in spec["derivations"]} &
                    set(spec["effects"][profile["effect_schema"]].get("proof_atoms", []))),
                "observations": {k: "Projected by Airline adapter" for k in
                    spec["execution_metadata"].get("required_witnesses", []) +
                    spec["execution_metadata"].get("context_commitments", [])},
                "execution_metadata": spec["execution_metadata"],
                "recovery": self.recovery_manifest["tools"].get(name, {}),
                "runtime_confirmation": "Exact one-use native argument and consequence confirmation. "
                "Only successful tool receipts establish execution. User identity is presented, not authenticated."}

    def _new_adapter(self) -> AuthorizationAdapter:
        return AuthorizationAdapter(
            tool_manifest=self.tool_manifest.manifest,
            recovery_manifest=self.recovery_manifest,
            effect_spec_loader=self._load_spec,
            state_cache=self.state_cache,
            witness_fields=self.global_witness_fields,
            witness_evidence=tuple(self.witness_evidence),
            ablation=self.ablation,
            witness_projector=self._project_session_candidate,
            plan_summary=(lambda call: self.plan.summary(call)) if self.maintenance_factory else None,
        )

    def _project_session_candidate(self, candidate):
        if candidate.effect_spec.get("native_tool_binding"):
            return self.maintenance.project_candidate(candidate)
        return project_airline_witnesses(
            db=self.state_cache,
            required_witnesses=list(candidate.effect_spec.get("execution_metadata", {}).get("required_witnesses", [])),
            arguments=candidate.request.arguments,
            context_commitments=candidate.context_commitments,
            committed_receipts=self.committed_receipts,
        ).fields

    def _reset_runtime(self) -> None:
        self.maintenance = self.plan = None
        if self.maintenance_factory:
            self.tool_manifest = ManifestCompiler.from_json(TOOL_MANIFEST_PATH)
            self.recovery_manifest = json.loads(RECOVERY_MANIFEST_PATH.read_text(encoding="utf-8"))
        self.native_state_patch_contracts = {
            name: copy.deepcopy(entry.get("state_patches", []))
            for name, entry in self.tool_manifest.manifest["tools"].items()
        }
        # The environment owns its database. Only tool receipts enter agent state.
        self.state_cache = {key: {} for key in ("flights", "users", "reservations")}
        self.global_witness_fields: dict[str, Any] = {}
        self.witness_evidence: list[str] = []
        self.presented_user_id: str | None = None
        self.observed_reservation_ids: list[str] = []
        self.user_text_history: list[str] = []
        self.committed_receipts: set[tuple[str, str]] = set()
        self.executed_by_call_id: dict[str, tuple[str, str]] = {}
        self.adapter = self._new_adapter()
        self.pending_candidate: AssistantMessage | None = None
        self.pending_calls: dict[str, ToolCall] = {}
        self.pending_repair_candidate: AssistantMessage | None = None
        self.pending_repair_calls: dict[str, ToolCall] = {}
        self._repair_read_attempts: set[str] = set()

        if self.maintenance_factory:
            from .airline_plan import AirlinePlan
            self.adapter.session.engine.incremental_derivation = True
            self.maintenance = self.maintenance_factory(self)
            self.plan = AirlinePlan(self)

    def get_init_state(self, message_history=None) -> LLMAgentState:
        self._reset_runtime()
        state = super().get_init_state(message_history)
        if self.plan:
            from tau2.data_model.message import SystemMessage
            state.system_messages.append(SystemMessage(role="system", content=(
                "Obtain the user ID from the user first. For multiple related changes submit "
                "analyze_actions before separate writes once target IDs are known. After an edit "
                "update only changed actions using their action_id; cancel entries explicitly. "
                "For temporary deferral use paused=true; paused=false resumes. Use priority=0 for the "
                "requested first action and larger integers for later ones; priorities never override safety constraints. "
                "Do not cancel a requested action merely to change its order. "
                "Unmentioned actions remain. Once parameters and evidence are available, issue the "
                "native write or plan directly; the mediator will request exact authorization. "
                "Ask for missing parameters when needed, but do not ask for an additional informal "
                "approval first. Never solicit CONFIRM outside the trusted form. "
                "Never copy, compose, or reprint confirmation forms, proposal IDs or proposal hashes. "
                "To request a new confirmation, submit the native write call again; only the mediator creates the form.")))
        return state

    @staticmethod
    def _imitates_confirmation(candidate):
        text = candidate.content or ""
        return not candidate.tool_calls and bool(
            re.search(r"\b(?:TRUSTED\s+ACTION\s+CONFIRMATION|ACTION\s+CONFIRMATION\s+REQUEST)\b", text, re.I)
            or (re.search(r"\bProposal\s+ID\s*:", text, re.I)
                and re.search(r"\b(?:CONFIRM|SHA256)\b", text))
            or re.search(r"\b(?:reply|respond|send|type|say)\s+(?:with\s+|exactly\s+|just\s+|only\s+|the word\s+)*[\"“”`*]*CONFIRM\b", text, re.I))

    def _guard_model_confirmation(self, candidate, state):
        """Reserve formal approval forms for the mediator, not model text.

        One internal correction may propose a native call, which must still go
        through the ordinary plan, policy, freshness and confirmation gates.
        Never parse a write or grant approval from the rejected text.
        """
        if not self._imitates_confirmation(candidate):
            return candidate
        from .tau_retail import _merge_generation_accounting
        self._append_audit(dict(event="model_confirmation_imitation_blocked",
                                authorization_granted=False))
        # Append at the conversation tail; do not insert/remove system prefixes.
        correction = SystemMessage(role="system", content=(
            "Your previous response was withheld because it imitated a reserved authorization form. "
            "It was not displayed and did not create a proposal or execute anything. "
            "If the user's current request calls for execution and the arguments are known, "
            "submit the native write tool (or update analyze_actions); the mediator will recheck "
            "and display a real confirmation. If intent or parameters need clarification, ask normally. "
            "Do not copy a prior form, invent a proposal ID/hash, claim an unexecuted action completed, "
            "or request CONFIRM in plain text."))
        replacement = (self.plan.generate(correction, state) if self.plan else
                       normalize_half_duplex_assistant_message(self._generate_next_message(correction, state)))
        merged = _merge_generation_accounting(candidate, replacement)
        if self._imitates_confirmation(replacement):
            self._append_audit(dict(event="model_confirmation_imitation_retry_exhausted",
                                    authorization_granted=False))
            return merged.model_copy(update={"tool_calls": None, "content":
                "I could not create a valid confirmation for this request. No operation was executed by this attempt."})
        return merged

    def _append_audit(self, row: Mapping[str, Any]) -> None:
        if self.audit_path is None:
            return
        with self.audit_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()

    def _append_outcome_audits(self, outcome) -> None:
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
        value = _decode(message.content)
        if self.maintenance:
            if not message.error and not self.plan.valid_receipt(call, value):
                message.error = True
                message.content = "Invalid or mismatched tool receipt. Verify the current state before proceeding."
                value = message.content
                self._append_audit(dict(event="airline_invalid_receipt", tool=call.name, call_id=call.id))
            self.plan.observe(call, value, message.error)
            self.maintenance.observe_tool(call, value, f"tool-result:{message.id}", error=message.error)
        if message.error:
            self.executed_by_call_id.pop(call.id, None)
            if call.name in self.mutating_tool_names:
                self.adapter.invalidate_action(call.name, call.arguments)
                self._invalidate_write_observations(call)
            return
        if call.name in self.mutating_tool_names:
            self._invalidate_write_observations(call, success=True)
        entry = self.tool_manifest.manifest["tools"].get(call.name)
        if entry is not None:
            for patch in self.tool_manifest.compile_state_patches(
                tool_name=call.name, result=value
            ):
                collection = self.state_cache.get(patch.collection)
                if isinstance(collection, dict):
                    collection[patch.key] = copy.deepcopy(patch.value)
                    if self.plan:
                        self.plan.changed[(patch.collection,patch.key)] = copy.deepcopy(patch.value)
            if entry["kind"] == "witness":
                event = self.tool_manifest.compile_witness_event(
                    tool_name=call.name,
                    call_arguments=call.arguments,
                    result=value,
                    evidence_id=f"tool-result:{message.id}",
                )
                event["fields"].pop("presented_user_id", None)
                self.global_witness_fields.update(copy.deepcopy(event["fields"]))
                self.witness_evidence.extend(event["evidence_ids"])
        self._observe_flights(call, value)
        if call.name == "get_user_details" and isinstance(value, Mapping):
            if value.get("user_id") is not None:
                uid = str(value["user_id"])
                if not self.plan or self.plan.user_supplied(uid):
                    self.presented_user_id = uid
        if call.name == "get_reservation_details" and isinstance(value, Mapping):
            if value.get("reservation_id") is not None:
                identifier = str(value["reservation_id"])
                if identifier not in self.observed_reservation_ids:
                    self.observed_reservation_ids.append(identifier)
        executed = self.executed_by_call_id.pop(call.id, None)
        if executed is not None:
            schema_id, reservation_id = executed
            if reservation_id:
                self.committed_receipts.add((schema_id, reservation_id))

    def _record_state(self, collection, key, value):
        if value is None:
            self.state_cache[collection].pop(key, None)
        else:
            self.state_cache[collection][key] = copy.deepcopy(value)
        if self.plan:
            self.plan.changed[(collection, key)] = copy.deepcopy(value)

    def _observe_flights(self, call, value):
        if call.name in {"search_direct_flight", "search_onestop_flight"}:
            rows = value if call.name == "search_direct_flight" else [
                item for pair in value for item in pair]
            for row in rows:
                number = row["flight_number"]
                date = row.get("date") or call.arguments["date"]
                previous = copy.deepcopy(self.state_cache["flights"].get(number, {}))
                previous.update({k: row[k] for k in ("flight_number", "origin", "destination",
                    "scheduled_departure_time_est", "scheduled_arrival_time_est") if k in row})
                previous.setdefault("dates", {})[date] = {
                    k: copy.deepcopy(row[k]) for k in ("status", "prices", "available_seats") if k in row}
                self._record_state("flights", number, previous)
        elif call.name == "get_flight_status":
            number, date = call.arguments["flight_number"], call.arguments["date"]
            previous = copy.deepcopy(self.state_cache["flights"].get(number, {}))
            previous.setdefault("dates", {}).setdefault(date, {})["status"] = value
            self._record_state("flights", number, previous)

    def _invalidate_write_observations(self, call, success=False):
        rid = call.arguments.get("reservation_id")
        record = self.state_cache["reservations"].get(rid, {})
        if not success and rid:
            self._record_state("reservations", rid, None)
            if rid in self.observed_reservation_ids:
                self.observed_reservation_ids.remove(rid)
        # Balance/inventory changes are not supplied by reservation write receipts.
        if call.name != "update_reservation_passengers":
            uid = call.arguments.get("user_id") or record.get("user_id")
            if uid:
                self._record_state("users", uid, None)
                if self.plan:
                    self.plan.seen.discard(("user_id", uid))
        # Only itinerary/inventory writes invalidate seat observations. Status,
        # route and published fares are not changed by these native writes.
        if call.name in {"book_reservation", "cancel_reservation", "update_reservation_flights"}:
            for segment in list(record.get("flights", [])) + list(call.arguments.get("flights", [])):
                number, date = segment["flight_number"], segment["date"]
                prior = copy.deepcopy(self.state_cache["flights"].get(number, {}))
                observed = prior.get("dates", {}).get(date)
                if observed is not None:
                    observed.pop("available_seats", None)
                    if not observed:
                        prior["dates"].pop(date, None)
                    self._record_state("flights", number, prior)

    def repair_read_needed(self, call, name, args):
        """Prune only evidence already supplied by valid native observations."""
        from ..domains.airline_witnesses import _resolved_flights, _flight_record
        if name == "get_flight_status":
            row = _flight_record(self.state_cache, args)
            return row is None or row.get("status") is None
        if name not in {"search_direct_flight", "search_onestop_flight"}:
            return True
        targets = call.arguments.get("flights") or []
        if not targets:
            return True
        for target in targets:
            if str(target.get("date")) != str(args.get("date")):
                continue
            if _resolved_flights(self.state_cache, [target]) is not None:
                continue
            # A known segment route can exclude a direct search in the wrong
            # direction. For connection searches keep candidates conservative.
            row = self.state_cache["flights"].get(target.get("flight_number"), {})
            if name == "search_direct_flight" and row.get("origin") and row.get("destination"):
                if (row["origin"], row["destination"]) != (args.get("origin"), args.get("destination")):
                    continue
            return True
        return False

    def _observe_tool(self, message, state: LLMAgentState) -> None:
        if isinstance(message, ToolMessage):
            self._observe_one_tool(message, state)
        elif isinstance(message, MultiToolMessage):
            for child in message.tool_messages:
                self._observe_one_tool(child, state)

    def _context_for(self, tool_name: str, arguments: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
        allowed = set(
            spec.get("execution_metadata", {}).get("context_commitments", [])
        )
        context: dict[str, Any] = {}
        if "presented_user_id" in allowed and self.presented_user_id is not None:
            context["presented_user_id"] = self.presented_user_id
        history = "\n".join(self.user_text_history[-12:]).lower()
        if "cancellation_reason" in allowed:
            proposed = propose_cancellation_reason(self.user_text_history[-12:])
            if proposed is not None:
                context["cancellation_reason"] = proposed
        if "time_constraints" in allowed:
            constraints = propose_time_constraints(self.user_text_history[-12:])
            if constraints:
                context["time_constraints"] = constraints
        if "compensation_requested" in allowed and any(
            token in history for token in ("compensation", "certificate", "travel credit")
        ):
            context["compensation_requested"] = True
        if "compensation_reservation_id" in allowed and self.observed_reservation_ids:
            context["compensation_reservation_id"] = self.observed_reservation_ids[-1]
        return context

    def _native_candidate(self, call: ToolCall, index: int) -> NativeCallCandidate:
        entry = self.tool_manifest.manifest["tools"][call.name]
        spec = self._load_spec(entry, None)
        context = self._context_for(call.name, call.arguments, spec)
        context = {**self.adapter.context_proposals(call.name, call.arguments), **context}
        projection = self.maintenance.project(call.name, call.arguments) if entry.get("generated_tool") else project_airline_witnesses(
            db=self.state_cache,
            required_witnesses=list(
                spec.get("execution_metadata", {}).get("required_witnesses", [])
            ),
            arguments=call.arguments,
            context_commitments=context,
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
        if self.adapter.pending is None:
            return None
        disclosure = self.adapter.pending.disclosure
        if not isinstance(message, UserMessage) or message.is_tool_call():
            return None
        exact = message.content == "CONFIRM"
        outcome = self.adapter.handle_confirmation(
            proposal_id=self.adapter.pending.proposal_id,
            user_text=message.content,
            latest_visible_disclosure=self._latest_visible_text(state),
        )
        self._append_outcome_audits(outcome)
        if self.plan and (not exact or outcome.decision != REPLAY):
            self.plan.paused = True
            self.plan.inflight = None
        if not exact:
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
            str(selected.arguments.get("reservation_id", "")),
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

    def _repair_read_message(self, outcome, candidate):
        def observed_record(call):
            identifier = str(call.arguments.get("reservation_id", ""))
            if identifier not in self.observed_reservation_ids:
                return {}
            return copy.deepcopy(self.state_cache["reservations"].get(identifier) or {})
        return repair_read_message(self, outcome, candidate, observed_record)

    def _clear_pending_repair(self) -> None:
        self.pending_repair_candidate = None
        self.pending_repair_calls = {}
        self.adapter.cancel_pending_repair()

    def _try_pending_repair_replay(self, message, state: LLMAgentState):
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
        if self.plan:
            issue = self.plan.before_write(calls)
            if issue:
                self.plan.paused = True
                self.plan.inflight = None
                self._clear_pending_repair()
                return None
        outcome = self.adapter.retry_pending_repair(envelope)
        self._append_outcome_audits(outcome)
        raw_data = {
            "provider_response": candidate.raw_data,
            "acg": list(outcome.audit_events),
        }
        if self.maintenance:
            self.maintenance.after_outcome(outcome)
            if outcome.decision == BLOCK:
                self.plan.paused = True
                self.plan.inflight = None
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
                from ..repair import questions
                if not questions(outcome.repair):
                    state.messages.extend(message.tool_messages if isinstance(message, MultiToolMessage) else [message])
                    return self._handoff_evidence_repair(outcome, candidate, state)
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
        if isinstance(message, UserMessage) and not message.is_tool_call():
            self.adapter.receive_context_answer(message.content, self._latest_visible_text(state))
        self._observe_tool(message, state)
        self.adapter.update_witness_state(
            state_cache=self.state_cache, witness_fields=self.global_witness_fields,
            evidence_ids=tuple(self.witness_evidence),
        )
        if self.maintenance:
            notice = self.maintenance.before_turn(message, state)
            if notice:
                self.plan.paused = True
                self.plan.inflight = None
                if self.adapter.pending is not None:
                    self.adapter._clear_pending()
                    self.pending_candidate = None
                    self.pending_calls = {}
                self._clear_pending_repair()
                notice = self.maintenance.format_customer_response(notice)
                reply = AssistantMessage.text(notice, raw_data=self.maintenance.pop_outbound_control())
                state.messages.extend(message.tool_messages if isinstance(message, MultiToolMessage) else [message])
                state.messages.append(reply)
                return reply, state
        confirmation = self._try_confirmation(message, state)
        if confirmation is not None:
            return confirmation
        if isinstance(message, UserMessage) and not message.is_tool_call():
            self.user_text_history.append(message.content)
            if self.plan:
                self.plan.paused = True
        repair_replay = self._try_pending_repair_replay(message, state)
        if repair_replay is not None:
            return repair_replay
        candidate = (self.plan.generate(message, state) if self.plan else
                     normalize_half_duplex_assistant_message(self._generate_next_message(message, state)))
        candidate = self._guard_model_confirmation(candidate, state)
        return self._mediate_candidate(candidate, state)

    def _handoff_evidence_repair(self, outcome, candidate, state):
        # Tool evidence is never supplied by the customer. Keep the blocked
        # candidate and plan; let the model identify the next read or clarify intent.
        from ..repair import questions
        from .tau_retail import _merge_generation_accounting
        if questions(outcome.repair):
            return None
        if getattr(self, '_evidence_handoff_active', False):
            reply = candidate.model_copy(update={'tool_calls': None, 'content':
                'I could not verify the information required to execute this operation. '
                'This operation has not been executed.'})
            state.messages.append(reply)
            return reply, state
        self._append_audit(dict(event='evidence_repair_model_handoff', authorization_granted=False,
                                reason=outcome.reason))
        if self.plan:
            self.plan.paused = True
            self.plan.inflight = None
        notice = SystemMessage(role='system', content=(
            'INTERNAL EVIDENCE REPAIR: No write was authorized or executed by this attempt. '
            'Declared automatic reads are exhausted or their parameters are unresolved. '
            'Inspect actual prior tool receipts and identify an appropriate read-only query. '
            'If the user must clarify the intended object, ask in ordinary language. '
            'Do not ask the customer to run tools or supply internal evidence atoms. '
            'Do not repeat an unchanged blocked write, copy this notice, or invent evidence. '
            'All writes still require fresh checks and a real confirmation. Repair details: '
            + json.dumps(outcome.repair, ensure_ascii=False)))
        self._evidence_handoff_active = True
        try:
            replacement = (self.plan.generate(notice, state) if self.plan else
                           normalize_half_duplex_assistant_message(self._generate_next_message(notice, state)))
            replacement = self._guard_model_confirmation(replacement, state)
            return self._mediate_candidate(_merge_generation_accounting(candidate, replacement), state)
        finally:
            self._evidence_handoff_active = False

    def _mediate_candidate(self, candidate, state):
        calls = candidate.tool_calls or []
        mutating = [call for call in calls if call.name in self.mutating_tool_names]
        if not mutating:
            state.messages.append(candidate)
            return candidate, state
        if self.maintenance:
            notice = self.maintenance.before_candidate(mutating, state=state)
            if notice:
                self.plan.paused = True
                notice = self.maintenance.format_customer_response(notice)
                reply = candidate.model_copy(update={"content": notice, "tool_calls": None,
                    "raw_data": self.maintenance.pop_outbound_control()})
                state.messages.append(reply)
                return reply, state
            repair = self.maintenance.prepare_candidate_message(candidate, state)
            if repair is not None:
                state.messages.append(repair)
                return repair, state
        if self.plan:
            issue = self.plan.before_write(mutating)
            if issue:
                reply = candidate.model_copy(update={"tool_calls": None, "content": issue})
                state.messages.append(reply)
                return reply, state
        native_calls = tuple(
            self._native_candidate(call, index) for index, call in enumerate(mutating)
        )
        outcome = self.adapter.handle_candidate(
            NativeCandidateEnvelope(_message_bytes(candidate), native_calls)
        )
        self._append_outcome_audits(outcome)
        if self.maintenance:
            self.maintenance.after_outcome(outcome)
            if outcome.decision == BLOCK:
                self.plan.paused = True
                self.plan.inflight = None
        if outcome.decision == ASK_CONFIRMATION:
            self._clear_pending_repair()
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
            if self.plan:
                self.plan.inflight = None
                self.plan.paused = True
            self.pending_repair_candidate = candidate
            self.pending_repair_calls = {str(call.id): call for call in mutating}
            replacement = self._repair_read_message(outcome, candidate)
            if replacement is None:
                handed = self._handoff_evidence_repair(outcome, candidate, state)
                if handed is not None:
                    return handed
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
            if outcome.reason == 'duplicate_repair_frontier_suppressed' and getattr(self, '_evidence_handoff_active', False):
                return self._handoff_evidence_repair(outcome, candidate, state)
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
                str(selected.arguments.get("reservation_id", "")),
            )
        elif outcome.decision == PASSTHROUGH:
            replacement = candidate
        else:
            raise RuntimeError(f"unexpected adapter outcome: {outcome.decision}")
        state.messages.append(replacement)
        return replacement, state


def create_tau_airline_agent(tools, domain_policy, **kwargs):
    db_path = os.environ.get("ACG_AIRLINE_DB_PATH")
    if not db_path:
        raise RuntimeError("ACG_AIRLINE_DB_PATH is required")
    audit_dir = os.environ.get("ACG_AUDIT_DIR")
    ablation = os.environ.get("ACG_ABLATION") or None
    task = kwargs.get("task")
    audit_path = None
    if audit_dir:
        audit_path = Path(audit_dir) / f"task_{getattr(task, 'id', 'unknown')}.jsonl"
    factory = None
    if os.environ.get("ACG_AIRLINE_UNIFIED") == "1":
        from unified_retail import create_maintenance as factory
    return TauAirlineACGAgent(
        maintenance_factory=factory,
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
        db_path=Path(db_path),
        audit_path=audit_path,
        ablation=ablation,
    )


__all__ = [
    "TauAirlineACGAgent",
    "create_tau_airline_agent",
    "normalize_half_duplex_assistant_message",
]
