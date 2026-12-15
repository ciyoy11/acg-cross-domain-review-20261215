"""Airline action plans. Only the native mediator may issue a write."""
import copy
import json
import re
import uuid

from jsonschema import Draft202012Validator
from tau2.environment.tool import Tool
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, MultiToolMessage

from ..dependency_planner import Obligation, ObligationOption, PersistentIncrementalDependencyPlanner, ReadCandidate, WorkCounters, _select_shared_read_full
from ..domains.airline_witnesses import project_airline_witnesses
from .tau_airline import normalize_half_duplex_assistant_message
from .tau_retail import _merge_generation_accounting


def analyze_actions(actions: list[dict]) -> dict:
    """For multiple related changes, submit known actions before writing; later update them by action_id.

    Args:
        actions: Entries contain tool, known_args and optional action_id from a prior
            response. Supply action_id to update a plan entry, or action_id and cancel=true
            to cancel it. paused=true defers without cancellation; paused=false resumes.
            priority is a nonnegative integer; lower values go first among safe ready actions.
            Unmentioned actions remain pending. Omit unknown arguments.
            Use only user-requested changes.
            One approval covers exactly one displayed change.
    """
    raise RuntimeError("Local analysis only")


class AirlinePlanTool(Tool):
    @property
    def openai_schema(self):
        schema=super().openai_schema
        schema["function"]["parameters"]={"type":"object","required":["actions"],
            "additionalProperties":False,"properties":{"actions":{"type":"array","minItems":1,"maxItems":32,
                "items":{"type":"object","additionalProperties":False,"properties":{
                    "tool":{"type":"string","description":"Native write tool; required except cancellation"},
                    "known_args":{"type":"object","description":"Known native parameters only; omit unknowns"},
                    "action_id":{"type":"string","description":"Existing ID when updating or cancelling"},
                    "cancel":{"type":"boolean","description":"True cancels this action_id only"},
                    "paused":{"type":"boolean","description":"Temporarily defer/resume this action; it remains in the graph"},
                    "priority":{"type":"integer","minimum":0,"description":"Lower executes first among policy-ready unconstrained actions; does not override dependencies"}}}}}}
        return schema


def native(name, args):
    return ToolCall(id="air_" + uuid.uuid4().hex, name=name,
                    arguments=copy.deepcopy(args), requestor="assistant")


class AirlinePlan:
    def __init__(self, agent):
        self.agent = agent
        self.schemas = {t.name: t.openai_schema["function"]["parameters"] for t in agent.tools}
        self.pending = {}
        self.seen = set()
        self.changed = {}
        self.paused = True
        self.planner = None
        self.specs = {}
        self.inflight = None
        self.completed = []
        self.suspended = set()
        self.priorities = {}

    @staticmethod
    def missing_args(args, schema):
        return sorted(k for k in schema.get("required", [])
                      if k not in args or args[k] is None or args[k] == "")

    def match(self, call):
        return [oid for oid, old in self.pending.items() if old.name == call.name
                and all(k not in call.arguments or v == call.arguments[k]
                        for k,v in old.arguments.items() if v is not None and v != "")]

    def before_write(self, calls):
        if not self.pending:
            return None
        if len(calls) != 1:
            return "Submit related changes through analyze_actions; execute one approved action at a time."
        call = calls[0]
        matches = self.match(call)
        if len(matches) > 1:
            return "Several pending actions match. Use analyze_actions with the action_id to identify the update."
        # Inspect a staged candidate. A rejected call is not a plan edit.
        original = self.pending
        self.pending = dict(original)
        if matches:
            oid = matches[0]
            self.pending[oid] = call.model_copy(update={"id":oid})
        else:
            self.pending[call.id] = call
            oid = call.id
        accepted = False
        try:
            if oid in self.suspended:
                return "This action is paused. Resume its action_id explicitly before proposing execution."
            _, advice = self.next_action(inspect_only=True)
            if oid not in advice.get("first", []):
                return "Resolve the pending order constraints first: " + json.dumps(advice)
            if self.missing_args(call.arguments, self.schemas[call.name]):
                return "Supply the missing native parameters before requesting execution."
            accepted = True
            return None
        finally:
            if not accepted:
                self.pending = original
                # Rebuild against current real observations next time; never
                # restore a cache that predates reads or a specification update.
                self.planner = None
                self.inflight = None
                self.paused = True

    def user_supplied(self, uid):
        return bool(uid) and any(re.search(r"(?<![\w-])" + re.escape(uid) + r"(?![\w-])", text)
                                 for text in self.agent.user_text_history)

    def summary(self, call):
        count = len(self.pending)
        if count < 2:
            return ""
        rows = [f"{a.name} ({a.arguments.get('reservation_id') or a.arguments.get('user_id') or 'target unresolved'})"
                for a in self.pending.values()]
        return (f"This is step {len(self.completed)+1} of {len(self.completed)+count} proposed changes. "
                "Remaining changes: " + "; ".join(rows) +
                ". Send CONFIRM alone to authorize only the exact change shown below. "
                "The remaining changes will be presented separately.")

    @staticmethod
    def valid_receipt(call, value):
        from tau2.domains.airline.data_model import Reservation, User
        if call.name == "get_user_details":
            model = User
        elif call.name in {"get_reservation_details", "cancel_reservation", "book_reservation",
                           "update_reservation_baggages", "update_reservation_flights",
                           "update_reservation_passengers"}:
            model = Reservation
        elif call.name == "send_certificate":
            return (isinstance(value, str) and value.startswith("Certificate ") and
                    value.endswith(f" added to user {call.arguments.get('user_id')} with amount {call.arguments.get('amount')}."))
        else:
            return True
        try:
            model.model_validate(value)
        except ValueError:
            return False
        return all(value.get(k) == call.arguments[k]
                   for k in ("reservation_id", "user_id") if k in call.arguments)

    def observe(self, call, value, error):
        if self.inflight == call.id:
            self.inflight = None
        if error:
            if call.name in self.agent.mutating_tool_names:
                for key in ("reservation_id","user_id"):
                    self.seen.discard((key, call.arguments.get(key)))
            self.paused = True
            self.agent._append_audit(dict(event="airline_outcome_unconfirmed", call_id=call.id))
            return
        if call.name in {"get_reservation_details", "get_user_details"}:
            key = "reservation_id" if call.name == "get_reservation_details" else "user_id"
            self.seen.add((key, value[key]))
        if call.name in self.agent.mutating_tool_names:
            for oid, action in list(self.pending.items()):
                if (action.name, action.arguments) == (call.name, call.arguments):
                    self.completed.append(oid)
                    del self.pending[oid]
                    break

    def submit(self, rows, state):
        if not isinstance(rows, list) or not 1 <= len(rows) <= 32:
            raise ValueError("Expected 1 to 32 actions")
        staged = {json.dumps([c.name,c.arguments],sort_keys=True): c for c in self.pending.values()}
        suspended = set(self.suspended)
        priorities = dict(self.priorities)
        existing = {json.dumps([c.name, c.arguments], sort_keys=True): c for c in self.pending.values()}
        for row in rows:
            if not isinstance(row, dict) or row.keys() - {"tool","known_args","action_id","cancel","paused","priority"}:
                raise ValueError("Expected tool, known_args and optional action_id or cancel")
            oid = row.get("action_id")
            if oid is not None and oid not in self.pending:
                raise ValueError("Unknown action_id")
            if "paused" in row and not isinstance(row["paused"], bool):
                raise ValueError("paused must be boolean")
            if "priority" in row and (type(row["priority"]) is not int or row["priority"] < 0):
                raise ValueError("priority must be a nonnegative integer")
            if row.get("cancel") is True:
                if oid is None:
                    raise ValueError("Cancellation requires action_id")
                staged = {k:c for k,c in staged.items() if c.id != oid}
                suspended.discard(oid)
                priorities.pop(oid, None)
                continue
            if oid and not ({"tool", "known_args"} & row.keys()):
                if "paused" in row:
                    suspended.add(oid) if row["paused"] else suspended.discard(oid)
                if "priority" in row:
                    priorities[oid] = row["priority"]
                continue
            if not {"tool","known_args"} <= row.keys():
                raise ValueError("Expected tool and known_args")
            name, args = row["tool"], row["known_args"]
            args = {k:v for k,v in args.items() if v is not None and v != ""} if isinstance(args,dict) else args
            if not isinstance(name, str) or name not in self.agent.mutating_tool_names or not isinstance(args, dict):
                raise ValueError("Expected native write and argument object")
            schema = self.schemas[name]
            if args.keys() - schema["properties"].keys():
                raise ValueError("Unknown argument")
            for err in Draft202012Validator(schema).iter_errors(args):
                if err.validator != "required" or err.path:
                    raise ValueError(err.message)
            key = json.dumps([name, args], sort_keys=True)
            candidate = native(name,args)
            matches = self.match(candidate)
            if oid is None and len(matches)==1:
                oid = matches[0]
            if oid:
                staged = {k:c for k,c in staged.items() if c.id != oid}
                candidate = candidate.model_copy(update={"id":oid})
            candidate = staged.setdefault(key, existing.get(key) or candidate)
            if "paused" in row:
                suspended.add(candidate.id) if row["paused"] else suspended.discard(candidate.id)
            if "priority" in row:
                priorities[candidate.id] = row["priority"]
        notice = self.agent.maintenance.before_candidate(list(staged.values()), state=state)
        if notice:
            self.paused = True
            return None, {"blocked": notice}
        self.inflight = None
        self.pending = {c.id: c for c in staged.values()}
        self.suspended = suspended & self.pending.keys()
        self.priorities = {k:v for k,v in priorities.items() if k in self.pending}
        self.paused = False
        self.agent._append_audit(dict(event="oneshot_submission_accepted", count=len(self.pending)))
        return self.next_action()

    def project(self, opt, db):
        spec = opt.effect_spec
        if spec.get("native_tool_binding"):
            from .generated_projection import project_generated
            return project_generated(self.agent, opt, db, self.agent.state_cache)
        ctx = self.agent._context_for(opt.tool_name, opt.known_arguments, spec)
        return {**ctx, **project_airline_witnesses(
            db=db, required_witnesses=spec["execution_metadata"].get("required_witnesses", []),
            arguments=opt.known_arguments, context_commitments=ctx,
            committed_receipts=self.agent.committed_receipts).fields}

    def next_action(self, inspect_only=False):
        agent = self.agent
        if not self.pending or (not inspect_only and (self.paused or self.inflight)):
            return None, {}
        if not inspect_only and not agent.presented_user_id and any("reservation_id" in c.arguments for c in self.pending.values()):
            explicit = {c.arguments["user_id"] for c in self.pending.values() if c.arguments.get("user_id")}
            if len(explicit)==1 and self.user_supplied(next(iter(explicit))) and "get_user_details" in self.schemas:
                call = native("get_user_details", {"user_id":next(iter(explicit))})
                self.inflight = call.id
                agent._append_audit(dict(event="oneshot_shared_read", tool=call.name,batch_size=1))
                return call, {"reading":call.name}
            self.paused = True
            return None, {"missing": "Obtain the user ID from the customer and look up the user first."}
        reads = {}
        for key, read in (("reservation_id", "get_reservation_details"), ("user_id", "get_user_details")):
            for c in self.pending.values():
                target = c.arguments.get(key)
                if target and (key,target) not in self.seen and read in self.schemas:
                    if key=="user_id" and not self.user_supplied(target):
                        continue
                    reads[(key,target)] = native(read,{key:target})
        if reads and not inspect_only:
            # One unique native read provides the same observation to every consumer.
            candidates = [ReadCandidate(str(i),call.name,call.arguments,(str(i),))
                          for i,call in enumerate(reads.values())]
            choice, _ = _select_shared_read_full(set(str(i) for i in range(len(reads))), candidates, WorkCounters())
            call = list(reads.values())[int(choice.read_id)]
            self.inflight = call.id
            agent._append_audit(dict(event="oneshot_shared_read",tool=call.name,batch_size=1))
            return call, {"reading":call.name}
        specs, nodes, missing = {}, [], {}
        for oid, c in self.pending.items():
            entry = agent.tool_manifest.manifest["tools"][c.name]
            spec = specs[c.name] = agent._load_spec(entry, None)
            recovery = agent.recovery_manifest["tools"].get(c.name, {})
            args = c.arguments
            missing[oid] = self.missing_args(args,self.schemas[c.name])
            rid = args.get("reservation_id")
            context = agent._context_for(c.name,args,spec)
            version = [context, sorted(pair for pair in agent.committed_receipts if pair[1]==rid)]
            if spec.get("native_tool_binding"):
                projection = agent.maintenance.project(c.name,args)
                version.extend([projection.evidence_ids,projection.fields])
            opt = ObligationOption(oid, c.name, entry["effect_schema"], spec, args, tuple(missing[oid]),
                                   recovery.get("predicted_transition"),
                                   scope_collection="reservations" if rid else None, scope_key=rid,
                                   extra_read_entities=(("users",agent.presented_user_id),) if agent.presented_user_id else (),
                                   evidence_revision=json.dumps(version,sort_keys=True,default=str))
            nodes.append(Obligation(oid, (opt,)))
        if (self.planner is None or any(self.specs.get(k)!=v for k,v in specs.items())
                or self.recovery != agent.recovery_manifest
                or any(k not in agent.state_cache.get(c,{}) for c,rows in self.planner.state_cache.items() for k in rows)):
            self.specs = copy.deepcopy(specs)
            self.recovery = copy.deepcopy(agent.recovery_manifest)
            self.planner = PersistentIncrementalDependencyPlanner(self.recovery, self.project, specs)
            report = self.planner.set_state(agent.state_cache, nodes)
        else:
            patches = {key:value for key,value in self.changed.items()
                       if self.planner.state_cache.get(key[0],{}).get(key[1]) != value}
            report = self.planner.apply_update(state_patches=patches,
                upsert_obligations=[n for n in nodes if self.planner.obligations.get(n.obligation_id) != n],
                remove_obligation_ids=list(self.planner.obligations.keys() - self.pending.keys()))
        self.changed.clear()
        advice = dict(actions={k: v.name for k,v in self.pending.items()}, missing=missing,
                      first=report.ordering_unblocked_frontier, wait=report.uncertainty_holds,
                      cycles=report.cyclic_sccs, precedence=report.hard_precedence_edges,
                      paused=sorted(self.suspended), priorities=dict(self.priorities))
        agent._append_audit(dict(event="oneshot_analysis", **advice))
        if inspect_only:
            return None, advice
        # The ordering frontier is not a policy-ready frontier. Keep blocked
        # actions registered; never submit a known-refuted action just because
        # its arguments are complete. Prefer ready writes, then evidence repair.
        frontier = sorted(report.ordering_unblocked_frontier,
                          key=lambda oid: (self.priorities.get(oid, 100), list(self.pending).index(oid)))
        probes = self.planner._probes
        for phase in ("satisfied", "unknown"):
            for oid in frontier:
                states = probes[oid].policy_states.values()
                if oid in self.suspended or "refuted" in states:
                    continue
                if ("unknown" in states) != (phase == "unknown"):
                    continue
                if not missing[oid]:
                    previous = self.pending[oid]
                    c = native(previous.name, previous.arguments)
                    self.inflight = c.id
                    agent._append_audit(dict(event="oneshot_auto_advanced_action", tool=c.name,
                                             authorization_granted=False))
                    return c, advice
        self.paused = True
        return None, advice

    def generate(self, message, state):
        resumed = self.agent.maintenance.take_resumable_candidate(message, state)
        if resumed is not None:
            state.messages.extend(message.tool_messages if isinstance(message, MultiToolMessage) else [message])
            return resumed
        auto, advice = self.next_action()
        if auto:
            state.messages.extend(message.tool_messages if isinstance(message, MultiToolMessage) else [message])
            return AssistantMessage.text(None, tool_calls=[auto])
        if advice and isinstance(message, ToolMessage):
            # Preserve the actual tool receipt in the transcript.
            message = message.model_copy(update={"content": (message.content or "") +
                "\nPlanning status: " + json.dumps(advice)})
        total = None
        for _ in range(4):
            reply = normalize_half_duplex_assistant_message(self.agent._generate_next_message(message, state))
            total = _merge_generation_accounting(total, reply) if total else reply
            calls = reply.tool_calls or []
            if not any(c.name == "analyze_actions" for c in calls):
                return total
            state.messages.append(reply)
            self.paused = True
            try:
                if len(calls) != 1:
                    raise ValueError("Call analyze_actions alone")
                auto, advice = self.submit(calls[0].arguments.get("actions"), state)
            except ValueError as exc:
                self.paused = True
                auto, advice = None, {"error": str(exc)}
            for c in calls:
                state.messages.append(ToolMessage(id=c.id, role="tool", requestor="assistant",
                    content=json.dumps(advice), error="error" in advice))
            if auto:
                return total.model_copy(update={"tool_calls": [auto], "content": None})
            message = state.messages.pop()
        state.messages.append(message)
        return total.model_copy(update={"tool_calls": None, "content": "The submitted plan still needs correction. " + json.dumps(advice)})
