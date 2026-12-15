"""Outcome-blind, actual-adapter counterfactual census. No model/network calls.

Validate full replay against the selected trajectory. Every arm stops before
feeding a frozen answer to a changed visible output or model-input history.
Internal differences alone do not select a task for an online efficacy trial.
"""
from __future__ import annotations
import copy
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def no_network(*args, **kwargs):
    raise RuntimeError("network forbidden during outcome-blind CPU replay")


class Divergence(Exception):
    pass


def replay(sim, domain, db, mode=None, comparator=None):
    from tau2.agent.llm_agent import LLMAgentState
    from tau2.data_model.message import AssistantMessage, UserMessage, ToolMessage, MultiToolMessage, ToolCall
    from acg.core import AuthorizationClosureEngine
    from acg.manifest import ManifestCompiler
    from acg.integrations.tau_airline import TauAirlineACGAgent
    from acg.integrations.tau_retail import TauRetailACGAgent

    cls = TauAirlineACGAgent if domain == "airline" else TauRetailACGAgent
    agent = object.__new__(cls)
    agent.db_path, agent.audit_path, agent.ablation = db, None, mode
    spec = ROOT / "specs" / domain
    agent.tool_manifest = ManifestCompiler.from_json(spec / "tools.json")
    agent.recovery_manifest = json.loads((spec / "recovery.json").read_text())
    agent.mutating_tool_names = {n for n, e in agent.tool_manifest.manifest["tools"].items() if e["kind"] == "effect"}
    agent._reset_runtime()
    events, prepares, trace = [], [], []
    agent._append_audit = lambda row: events.append(copy.deepcopy(dict(row)))
    original_prepare = AuthorizationClosureEngine.prepare

    def capture(engine, request):
        result = original_prepare(engine, request)
        prepares.append({"decision": result.decision, "reason": result.reason,
                         "repair_atoms": list(result.repair_atoms)})
        return result

    def visible(message):
        return {"content": message.content or "", "tool_calls": [c.model_dump(mode="json") for c in (message.tool_calls or [])]}

    def response(source):
        raw = source.get("raw_data") or {}
        if not raw.get("acg"):
            return AssistantMessage.model_validate(source)
        provider = raw.get("provider_response") or raw
        while isinstance(provider.get("provider_response"), dict):
            provider = provider["provider_response"]
        choices = provider.get("choices") or []
        if not choices:
            raise ValueError("original model response not retained")
        body = choices[0]["message"]
        calls = []
        for call in body.get("tool_calls") or []:
            fn = call["function"]; values = fn["arguments"]
            calls.append(ToolCall(id=call["id"], name=fn["name"],
                                  arguments=json.loads(values) if isinstance(values, str) else values,
                                  requestor="assistant"))
        return AssistantMessage(role="assistant", content=body.get("content"), tool_calls=calls or None,
                                raw_data=copy.deepcopy(provider), usage=source.get("usage"), cost=source.get("cost"),
                                generation_time_seconds=source.get("generation_time_seconds"))

    messages = sim["messages"]
    state = LLMAgentState(system_messages=[], messages=[])
    start = 0
    if messages and messages[0]["role"] == "assistant" and not messages[0].get("raw_data"):
        state.messages.append(AssistantMessage.model_validate(messages[0])); start = 1
    pending, mismatch = [], None
    compare = {r["message_index"]: r for r in comparator["trace"]} if comparator else {}
    structural = {k: False for k in ("version", "dependency", "group", "value_authority", "local_repair")}
    previous_prepares = 0
    AuthorizationClosureEngine.prepare = capture
    try:
        for index in range(start, len(messages)):
            source = messages[index]
            if source["role"] != "assistant":
                pending.append(source); continue
            model_inputs = []
            generated = []

            def fake_generate(message, st):
                generated.append(True)
                st.messages.extend(message.tool_messages) if isinstance(message, MultiToolMessage) else st.messages.append(message)
                view = [m.model_dump(mode="json", exclude={"raw_data", "usage", "cost", "timestamp", "generation_time_seconds"}) for m in st.messages]
                model_inputs.append(digest(view))
                if comparator and model_inputs != compare[index]["model_inputs"]:
                    raise Divergence("model_input_or_generation_timing_changed")
                return response(source)

            agent._generate_next_message = fake_generate
            try:
                if len(pending) == 1:
                    cls_in = ToolMessage if pending[0]["role"] == "tool" else UserMessage
                    incoming = cls_in.model_validate(pending[0])
                elif pending and all(m["role"] == "tool" for m in pending):
                    incoming = MultiToolMessage(role="tool", tool_messages=[ToolMessage.model_validate(m) for m in pending])
                else:
                    raise ValueError("unsupported incoming sequence")
                actual, state = agent.generate_next_message(incoming, state)
                val = visible(actual)
                row = {"message_index": index, "visible_sha256": digest(val), "model_inputs": model_inputs,
                       "model_generation_used": bool(generated), "prepare_trace_sha256": digest(prepares[previous_prepares:])}
                previous_prepares = len(prepares)
                trace.append(row)
                expected = visible(AssistantMessage.model_validate(source))
                engine = agent.adapter.session.engine
                structural["version"] |= bool(engine.atom_versions)
                structural["dependency"] |= any(b.parents for b in engine.bindings.values())
                structural["group"] |= bool(engine.groups)
                structural["value_authority"] |= any(b.authority_mode == "confirm" for b in engine.bindings.values())
                structural["local_repair"] |= any(p["repair_atoms"] for p in prepares)
                if val != expected:
                    mismatch = {"message_index": index, "reason": "visible_output_changed", "old": expected, "new": val}
                    break
                if comparator and (model_inputs != compare[index]["model_inputs"] or bool(generated) != compare[index]["model_generation_used"]):
                    mismatch = {"message_index": index, "reason": "model_generation_timing_changed"}; break
                pending = []
            except Divergence as exc:
                mismatch = {"message_index": index, "reason": str(exc)}; break
            except Exception as exc:
                mismatch = {"message_index": index, "reason": "replay_exception", "error_type": type(exc).__name__, "error": str(exc)[:300]}; break
    finally:
        AuthorizationClosureEngine.prepare = original_prepare
    engine = agent.adapter.session.engine
    internal = bool(comparator and any(r["prepare_trace_sha256"] != compare[r["message_index"]]["prepare_trace_sha256"] for r in trace))
    return {"task_id": str(sim["task_id"]), "mode": mode or "full", "first_difference": mismatch,
            "visible_equivalent": mismatch is None, "internal_prepare_difference": internal,
            "structural": structural, "trace": trace,
            "event_reasons": dict(Counter(e.get("reason", "unknown") for e in events)),
            "source_revisions": sum(e.get("event_type") == "revision" for e in engine.event_log),
            "changed_source_events": [e for e in engine.event_log if e.get("event_type") in {"revision", "revoke"}],
            "dependency_nodes": sum(bool(b.parents) for b in engine.bindings.values()),
            "confirm_nodes": sum(b.authority_mode == "confirm" for b in engine.bindings.values())}


def audit_one(sim, domain, db, arms):
    socket.socket.connect = no_network
    socket.create_connection = no_network
    full = replay(sim, domain, db)
    variants = {}
    if full["visible_equivalent"]:
        for axis, arm in arms.items():
            variants[axis] = replay(sim, domain, db, arm["mode"], full)
    return {"task_id": str(sim["task_id"]), "full": full, "arms": variants}
