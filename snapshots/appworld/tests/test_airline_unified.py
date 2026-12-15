import os
from pathlib import Path
from unittest.mock import Mock
import json

import pytest
pytest.importorskip("tau2")
from tau2.domains.airline.environment import get_environment
from tau2.data_model.message import AssistantMessage, UserMessage, ToolMessage
from acg.integrations.tau_airline import TauAirlineACGAgent
from acg.integrations.airline_plan import native


@pytest.mark.parametrize("outcome", ["error", "wrong_id", "success", "maintenance_pause", "edit"])
def test_airline_unified_real_tools(monkeypatch, outcome):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"experiments/lambda_pilot"))
    import unified_retail
    from tau2.utils.utils import DATA_DIR
    path = DATA_DIR/"tau2/domains/airline/db.json"
    if not path.exists():
        pytest.skip("Airline data unavailable")
    env = get_environment()
    deny = Mock(side_effect=AssertionError("No network"))
    monkeypatch.setattr(unified_retail, "_recorded_clients", lambda a: (deny, deny))
    agent = TauAirlineACGAgent(env.get_tools(), env.get_policy(), "fake", {}, path, None,
                              maintenance_factory=unified_retail.create_maintenance)
    state = agent.get_init_state()
    assert len(agent.maintenance.lifecycles) == 6
    extension = agent.maintenance.extensions
    with pytest.raises(ValueError, match="presented_user_id"):
        extension._check_candidate_state("cancel_reservation",
            {"witnesses":{"uid":{"context":"authenticated_user_id"}}})
    assert "authenticated_user_id" not in extension._revision("cancel_reservation").construction_prompt
    assert agent.adapter.session.engine.incremental_derivation
    for name, life in agent.maintenance.lifecycles.items():
        assert life.structural_check(life.spec)["accepted"], (name, life.structural_check(life.spec))
        monkeypatch.setattr(life, "check", lambda *args: {"accepted": True})
    rid, record = next(iter(json.loads(agent.db_path.read_text())["reservations"].items()))
    agent.presented_user_id = record["user_id"]
    agent.user_text_history.append(record["user_id"])
    rows = [{"tool": name, "known_args": {"reservation_id": rid}}
            for name in ("update_reservation_baggages", "update_reservation_passengers")]
    proposal = AssistantMessage.text(None, tool_calls=[native("analyze_actions", {"actions": rows})])
    def respond(m,s):
        s.messages.append(m)
        return proposal
    monkeypatch.setattr(agent, "_generate_next_message", respond)
    first, state = agent.generate_next_message(UserMessage(role="user", content="Update my booking"),state)
    assert len(first.tool_calls) == 1
    read = first.tool_calls[0]
    assert read.name == "get_reservation_details"
    receipt = ToolMessage(id=read.id, role="tool", requestor="assistant", content=json.dumps(record), error=False)
    agent._observe_tool(receipt,state)
    action, advice = agent.plan.next_action()
    assert not action and len(advice["missing"]) == 2
    assert all(advice["missing"].values())
    assert agent.adapter.pending is None
    agent.plan.inflight = read.id
    agent.plan.observe(read,None,True)
    assert agent.plan.inflight is None and agent.plan.paused
    import copy
    passengers = copy.deepcopy(record["passengers"])
    passengers[0]["first_name"] = "Changed"
    proposal = AssistantMessage.text(None,tool_calls=[native("analyze_actions", {"actions":[
        {"tool":"update_reservation_passengers","known_args":{"reservation_id":rid,"passengers":passengers}},
        *[{"action_id":k,"cancel":True} for k,c in agent.plan.pending.items()
          if c.name=="update_reservation_baggages"]
    ]})])
    form,state = agent.generate_next_message(UserMessage(role="user",content="Please correct the name"),state)
    assert not form.tool_calls and agent.adapter.pending is not None, form.content
    if outcome in {"maintenance_pause", "edit"}:
        if outcome == "maintenance_pause":
            monkeypatch.setattr(agent.maintenance, "before_turn", lambda *a: "Review pending")
            text = "CONFIRM"
        else:
            proposal = AssistantMessage.text("Please give me the revised passenger name.")
            text = "Wait, I need to change the name again"
        paused, state = agent.generate_next_message(UserMessage(role="user", content=text), state)
        assert not paused.tool_calls and not agent.executed_by_call_id
        assert agent.plan.paused and not agent.plan.inflight
        assert not agent.adapter.pending and not agent.pending_calls and not agent.pending_candidate
        assert not agent.committed_receipts
        return
    replay,state = agent.generate_next_message(UserMessage(role="user",content="CONFIRM"),state)
    assert [c.name for c in replay.tool_calls] == ["update_reservation_passengers"]
    assert replay.tool_calls[0].arguments["passengers"] == passengers
    result = dict(record, passengers=passengers)
    if outcome == "wrong_id":
        result["reservation_id"] = "WRONG"
    receipt = ToolMessage(id=replay.tool_calls[0].id, role="tool", requestor="assistant",
                          content=json.dumps(result),error=outcome=="error")
    agent._observe_tool(receipt,state)
    assert not agent.executed_by_call_id and not agent.plan.inflight
    if outcome == "success":
        assert not agent.plan.pending and agent.committed_receipts
    else:
        assert receipt.error and agent.plan.paused and agent.plan.pending
        assert "WRONG" not in agent.state_cache["reservations"]
        assert not agent.committed_receipts
    deny.assert_not_called()


def test_missing_airline_rule_installed_and_reprojected(monkeypatch,tmp_path):
    import copy
    from tau2.utils.utils import DATA_DIR
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"experiments/lambda_pilot"))
    import unified_retail
    from domain_lambda import bundle_entries
    from acg.dependency_planner import ObligationOption
    tool="cancel_reservation"
    cfg=tmp_path/"missing.json"
    cfg.write_text(json.dumps(dict(mode="original_acg",uncovered_tools=[tool])))
    monkeypatch.setenv("ACG_AUTONOMOUS_LAMBDA_CONFIG",str(cfg))
    def proposer(messages):
        if len(messages)==2:
            return dict(queries=[dict(tool=t,target="*") for t in ("sources","upstream","downstream")])
        fields={"reservation_id":{"atom":"reservation_id"},"owner":{"atom":"owner"}}
        bundle=dict(tool_name=tool,witnesses={
            "owner":dict(tool="get_reservation_details",arguments={"reservation_id":{"argument":"reservation_id"}},
                         value_path="$.user_id"),
            "provided":{"context":"presented_user_id"}},task_inputs={},
            spec=dict(authorization_scope=dict(namespace="reservation",arguments=["reservation_id"]),
                execution_metadata=dict(required_witnesses=["owner","provided"],context_commitments=[]),
                derivations=[dict(id="disclose",output="change",authority="confirm",expression=dict(op="record",fields=fields))],
                effects=dict(cancel=dict(argument_bindings={"reservation_id":"reservation_id"},
                    budget=1,proof_atoms=["change"],policies=[dict(id="owner_check",expression=dict(op="eq",
                        args=[dict(atom="owner"),dict(atom="provided")]))]))))
        refs=["policy","tool:"+tool,"tool:get_reservation_details"]
        return dict(proposal=dict(diagnosis="extend",bundle=bundle,source_links={k:refs for k in bundle_entries(bundle)},evidence=refs))
    def reviewer(messages):
        return dict(accepted=True,findings=[],covered_sources=list(json.loads(messages[1]["content"])["sources"]))
    monkeypatch.setattr(unified_retail,"_recorded_clients",lambda a:(proposer,reviewer))
    env=get_environment()
    agent=TauAirlineACGAgent(env.get_tools(),env.get_policy(),"fake",{},DATA_DIR/"tau2/domains/airline/db.json",
                              None,maintenance_factory=unified_retail.create_maintenance)
    state=agent.get_init_state()
    rid,record=next(iter(json.loads(agent.db_path.read_text())["reservations"].items()))
    agent.presented_user_id=record["user_id"]
    args={"reservation_id":rid}
    agent.maintenance.observe_tool(native("get_reservation_details",args),record,"real-read")
    assert tool not in agent.tool_manifest.manifest["tools"]
    assert agent.maintenance.before_candidate([native(tool,args)],state) is None
    entry=agent.tool_manifest.manifest["tools"][tool]
    assert entry["state_patches"]==agent.native_state_patch_contracts[tool]
    opt=ObligationOption("A",tool,"cancel",agent._load_spec(entry,None),args)
    agent.state_cache["reservations"][rid]=copy.deepcopy(record)
    db=copy.deepcopy(agent.state_cache)
    db["reservations"][rid]["user_id"]="different"
    assert agent.plan.project(opt,db)["owner"]=="different"
    assert agent.plan.project(opt,agent.state_cache)["owner"]==record["user_id"]
    assert agent.adapter.pending is None and not agent.executed_by_call_id


def test_two_airline_actions_continue_through_two_exact_approvals(monkeypatch):
    import copy
    from tau2.utils.utils import DATA_DIR
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"experiments/lambda_pilot"))
    import unified_retail
    env=get_environment()
    deny=Mock(side_effect=AssertionError("Unexpected model call"))
    monkeypatch.setattr(unified_retail,"_recorded_clients",lambda a:(deny,deny))
    agent=TauAirlineACGAgent(env.get_tools(),env.get_policy(),"fake",{},DATA_DIR/"tau2/domains/airline/db.json",
                              None,maintenance_factory=unified_retail.create_maintenance)
    state=agent.get_init_state()
    for life in agent.maintenance.lifecycles.values():
        monkeypatch.setattr(life,"check",lambda *a: {"accepted":True})
    by_user={}
    for rid,r in json.loads(agent.db_path.read_text())["reservations"].items():
        if r.get("status")!="cancelled" and r["passengers"]:
            by_user.setdefault(r["user_id"],[]).append(rid)
    uid,ids=next((k,v[:2]) for k,v in by_user.items() if len(v)>=2)
    rows=[]
    for rid in ids:
        ps=copy.deepcopy(json.loads(agent.db_path.read_text())["reservations"][rid]["passengers"])
        ps[0]["first_name"]="Revised"
        rows.append(dict(tool="update_reservation_passengers",known_args=dict(reservation_id=rid,passengers=ps)))
    agent.presented_user_id=uid
    agent.user_text_history.append(uid)
    def propose(m,s):
        s.messages.append(m)
        return AssistantMessage.text(None,tool_calls=[native("analyze_actions",{"actions":rows})])
    monkeypatch.setattr(agent,"_generate_next_message",propose)
    msg,state=agent.generate_next_message(UserMessage(role="user",content="Fix both names"),state)
    monkeypatch.setattr(agent,"_generate_next_message",deny)
    for _ in ids:
        call,=msg.tool_calls
        assert call.name=="get_reservation_details"
        response=env.get_response(call)
        assert not response.error
        msg,state=agent.generate_next_message(response,state)
    for i in range(2):
        assert agent.adapter.pending and not msg.tool_calls
        replay,state=agent.generate_next_message(UserMessage(role="user",content="CONFIRM"),state)
        call,=replay.tool_calls
        assert call.name=="update_reservation_passengers"
        response=env.get_response(call)
        assert not response.error
        if i==0:
            msg,state=agent.generate_next_message(response,state)
        else:
            agent._observe_tool(response,state)
    assert not agent.plan.pending and not agent.plan.inflight
    assert {rid for _,rid in agent.committed_receipts}==set(ids)
    deny.assert_not_called()


def test_observed_state_only_and_flight_receipts(monkeypatch):
    from tau2.utils.utils import DATA_DIR
    env=get_environment()
    db=DATA_DIR/"tau2/domains/airline/db.json"
    agent=TauAirlineACGAgent(env.get_tools(),env.get_policy(),"fake",{},db,None)
    state=agent.get_init_state()
    assert agent.state_cache==dict(users={},reservations={},flights={})
    def receive(call,result):
        state.messages.append(AssistantMessage.text(None,tool_calls=[call]))
        agent._observe_tool(ToolMessage(id=call.id,role="tool",requestor="assistant",
                                      content=json.dumps(result),error=False),state)
    row=dict(flight_number="F1",date="2024-05-16",origin="JFK",destination="LAX",
             status="available",prices={"economy":100},available_seats={"economy":2})
    receive(native("search_direct_flight",dict(origin="JFK",destination="LAX",date="2024-05-16")),[row])
    assert set(agent.state_cache["flights"])=={"F1"}
    assert agent.state_cache["flights"]["F1"]["dates"]["2024-05-16"]["prices"]=={"economy":100}
    receive(native("get_flight_status",dict(flight_number="F1",date="2024-05-16")),"cancelled")
    assert agent.state_cache["flights"]["F1"]["dates"]["2024-05-16"]["status"]=="cancelled"
    assert not agent.state_cache["users"] and not agent.state_cache["reservations"]


def test_write_invalidates_old_and_new_inventory(monkeypatch):
    from tau2.utils.utils import DATA_DIR
    env=get_environment()
    agent=TauAirlineACGAgent(env.get_tools(),env.get_policy(),"fake",{},
                            DATA_DIR/"tau2/domains/airline/db.json",None)
    agent.get_init_state()
    agent.state_cache["users"]={"u":{},"other":{}}
    segment=lambda n:dict(flight_number=n,date="2024-05-16")
    agent.state_cache["reservations"]["r"]=dict(user_id="u",flights=[segment("old")])
    agent.state_cache["flights"]={n:dict(dates={"2024-05-16":dict(available_seats=3)}) for n in ("old","new","other")}
    agent._invalidate_write_observations(native("update_reservation_flights",dict(reservation_id="r",flights=[segment("new")])),success=True)
    assert "u" not in agent.state_cache["users"] and "other" in agent.state_cache["users"]
    assert not agent.state_cache["flights"].get("old",{}).get("dates")
    assert not agent.state_cache["flights"].get("new",{}).get("dates")
    assert agent.state_cache["flights"]["other"]["dates"]


def test_unobserved_or_status_only_is_missing_not_false():
    from acg.domains.airline_witnesses import project_airline_witnesses
    cache=dict(users={},reservations={},flights={"F1":{"dates":{"2024-05-16":{"status":"available"}}}})
    projected=project_airline_witnesses(db=cache,required_witnesses=["users","reservations","resolved_candidate_flights"],
        arguments=dict(user_id="u",reservation_id="r",flights=[dict(flight_number="F1",date="2024-05-16")]),context_commitments={})
    assert set(projected.missing_witnesses)=={"users","reservations","resolved_candidate_flights"}
    assert not projected.fields


def test_status_repair_can_use_observed_reservation_segments():
    from acg.integrations.tau_read_repair import plan_read
    plans={"get_flight_status":dict(foreach=["$.arguments.flights[*]","$.record.flights[*]"],
        arguments=dict(flight_number="$.item.flight_number",date="$.item.date"))}
    from acg.integrations.tau_airline import RECOVERY_MANIFEST_PATH, TOOL_MANIFEST_PATH
    context=dict(arguments={"reservation_id":"r"},record={"flights":[dict(flight_number="F1",date="2024-05-16")]},
                 request_id="call",write={"tool":"cancel_reservation","arguments":{"reservation_id":"r"}})
    repair={"kind":"READ","native_witness_tools":{"status":["get_flight_status"]}}
    selected=plan_read(repair,plans,json.loads(TOOL_MANIFEST_PATH.read_text()),context,set())
    assert selected and selected["arguments"]==dict(flight_number="F1",date="2024-05-16")
