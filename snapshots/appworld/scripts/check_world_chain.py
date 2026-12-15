"""Offline, disposable AppWorld DB. Exercise two approved writes across a real generated ID."""
import json
import os
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4
from run_appworld_unified import ROOT, STAGE1, read, run_job

def replay(shared_unknown):
    os.environ["MODEL_API_KEY"]="offline-placeholder"
    output=ROOT/"output"/("world_chain_"+uuid4().hex[:8])
    os.environ["ACG_REVIEW_CACHE_DIR"]=str(output/"approved_reviews")
    print(output,flush=True)
    cfg=read(ROOT/"configs/appworld_unified.json")
    tasks=STAGE1/"pilot_20_tasks.json"
    for mode in ("bootstrap_A","unified"):
        cfg["runtime"]["max_steps"]=2 if mode=="bootstrap_A" else 4
        calls=[]
        def scripted(url,**kwargs):
            body=kwargs["json"]
            msgs=body["messages"]
            if body["model"]==cfg["maintenance"]["model"]:
                from world_offline_fixture import fake_proposal, fake_review
                response=fake_review(msgs) if "Independently review" in msgs[0]["content"] else fake_proposal(msgs)
                if "proposal" in response and (shared_unknown or response["proposal"]["bundle"]["tool_name"]=="simple_note.create_note"):
                    proposal=response["proposal"]
                    b=proposal["bundle"]
                    # Synthetic cross-app dependency, solely to test credential routing.
                    b["witnesses"]["mail_profile"]=dict(tool="gmail.show_account",
                        arguments={"access_token":{"context":"app_token:gmail"}}, value_path="$")
                    b["spec"]["execution_metadata"]["required_witnesses"]=["mail_profile"]
                    proposal["source_links"]["witness:mail_profile"]=["tool:gmail.show_account"]
                content=json.dumps(response)
            elif msgs[0]["content"].startswith("You simulate the user"):
                payload=json.loads(msgs[1]["content"])
                assert len(payload["exact_actions"])==1
                content=json.dumps({"approved_indices":[0],"reason":"scripted test"})
            else:
                calls.append(True)
                text="print(apis.supervisor.show_active_task())"
                if mode=="unified" and len(calls)==1:
                    text="""profile=apis.supervisor.show_profile()
accounts=apis.supervisor.show_account_passwords()
pw=next(x['password'] for x in accounts if x['account_name']=='simple_note')
mail_pw=next(x['password'] for x in accounts if x['account_name']=='gmail')
mail_session=apis.gmail.login(username=profile['email'],password=mail_pw)
token=apis.simple_note.login(username=profile['email'],password=pw)['access_token']
print('ready')"""
                elif mode=="unified" and len(calls)==2:
                    text="""print(plan_actions([
dict(app='simple_note',api='create_note',arguments=dict(title='Offline fixture',content='Temporary',access_token=token)),
dict(app='simple_note',api='delete_note',arguments=dict(access_token=token),from_results={'note_id':[0,'$.note_id']})
]))"""
                content="\x60\x60\x60python\n"+text+"\n\x60\x60\x60"
            return SimpleNamespace(status_code=200,ok=True,json=lambda:dict(model=body["model"],
                choices=[dict(message=dict(content=content),finish_reason="stop")],usage={"total_tokens":0}))
        with patch("requests.post",side_effect=scripted):
            assert run_job(0,mode,output,tasks_file=tasks,enable_provenance=False,paper_config=cfg)
    path,=(output/"unified").glob("*/job_meta.json")
    meta=read(path)
    events=[json.loads(row) for row in (path.parent/"acg_audit.jsonl").read_text(encoding="utf8").splitlines()]
    writes=[e for e in events if e["event"]=="tool_result" and e["effect"]["api"] in {"create_note","delete_note"}]
    shared=[e for e in events if e["event"]=="shared_read"]
    assert len(shared)==1 and shared[0]["tool"]=="gmail.show_account"
    received=[e for e in events if e["event"]=="tool_result"]
    login=next(e["result"] for e in received if e["effect"]["app"]=="gmail" and e["effect"]["api"]=="login")
    read_token=next(e["effect"]["arguments"]["access_token"] for e in received if e["effect"]["app"]=="gmail" and e["effect"]["api"]=="show_account")
    note_session=next(e["result"] for e in received if e["effect"]["app"]=="simple_note" and e["effect"]["api"]=="login")
    assert read_token == login["access_token"] and read_token!=note_session["access_token"]
    if shared_unknown:
        assert not writes and not meta["automatic_steps"]
        assert any(e["event"]=="dependency_analysis" and len(e["holds"])==2 for e in events)
        print("PASS: two unknown overlapping effects, one shared cross-app read, held before writes")
        return
    assert [e["effect"]["api"] for e in writes]==["create_note","delete_note"]
    assert writes[0]["result"]["note_id"]==writes[1]["effect"]["arguments"]["note_id"]
    assert meta["automatic_steps"]==meta["agent_calls"]==meta["confirm_prompts"]==2
    trajectory = read(path.parent/"trajectory.json")["steps"]
    assert sum(x.get("metadata",{}).get("origin")=="acg_automatic" for x in trajectory)==2
    print("PASS: two automatic writes, two approvals, one authenticated cross-app read, receipt ID bound, no provider calls")

if __name__=="__main__":
    replay(False)
    replay(True)

