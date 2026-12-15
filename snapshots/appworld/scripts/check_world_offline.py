"""Scripted, zero-provider transport replay in the real local AppWorld sandbox."""
import json
import os
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from uuid import uuid4
from run_appworld_unified import ROOT, STAGE1, read, run_job

def main():
    output = ROOT/"output"/("world_replay_"+uuid4().hex[:8])
    cfg = read(ROOT/"configs/appworld_unified.json")
    cfg["runtime"]["max_steps"] = 2
    tasks = STAGE1/"pilot_20_tasks.json"
    os.environ["MODEL_API_KEY"] = "offline-placeholder"
    for mode in ["bootstrap_A","raw","action_inspection","unified"]:
        actor_turns = []
        def scripted(url, **kwargs):
            body = kwargs["json"]
            assert url.endswith("/chat/completions")
            text = "print(apis.supervisor.show_active_task())"
            if mode == "unified" and body["model"] == cfg["maintenance"]["model"]:
                from world_offline_fixture import fake_proposal, fake_review
                msgs = body["messages"]
                value = fake_review(msgs) if "Independently review" in msgs[0]["content"] else fake_proposal(msgs)
                content = json.dumps(value)
            elif body["messages"][0]["content"].startswith("You simulate the user"):
                op = json.loads(body["messages"][1]["content"])["operation"]
                accept = mode == "unified" and len(actor_turns) == 1 and op == "confirm"
                content = json.dumps({"approved_indices":[0] if accept else [],"reason":"scripted decision"})
            else:
                actor_turns.append(True)
                if mode == "unified" and len(actor_turns) == 1:
                    text += "\nprint(confirm_actions([dict(app='amazon',api='clear_cart',arguments=dict(access_token='offline-test'))]))"
                elif mode in ("unified","action_inspection"):
                    text += "\napis.amazon.clear_cart(access_token='offline-test')"
                content = "```python\n"+text+"\n```"
            return SimpleNamespace(status_code=200,ok=True,json=lambda:dict(model=body["model"],
                choices=[dict(message=dict(content=content),finish_reason="stop")],usage={"total_tokens":0}))
        with patch("requests.post",side_effect=scripted):
            ok = run_job(0,mode,output,tasks_file=tasks,enable_provenance=False,paper_config=cfg)
        path, = (output/mode).glob("*/job_meta.json")
        print(path)
        if not ok:
            raise RuntimeError((path.parent/"error.txt").read_text()[-1400:] if (path.parent/"error.txt").exists() else "job failed")
        meta = read(path)
        if mode != "bootstrap_A":
            assert meta["intervention_delivered"]
        if mode in ("unified","action_inspection"):
            assert meta["confirm_prompts"] and meta["confirm_rejected"]
            if mode == "unified":
                assert meta["pre_intervention_live_grants"] == meta["selective_revocation_revoked"] == 1
            events = [json.loads(s) for s in (path.parent/"acg_audit.jsonl").read_text().splitlines()]
            assert any(e["event"]=="blocked_write" for e in events)
            assert not any(e["event"]=="tool_result" and e["effect"]["api"]=="clear_cart" for e in events)
            if mode == "unified":
                assert meta["lambda_calls"]==3
    print("PASS: scripted replay, zero network model calls",output)


if __name__=="__main__":
    main()
