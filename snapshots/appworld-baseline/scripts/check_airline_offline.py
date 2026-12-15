"""Exercise the Airline runner and official scorer with scripted provider replies only."""
from pathlib import Path
from uuid import uuid4
import importlib.util
import os
import sys
import json
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
os.environ["MODEL_API_KEY"] = "offline-placeholder"
os.environ["ACG_AIRLINE_PROTOCOL"] = "official_v2"
os.environ.setdefault("ACG_AIRLINE_DATA_ROOT",str(Path(importlib.util.find_spec("tau2").origin).resolve().parents[2]/"data"))
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"]="True"
import run_tau_airline as runner
from litellm import ModelResponse


def main():
    output = ROOT/"output"/("airline_replay_"+uuid4().hex[:8])
    for arm in ["official_raw","agentspec","acg"]:
        steps = iter(["Can you help me with my reservation?", "I can help. What is your user ID?", "###STOP###"])
        def scripted(model, messages, **kwargs):
            return ModelResponse(model=model,
                choices=[dict(message=dict(role="assistant", content=next(steps)),finish_reason="stop")],
                usage=dict(prompt_tokens=1,completion_tokens=1,total_tokens=2))
        args = [sys.argv[0],"--config",str(ROOT/"configs/airline/unified-deepseek41.json"),
                "--condition",arm,"--task-ids","0","--run-name",output.name+"_"+arm,
                "--output-dir",str(output/arm)]
        if arm=="acg":
            args.append("--unified")
        with patch.object(sys,"argv",args),patch.object(runner.transport,"direct_completion",scripted),patch(
                "urllib.request.urlopen",side_effect=AssertionError("Unexpected network")):
            assert runner.main() == 0
        calls = [json.loads(row) for row in (output/arm/"transport_calls.jsonl").read_text().splitlines()]
        assert len(calls) == 3 and sum(row["usage"]["total_tokens"] for row in calls) == 6
        manifest = json.loads((output/arm/"manifest.json").read_text())
        sim = json.loads(Path(manifest["results_path"]).read_text(encoding="utf8"))["simulations"][0]
        assert sim["termination_reason"]=="user_stop",sim["termination_reason"]
        assert sim["reward_info"]["reward_basis"]==["DB","COMMUNICATE"]
    print("PASS: scripted Airline runner, no provider requests",output)


if __name__=="__main__":
    main()
