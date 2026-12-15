import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from tau2.evaluator import evaluator_communicate
from tau2.data_model.message import AssistantMessage

@pytest.mark.parametrize("condition", ["acg", "official_raw", "agentspec"])
def test_real_communicate_evaluator_uses_deepseek(monkeypatch, condition):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("airline_runner_under_test", root / "scripts/run_tau_airline.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    config = json.loads((root / "configs/airline/unified-deepseek41.json").read_text(encoding="utf-8"))
    run = runner.run_config(condition, ["3"], "offline_judge", config)
    captured = []
    def fake_generate(**kwargs):
        captured.append(kwargs)
        assert kwargs["model"] == "openai/DeepSeek-V4.1-Flash"
        assert "gpt" not in kwargs["model"].lower()
        return SimpleNamespace(content='{"met": true, "reasoning": "matched"}')
    monkeypatch.setattr(evaluator_communicate, "generate", fake_generate)
    checks = evaluator_communicate.CommunicateEvaluator.evaluate_communicate_info(
        [AssistantMessage(role="assistant", content="The fee is 50 dollars.")],
        ["The fee is 50 dollars."], scoring=run.communicate_scoring)
    assert len(captured) == 1 and checks[0].met
    assert captured[0]["api_base"] == config["agent_model"]["endpoint"]
