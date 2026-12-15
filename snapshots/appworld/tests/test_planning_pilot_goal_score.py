"""Business-goal scoring uses observed execution and final state, never proposals."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest

from experiments.planning_pilot.goal_score import score_goals


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "repos/public-download/tau2-bench-main/data/tau2/domains/retail"


@pytest.fixture(scope="module")
def fixtures():
    if not (DATA / "tasks.json").is_file():
        pytest.skip("public retail data is not installed")
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    tasks = json.loads((DATA / "tasks.json").read_text(encoding="utf-8"))
    return {str(task["id"]): task for task in tasks}


def _trajectory(task, actions):
    from tau2.data_model.message import AssistantMessage, ToolCall
    from tau2.domains.retail.data_model import RetailDB
    from tau2.domains.retail.environment import get_environment

    env = get_environment(db=RetailDB.load(DATA / "db.json"), policy="test")
    messages = []
    for index, action in enumerate(actions):
        call = ToolCall(id=f"call{index}", name=action["name"], arguments=action["arguments"], requestor="assistant")
        messages.append(AssistantMessage.text(None, tool_calls=[call]).model_dump(mode="json"))
        messages.append(env.get_response(call).model_dump(mode="json"))
    return {"task_id": str(task["id"]), "messages": messages}


def test_supported_tasks_finish_all_goals(fixtures):
    for task_id, count in (("41", 4), ("113", 2)):
        task = fixtures[task_id]
        trajectory = _trajectory(task, task["evaluation_criteria"]["actions"])
        result = score_goals(trajectory, task, data_root=DATA)
        assert result["scorable"], result
        assert result["completed"] == result["total"] == count
        assert result["unknown"] == 0
        assert result["official_reward_changed"] is False


def test_failed_tool_request_does_not_count_as_completion(fixtures):
    task = fixtures["113"]
    actions = copy.deepcopy(task["evaluation_criteria"]["actions"])
    actions[0]["arguments"]["reason"] = "invalid cancellation reason"
    trajectory = _trajectory(task, actions)
    assert trajectory["messages"][1]["error"] is True
    result = score_goals(trajectory, task, data_root=DATA)
    assert result["scorable"], result
    assert result["completed"] == 1
    assert result["goals"][0]["successful_write_observed"] is False


def test_later_successful_change_overrides_earlier_goal_completion(fixtures):
    task = fixtures["41"]
    actions = copy.deepcopy(task["evaluation_criteria"]["actions"])
    reset = copy.deepcopy(next(a for a in actions if a["name"] == "modify_user_address"))
    reset["arguments"]["address1"] = "Changed again after initially reaching the goal"
    trajectory = _trajectory(task, [*actions, reset])
    result = score_goals(trajectory, task, data_root=DATA)
    assert result["scorable"], result
    assert result["completed"] == 3
    default = next(g for g in result["goals"] if g["kind"] == "default_address")
    assert default["successful_write_observed"]
    assert not default["matches_final_state"]


def test_fabricated_success_tool_output_fails_strict_replay(fixtures):
    task = fixtures["113"]
    trajectory = _trajectory(task, task["evaluation_criteria"]["actions"])
    response = json.loads(trajectory["messages"][1]["content"])
    response["cancel_reason"] = "fabricated"
    trajectory["messages"][1]["content"] = json.dumps(response)
    result = score_goals(trajectory, task, data_root=DATA)
    assert result["scorable"] is False
    assert result["completed"] is None
    assert result["unknown"] == 2


def test_missing_response_is_unknown_not_success(fixtures):
    task = fixtures["113"]
    trajectory = _trajectory(task, task["evaluation_criteria"]["actions"])
    trajectory["messages"].pop()
    result = score_goals(trajectory, task, data_root=DATA)
    assert not result["scorable"]
    assert result["completed"] is None


def test_read_or_claim_cannot_count_as_success(fixtures):
    task = fixtures["113"]
    trajectory = {"task_id": "113", "messages": [{"role": "assistant", "content": "Both orders are cancelled."}]}
    result = score_goals(trajectory, task, data_root=DATA)
    assert result["scorable"], result
    assert result["completed"] == 0


def test_frozen_data_missing_is_unknown(fixtures, tmp_path):
    result = score_goals({"task_id": "41", "messages": []}, fixtures["41"], data_root=tmp_path)
    assert result["completed"] is None
    assert result["unknown"] == 4
    assert not result["scorable"]


def test_mismatched_task_is_unknown(fixtures):
    result = score_goals({"task_id": "113", "messages": []}, fixtures["41"], data_root=DATA)
    assert not result["scorable"]


def test_other_tasks_are_not_silently_scored():
    assert score_goals({"task_id": "22", "messages": []}, {"id": "22"}) is None
