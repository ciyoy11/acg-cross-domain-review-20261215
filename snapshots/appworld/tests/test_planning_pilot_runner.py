"""No network: paired design, isolation, and source-based result accounting."""
import copy
import json
from pathlib import Path

import pytest

from experiments.planning_pilot import run, summarize


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def prepared(tmp_path):
    root, data, suite = tmp_path / "repo", tmp_path / "public", tmp_path / "suite"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts/run_tau_retail.py").write_text("# unchanged stock runner\n")
    domain = data / "tau2/domains/retail"
    write(domain / "db.json", {"users": {}, "orders": {}})
    write(domain / "tasks.json", [{"id": str(i), "user_scenario": {}} for i in range(114)])
    write(domain / "split_tasks.json", {"base": [str(i) for i in range(114)]})
    (domain / "policy.md").write_text("Test policy", encoding="utf-8")
    language = data / "tau2/multilingual/en"
    write(language / "pack.yaml", {"language": "en", "domains": {"retail": {
        "source": "registry", "tasks_file": "retail_tasks_en.json",
        "task_metadata_file": "retail_metadata_en.json"}}})
    write(language / "retail_tasks_en.json", [])
    write(language / "retail_metadata_en.json", {})
    model = {"requested": "openai/test-model", "required_returned": "test-model", "key_env": "TEST_MODEL_KEY"}
    config = {"conditions": ["acg"], "runtime": {"seed": 300, "max_concurrency": 1, "task_retries": 0},
              "agent_model": model, "user_model": model.copy()}
    write(tmp_path / "models.json", config)
    plan = run.prepare(suite, root=root, config_path=tmp_path / "models.json", data_root=data)
    return root, data, suite, plan


def completed(suite, job, *, directory_format=False):
    folder = suite / job["name"]
    sim = {"task_id": str(job["task_id"]), "duration": 10.0, "termination_reason": "agent_stop",
           "reward_info": {"reward": 1.0, "reward_basis": ["DB"], "db_check": {"db_match": True},
                           "action_checks": [{"action_match": True, "tool_type": "write"}]},
           "messages": [
               {"role": "user", "content": "Cancel my orders", "raw_data": {"model": "test-model"}},
               {"role": "assistant", "content": "What is the cancellation reason?", "raw_data": {"model": "test-model"}},
               {"role": "user", "content": "Ordered by mistake", "raw_data": {"model": "test-model"}},
               {"role": "assistant", "content": "TRUSTED ACTION CONFIRMATION\nConfirm this exact cancellation.", "raw_data": {"acg": [{"decision": "ask", "reason": "canonical_native_confirmation_required", "proposal_id": "test-proposal"}]}},
               {"role": "assistant", "content": None, "tool_calls": [{"id": "call1", "name": "cancel_pending_order", "arguments": {"order_id": "A"}}]},
               {"role": "tool", "id": "call1", "content": '{"status":"cancelled"}', "error": False},
               {"role": "assistant", "content": "Done.", "raw_data": {"model": "test-model"}}]}
    source = suite / "data/simulations" / job["name"] / "results.json"
    if directory_format:
        write(source, {"simulations": [], "simulation_index": [{"task_id": job["task_id"], "reward": 1.0}]})
        write(source.parent / "simulations/one.json", sim)
    else:
        write(source, {"simulations": [sim]})
    write(folder / "manifest.json", {"task_ids": [job["task_id"]], "ablation": "full", "lambda_maintenance": None,
          "config_sha256": run.sha256(suite / "models.json"), "results_path": str(source), "results_sha256": run.sha256(source),
          "returned_model_validation": {"valid": True}, "official_data_validation": run.read_json(suite / "data.json")["domains"]["retail"],
          "rewards": [1.0], "termination_reasons": ["agent_stop"]})
    run._snapshot_result(folder)
    write(suite / (job["name"] + ".status.json"), {"status": "completed", "wall_seconds": 12.0})
    (folder / "transport_calls.jsonl").write_text(
        json.dumps({"status": "received", "usage": {"total_tokens": 15}, "seconds": 3}) + "\n" +
        json.dumps({"status": "failed", "usage_unknown": True, "seconds": 2}) + "\n", encoding="utf-8")
    return folder, sim


def test_prepare_is_twelve_paired_episodes_and_copies_unmodified_data(prepared, monkeypatch):
    root, data, suite, plan = prepared
    assert len(plan["jobs"]) == 12
    assert [(job["task_id"], job["arm"]) for job in plan["jobs"]] == [
        ("41", arm) for arm in run.ARMS] + [("113", arm) for arm in reversed(run.ARMS)]
    assert {job["seed"] for job in plan["jobs"]} == {300}
    assert plan["lambda_maintenance"] is False
    assert run.sha256(data / "tau2/domains/retail/tasks.json") == run.sha256(suite / "data/tau2/domains/retail/tasks.json")
    assert not list(suite.glob("*.status.json"))
    assert (suite / "data/tau2/multilingual/en/pack.yaml").is_file()
    assert {path.name for path in (suite / "data/tau2/multilingual/en").iterdir()} == {
        "pack.yaml", "retail_tasks_en.json", "retail_metadata_en.json"}
    assert "data/tau2/multilingual/en/pack.yaml" in plan["frozen_sha256"]
    assert run.validate_frozen(suite, root) == plan
    with pytest.raises(FileExistsError):
        run.prepare(suite, root=root)


def test_changed_code_or_config_cannot_silently_run(prepared):
    root, _, suite, _ = prepared
    (root / "scripts/run_tau_retail.py").write_text("changed")
    with pytest.raises(RuntimeError, match="changed"):
        run.validate_frozen(suite, root)


def test_single_task_preparation_freezes_exactly_six_trials_and_summary(prepared):
    root, data, suite, _ = prepared
    selected_suite = suite.parent / "task41_only"
    plan = run.prepare(selected_suite, root=root, data_root=data,
                       config_path=suite / "models.json", task_ids=["41"])
    assert plan["task_ids"] == ["41"]
    assert plan["episodes"] == 6
    assert [(job["task_id"], job["arm"], job["trial"]) for job in plan["jobs"]] == [
        ("41", arm, 1) for arm in run.ARMS]
    assert run.validate_frozen(selected_suite, root) == plan
    report = summarize.summarize(selected_suite)
    assert report["planned"] == 6
    assert report["status_counts"] == {"not_started": 6}
    assert all(row["planned"] == 1 for row in report["by_arm"].values())


@pytest.mark.parametrize("task_ids", [[], ["41", "41"], ["22"], ["41", "22"]])
def test_preparation_rejects_empty_duplicate_or_unapproved_tasks(prepared, task_ids):
    root, data, suite, _ = prepared
    with pytest.raises(ValueError, match="nonempty unique subset"):
        run.prepare(suite.parent / "invalid_selection", root=root, data_root=data,
                    config_path=suite / "models.json", task_ids=task_ids)


def test_selected_plan_cannot_add_another_trial(prepared):
    root, _, suite, plan = prepared
    plan["jobs"][0]["trial"] = 2
    write(suite / "plan.json", plan)
    with pytest.raises(ValueError, match="one no-maintenance trial"):
        run.validate_frozen(suite, root)


def test_env_removes_maintenance_and_arm_is_explicit(tmp_path):
    original = {name: "unexpected" for name in run.LAMBDA_ENV}
    original["TEST_MODEL_KEY"] = "opaque"
    env = run.job_environment(tmp_path, "B4", original)
    assert all(name not in env for name in run.LAMBDA_ENV)
    assert env["ACG_PLANNING_ARM"] == "B4"
    assert env["TEST_MODEL_KEY"] == "opaque"
    assert original[run.LAMBDA_ENV[0]] == "unexpected"
    with pytest.raises(ValueError):
        run.job_environment(tmp_path, "B99", original)


@pytest.mark.parametrize("directory_format", [False, True])
def test_verify_actual_payload_and_do_not_infer_partial_goals(prepared, directory_format):
    _, _, suite, plan = prepared
    job = plan["jobs"][0]
    _, sim = completed(suite, job, directory_format=directory_format)
    assert summarize.verified_episode(suite, job) == sim
    report = summarize.write_report(suite)
    row = report["jobs"][0]
    assert row["official_reward"] == 1.0
    assert row["trusted_confirmation_count"] == 1
    assert row["clarification_count"] is None
    assert row["other_texts_requiring_review"] == 2
    assert row["known_total_tokens"] == 15
    assert row["attempts_without_usage"] == 1
    assert row["total_tokens"] is None
    assert row["transport_seconds"] == 5
    assert row["wall_seconds"] == 12
    assert row["official_subchecks"]["action_matches"] == 1
    assert row["official_subchecks"]["user_requirements_completed"] is None
    assert row["tool_calls"][0]["result"]["error"] is False
    assert row["planning_selection_events"] == 0
    assert report["status_counts"] == {"completed": 1, "not_started": 11}


def test_tampered_raw_result_cannot_count_as_success(prepared):
    _, _, suite, plan = prepared
    job = plan["jobs"][0]
    folder, _ = completed(suite, job, directory_format=True)
    source = folder / "raw_results/simulations/one.json"
    sim = run.read_json(source)
    sim["reward_info"]["reward"] = 0
    write(source, sim)
    report = summarize.summarize(suite)
    assert report["jobs"][0]["status"] == "invalid_result"
    assert report["by_arm"]["B1"]["official_passes"] == 0
    assert report["by_arm"]["B1"]["verified_completed"] == 0


def test_manifest_provider_flag_cannot_override_wrong_raw_model(prepared):
    _, _, suite, plan = prepared
    job = plan["jobs"][0]
    folder, _ = completed(suite, job)
    source = folder / "raw_results/results.json"
    raw = run.read_json(source)
    raw["simulations"][0]["messages"][0]["raw_data"]["model"] = "wrong-model"
    write(source, raw)
    hashes = run.read_json(folder / "raw_result_hashes.json")
    hashes["results.json"] = run.sha256(source)
    write(folder / "raw_result_hashes.json", hashes)
    manifest = run.read_json(folder / "manifest.json")
    manifest["results_sha256"] = hashes["results.json"]
    write(folder / "manifest.json", manifest)
    with pytest.raises(ValueError, match="provider model"):
        summarize.verified_episode(suite, job)


def test_execute_stops_on_first_error_and_preserves_log(prepared, monkeypatch):
    root, _, suite, plan = prepared
    monkeypatch.setenv("TEST_MODEL_KEY", "opaque")
    monkeypatch.setattr(run, "check", lambda *args, **kwargs: {"passed": True})
    calls = []
    def fail(command, **kwargs):
        calls.append(command)
        return type("Result", (), {"returncode": 7})()
    monkeypatch.setattr(run.subprocess, "run", fail)
    assert run.execute(suite, root=root) == 7
    assert len(calls) == 1
    status = run.read_json(suite / (plan["jobs"][0]["name"] + ".status.json"))
    assert status["status"] == "failed" and status["wall_seconds"] >= 0
    assert not (suite / "execution.lock").exists()
    with pytest.raises(RuntimeError, match="unfinished attempt"):
        run.execute(suite, root=root)


def test_maintenance_contamination_is_rejected(prepared):
    _, _, suite, plan = prepared
    job = plan["jobs"][0]
    folder, _ = completed(suite, job)
    manifest = run.read_json(folder / "manifest.json")
    manifest["lambda_maintenance"] = {"factory": "unexpected"}
    write(folder / "manifest.json", manifest)
    with pytest.raises(ValueError, match="maintenance"):
        summarize.verified_episode(suite, job)


def test_planner_time_and_distinct_fallback_paths_are_not_lost(prepared):
    _, _, suite, plan = prepared
    job = plan["jobs"][0]
    folder, _ = completed(suite, job)
    (folder / "audits").mkdir()
    events = [
        {"event": "planning_pilot_selection", "selector_audit": {
            "elapsed_seconds": 0.2, "diagnostic_seconds": 0.1,
            "wall_seconds": 0.35, "fallback_reason": "time_budget"}},
        {"event": "planning_pilot_fallback", "reason": "invalid_plan"},
        {"event": "planning_pilot_bypass", "reason": "native_read"}]
    (folder / "audits/one.jsonl").write_text("\n".join(json.dumps(row) for row in events), encoding="utf-8")
    row = summarize.summarize(suite)["jobs"][0]
    assert row["planner_total_seconds"] == 0.35
    assert row["planner_selector_seconds"] == 0.2
    assert row["diagnostic_seconds"] == 0.1
    assert row["planner_search_fallbacks"] == 1
    assert row["planner_interface_fallbacks"] == 1
    assert row["planner_bypasses"] == 1


def test_failed_offline_preflight_cannot_start_a_task(prepared, monkeypatch):
    root, _, suite, _ = prepared
    def fail_check(*args, **kwargs):
        raise RuntimeError("offline loader rejected data")
    monkeypatch.setattr(run, "check", fail_check)
    monkeypatch.setattr(run.subprocess, "run", lambda *args, **kwargs: pytest.fail("no task may launch"))
    with pytest.raises(RuntimeError, match="offline loader"):
        run.execute(suite, root=root)
    assert not list(suite.glob("*.status.json"))


@pytest.mark.parametrize("task_ids", [("41", "113"), ("41",)])
def test_public_offline_loader_uses_isolated_english_retail_assets(tmp_path, task_ids):
    """Real public TextRunConfig + language pinning; sockets disabled in child."""
    pytest.importorskip("tau2")
    if not run.DEFAULT_DATA.is_dir() or not run.DEFAULT_CONFIG.is_file():
        pytest.skip("public environment/model config not available")
    suite = tmp_path / "real_public_preflight"
    plan = run.prepare(suite, task_ids=task_ids)
    expected = {"pack.yaml", "retail_tasks_en.json", "retail_metadata_en.json"}
    frozen = suite / "data/tau2/multilingual/en"
    assert {path.name for path in frozen.iterdir()} == expected
    assert not (suite / "data/tau2/domains/airline").exists()
    report = run.check(suite)
    assert report["passed"] and report["provider_calls"] == 0 and report["network_enabled"] is False
    assert len(report["checks"]) == 6 * len(task_ids)
    assert report["episodes"] == 6 * len(task_ids)
    assert {tuple(row["task_ids"]) for row in report["checks"]} == {(task,) for task in task_ids}
    assert {row["language"] for row in report["checks"]} == {"en"}
    assert not list(suite.glob("*.status.json"))
    assert not (suite / "data/simulations").exists()
    # A language asset is part of the same reproducibility gate as the DB.
    (frozen / "retail_metadata_en.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed"):
        run.validate_frozen(suite)


def method_failure(suite, job):
    folder = suite / job["name"]
    info = {"error_type": "RuntimeError", "error": run.MODEL_PLAN_FAILURE, "failed_after_attempts": 1,
            "error_traceback": 'Traceback (most recent call last):\n  File "/repo/experiments/planning_pilot/tau_agent.py", line 265, in _interface_problem\n    raise RuntimeError(...)\nRuntimeError: ' + run.MODEL_PLAN_FAILURE + '\n'}
    write(folder / "infrastructure_errors.json", [{"task_id": job["task_id"], "info": info}])
    (folder / "audits").mkdir()
    (folder / "audits/one.jsonl").write_text(json.dumps({"event": "planning_pilot_interface_error",
        "arm": job["arm"], "interface_version": "test-frozen-interface", "reason": "invalid model plan"}) + "\n")
    (folder / "transport_calls.jsonl").write_text(json.dumps({"status": "received", "returned_model": "test-model",
        "empty_message": False, "usage": {"total_tokens": 15}, "seconds": 2}) + "\n")
    return folder


def test_audited_model_failure_continues_remaining_groups_without_fabricated_reward(prepared, monkeypatch):
    root, _, suite, plan = prepared
    monkeypatch.setenv("TEST_MODEL_KEY", "opaque")
    monkeypatch.setattr(run, "check", lambda *args, **kwargs: {"passed": True})
    snapshot = run._snapshot_result
    monkeypatch.setattr(run, "_snapshot_result", lambda folder: None)
    calls = []
    def simulate(command, **kwargs):
        job = next(row for row in plan["jobs"] if row["name"] == command[-1])
        calls.append(job["name"])
        if job["arm"] == "B2":
            method_failure(suite, job)
            return type("Result", (), {"returncode": 1})()
        folder, _ = completed(suite, job)
        snapshot(folder)
        return type("Result", (), {"returncode": 0})()
    monkeypatch.setattr(run.subprocess, "run", simulate)
    assert run.execute(suite, root=root) == 0
    assert len(calls) == 12
    report = summarize.summarize(suite)
    assert report["status_counts"] == {"completed": 10, "method_failure": 2}
    assert report["by_arm"]["B2"]["attempted"] == 2
    assert report["by_arm"]["B2"]["method_failures"] == 2
    assert report["by_arm"]["B2"]["verified_completed"] == 0
    assert all(row["official_reward"] is None for row in report["jobs"] if row["status"] == "method_failure")
    assert run.execute(suite, root=root) == 0  # Verified failure is an attempt, not a retry.
    assert len(calls) == 12


@pytest.mark.parametrize("corruption", ["api_error", "other_exception", "wrong_arm", "missing_trace"])
def test_interface_event_alone_cannot_hide_real_infrastructure_failure(prepared, corruption):
    _, _, suite, plan = prepared
    job = next(row for row in plan["jobs"] if row["arm"] == "B2")
    folder = method_failure(suite, job)
    assert run.method_failure_evidence(suite, job) is not None
    if corruption == "api_error":
        (folder / "transport_calls.jsonl").write_text(json.dumps({"status": "failed", "error_type": "TimeoutError"}) + "\n")
    elif corruption == "wrong_arm":
        (folder / "audits/one.jsonl").write_text(json.dumps({"event": "planning_pilot_interface_error", "arm": "B3", "reason": "wrong", "interface_version": "test"}) + "\n")
    else:
        failures = run.read_json(folder / "infrastructure_errors.json")
        failures[0]["info"]["error" if corruption == "other_exception" else "error_traceback"] = "unrelated code failure"
        write(folder / "infrastructure_errors.json", failures)
    assert run.method_failure_evidence(suite, job) is None
