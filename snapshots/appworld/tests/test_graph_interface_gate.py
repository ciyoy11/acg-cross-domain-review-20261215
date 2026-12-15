"""A failed interface check must prevent, not merely annotate, paid runs."""
import json
from types import SimpleNamespace

import pytest
from experiments.graph_pilot import run


def setup_gate(tmp_path, monkeypatch):
    hashes = {'source': 'frozen'}
    monkeypatch.setattr(run, 'current_code_hashes', lambda: dict(hashes))
    plan = dict(goal_interface_version=run.INTERFACE_VERSION, code_hashes=dict(hashes), jobs=[])
    (tmp_path / 'plan.json').write_text(json.dumps(plan), encoding='utf-8')
    return hashes, plan


def test_failed_tests_prevent_any_paid_job(tmp_path, monkeypatch):
    _, plan = setup_gate(tmp_path, monkeypatch)
    plan['jobs'] = [{'job_id': 'must_not_launch', 'task_id': '0', 'arm': 'graph_inc'}]
    (tmp_path / 'plan.json').write_text(json.dumps(plan), encoding='utf-8')
    calls = []
    def fail_checks(command, **kwargs):
        calls.append(command)
        assert command[1:3] == ['-m', 'pytest']
        return SimpleNamespace(returncode=1, stdout='FAILED', stderr='')
    monkeypatch.setattr(run.subprocess, 'run', fail_checks)
    with pytest.raises(RuntimeError, match='no live jobs started'):
        run.execute_suite(tmp_path)
    assert len(calls) == 1 and not (tmp_path / 'runs').exists()
    assert not json.loads((tmp_path / 'interface_checks.json').read_text())['passed']


def test_changed_source_rejected_before_any_subprocess(tmp_path, monkeypatch):
    hashes, plan = setup_gate(tmp_path, monkeypatch)
    hashes['source'] = 'changed'
    monkeypatch.setattr(run.subprocess, 'run', lambda *a, **k: pytest.fail('Should not launch anything'))
    with pytest.raises(RuntimeError, match='NEW suite'):
        run.ensure_interface_checks(tmp_path, plan)


def test_source_changed_during_checks_invalidates_pass(tmp_path, monkeypatch):
    hashes, plan = setup_gate(tmp_path, monkeypatch)
    def passed_then_changed(*args, **kwargs):
        hashes['source'] = 'changed'
        return SimpleNamespace(returncode=0, stdout='passed', stderr='')
    monkeypatch.setattr(run.subprocess, 'run', passed_then_changed)
    with pytest.raises(RuntimeError, match='source changed'):
        run.ensure_interface_checks(tmp_path, plan)


def test_successful_gate_records_exact_tested_source(tmp_path, monkeypatch):
    hashes, plan = setup_gate(tmp_path, monkeypatch)
    monkeypatch.setattr(run.subprocess, 'run', lambda *a, **k:
                        SimpleNamespace(returncode=0, stdout='passed', stderr=''))
    run.ensure_interface_checks(tmp_path, plan)
    report = json.loads((tmp_path / 'interface_checks.json').read_text())
    assert report['passed'] and report['code_hashes'] == hashes
    assert report['online_calls'] == 0
