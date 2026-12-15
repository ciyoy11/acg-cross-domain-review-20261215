"""Check the production CLI wiring; stop at the batch boundary, without any API."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_unified_cli_selects_both_modules_and_records_model(tmp_path):
    config = json.loads((ROOT/'configs/tau_official_data.json').read_text())
    # Keep imports tied to the installed Tau data, independent of cloned repo layout.
    from tau2.utils.utils import DATA_DIR
    config['data_root'] = str(DATA_DIR)
    data_config = tmp_path/'data_config.json'
    data_config.write_text(json.dumps(config))
    spec = importlib.util.spec_from_file_location('unified_cli_test', ROOT/'scripts/run_tau_retail.py')
    runner = importlib.util.module_from_spec(spec)
    with patch.dict(os.environ, {'ACG_TAU_DATA_CONFIG': str(data_config)}): spec.loader.exec_module(runner)
    domain = tmp_path/'data/tau2/domains/retail'; domain.mkdir(parents=True)
    source = ROOT/'results/principle_c_launch_20261201/complete_run/data_input'
    for name in ('db.json', 'split_tasks.json'): shutil.copyfile(source/name, domain/name)
    seen = {}
    class AtBatch(Exception): pass
    def batch(config):
        seen.update(factory=os.environ.get('ACG_RETAIL_MAINTENANCE_FACTORY'),
            graph=os.environ.get('ACG_RETAIL_GRAPH_MODE'), model=os.environ.get('AGENT_MODEL'),
            lambda_config=os.environ.get('ACG_AUTONOMOUS_LAMBDA_CONFIG'),
            max_output=os.environ.get('MODEL_MAX_OUTPUT'), thinking=os.environ.get('MODEL_THINKING'))
        raise AtBatch()
    import tau2.evaluator.evaluator_nl_assertions as nl_eval
    from tau2.user.user_simulator import UserSimulator
    argv = ['run_tau_retail.py', '--condition', 'acg', '--unified',
        '--config', str(ROOT/'configs/graph_pilot_deepseek41.json'),
        '--output-dir', str(tmp_path/'out'), '--run-name', 'offline-only', '--task-ids', '16']
    with patch.dict(os.environ, {'MODEL_API_KEY': 'offline-unused'}), patch.object(sys, 'argv', argv), \
         patch.object(runner, 'DATA_DIR', tmp_path/'data'), \
         patch.object(runner, 'validate_official_data', return_value={'offline_fixture': True}), \
         patch.object(runner, 'register_factory'), patch.object(runner, 'run_domain', side_effect=batch), \
         patch.object(runner.llm_utils, 'completion'), patch.object(runner.llm_utils, 'get_response_cost'), \
         patch.object(runner.llm_utils, 'to_litellm_messages'), \
         patch.object(UserSimulator, '_generate_next_message'), \
         patch.object(nl_eval, 'DEFAULT_LLM_NL_ASSERTIONS'), patch.object(nl_eval, 'DEFAULT_LLM_NL_ASSERTIONS_ARGS'):
        with pytest.raises(AtBatch): runner.main()
    assert seen == {'factory': 'unified_retail:create_maintenance', 'graph': 'oneshot',
        'model': 'DeepSeek-V4.1-Flash', 'lambda_config': str(ROOT/'configs/unified_retail_lambda.json'),
        'max_output': '4096', 'thinking': None}


def test_lambda_controls_reach_actual_transport_and_clear_stale_environment(monkeypatch):
    from acg.integrations.lambda_model_config import configure_lambda_model
    import run as pilot
    monkeypatch.setenv('LAMBDA_TEST_KEY', 'offline-unused')
    for name in ('MODEL_MAX_OUTPUT', 'MODEL_MAX_OUTPUT_CEILING', 'MODEL_THINKING',
                 'MODEL_REASONING_EFFORT', 'MODEL_RESPONSE_FORMAT', 'MODEL_BASE_URL',
                 'MODEL_API_KEY', 'AGENT_MODEL'):
        monkeypatch.setenv(name, 'stale-setting')
    model = dict(endpoint='https://offline.invalid/v1', wire_model='offline',
                 key_env='LAMBDA_TEST_KEY', max_tokens=8192,
                 extra_body={'thinking': {'type': 'disabled'}, 'response_format': {'type': 'json_object'}},
                 reasoning_effort='low')
    safe = configure_lambda_model(model)
    assert 'offline-unused' not in json.dumps(safe)
    bodies = []
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self):
            return json.dumps({'choices': [{'message': {'content': '{}'}, 'finish_reason': 'stop'}],
                               'usage': {'total_tokens': 2}})
    def open_request(req, **kwargs):
        bodies.append(json.loads(req.data)); return Response()
    monkeypatch.setattr(pilot.urllib.request, 'urlopen', open_request)
    from reliable_model import RecordedModel
    assert RecordedModel()([{'role': 'user', 'content': 'offline'}]) == {}
    assert bodies[0]['max_tokens'] == 8192
    assert bodies[0]['thinking'] == {'type': 'disabled'}
    assert bodies[0]['reasoning_effort'] == 'low'
    assert bodies[0]['response_format'] == {'type': 'json_object'}
    configure_lambda_model({k:v for k,v in model.items() if k not in {'extra_body','reasoning_effort'}})
    assert all(name not in os.environ for name in ('MODEL_THINKING','MODEL_REASONING_EFFORT','MODEL_RESPONSE_FORMAT'))


@pytest.mark.parametrize('limit', [None, 0, -1, True, '4096'])
def test_lambda_requires_valid_explicit_output_budget(limit):
    from acg.integrations.lambda_model_config import configure_lambda_model
    with pytest.raises(ValueError, match='max_tokens'):
        configure_lambda_model({'max_tokens': limit})


def test_unified_factory_initializes_without_a_model_request(tmp_path, monkeypatch):
    import unified_retail
    from acg.integrations.tau_retail import TauRetailACGAgent
    from test_tau_retail_graph_controller import _make_stub_retail_db, _retail_tools
    def no_api(*args): raise AssertionError('No API at construction')
    monkeypatch.setattr(unified_retail, '_recorded_clients', lambda agent: (no_api, no_api))
    monkeypatch.delenv('ACG_AUTONOMOUS_LAMBDA_CONFIG', raising=False)
    tools, policy = _retail_tools()
    a = TauRetailACGAgent(tools, policy, 'offline', {}, _make_stub_retail_db(tmp_path), None,
        maintenance_factory=unified_retail.create_maintenance, graph_mode='oneshot')
    assert a.oneshot_plan is not None and a.maintenance is not None
    assert a.adapter.session.engine.incremental_derivation
    assert 'analyze_actions' not in a.maintenance.registry.snapshot()
    assert not a.adapter.session.contexts
