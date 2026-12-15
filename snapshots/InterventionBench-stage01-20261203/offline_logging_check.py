"""Regression: real client logging inside AppWorld, fake HTTP transport only."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import os
import tempfile

ROOT = Path(__file__).parent.resolve()
os.environ['APPWORLD_ROOT'] = str(ROOT / 'world')
os.environ['MODEL_API_KEY'] = 'offline-fixture-not-a-key'
from appworld.environment import AppWorld
from model_client import Client

def main():
    task = json.loads((ROOT / 'pilot_20_tasks.json').read_text())['tasks'][0]['base_task_id']
    output = Path(tempfile.mkdtemp(prefix='offline_logging_', dir=ROOT)) / 'usage.jsonl'
    client = Client(output, 'user_simulator')
    response = SimpleNamespace(ok=True, status_code=200, json=lambda: dict(
        id='offline-http-fixture', usage={'total_tokens': 0},
        choices=[dict(finish_reason='stop', message=dict(content='{"approved_indices": [0]}'))]))
    with AppWorld(task_id=task, experiment_name='offline_logging') as world:
        def ask_fixture():
            return client.chat([dict(role='user', content='offline fixture')]).content
        world.shell.user_ns['ask_fixture'] = ask_fixture
        with patch('model_client.requests.post', return_value=response) as transport:
            value = world.execute('print(ask_fixture())')
            assert 'approved_indices' in value, value
            assert transport.call_count == 1
        assert len(client.pending_records) == 1
        assert not output.exists(), 'Logging attempted to write inside protected execution'
        client.flush()
        assert json.loads(output.read_text())['completed'] is True
        # Agent code must still be forbidden from direct OS writes.
        rejected = world.execute("open('must_not_exist.txt', 'w').write('x')")
        assert 'not allowed' in rejected or 'disabled' in rejected, rejected
    (ROOT / 'offline_logging_check.json').write_text(json.dumps(dict(passed=True,
        external_model_calls=0, mock_http_calls=1, execution_restrictions_preserved=True), indent=2))
    print('Logging boundary passed; model calls 0; AppWorld restrictions unchanged')

if __name__ == '__main__':
    main()
