import json
from unittest.mock import MagicMock, patch

from acg import transport
from experiments.planning_pilot.protocol_diagnostics import install


def test_capture_preserves_wire_messages_and_records_preparse_response_without_key(tmp_path, monkeypatch):
    secret = 'REDACTED_TEST_CREDENTIAL'
    monkeypatch.setenv('DIAGNOSTIC_KEY', secret)
    monkeypatch.setattr(transport, 'MODEL_ROUTES', {'example': {
        'base_url': 'https://example.invalid/v1', 'wire_model': 'example', 'key_env': 'DIAGNOSTIC_KEY'}})
    # Register original hooks for automatic restoration after the process-local install.
    monkeypatch.setattr(transport, 'ModelResponse', transport.ModelResponse)
    monkeypatch.setattr(transport, 'direct_completion', transport.direct_completion)
    raw = {'id': 'test', 'object': 'chat.completion', 'created': 0, 'model': 'example',
           'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {
               'role': 'assistant', 'content': 'OK ' + secret}}],
           'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}
    reply = MagicMock()
    reply.__enter__.return_value.read.return_value = json.dumps(raw).encode()
    path = tmp_path / 'new_job' / 'protocol.jsonl'
    install(path)
    assert not path.parent.exists()  # Stock runner owns creating its new output directory.
    messages = [{'role': 'user', 'content': 'A synthetic request'}]
    with patch('urllib.request.urlopen', return_value=reply) as opened:
        result = transport.direct_completion(model='openai/example', messages=messages,
            api_key=secret, max_tokens=4096, timeout=1, num_retries=0)
    assert result.choices[0].message.content == 'OK ' + secret
    wire = json.loads(opened.call_args.args[0].data)
    record = json.loads(path.read_text(encoding='utf-8'))
    assert record['request'] == wire
    assert record['request']['messages'] == messages
    assert record['raw_response']['choices'][0]['finish_reason'] == 'stop'
    assert secret not in path.read_text(encoding='utf-8')
    assert 'api_key' not in record['request']
