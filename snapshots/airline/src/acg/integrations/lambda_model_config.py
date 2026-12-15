"""Configure the standalone Lambda client from the selected experiment model."""
import os


def configure_lambda_model(model):
    """Validate before mutating process settings; return only non-secret controls."""
    limit = model.get('max_tokens')
    if type(limit) is not int or limit <= 0:
        raise ValueError('lambda_model.max_tokens must be an explicit positive integer')
    extra = model.get('extra_body') or {}
    thinking = extra.get('thinking', model.get('thinking'))
    if isinstance(thinking, dict):
        thinking = thinking.get('type')
    thinking = {'off': 'disabled', 'on': 'enabled'}.get(thinking, thinking)
    effort = extra.get('reasoning_effort', model.get('reasoning_effort'))
    response = extra.get('response_format', model.get('response_format'))
    if isinstance(response, dict):
        response = response.get('type')
    for name, value, allowed in (
        ('thinking', thinking, {'enabled', 'disabled'}),
        ('reasoning_effort', effort, {'low', 'high', 'max'}),
        ('response_format', response, {'json_object'}),
    ):
        if value is not None and value not in allowed:
            raise ValueError(f'Unsupported lambda_model.{name}: {value!r}')
    key_env = model.get('key_env', 'MODEL_API_KEY')
    key = os.environ.get(key_env)
    if not key:
        raise RuntimeError('Unified Lambda model key is missing from process memory')
    settings = {
        'MODEL_BASE_URL': model['endpoint'], 'AGENT_MODEL': model['wire_model'],
        'MODEL_API_KEY': key, 'MODEL_MAX_OUTPUT': str(limit),
        'MODEL_MAX_OUTPUT_CEILING': str(limit), 'MODEL_THINKING': thinking,
        'MODEL_REASONING_EFFORT': effort, 'MODEL_RESPONSE_FORMAT': response,
    }
    for name, value in settings.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    return dict(endpoint=model['endpoint'], wire_model=model['wire_model'], key_env=key_env,
                max_tokens=limit, thinking=thinking, reasoning_effort=effort,
                response_format=response)
