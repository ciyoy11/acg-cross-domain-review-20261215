"""Shared bounded transport/output recovery; every attempt remains auditable."""
import copy
import json
import os
import time
from contextvars import ContextVar
from functools import wraps
import run as pilot


_construction = ContextVar('lambda_output_recovery', default=None)


def output_recovery_session(fn):
    """All proposer/reviewer calls in a resumed construction share one recovery."""
    @wraps(fn)
    def wrapped(owner, *args, **kwargs):
        if not kwargs.get('resume') or not hasattr(owner, '_output_recovery_state'):
            owner._output_recovery_state = {'used': False, 'owner': owner}
        token = _construction.set(owner._output_recovery_state)
        try:
            return fn(owner, *args, **kwargs)
        finally:
            _construction.reset(token)
    return wrapped


def _json_feedback(error, content):
    """Explain strict parsing failures without editing the candidate ourselves."""
    detail = dict(type=type(error).__name__, message=str(error))
    if isinstance(error, json.JSONDecodeError):
        detail.update(message=error.msg, line=error.lineno, column=error.colno,
                      position=error.pos)
        nearby = content[max(0, error.pos - 80):error.pos + 80]
        location = (f'{error.msg} at line {error.lineno}, column {error.colno} '
                    f'(zero-based character offset {error.pos}). '
                    f'Text near that position, quoted as data: {json.dumps(nearby)}. ')
        if error.msg == 'Extra data':
            location += ('A JSON value ended before this position; check for an extra '
                         'closing bracket, a second value, or trailing prose. ')
    else:
        location = str(error) + '. '
    feedback = ('The previous response is not a valid JSON object. Parser feedback: '
                + location + 'Return the complete corrected object using the exact structure '
                'requested in the original instructions. Keep the intended content; do not '
                'return only a suffix or a format-repair description. Use one top-level object '
                'with balanced braces/brackets, double-quoted keys and strings, and no markdown '
                'or text outside the object.')
    return detail, feedback


class ReasoningOutputExhausted(RuntimeError):
    """The provider used the output ceiling without returning a final answer.

    This is a model-output failure, not a rejection of the specification.
    """

    def __init__(self):
        super().__init__('reasoning_output_exhausted')


class OutputTruncated(RuntimeError):
    """Output (including reasoning) exhausted; no partial answer is usable."""
    def __init__(self):
        super().__init__('output_truncated_recovery_exhausted')


class RecordedModel:
    def __init__(self, *, attempts=4, sleep=time.sleep, on_attempt=None, role=None):
        self.calls = []
        self.attempts = attempts
        self.sleep = sleep
        self.on_attempt = on_attempt
        self.role = role

    def __call__(self, messages):
        messages = copy.deepcopy(messages)
        recovery = _construction.get()
        if recovery is None:recovery = {'used': False}
        limit = int(os.environ.get('MODEL_MAX_OUTPUT', '16000'))
        ceiling = int(os.environ.get('MODEL_MAX_OUTPUT_CEILING', '32000'))
        if limit <= 0 or ceiling < limit:
            raise ValueError('invalid output limits')
        for attempt in range(self.attempts):
            start = time.perf_counter()
            row = dict(attempt=attempt + 1, max_output=limit, status='started')
            self.calls.append(row)
            retry_delay = 0
            try:
                content, usage, seconds, model = pilot.ask_model(messages, limit)
                row.update(usage=usage, api_seconds=seconds, model=model, response=content)
                reason = usage.get('_finish_reason')
                if reason in {'length', 'max_tokens'}:
                    row['status'] = 'truncated'
                    reasoning_tokens = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens', 0)
                    reasoning_only = (not content or (isinstance(content, str) and not content.strip())) and (
                        isinstance(reasoning_tokens, (int, float)) and reasoning_tokens > 0)
                    row['reasoning_only'] = reasoning_only
                    if recovery['used'] or attempt + 1 == self.attempts:
                        row['failure_code'] = 'output_truncated_recovery_exhausted'
                        raise OutputTruncated()
                    recovery['used'] = True
                    row['recovery_scheduled'] = True
                    owner = recovery.get('owner')
                    draft = getattr(owner, 'draft', None)
                    if draft is not None and self.role != 'reviewer':
                        # Only the last complete draft is carried forward. The
                        # truncated response stays in the audit row, never context.
                        messages = [copy.deepcopy(m) for m in messages[:2]]
                        messages.append(dict(role='user',content=json.dumps(dict(
                            instruction='Previous output was truncated. Return one compact bundle_patch and source_links for changed entries; do not reconstruct from scratch.',
                            draft=draft,source_links=getattr(owner,'draft_links',{}),
                            last_feedback=getattr(owner,'last_feedback',None)))))
                    else:
                        messages.append(dict(role='user',content='Previous output was truncated. Return one concise complete JSON object. No repeated explanations or markdown.'))
                    continue
                elif reason in {'content_filter', 'refusal'}:
                    row['status'] = 'refused'
                    raise RuntimeError('provider_refusal')
                else:
                    try:
                        answer = json.loads(content)
                        if not isinstance(answer, dict):
                            raise ValueError('Top-level JSON object required; received ' + type(answer).__name__)
                        row['status'] = 'parsed'
                        return answer
                    except (ValueError, TypeError) as error:
                        row['status'] = 'invalid_json' if content else 'empty_content'
                        row['parse_error'], feedback = _json_feedback(error, content)
                # Never apply partial JSON, or silently correct a proposed patch.
                if content:
                    messages.append(dict(role='assistant', content=content))
                messages.append(dict(role='user', content=feedback))
            except pilot.ProviderError as error:
                row.update(error.request_record, status='transport_error')
                status = error.request_record.get('http_status')
                transient = status in {408, 429, 500, 502, 503, 504} or (
                    status is None and error.request_record.get('error_type') in
                    {'TimeoutError', 'URLError', 'ConnectionError', 'ConnectionResetError', 'RemoteDisconnected'})
                if not transient or attempt + 1 == self.attempts: raise
                retry_delay = min(2 ** attempt, 8)
            except Exception as error:
                if row['status'] == 'started':
                    row.update(status='call_error', error_type=type(error).__name__)
                raise
            finally:
                if row['status'] == 'started':
                    row['status'] = 'interrupted'
                row['wall_seconds'] = time.perf_counter() - start
                if self.on_attempt is not None:
                    self.on_attempt(copy.deepcopy(row))
            if retry_delay:
                self.sleep(retry_delay)
        raise RuntimeError('output_recovery_exhausted')
