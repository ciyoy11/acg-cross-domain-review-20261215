"""One logged HTTP request per call; no silent retry or fabricated usage."""
from pathlib import Path
from types import SimpleNamespace
import json
import os
import uuid
import requests
import ast
import re
from guard import real_counter

ROOT = Path(__file__).parent

class Client:
    def __init__(self, output, role='agent'):
        self.output = Path(output)
        self.role = role
        self.last_error = None
        self.abort_if = None
        self.pending_records = []
        self.config = json.loads((ROOT / 'models.json').read_text())
        self.output.parent.mkdir(parents=True, exist_ok=True)

    def chat(self, messages, **ignored):
        if self.abort_if and self.abort_if():
            raise RuntimeError('Stopped after simulator/interface failure; no repeated model retries')
        cfg = self.config
        messages = [dict(role=m.role, content=m.content) if hasattr(m, 'role') else m for m in messages]
        body = dict(model=cfg['model'], messages=messages, temperature=cfg['temperature'],
                    seed=cfg['seed'], max_tokens=cfg['max_tokens'], stream=False)
        body.update(getattr(self, "extra_controls", {}))
        request_id, start = uuid.uuid4().hex, real_counter()
        record = dict(request_id=request_id, role=self.role, model=cfg['model'],
                      request=body, usage=None, completed=False)
        try:
            response = requests.post(cfg['base_url'] + '/chat/completions', json=body,
                headers={'Authorization': 'Bearer ' + os.environ['MODEL_API_KEY']},
                timeout=cfg['timeout_seconds'])
            record['http_status'] = response.status_code
            if not response.ok:
                # Keep provider error text, never request headers or credentials.
                record['error'] = response.text[:2000]
                raise RuntimeError(f'Model HTTP {response.status_code}')
            data = response.json()
            # Preserve the provider body, including empty-content responses.
            # Request headers (and therefore the real API key) are never logged.
            record['provider_response'] = data
            record['returned_model'] = data.get('model')
            if getattr(self, 'verify_model', False) and data.get('model') != cfg['model']:
                raise RuntimeError('Provider returned unexpected model')
            record['provider_request_id'] = data.get('id')
            record['usage'] = data.get('usage')
            choice = data['choices'][0]
            record['finish_reason'] = choice.get('finish_reason')
            message = choice['message']
            record['response_content'] = message.get('content') or ''
            record['response_refusal'] = message.get('refusal')
            if message.get('refusal') or choice.get('finish_reason') == 'content_filter':
                record['response_issue'] = 'refusal'
                raise RuntimeError('Provider refused the response; not a transport-recovery case')
            if not isinstance(record['response_content'],str):
                record['response_issue'] = 'invalid_content_type'
                raise RuntimeError('Expected textual final assistant response')
            if not record['response_content'].strip():
                record['response_issue'] = 'missing_final_content'
                raise RuntimeError('Model returned no visible response')
            if choice.get('finish_reason') == 'length':
                # Official AppWorld ReAct consumes only the first code block.
                # Accept a complete first step, never a partial block, invented
                # closing delimiter, reasoning text, or a truncated Lambda JSON.
                match = (re.search(r'```python\n(.*?)```',record['response_content'],re.S)
                         if getattr(self,'accept_complete_first_code_block',False) and self.role=='agent' else None)
                complete_code = False
                if match:
                    try:
                        ast.parse(match.group(1).strip())
                        complete_code = bool(match.group(1).strip())
                    except SyntaxError:
                        pass
                if not complete_code:
                    raise RuntimeError('Model response was truncated without a complete executable first step')
                delivered = record['response_content'][:match.end()]
                record.update(completed=True,accepted_complete_first_code_block=True,delivered_content=delivered)
                return SimpleNamespace(content=delivered,usage=record['usage'] or {},raw={})
            record['completed'] = True
            return SimpleNamespace(content=record['response_content'], usage=record['usage'] or {}, raw={})
        except Exception as exc:
            self.last_error = type(exc).__name__ + ': ' + str(exc)
            record.setdefault('error', type(exc).__name__ + ': ' + str(exc))
            raise
        finally:
            record['wall_seconds'] = real_counter() - start
            self.pending_records.append(record)
            if self.role == 'agent':
                self.flush()

    def flush(self):
        # Simulator calls run synchronously inside AppWorld's protected API
        # dispatch. Flush their logs only after world.execute has returned;
        # never disable AppWorld's execution restrictions to write a log.
        if self.pending_records:
            with self.output.open('a', encoding='utf-8') as out:
                for record in self.pending_records:
                    out.write(json.dumps(record, ensure_ascii=False) + '\n')
            self.pending_records.clear()
