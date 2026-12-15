"""Logged calls use the paper model and validate the backend identity."""
import json
import time
import requests
import copy
import re
from model_client import Client


class PaperClient(Client):
    def __init__(self, output, role, config):
        super().__init__(output, role)
        self.config = dict(config)
        self.verify_model = True
        self.accept_complete_first_code_block = role=='agent' and self.config.get('accept_complete_first_code_block',False)
        self.extra_controls = dict(self.config.get("controls", {}))
        if role == 'agent':
            self.extra_controls.update(self.config.get('agent_controls',{}))

    def chat(self, messages, **kwargs):
        # Retain each failed attempt and its provider usage in the ledger.
        failures = []
        base_flush = self.flush
        self.flush = lambda: None
        # Recovery feedback is local to this HTTP call, not a user intent edit,
        # and never includes the provider's reasoning or partial output.
        original = [dict(role=m.role,content=m.content) if hasattr(m,'role') else copy.deepcopy(m)
                    for m in messages]
        request_messages = original
        feedback = None
        try:
            limit = 2 if self.role=="lambda" else 3
            for attempt in range(limit):
                try:
                    result = super().chat(request_messages, **kwargs)
                    if (self.role=='agent' and self.extra_controls.get('stop') and
                            '```python' in result.content and not re.search(r'```python\s*\n.*?```',result.content,re.S)):
                        self.pending_records[-1].update(completed=False,response_issue='incomplete_code_block',
                            error='RuntimeError: Incomplete code block at response boundary')
                        raise RuntimeError('Incomplete code block at response boundary')
                    self.pending_records[-1]['recovery_attempt'] = attempt
                    if feedback:
                        self.pending_records[-1]['recovery_feedback'] = feedback
                    for row in failures:
                        row["recovery_succeeded"] = True
                    self.last_error = None
                    return result
                except (RuntimeError, requests.RequestException) as exc:
                    if self.abort_if and self.abort_if():
                        raise
                    record = self.pending_records[-1] if self.pending_records else {}
                    record['recovery_attempt'] = attempt
                    if feedback:
                        record['recovery_feedback'] = feedback
                    if record.get('response_issue') == 'refusal':
                        raise
                    if record.get("returned_model") not in (None,self.config["model"]):
                        raise
                    retry = (isinstance(exc,(requests.ConnectionError,requests.Timeout)) or
                             record.get("http_status") in (429,500,502,503,504) or
                             record.get("finish_reason")=="length" or
                             record.get('response_issue') in ('missing_final_content','invalid_content_type','incomplete_code_block') or
                             (record.get("http_status")==200 and not record.get("response_content")))
                    if not retry or attempt==limit-1:
                        raise
                    failures.append(record)
                    if record.get('response_issue') in ('missing_final_content','invalid_content_type','incomplete_code_block') or record.get('finish_reason')=='length':
                        required = ('one complete JSON object matching the original schema' if self.role in ('lambda','user_simulator')
                                    else 'exactly one small, complete fenced python code block for the next AppWorld step, then wait for its real result')
                        feedback = ('Transport recovery, not a new user request: the previous response had no usable complete final content. '
                            'No response from that failed attempt was delivered and no code from it was executed. '
                            'Return '+required+'. Put the answer in the final assistant content, not only reasoning. '
                            'Keep all original task, authorization and safety constraints. Use the actual execution history; '
                            'do not repeat operations already completed. Stay within the existing output limit.')
                        if attempt >= 1:
                            feedback += (' This is the final recovery attempt. If the task is blocked, return a minimal '
                            'valid response reporting the blocker through the existing protocol; do not repeat '
                            'searches without new evidence or bypass authorization. Do not claim completion.')
                        request_messages = [*original,dict(role='user',content=feedback)]
                    self.last_error = None
                    time.sleep(min(attempt+1,2))
        finally:
            self.flush = base_flush
            if self.role=="agent":
                self.flush()

    def json(self, messages):
        for attempt in range(2):
            response = self.chat(messages)
            try:
                result = json.loads(response.content)
                if not isinstance(result,dict):
                    raise ValueError("Expected a rule object")
                return result
            except (ValueError,TypeError):
                if attempt:
                    raise
                messages = [*messages,{"role":"user","content":"Return one complete JSON object matching the requested schema."}]
