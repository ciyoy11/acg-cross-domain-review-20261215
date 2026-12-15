"""Dedicated, bounded goal synchronization; never modifies native tool schemas."""
from __future__ import annotations
import copy
import json
import os
import time
from pydantic import Field
from .tau_inline_goals import GoalAddition, GoalDelta, normalize_source_quote
from .tau_retail_graph_controller import PreConfirmDecision
from .tau_retail_proactive import ProactiveRetailGraphController
from ..dependency_planner import FullRecomputeDependencyPlanner


class SourcedAddition(GoalAddition):
    source_turn: int = Field(ge=1)
    quote: str = Field(min_length=1)


class SourcedDelta(GoalDelta):
    add: list[SourcedAddition] = Field(default_factory=list)


class GoalSyncError(RuntimeError):
    pass


class BatchedRetailGraphController(ProactiveRetailGraphController):
    inline_goals = False

    def __init__(self, agent, *, variant='incremental', extractor=None):
        super().__init__(agent, extractor=extractor)
        self.variant = variant
        self._dedicated_extract = extractor
        self.goal_sources = {}
        self.sync_errors = 0
        self.goal_model_config = json.loads(os.environ.get('ACG_GOAL_MODEL_CONFIG','{}'))
        if variant == 'full':
            self.mode = 'full'
            self.planner = FullRecomputeDependencyPlanner(agent.recovery_manifest, self._project_witnesses,
                                                          effect_specs_by_tool=self.specs_by_tool)

    def on_user_message(self, user_text, last_assistant_text):
        super().on_user_message(user_text, last_assistant_text)
        if self._pending_user_turns:
            self._pending_user_turns[-1]['last_assistant'] = last_assistant_text or ''
            row = self._pending_user_turns[-1]
            self.goal_sources[row['turn']] = row['user']

    def _request_delta(self, payload):
        if self._dedicated_extract:
            return self._dedicated_extract(payload)
        from tau2.utils import llm_utils
        prompt = ('Extract changes to requested retail writes from user messages only. '
                  'Keep all distinct objects and conditional or incomplete requests. '
                  'conditional=true only means the user wants verification of WHETHER the action is needed; missing parameters alone do not make an action conditional. '
                  'Never mark goals completed; execution receipts do that. '
                  'A change to swap payment parameters is not a separate change-payment goal. '
                  'Use exact user quotes and source turns for additions and resolutions. '
                  'Quotes establish traceability, not authorization. Return one JSON object matching schema: '
                  + json.dumps(SourcedDelta.model_json_schema(), separators=(',', ':')))
        args = copy.deepcopy(self.agent.llm_args or {})
        goal_config = getattr(self, 'goal_model_config', {})
        for key in ('temperature','top_p','max_tokens'):
            if key in goal_config:
                args[key] = goal_config[key]
        args['num_retries'] = 0  # this module owns the bounded retry loop
        args['response_format'] = {'type':'json_object'}
        completion = getattr(llm_utils, 'goal_completion', llm_utils.completion)
        response = completion(model=goal_config.get('requested',self.agent.llm),
            messages=[{'role':'system','content':prompt},
                      {'role':'user','content':json.dumps(payload,ensure_ascii=False)}], **args)
        usage = response.usage.model_dump() if getattr(response, 'usage', None) else {}
        return response.choices[0].message.content or '', usage

    def _validate(self, raw, last_turn):
        obj = SourcedDelta.model_validate_json(raw) if isinstance(raw, str) else SourcedDelta.model_validate(raw)
        delta = obj.model_dump()
        if delta['through_turn'] != last_turn:
            raise ValueError('through_turn does not acknowledge the pending batch')
        for entry in delta['add'] + delta['mark_not_needed'] + delta['mark_cancelled']:
            source = self.goal_sources.get(entry['source_turn'], '')
            if not source or normalize_source_quote(entry['quote']) not in normalize_source_quote(source):
                raise ValueError('Source quote is absent from the specified user message')
        changed = list(delta['confirm_needed'])
        for key in ('mark_not_needed','mark_cancelled'):
            for entry in delta[key]:
                goal = self.goals.get(entry['id'])
                if goal is None or entry['source_turn'] < goal.source_turn:
                    raise ValueError('Resolution references unknown goal or predates it')
            delta[key] = [entry['id'] for entry in delta[key]]
            changed.extend(delta[key])
        if len(changed) != len(set(changed)) or any(gid not in self.goals for gid in changed):
            raise ValueError('Unknown or conflicting goal resolution')
        return delta

    def flush_pending_user_messages(self):
        if not self._pending_user_turns:
            return
        batch = copy.deepcopy(self._pending_user_turns)
        payload = dict(pending_user_turns=batch, current_goals=self._ledger_summary(),
                       referenced_user_messages={str(g.source_turn): self.goal_sources.get(g.source_turn,'')
                           for g in self.goals.values() if g.status=='pending'},
                       observed_orders=[dict(order_id=k,status=v.get('status'),address=v.get('address'),
                                             items=[{key:item.get(key) for key in ('name','item_id','product_id')} for item in v.get('items',[])])
                           for k,v in self._observed_snapshot().get('orders',{}).items()])
        last_error = None
        for attempt in range(2):
            started = time.perf_counter()
            request_payload = copy.deepcopy(payload)
            usage = {}
            raw = None
            try:
                raw, usage = self._request_delta(payload)
                delta = self._validate(raw, batch[-1]['turn'])
            except Exception as exc:
                last_error = f'{type(exc).__name__}: {exc}'
                self.sync_errors += 1
                payload['validation_error'] = last_error
                delta = None
            elapsed = (time.perf_counter()-started)*1000
            self.extractor_calls += 1
            self.extractor_elapsed_ms += elapsed
            self.extractor_total_tokens += int(usage.get('total_tokens') or 0)
            self.agent._append_audit(dict(decision='batched_goal_attempt', attempt=attempt+1,
                through_turn=batch[-1]['turn'], usage=usage, elapsed_ms=elapsed,
                input=request_payload, model=self.goal_model_config.get('requested',self.agent.llm),
                response=raw, error=last_error if delta is None else None))
            if delta is None:
                continue
            # Validation is complete before any state changes. No main-agent retry.
            saved_goals, saved_seq = copy.deepcopy(self.goals), self._goal_seq
            try:
                self._apply_goal_delta(delta, batch, dict(ok=True,elapsed_ms=elapsed,usage=usage))
            except Exception:
                self.goals, self._goal_seq = saved_goals, saved_seq
                self._planner_initialized = False
                raise
            self._pending_user_turns = [row for row in self._pending_user_turns if row['turn'] > batch[-1]['turn']]
            return
        raise GoalSyncError('Goal synchronization failed after two dedicated attempts: '+str(last_error))

    def before_decision_batch(self, message, *, limit=1):
        if self._read_checkpoint:
            self.flush_pending_user_messages()
        if self._pending_user_turns:
            self._read_checkpoint = False
            return [], ''  # ordinary dialogue continues; never ask main model for metadata
        return super().before_decision_batch(message, limit=1)

    def guidance(self, report=None):
        if self.variant != 'no_ordering':
            return super().guidance(report)
        return ('[ACG_PENDING_REQUIREMENTS] User requirements still pending; these are not approvals. '
                + json.dumps([dict(id=g.goal_id,tool=g.tool_name,scope=g.order_id or g.scope_mode,
                                   conditional=g.conditional) for g in self.pending_goals()])) if self.pending_goals() else ''

    def check_before_confirmation(self, mutating_calls):
        self.flush_pending_user_messages()
        if self.variant == 'no_ordering':
            return PreConfirmDecision(action='allow', reason='cross_goal_ordering_disabled')
        return super().check_before_confirmation(mutating_calls)

    def summary_stats(self):
        result = super().summary_stats()
        result['goal_sync_errors'] = self.sync_errors
        result['goal_interface'] = 'dedicated-batched-v1'
        return result
