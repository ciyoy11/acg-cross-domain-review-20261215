"""Goal deltas carried by the ordinary assistant response, never a separate LLM."""
from __future__ import annotations

import json
import re
import unicodedata
import time
from contextlib import contextmanager
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from tau2.data_model.message import AssistantMessage, SystemMessage, ToolMessage
from tau2.agent import llm_agent
from ..transport import inline_local_schema_refs
from .tau_retail_graph_controller import RetailGraphController, RETAIL_WRITE_TOOLS, PreConfirmDecision
from .tau_retail_proactive import ProactiveRetailGraphController

TAG = re.compile(r'<acg_goals>(.*?)</acg_goals>', re.S)
FIELDS = {'through_turn', 'add', 'confirm_needed', 'mark_not_needed', 'mark_cancelled'}
PROTOCOL_VERSION = 'acg-goal-delta-v1'
PROMPT = '''Synchronize pending_user_turns in your normal response, without a registration turn.
Tool calls: include `_acg_goals` on the first call using `goal_delta_schema` below. Text: prepend <acg_goals>JSON</acg_goals> using the same `goal_delta_schema`.
through_turn must acknowledge the latest pending turn. Omitted lists mean no changes in that category; an absent block does NOT mean no changes.
Record every requested write, including conditional requirements and unknown parameters. Add only new or newly grounded goals, never plans or execution-complete claims.
confirm_needed names existing conditional goals now required. mark_not_needed/mark_cancelled require exact user quotes and their source turns. Goal tracking never grants authorization.
Item-swap payment is a parameter of modify_pending_order_items, not a separate modify_pending_order_payment goal.'''


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class GoalAddition(_StrictModel):
    tool: Literal[tuple(sorted(RETAIL_WRITE_TOOLS))]
    scope_mode: Literal['explicit', 'unspecified_order', 'all_pending_orders',
                        'all_delivered_orders', 'current_user'] = 'unspecified_order'
    order_id: str | None = None
    conditional: bool = False
    note: str = ''


class GoalResolution(_StrictModel):
    id: str
    source_turn: int
    quote: str = Field(min_length=1)


class GoalDelta(_StrictModel):
    through_turn: int = Field(ge=1)
    add: list[GoalAddition] = Field(default_factory=list)
    confirm_needed: list[str] = Field(default_factory=list)
    mark_not_needed: list[GoalResolution] = Field(default_factory=list)
    mark_cancelled: list[GoalResolution] = Field(default_factory=list)


def _strip_schema_titles(node: Any) -> Any:
    if isinstance(node, list):
        return [_strip_schema_titles(item) for item in node]
    if not isinstance(node, dict):
        return node
    return {k: _strip_schema_titles(v) for k, v in node.items() if k != 'title'}


def goal_delta_json_schema() -> dict[str, Any]:
    """Single-source-of-truth JSON Schema for GoalDelta without local $ref/$defs."""
    return _strip_schema_titles(inline_local_schema_refs(GoalDelta.model_json_schema()))


_COMPACT_GOAL_DELTA_SCHEMA = json.dumps(
    goal_delta_json_schema(), ensure_ascii=False, separators=(',', ':')
)


class GoalProtocolError(ValueError):
    def __init__(self, code, detail):
        self.code = code
        super().__init__(detail)


def _unique_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise GoalProtocolError('duplicate_key', f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def _reject_json_constant(value):
    raise GoalProtocolError('invalid_json', f'Invalid JSON constant: {value}')


def decode_goal_delta(payload):
    """Decode at most one JSON string, then validate the shared wire schema.

    Defaults apply only inside an explicitly supplied, valid turn acknowledgement.
    This does not validate goal IDs or user evidence; the controller does that.
    """
    if isinstance(payload, str):
        try:
            payload = json.loads(payload, object_pairs_hook=_unique_json_keys,
                                 parse_constant=_reject_json_constant)
        except json.JSONDecodeError as exc:
            raise GoalProtocolError('invalid_json', f'Invalid JSON at position {exc.pos}: {exc.msg}') from exc
    if not isinstance(payload, dict):
        raise GoalProtocolError('expected_object', f'Expected an object after one decode; received {type(payload).__name__}')
    try:
        return GoalDelta.model_validate(payload).model_dump()
    except ValidationError as exc:
        details = ['.'.join(map(str, e['loc'])) + ': ' + e['msg']
                   for e in exc.errors(include_url=False, include_input=False)]
        raise GoalProtocolError('invalid_fields', '; '.join(details)) from exc


def no_extractor(*args, **kwargs):
    raise RuntimeError('Independent extraction is disabled in the inline-goal pilot')


def normalize_source_quote(text):
    """Ignore typography, not words, negation, identifiers, or numeric values."""
    text = unicodedata.normalize('NFC', text).translate(str.maketrans({
        '\u2018': "'", '\u2019': "'", '\u201c': '"', '\u201d': '"',
    }))
    return ' '.join(text.casefold().split())


class InlineGoalMixin:
    inline_goals = True

    def __init__(self, *args, **kwargs):
        kwargs['extractor'] = no_extractor
        super().__init__(*args, **kwargs)
        self.inline_updates = 0
        self.inline_errors = 0
        self.last_inline_error = None
        self.last_inline_error_code = None
        self.inline_protocol_failed = False
        self._goal_user_sources = {}

    def on_user_message(self, user_text, last_assistant_text):
        if self.inline_protocol_failed:
            return
        super().on_user_message(user_text, last_assistant_text)
        if self._pending_user_turns:
            row = self._pending_user_turns[-1]
            self._goal_user_sources[row['turn']] = row['user']

    def flush_pending_user_messages(self):
        # Neither read checkpoints nor completion checks may invoke an extractor.
        return

    def tracking_prompt(self):
        if not self._pending_user_turns:
            return ''
        observed = self._observed_snapshot().get('orders') or {}
        payload = dict(pending_user_turns=self._pending_user_turns,
                       ledger=self._ledger_summary(),
                       observed_orders=[dict(order_id=k, status=v.get('status')) for k,v in observed.items()],
                       previous_parse_error=self.last_inline_error)
        return (PROMPT + '\ngoal_delta_schema=' + _COMPACT_GOAL_DELTA_SCHEMA
                + '\n' + json.dumps(payload, ensure_ascii=False))

    def consume_inline(self, candidate):
        content = candidate.content or ''
        matches = TAG.findall(content)
        carriers = [dict(source='text', type='str') for _ in matches]
        for call in candidate.tool_calls or []:
            if '_acg_goals' in call.arguments:
                payload = call.arguments.pop('_acg_goals')
                if payload is not None:
                    matches.append(payload)
                    carriers.append(dict(source='tool', type=type(payload).__name__,
                                         keys=sorted(payload) if isinstance(payload, dict) else None))
        # Strip private metadata before half-duplex normalization/customer delivery.
        stripped = TAG.sub('', content)
        if '<acg_goals>' in stripped:
            stripped = stripped.split('<acg_goals>', 1)[0]
        candidate.content = stripped.strip() or None
        pending = self._pending_user_turns
        if self.inline_protocol_failed:
            return self.protocol_failure_response()
        if not pending:
            if matches:
                self.agent._append_audit(dict(decision='graph_inline_unsolicited_delta_ignored'))
            return candidate
        try:
            if not candidate.tool_calls and not candidate.content:
                raise GoalProtocolError('empty_response', 'A goal update must accompany a normal reply or tool call, not a registration-only turn')
            if not matches:
                raise GoalProtocolError('missing_delta', 'Missing acg_goals block; pending user update retained')
            parsed_deltas = [decode_goal_delta(m) for m in matches]
            # Deduplicate identical delta payloads repeated across parallel tool calls,
            # while still rejecting conflicting multiple deltas.
            canonical_set = {
                json.dumps(d, sort_keys=True, ensure_ascii=False)
                for d in parsed_deltas
            }
            if len(canonical_set) != 1:
                raise GoalProtocolError('conflicting_deltas', 'Conflicting multiple acg_goals blocks; pending user update retained')
            delta = parsed_deltas[0]
            if type(delta['through_turn']) is not int or delta['through_turn'] != pending[-1]['turn']:
                raise GoalProtocolError('wrong_turn', f'through_turn must be {pending[-1]["turn"]}; received {delta["through_turn"]}')
            for gid in delta['confirm_needed']:
                if not isinstance(gid, str) or gid not in self.goals:
                    raise ValueError('Unknown conditional goal ID')
            # Validate every change before mutating any ledger state. Exact source checks
            # establish traceability, not a proof of natural-language entailment.
            for key in ['mark_not_needed','mark_cancelled']:
                ids = []
                for item in delta[key]:
                    if not isinstance(item, dict) or not isinstance(item.get('id'), str) or item.get('id') not in self.goals:
                        raise ValueError('Resolution needs an existing goal and user evidence')
                    if type(item.get('source_turn')) is not int:
                        raise ValueError('Resolution requires an integer user turn')
                    text = self._goal_user_sources.get(item.get('source_turn'), '')
                    quote = item.get('quote')
                    if not isinstance(quote, str) or not quote.strip() or normalize_source_quote(quote) not in normalize_source_quote(text):
                        raise ValueError('Resolution quote must occur in its actual user message')
                    if item['source_turn'] < self.goals[item['id']].source_turn:
                        raise ValueError('Resolution evidence predates the requirement')
                    ids.append(item['id'])
                delta[key] = ids
            changed = delta['confirm_needed'] + delta['mark_not_needed'] + delta['mark_cancelled']
            if len(changed) != len(set(changed)):
                raise GoalProtocolError('conflicting_resolutions', 'A goal must not have multiple resolutions in one delta')
            batch = list(pending)
            self._apply_goal_delta(delta, batch, dict(ok=True, elapsed_ms=0, usage={}, inline=True))
            self._pending_user_turns.clear()
            self.inline_updates += 1
            self.last_inline_error = None
            self.last_inline_error_code = None
            self.agent._append_audit(dict(decision='graph_inline_delta_applied', through_turn=delta['through_turn'], delta=delta))
        except (ValueError, TypeError, KeyError) as exc:
            self.inline_errors += 1
            self.last_inline_error = str(exc)
            self.last_inline_error_code = getattr(exc, 'code', 'invalid_reference')
            self.agent._append_audit(dict(decision='graph_inline_delta_error', error=str(exc),
                                         code=self.last_inline_error_code, carriers=carriers,
                                         protocol=PROTOCOL_VERSION, through_turn=pending[-1]['turn']))
        return candidate

    def protocol_failure_response(self):
        return AssistantMessage.text(
            "A system error prevented me from reliably processing your latest request. "
            "I have not dispatched the pending changes. Repeating your identity or confirmation will not fix this technical issue.",
            raw_data={'goal_protocol': dict(version=PROTOCOL_VERSION, failure=True,
                                           code=self.last_inline_error_code,
                                           error=self.last_inline_error)})

    def check_before_confirmation(self, mutating_calls):
        if self._pending_user_turns:
            return PreConfirmDecision(action='redirect_agent', reason='unprocessed_user_update',
                message='Synchronize the pending user requirement delta (pass _acg_goals on your first tool call, '
                        'or prepend <acg_goals>JSON</acg_goals> in a text reply) before proposing a write. '
                        'Do not infer no change from a missing block. ' + (self.last_inline_error or ''),
                audit=dict(decision='graph_inline_write_wait'))
        return super().check_before_confirmation(mutating_calls)


class InlineRetailGraphController(InlineGoalMixin, RetailGraphController):
    pass


class InlineProactiveRetailGraphController(InlineGoalMixin, ProactiveRetailGraphController):
    pass


@contextmanager
def inline_tool_schemas(controller):
    """Expose lightweight _acg_goals carrier on tools without repeating nested schemas.

    The exact GoalDelta schema is derived once from GoalDelta.model_json_schema()
    and delivered in tracking_prompt(), avoiding 16x nested schema duplication and
    $defs/$ref/anyOf incompatibilities on OpenAI-compatible gateways.
    """
    agent = controller.agent
    original = agent.tools
    if not controller._pending_user_turns:
        yield
        return
    presented = []
    for tool in original:
        clone = tool.model_copy()
        clone.params = create_model('GoalAware_' + tool.name, __base__=tool.params,
            acg_goal_delta=(dict[str, Any], Field(default=None, alias='_acg_goals',
                description='Private acg-goal-delta-v1 JSON object matching goal_delta_schema in the system prompt; include on first call only. Removed before tool execution.')))
        presented.append(clone)
    agent.tools = presented
    try:
        yield
    finally:
        agent.tools = original


def _raw_generation(controller, state):
    agent = controller.agent
    return llm_agent.generate(model=agent.llm, tools=agent.tools,
                              messages=state.system_messages + state.messages,
                              call_name='agent_response', **agent.llm_args)


def _account_attempts(candidate, attempts):
    """Expose every generation's cost even when its unsent draft is replaced."""
    candidate.usage = {key: sum((a.usage or {}).get(key, 0) or 0 for a in attempts)
                       for key in set().union(*(set(a.usage or {}) for a in attempts))}
    candidate.cost = sum(a.cost or 0 for a in attempts)
    candidate.generation_time_seconds = sum(a.generation_time_seconds or 0 for a in attempts)
    raw = dict(candidate.raw_data or {})
    raw['goal_protocol'] = {**raw.get('goal_protocol', {}), 'version': PROTOCOL_VERSION,
                            'generation_attempts': len(attempts),
                            'format_retries': max(0, len(attempts) - 1)}
    candidate.raw_data = raw
    return candidate


def generate_with_inline(controller, ordinary_generate, message, state, *, reason='ordinary'):
    """The only model-to-ledger boundary, including read/text/closing drafts.

    One ordinary generation; one correction only on invalid output. No tool from
    a rejected draft is dispatched. Exhaustion latches until runtime reset.
    """
    if controller.inline_protocol_failed:
        return controller.protocol_failure_response()
    attempts = []
    started = time.perf_counter()
    for attempt in range(2):
        text = controller.tracking_prompt()
        if attempt:
            text += ('\n[ACG_GOAL_FORMAT_ERROR] The previous draft was not delivered and none of its tools ran. '
                     'Correct the reported error and return your normal reply/tool calls with a valid delta. '
                     'Do not ask the user to repeat or confirm. Only use empty lists if the pending messages truly make no changes. '
                     'Latest through_turn=' + str(controller._pending_user_turns[-1]['turn']) +
                     '; error=' + str(controller.last_inline_error))
        hint = SystemMessage(role='system', content=text) if text else None
        if hint:
            state.system_messages.append(hint)
        try:
            with inline_tool_schemas(controller):
                candidate = ordinary_generate(message, state) if attempt == 0 else _raw_generation(controller, state)
            controller.agent._append_audit(dict(decision='main_model_generation',
                                                reason=reason if attempt == 0 else 'goal_format_retry'))
        except (json.JSONDecodeError, ValidationError) as exc:
            # Tau decodes the OUTER tool arguments before returning a message.
            # A failure there has no usable draft to correct or dispatch. Keep
            # it distinct from goal validation and do not invent missing usage.
            controller.inline_protocol_failed = True
            controller.last_inline_error_code = 'provider_message_decode_error'
            controller.last_inline_error = 'Provider response could not be converted to a valid assistant message: ' + type(exc).__name__
            controller.agent._append_audit(dict(decision='main_model_generation', reason=reason,
                                                response_decode_failed=True))
            controller.agent._append_audit(dict(decision='graph_inline_protocol_failure', protocol=PROTOCOL_VERSION,
                code=controller.last_inline_error_code, error=controller.last_inline_error,
                attempts=attempt + 1, accounting_incomplete=True))
            failed = controller.protocol_failure_response()
            failed.raw_data['goal_protocol'].update(generation_attempts=attempt + 1,
                format_retries=attempt, accounting_incomplete=True)
            failed.generation_time_seconds = time.perf_counter() - started
            # Usage remains unknown; transport-level logs remain the accounting source.
            return failed
        finally:
            if hint:
                state.system_messages.remove(hint)
        # Snapshot accounting before parse/normalization mutates the response.
        attempts.append(candidate.model_copy(deep=True))
        candidate = controller.consume_inline(candidate)
        if not controller._pending_user_turns:
            return _account_attempts(candidate, attempts)
        if attempt == 0 and candidate.tool_calls:
            # These are INTERNAL error receipts, not observations of actual tools.
            rejected = candidate.model_copy(update={'content': None})
            state.messages.append(rejected)
            state.messages.extend(ToolMessage(id=call.id, role='tool', error=True,
                content='[ACG_GOAL_FORMAT_ERROR] NOT EXECUTED: ' + str(controller.last_inline_error),
                requestor='assistant') for call in candidate.tool_calls)
    controller.inline_protocol_failed = True
    controller.agent._append_audit(dict(decision='graph_inline_protocol_failure', protocol=PROTOCOL_VERSION,
                                        code=controller.last_inline_error_code,
                                        error=controller.last_inline_error, attempts=len(attempts)))
    return _account_attempts(controller.protocol_failure_response(), attempts)


def generate_inline_draft(controller, state, *, reason):
    """Generate an internal review without inventing another user message."""
    return generate_with_inline(controller, lambda _message, st: _raw_generation(controller, st),
                                None, state, reason=reason)
