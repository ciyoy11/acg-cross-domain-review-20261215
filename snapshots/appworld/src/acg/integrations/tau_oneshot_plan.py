"""Required one-submission analysis for multiple writes; no dialogue ledger.

Only reads selected while answering this explicit request can be dispatched.
Action nodes persist through replies and submissions. Updates and cancellations
touch named/unambiguously matched actions; omission never cancels another action.
"""
import copy
import json
import re
import time
import uuid
from jsonschema.exceptions import ValidationError

from tau2.environment.tool import Tool
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from .tau_retail_graph_controller import RetailGraphController, TrackedGoal, graph_arguments

MULTI_ACTION_INSTRUCTION = """Authenticate first using native tools. For multiple requested
write operations or an all-matching-orders request, call analyze_actions as soon as each requested action has a concrete resource ID or a supported collection scope.
Before that, use native reads to identify the target orders; after that, submit before further
evidence/product reads or writes; omit unknown arguments. One native write containing several
items is one action: no analysis. Collection scopes discover candidates, not consent
to change all; submit one scope entry even when its matching order count is unknown.
Never split it merely to increase the list length. Keep selective actions conditional until selected. Ask grouped missing
inputs together where suitable. Follow later user changes and native ACG confirmation;
analysis grants no authority. Later analyze_actions calls update only the supplied actions;
unmentioned actions remain. Use operation=cancel to withdraw an action, operation=add
for a distinct new action, and action_id only when the tool/target is ambiguous.
Ordinary native calls can bind missing or changed parameters to a unique pending action.
Cancel by operation=cancel and action_id alone. Never solicit CONFIRM in chat.
Only the trusted form can obtain approval. After any other reply the form expires.
Answer questions, apply edits or cancellations first. To show a fresh form, propose
the native write when requested. Partial refunds are not final totals."""


class HandoffNotReady(ValueError):
    """Target discovery is normal model work, not a malformed action protocol."""


def analyze_actions(actions: list[dict]) -> dict:
    """Analyze related writes after authentication. Call alone, once per group.

    Args:
        actions: Initial actions or subsequent per-action edits; omission preserves others.
            Tool and known native args; omit unknowns. Optional scope selects
            all_pending_orders/all_delivered_orders (one entry may cover many orders);
            conditional marks unselected actions. operation=cancel withdraws an existing
            action (action_id alone suffices with operation=cancel). operation=add
            creates a distinct one. Optional action_id disambiguates.
            A single new concrete action needs no cross-action analysis.
    """
    raise RuntimeError('Local analysis must be intercepted before environment dispatch')


def forbidden_extractor(*args, **kwargs):
    raise AssertionError('One-shot analysis never calls an extractor')


class ActionPlanTool(Tool):
    @property
    def openai_schema(self):
        schema = super().openai_schema
        action_schema = schema['function']['parameters']['properties']['actions']
        action_schema.update(minItems=1, maxItems=32)
        action_schema['items'] = {
            'type': 'object', 'additionalProperties': False,
            'properties': {
                'tool': {'type': 'string'},
                'known_args': {'type': 'object', 'description': 'Native tool arguments; omit unknown values'},
                'scope': {'type': 'string', 'enum': ['explicit', 'all_pending_orders', 'all_delivered_orders']},
                'action_id': {'type': 'string', 'description': 'Existing action ID, only if disambiguation is needed'},
                'operation': {'type': 'string', 'enum': ['upsert', 'add', 'cancel'], 'default': 'upsert'},
                'conditional': {'type': 'boolean', 'description': 'Only execute if later verification says needed'}},
            'anyOf': [
                {'required': ['tool', 'known_args']},
                {'required': ['operation', 'action_id'],
                 'properties': {'operation': {'enum': ['cancel']}}},
            ]}
        return schema


class OneShotPlan:
    def __init__(self, agent, ordering=True, *, auto_reads=True, auto_advance_ready=None):
        self.agent = agent
        self.ordering = ordering
        self.auto_reads = bool(auto_reads)
        self.auto_advance_ready = bool(ordering) if auto_advance_ready is None else bool(auto_advance_ready)
        self.controller = None
        self.tried_reads = set()
        self.active_read_id = None
        self.submission = 0
        self.analysis_mode = None
        self.consequence_cache = {}
        self.snapshot = {}
        self.retained_controller = None
        self.advanced_call_to_goal = {}
        self.last_completed_call_id = None
        self.execution_results = {}
        self._next_goal_id = 1
        self._cross_action = False
        self.authentication_handoff_sent = False
        self.unconfirmed_proposals = set()
        self.paused_call = None
        self.redisplaying = False

    @staticmethod
    def _proposal_key(gid, tool, arguments):
        return (gid, tool, json.dumps(graph_arguments(arguments), sort_keys=True))

    def confirmation_summary(self, call):
        """Summarize the recorded queue without disclosing unverified targets."""
        c = self.controller or self.retained_controller
        current = self.advanced_call_to_goal.get(call.candidate_id)
        intro = ('Each change is confirmed separately. Only the exact action below '
                 'is up for approval. To approve, send CONFIRM alone without extra text.')
        if self.redisplaying:
            intro = ('The previous form had expired. Your last reply did not authorize '
                     'or execute a change. This is a fresh request. ' + intro)
        if not c or current not in c.goals:
            return intro
        from .tau_plan_evidence import COLLECTION_STATUS
        goals = [g for g in c.goals.values() if g.scope_mode not in COLLECTION_STATUS
                 and g.status in {'pending', 'completed', 'outcome_unconfirmed'}]
        if not any(g.goal_id == current for g in goals):
            return intro
        a = self.agent
        expanding = any(g.scope_mode in COLLECTION_STATUS and g.status == 'pending'
                        for g in c.goals.values()) and (
            a.presented_user_id not in a.observed_user_ids or
            not set(c._known_user_order_ids).issubset(a.observed_order_ids))
        if len(goals) < 2 and not expanding:
            return intro
        report = c.last_report if self.ordering else None
        done = sum(g.status == 'completed' for g in goals)
        unverified = {r['action_id'] for r in self.execution_results.values() if r['error']}
        uncertain = expanding or any(g.conditional or (g.status == 'pending' and g.goal_id in unverified)
                                    for g in goals)
        heading = ('Known actions so far (scope still open)' if uncertain else
                   f'Current step {done + 1} of {len(goals)} recorded actions')
        lines = [intro, heading + '. Other actions are shown for context only.']
        for g in goals:
            label = g.tool_name.replace('_', ' ')
            oid = g.order_id
            if (oid and oid in a.observed_order_ids and re.fullmatch(r'#W[0-9]+', oid)
                    and a.presented_user_id and
                    a.state_cache.get('orders', {}).get(oid, {}).get('user_id') == a.presented_user_id):
                label += ' ' + oid
            if g.goal_id == current:
                status = 'confirm now'
            elif g.status != 'pending':
                status = g.status.replace('_', ' ')
            elif g.goal_id in unverified:
                status = 'previous outcome unconfirmed'
            elif g.conditional:
                status = 'awaiting selection'
            elif self._proposal_key(g.goal_id, g.tool_name, g.known_arguments) in self.unconfirmed_proposals:
                status = 'on hold'
            elif report and g.goal_id in report.blocked_by_cycle:
                status = 'blocked by conflict'
            elif report and g.goal_id not in report.ordering_unblocked_frontier:
                status = 'waiting for prerequisites'
            else:
                status = 'pending'
            lines.append(f'- {label} ({status})')
        return '\n'.join(lines)

    def hold_unconfirmed_calls(self, calls):
        """Stop automatic repetition of an unconfirmed proposal, not its goal.

        Native model proposals can still request confirmation after dialogue.
        Changed arguments form a new proposal; reads and unchanged resubmission do not.
        """
        for call in calls:
            gid = self.advanced_call_to_goal.pop(call.id, None)
            self.paused_call = (gid, copy.deepcopy(call), self.agent.presented_user_id)
            self.unconfirmed_proposals.add(self._proposal_key(gid, call.name, call.arguments))
            self.agent._append_audit(dict(decision='oneshot_unconfirmed_proposal_held',
                goal_id=gid, tool=call.name, call_id=call.id))

    def take_paused_call(self):
        """Recheck one unchanged proposal after clarification, never its authority."""
        paused, self.paused_call = self.paused_call, None
        if not paused:
            return None
        gid, call, uid = paused
        if not uid or uid != self.agent.presented_user_id:
            return None
        c = self.controller or self.retained_controller
        if gid is not None:
            g = c.goals.get(gid) if c else None
            if (not g or g.status != 'pending' or g.conditional or g.tool_name != call.name
                    or g.known_arguments != graph_arguments(call.arguments)):
                return None
        elif c and any(g.status == 'pending' for g in c.goals.values()):
            return None
        call.id = 'oneshot_review_' + uuid.uuid4().hex[:16]
        if gid is not None:
            self.advanced_call_to_goal[call.id] = gid
        if self.before_write([call]):
            self.advanced_call_to_goal.pop(call.id, None)
            return None
        return call

    def record_result(self, call, value, *, error):
        """Retain native receipts independently of the active scheduling frontier.

        Receipt IDs are idempotent. Error means outcome unconfirmed, never success.
        Raw payloads stay here and in native tool history; feedback only references
        them, rather than copying potentially large results into every model turn.
        """
        if call.id in self.execution_results:
            return
        self.execution_results[call.id] = {
            'action_id': self.advanced_call_to_goal.get(call.id),
            'tool': call.name, 'arguments': copy.deepcopy(call.arguments),
            'error': bool(error), 'result': copy.deepcopy(value),
        }

    def clear(self):
        self.controller = None
        self.analysis_mode = None
        self.active_read_id = None

    def retain(self):
        if self.controller is not None:
            self.retained_controller = self.controller
        self.clear()

    def _activate(self):
        self.controller = self.controller or self.retained_controller
        self.analysis_mode = 'analyze' if self._cross_action else 'native_single_action'
        return self.controller

    def _match(self, goals, tool, args, scope='explicit', action_id=None, *, include_terminal=False):
        if action_id is not None:
            g = goals.get(action_id)
            if g is None or g.tool_name != tool:
                raise ValueError(f'Unknown action_id or wrong tool: {action_id}')
            return g
        matches = [g for g in goals.values() if g.tool_name == tool
                   and (g.status == 'pending' or include_terminal)]
        if scope in {'all_pending_orders', 'all_delivered_orders'}:
            matches = [g for g in matches if g.scope_mode == scope]
        else:
            matches = [g for g in matches if g.scope_mode not in {'all_pending_orders', 'all_delivered_orders'}]
            target = args.get('order_id') or args.get('user_id')
            if target:
                exact = [g for g in matches if (g.order_id or g.user_id) == target]
                matches = exact or [g for g in matches if not (g.order_id or g.user_id)]
        pending = [g for g in matches if g.status == 'pending']
        if pending: matches = pending
        if len(matches) > 1:
            exact = [g for g in matches if g.known_arguments == args]
            if len(exact) == 1:
                return exact[0]
            raise ValueError('Ambiguous action: provide its existing action_id; no actions were changed')
        return matches[0] if matches else None

    def _invalidate(self, goals):
        """Invalidate the native authority, never the whole observed session."""
        for g in goals:
            adapter = self.agent.adapter
            had_pending = adapter.pending is not None
            adapter.invalidate_action(g.tool_name, g.known_arguments)
            if had_pending and adapter.pending is None:
                self.agent.pending_candidate = None
                self.agent.pending_calls = {}
            if adapter.pending_repair is None:
                self.agent.pending_repair_candidate = None
                self.agent.pending_repair_calls = {}
            for key in list(self.consequence_cache):
                branch = json.loads(key)
                if branch[0] == g.tool_name and branch[1] == g.known_arguments:
                    del self.consequence_cache[key]

    def bind_call(self, call, *, completed=False):
        c = self.controller or self.retained_controller
        if c is None:
            return
        args = graph_arguments(call.arguments)
        call_id = getattr(call, 'id', None)
        explicit_gid = self.advanced_call_to_goal.get(call_id) if call_id else None
        if explicit_gid and explicit_gid in c.goals and c.goals[explicit_gid].status == 'pending':
            matches = [c.goals[explicit_gid]]
        else:
            try:
                g = self._match(c.goals, call.name, args)
            except ValueError:
                g = None
                self.agent._append_audit(dict(decision='unified_binding_ambiguous', tool=call.name))
            matches = [g] if g is not None else []
        if len(matches) != 1:
            if matches:
                self.agent._append_audit(dict(decision='unified_binding_ambiguous', tool=call.name))
            return
        g = matches[0]
        if any(k in g.known_arguments and g.known_arguments[k] != v for k, v in args.items()):
            self._invalidate([g])
        g.known_arguments.update(args)
        if call_id and not completed:
            self.advanced_call_to_goal[call_id] = g.goal_id
        g.order_id = args.get('order_id', g.order_id)
        g.user_id = args.get('user_id', g.user_id)
        if g.order_id:
            g.scope_mode = 'explicit'
        if completed:
            g.status = 'completed'
            if call_id:
                self.last_completed_call_id = call_id
                self.advanced_call_to_goal.pop(call_id, None)
        c._sync_planner()
        self.agent._append_audit(dict(decision='unified_action_bound', goal=g.goal_id,
            tool=call.name, completed=completed, arguments=args))

    def submit(self, payload):
        example = ('Expected {"actions":[{"tool":"<write tool>","known_args":{}}]} '
                   'with the known target, or {"actions":[{"operation":"cancel","action_id":"<existing ID>"}]}. '
                   'For a single concrete write, use its native tool directly.')
        if not isinstance(payload, dict) or set(payload) != {'actions'}:
            raise ValueError(example)
        actions = copy.deepcopy(payload['actions'])
        if not isinstance(actions, list) or not 1 <= len(actions) <= 32:
            raise ValueError('Expected 1..32 actions. ' + example)
        c = self.controller or self.retained_controller
        existing = c.goals if c is not None else {}
        # Validate the complete request before invoking any construction API.
        for row in actions:
            if not isinstance(row, dict) or set(row) - {'tool','known_args','conditional','scope','operation','action_id'}:
                raise ValueError('Invalid action description')
            if 'action_id' in row and (not isinstance(row['action_id'], str) or not row['action_id'].strip()):
                raise ValueError('action_id must be a nonempty string')
            if row.get('operation') == 'cancel' and 'action_id' in row:
                target = existing.get(row['action_id'])
                if target is None:
                    raise ValueError('Unknown action_id for cancellation')
                row.setdefault('tool', target.tool_name)
                row.setdefault('known_args', {})
                if (row['tool'] != target.tool_name or row.get('scope', target.scope_mode) != target.scope_mode
                        or not isinstance(row['known_args'], dict)
                        or any(k not in target.known_arguments or target.known_arguments[k] != v
                               for k, v in graph_arguments(row['known_args']).items())):
                    raise ValueError('Cancellation conflicts with action_id. Supply only operation and action_id.')
            native = next((t for t in self.agent.tools if t.name == row.get('tool')), None)
            if native is None or row.get('tool') not in self.agent.mutating_tool_names:
                raise ValueError('Use a registered native write tool')
            import jsonschema
            args = row.get('known_args', {})
            schema = copy.deepcopy(native.openai_schema['function']['parameters'])
            schema.pop('required', None)
            schema['additionalProperties'] = False
            jsonschema.validate(args, schema)
            if type(row.get('conditional', False)) is not bool: raise ValueError('conditional must be boolean')
            if row.get('operation', 'upsert') not in {'upsert', 'add', 'cancel'}:
                raise ValueError('operation must be upsert, add or cancel')
            if row.get('operation') == 'add' and 'action_id' in row:
                raise ValueError('A new action cannot reuse an existing action_id')
            scope = row.get('scope', 'explicit')
            if scope not in {'explicit','all_pending_orders','all_delivered_orders'}: raise ValueError('Unsupported scope')
            if scope != 'explicit' and str(args.get('order_id', '')).strip():
                raise ValueError('Use scope or order_id')
        unresolved = []
        for index, row in enumerate(actions):
            if row.get('operation') == 'cancel': continue
            tool, args = row['tool'], row.get('known_args', {})
            scope = row.get('scope', 'explicit')
            if scope in {'all_pending_orders', 'all_delivered_orders'} and self.agent.presented_user_id:
                continue
            match = None if row.get('operation') == 'add' else self._match(
                existing, tool, args, scope, row.get('action_id'))
            merged = {**(match.known_arguments if match else {}), **args}
            entry = self.agent.recovery_manifest.get('tools', {}).get(tool)
            spec = self.agent._load_spec(entry, None) if entry else {}
            keys = spec.get('authorization_scope', {}).get('arguments', [])
            if not keys:
                native = next(t for t in self.agent.tools if t.name == tool)
                keys = [k for k in native.openai_schema['function']['parameters'].get('required', [])
                        if k in {'order_id', 'user_id'}]
            if not keys or any(not isinstance(merged.get(k), str) or not merged[k].strip() for k in keys):
                unresolved.append({'index': index, 'tool': tool, 'target_arguments': keys})
        if unresolved:
            raise HandoffNotReady(json.dumps({'status': 'needs_target_discovery', 'actions': unresolved,
                'instruction': 'Identify these targets using normal native queries, or supply a supported collection scope that actually matches the request. Preserve every user requirement; do not broaden selective requests. Resubmit when targets are ready; other execution parameters may remain unknown.'}))
        staged = copy.deepcopy(existing)
        allocated = self._next_goal_id
        touched = set()
        prior_pending = any(g.status == 'pending' for g in existing.values())
        unique, seen = [], set()
        for row in actions:
            tool, args = row['tool'], row.get('known_args', {})
            native = next(t for t in self.agent.tools if t.name == tool)
            required = set(native.openai_schema['function']['parameters'].get('required', []))
            spec = (c.specs_by_tool.get(tool, {}) if c is not None else {})
            if not spec:
                entry = self.agent.recovery_manifest.get('tools', {}).get(tool)
                if entry is not None:
                    spec = self.agent._load_spec(entry, None)
            declaration = spec.get('authorization_scope', {})
            concrete_resource = (declaration.get('lifecycle', 'resource') == 'resource'
                and bool(declaration.get('arguments')) and required <= set(args))
            collection = row.get('scope') in {'all_pending_orders', 'all_delivered_orders'}
            # Preserve partial/ambiguous intentions and repeatable new-effect actions.
            # Identical fully specified resource edits or collection templates can share one node.
            key = json.dumps([tool, row.get('scope', 'explicit'), graph_arguments(args),
                              row.get('conditional', False), row.get('operation', 'upsert'), row.get('action_id')], sort_keys=True)
            if key in seen:
                self.agent._append_audit(dict(decision='oneshot_identical_submission_deduplicated', tool=tool))
                continue
            if concrete_resource or collection or row.get('action_id'): seen.add(key)
            unique.append(row)
        for row in unique:
            tool = row.get('tool')
            args = copy.deepcopy(row.get('known_args', {}))
            cond = row.get('conditional', False)
            scope = row.get('scope', 'explicit')
            # Planning-only placeholder normalization. Keep the original submission
            # intact for audit; never change native execution arguments.
            if scope in {'all_pending_orders', 'all_delivered_orders'} and isinstance(args.get('order_id'), str) and not args['order_id'].strip():
                args = {k: v for k, v in args.items() if k != 'order_id'}
                self.agent._append_audit(dict(decision='oneshot_empty_scope_target_omitted',
                    tool=tool, field='order_id', scope=scope))
            args = graph_arguments(args)
            if scope != 'explicit' and 'order_id' in args:
                raise ValueError('Use either a collection scope or a concrete order_id')
            operation = row.get('operation', 'upsert')
            matched = None if operation == 'add' else self._match(
                existing, tool, args, scope, row.get('action_id'), include_terminal=operation == 'cancel')
            if matched is not None and matched.goal_id in touched:
                raise ValueError('An action may be edited only once in the same submission')
            if operation == 'cancel':
                if matched is None:
                    raise ValueError('Cancellation must identify an existing pending action')
                if matched.status == 'pending':
                    staged[matched.goal_id].status = 'cancelled_by_user'
                touched.add(matched.goal_id)
                continue
            if matched is not None and matched.status != 'pending':
                raise ValueError('Completed/cancelled actions are history; use operation=add for a new action')
            if matched is None and operation == 'upsert' and any(
                    old.tool_name == tool and old.scope_mode == scope and old.status != 'pending'
                    and old.known_arguments == args for old in existing.values()):
                raise ValueError('This action is already in history. Use operation=add only for a new request.')
            if matched is not None:
                g = staged[matched.goal_id]
                g.known_arguments.update(args)
                if 'conditional' in row: g.conditional = cond
                if 'scope' in row: g.scope_mode = scope
                g.order_id = g.known_arguments.get('order_id', g.order_id)
                g.user_id = g.known_arguments.get('user_id', g.user_id)
                if g.order_id: g.scope_mode = 'explicit'
                touched.add(g.goal_id)
                continue
            oid = args.get('order_id')
            uid = args.get('user_id')
            gid = f'a{allocated}'
            allocated += 1
            staged[gid] = TrackedGoal(goal_id=gid, tool_name=tool,
                scope_mode=scope if scope != 'explicit' else ('explicit' if oid else ('current_user' if uid else 'unspecified_order')),
                order_id=oid, user_id=uid, conditional=cond, known_arguments=args)
            touched.add(gid)
        # A collection edit/cancellation applies to its pending children, never
        # to completed history; omitted sibling actions remain the same objects.
        for gid in list(touched):
            parent = staged[gid]
            for child in staged.values():
                if child.parent_template_id == gid and child.status == 'pending':
                    if parent.status == 'cancelled_by_user': child.status = parent.status
                    else: child.known_arguments.update(parent.known_arguments)
                    touched.add(child.goal_id)
        changed = [gid for gid in touched if gid not in existing or staged[gid] != existing[gid]]
        dispatched = self.agent.executed_by_call_id
        if any(gid in changed and cid in dispatched for cid, gid in self.advanced_call_to_goal.items()):
            raise ValueError('An action has already been dispatched; wait for its receipt instead of rewriting its history')
        maintenance = getattr(self.agent, 'maintenance', None)
        if maintenance is not None:
            from types import SimpleNamespace
            calls = [SimpleNamespace(name=staged[gid].tool_name, arguments=staged[gid].known_arguments)
                     for gid in changed if staged[gid].status == 'pending']
            notice = maintenance.before_candidate(calls) if calls else None
            if notice: raise ValueError('Specification checks unavailable: ' + notice)
        if c is None:
            c = RetailGraphController(self.agent, extractor=forbidden_extractor)
        self._invalidate([existing[gid] for gid in changed if gid in existing])
        for cid, gid in list(self.advanced_call_to_goal.items()):
            if gid in changed: self.advanced_call_to_goal.pop(cid)
        for gid in changed:
            if gid in c.goals:
                c.goals[gid].__dict__.update(copy.deepcopy(staged[gid].__dict__))
            else:
                c.goals[gid] = staged[gid]
        self.controller = c
        self.retained_controller = c
        self._next_goal_id = allocated
        if not changed:
            self._activate()
            self.agent._append_audit(dict(decision='oneshot_submission_unchanged',
                submission=self.submission, actions=copy.deepcopy(payload['actions'])))
            return
        self.paused_call = None
        pending = [g for g in c.goals.values() if g.status == 'pending']
        multi = len(pending) > 1 or any(g.scope_mode in {'all_pending_orders','all_delivered_orders'} for g in pending)
        self._cross_action = (self._cross_action if prior_pending else False) or multi
        self.analysis_mode = 'analyze' if self._cross_action else 'native_single_action'
        self.active_read_id = None
        self.submission += 1
        self.agent._append_audit(dict(decision='oneshot_submission_accepted',
            submission=self.submission, actions=copy.deepcopy(payload['actions']),
            changed_actions=changed, planned_action_count=len(pending), analysis_mode=self.analysis_mode))

    def before_write(self, calls):
        """The same retained constraints cover model and program candidates."""
        c = self.controller or self.retained_controller
        if c is None or not self.ordering:
            return None
        if not any(g.status == 'pending' for g in c.goals.values()):
            return None  # A later independent single action keeps the native path.
        matched = []
        for call in calls:
            try:
                g = self._match(c.goals, call.name, graph_arguments(call.arguments))
            except ValueError as error:
                return str(error)
            if g is None:
                return 'Update the existing plan through analyze_actions before adding this write; omitted actions are retained.'
            self.bind_call(call)
            matched.append(g)
        self._activate()
        self._refresh_graph()
        allowed = set(c.last_report.ordering_unblocked_frontier)
        blocked = [g.goal_id for g in matched if g.goal_id not in allowed or g.conditional]
        if blocked:
            self.agent._append_audit(dict(decision='oneshot_order_redirect', actions=blocked,
                                          allowed=sorted(allowed)))
            return ('Current graph blocks these actions: ' + ', '.join(blocked)
                + '. Follow prerequisites; fill/update their known arguments via analyze_actions. '
                + 'Do not execute a later action while an earlier one lacks parameters.')
        return None

    def _refresh_graph(self):
        from .tau_plan_evidence import ground_collections
        c = self.controller
        ground_collections(c)
        snapshot = c._observed_snapshot()
        patches = {(collection, key): value for collection, rows in snapshot.items()
                   if isinstance(rows, dict) for key, value in rows.items()
                   if self.snapshot.get(collection, {}).get(key) != value}
        for collection, rows in self.snapshot.items():
            for key in rows:
                if key not in snapshot.get(collection, {}): patches[(collection, key)] = None
        report, _ = c._sync_planner(state_patches=patches or None)
        self.snapshot = copy.deepcopy(snapshot)
        return report

    def on_spec_installed(self, tool):
        if self.paused_call and self.paused_call[1].name == tool:
            self.paused_call = None
        # Keep unrelated cached evidence and consequence branches.
        for key in list(self.consequence_cache):
            if json.loads(key)[0] == tool: del self.consequence_cache[key]
        # A new specification starts a new repair attempt; preserve facts, not
        # the old specification's exhausted read-attempt suppression.
        self.tried_reads.clear()
        controllers = {id(c): c for c in (self.controller, self.retained_controller) if c is not None}
        for c in controllers.values():
            entry = self.agent.recovery_manifest['tools'][tool]
            c.specs_by_tool[tool] = copy.deepcopy(dict(self.agent._load_spec(entry, None)))
            from ..dependency_planner import DomainTransitionModel
            c.planner.transition_model = DomainTransitionModel(self.agent.recovery_manifest,
                effect_specs_by_tool=c.specs_by_tool)
            # Retain evidence and goals. Revalidate all planning impacts because
            # transition recoverability may depend on another tool's policy.
            c._planner_initialized = False
            c.last_report = None
        self.agent._append_audit(dict(decision='unified_spec_refreshed', tool=tool,
                                      authorization_granted=False))

    def analyze(self):
        c = self.controller
        if self.analysis_mode == 'native_single_action':
            self.agent._append_audit(dict(decision='oneshot_single_action_passthrough',
                                         submission=self.submission))
            return {'status': 'native_single_action',
                    'note': 'One concrete action needs no cross-action analysis. Continue native queries/dialogue and ACG confirmation; do not add actions to fill the list. No authorization granted.'}, None
        t = time.perf_counter()
        # Refresh strictly from current observed state. Never read a hidden database.
        from .tau_plan_evidence import summarize_inputs_and_refunds
        report = self._refresh_graph()
        advice = {'actions': {gid: {'tool': g.tool_name, 'known_args': g.known_arguments,
                                   'conditional': g.conditional, 'status': g.status} for gid, g in c.goals.items()},
                  'note': 'Advisory snapshot only. Follow later user changes; native confirmation remains required.'}
        if self.ordering:
            advice.update(before=report.hard_precedence_edges,
                          uncertain=report.uncertainty_holds,
                          conflicts=report.blocked_by_cycle,
                          frontier=report.ordering_unblocked_frontier)
        advice['execution_receipts'] = [
            {'call_id': cid, 'action_id': r['action_id'], 'tool': r['tool'],
             'status': 'outcome_unconfirmed' if r['error'] else 'tool_reported_success'}
            for cid, r in self.execution_results.items()]
        advice['missing'] = {k: list(v.missing_atoms) for k, v in c.planner._probes.items()}
        advice.update(summarize_inputs_and_refunds(c, self.consequence_cache))
        generated_reads = {}
        from ..dependency_planner import ReadCandidate
        for goal in c.goals.values():
            spec = c.specs_by_tool.get(goal.tool_name, {})
            if goal.status != 'pending' or not spec.get('native_tool_binding'): continue
            projection = self.agent.maintenance.project(goal.tool_name, goal.known_arguments)
            advice['missing'][goal.goal_id] = list(projection.missing)
            for req in projection.read_requests:
                key = json.dumps([req['tool'], req['arguments']], sort_keys=True)
                entry = generated_reads.setdefault(key, [req, set()])
                entry[1].update((goal.goal_id, atom) for atom in req['witnesses'])
        pending = [(key, req, atoms) for key, (req, atoms) in generated_reads.items()
                   if key not in self.tried_reads]
        if not self.auto_reads:
            read = None
        elif pending:
            key, req, atoms = max(pending, key=lambda x: (len(x[2]), x[0]))
            read = ReadCandidate(key, req['tool'], req['arguments'], tuple(str(a) for a in atoms))
        else:
            read = report.recommended_read or c._has_unobserved_orders_for_templates()
            if read is None:
                # Pick any remaining unobserved product read needed by observed item-change goals.
                read = next((r for r in c._build_read_candidates()
                             if r.tool_name == 'get_product_details'), None)
        # Collection discovery first needs the observed user's order list. The
        # ungrounded template has no entity-scoped atoms yet, so set cover alone
        # cannot select this prerequisite read.
        if self.auto_reads and read is None and any(g.scope_mode in {'all_pending_orders', 'all_delivered_orders'} for g in c.goals.values()):
            read = next((r for r in c._build_read_candidates()
                         if r.tool_name == 'get_user_details'), None)
        # No automatic read until authentication has succeeded. Only declared read tools.
        if self.auto_reads and read and self.agent.presented_user_id:
            key = json.dumps([read.tool_name, read.arguments], sort_keys=True)
            entry = self.agent.tool_manifest.manifest['tools'].get(read.tool_name, {})
            if (key in self.tried_reads or (key not in generated_reads and self._is_fresh_read(read.tool_name, read.arguments))
                    or entry.get('kind') not in {'witness', 'read'} or entry.get('mutates_state') is not False):
                read = None
            else:
                self.tried_reads.add(key)
        else:
            read = None
        self.agent._append_audit(dict(decision='oneshot_analysis', submission=self.submission,
            ordering=self.ordering, planner_ms=(time.perf_counter()-t)*1000,
            before=list(report.hard_precedence_edges) if self.ordering else [],
            selected_read=read.tool_name if read else None, extractor_calls=0))
        self.agent._append_audit(dict(decision='oneshot_grounded_actions', submission=self.submission,
            actions=[{'id': gid, 'tool': g.tool_name, 'known_args': g.known_arguments,
                      'conditional': g.conditional, 'status': g.status,
                      'parent': g.parent_template_id} for gid, g in c.goals.items()]))
        return advice, read

    def _is_fresh_read(self, tool_name, arguments):
        """Return True if this exact entity read is already freshly observed in the current session."""
        a = self.agent
        args = arguments or {}
        if tool_name == 'get_user_details' and args.get('user_id') in a.observed_user_ids:
            return True
        if tool_name == 'get_order_details' and args.get('order_id') in a.observed_order_ids:
            return True
        if tool_name == 'get_product_details' and args.get('product_id') in a.observed_product_ids:
            return True
        if tool_name == 'get_item_details' and args.get('item_id') in a.observed_item_ids:
            return True
        return False

    def select_ready_write_action(self, advice):
        """Pick the highest-priority unblocked frontier write action that is already complete,
        non-conditional, witness-complete, and policy-feasible, so the program can advance it
        directly into native ACG confirmation without making the LLM regenerate the tool call."""
        c = self.controller
        if (c is None or not self.ordering or not self.auto_advance_ready
                or self.analysis_mode == 'native_single_action'):
            return None
        if not self.agent.presented_user_id:
            return None
        frontier = list(advice.get('frontier') or [])
        if not frontier:
            return None
        missing_arg_goals = {
            gid for entry in advice.get('missing_inputs', []) for gid in entry.get('actions', [])
        }
        missing_evidence = advice.get('missing') or {}
        probes = getattr(c.planner, '_probes', {}) or {}
        for gid in frontier:
            g = c.goals.get(gid)
            if g is None or g.status != 'pending' or g.conditional:
                continue
            if self._proposal_key(gid, g.tool_name, g.known_arguments) in self.unconfirmed_proposals:
                continue
            if g.scope_mode in {'all_pending_orders', 'all_delivered_orders'}:
                continue
            if gid in missing_arg_goals or missing_evidence.get(gid):
                continue
            probe = probes.get(gid)
            if probe is not None and any(st in {'refuted', 'unknown'} for st in probe.policy_states.values()):
                continue
            # Verify all required native schema parameters are present and compile cleanly
            native = next((t for t in self.agent.tools if t.name == g.tool_name), None)
            if native is None:
                continue
            schema = native.openai_schema['function']['parameters']
            required_keys = set(schema.get('required') or [])
            if not required_keys.issubset(g.known_arguments.keys()):
                continue
            try:
                comp = self.agent.tool_manifest.compile_candidate(
                    tool_name=g.tool_name,
                    arguments=g.known_arguments,
                    runtime_mutation_signal=True,
                )
            except (KeyError, ValueError, TypeError):
                continue
            if comp.decision != 'effect' or comp.request is None:
                continue
            # Ensure all native required witnesses are already freshly observed before auto-advancing,
            # so auto_reads=False never triggers hidden witness-repair reads on an under-observed write.
            entry = self.agent.tool_manifest.manifest['tools'].get(g.tool_name, {})
            spec = c.specs_by_tool.get(g.tool_name, {})
            if (getattr(getattr(self.agent, 'maintenance', None), 'generated_only', False)
                    or entry.get('generated_tool')):
                proj = self.agent.maintenance.project(g.tool_name, g.known_arguments)
                if getattr(proj, 'missing', None):
                    continue
            else:
                from ..domains.retail_witnesses import project_retail_witnesses
                proj = project_retail_witnesses(
                    db=self.agent.state_cache,
                    required_witnesses=list(
                        spec.get('execution_metadata', {}).get('required_witnesses', [])
                    ),
                    arguments=g.known_arguments,
                    authenticated_user_id=self.agent.presented_user_id,
                    observed_user_ids=set(self.agent.observed_user_ids),
                    observed_order_ids=set(self.agent.observed_order_ids),
                    observed_product_ids=set(self.agent.observed_product_ids),
                    observed_item_ids=set(self.agent.observed_item_ids),
                    committed_receipts=self.agent.committed_receipts,
                )
                if proj.missing_witnesses:
                    continue
            return gid, g.tool_name, copy.deepcopy(dict(g.known_arguments))
        return None

    def write_message(self, gid, tool_name, arguments, *, trigger):
        """Construct a native write ToolCall for direct mediation by the original ACG gate."""
        cid = 'oneshot_write_' + uuid.uuid4().hex[:16]
        self.advanced_call_to_goal[cid] = gid
        self.agent._append_audit(dict(
            decision='oneshot_auto_advanced_action',
            submission=self.submission,
            goal_id=gid,
            tool=tool_name,
            arguments=copy.deepcopy(arguments),
            trigger=trigger,
            authorization_granted=False,
        ))
        return AssistantMessage.text(
            None,
            tool_calls=[ToolCall(id=cid, name=tool_name, arguments=copy.deepcopy(arguments), requestor='assistant')],
        )

    def read_message(self, read):
        cid = 'oneshot_read_' + uuid.uuid4().hex[:16]
        self.active_read_id = cid
        self.agent._append_audit(dict(decision='oneshot_shared_read', tool=read.tool_name,
                                     arguments=read.arguments, batch_size=1))
        return AssistantMessage.text(None, tool_calls=[ToolCall(id=cid, name=read.tool_name,
            arguments=read.arguments, requestor='assistant')])


def compact_advice(advice):
    """Wire-only view: preserve safety constraints, omit duplicate ledger/schema text."""
    if 'error' in advice or 'actions' not in advice:
        return advice
    actions = advice['actions']
    def label(gid):
        g = actions.get(gid, {})
        args = g.get('known_args', {})
        return ':'.join(str(x) for x in (g.get('tool', gid), args.get('order_id') or args.get('user_id') or gid))
    constraints = {}
    for key in ('before', 'uncertain', 'conflicts'):
        if advice.get(key):
            constraints[key] = advice[key]
    if actions:
        constraints['actions'] = {gid: label(gid) for gid in actions}
        terminal = {gid: g['status'] for gid, g in actions.items() if g.get('status', 'pending') != 'pending'}
        if terminal: constraints['status'] = terminal
    missing = [{'tool': x['tool'], 'arg': x['argument'],
                'targets': [label(gid) for gid in x['actions']]}
               for x in advice.get('missing_inputs', [])]
    # Unknown evidence remains visible when no legal automatic read can resolve it.
    unresolved_evidence = {label(k): v for k, v in advice.get('missing', {}).items() if v}
    inputs = {'arguments': missing}
    if unresolved_evidence:
        inputs['evidence'] = unresolved_evidence
    conditional = [label(gid) for gid, g in actions.items() if g.get('conditional')]
    if conditional:
        inputs['select_targets'] = conditional
    money = advice.get('refund_summary', {})
    refund = {'kind': money.get('kind', 'projected_refund'),
              'scope': money.get('scope', 'submitted_actions_including_completed'),
              'note': money.get('note'),
              'subtotal': money.get('known_subtotal'), 'complete': money.get('complete', False),
              'orders': [[x['order_id'], x['refund']] for x in money.get('branches', [])]}
    if money.get('unresolved'):
        refund['unresolved'] = [label(gid) for gid in money['unresolved']]
    return {'constraints': constraints, 'missing_inputs': inputs, 'refund': refund,
            'execution_receipts': advice.get('execution_receipts', []),
            'result_source': 'Use the corresponding native tool receipts in conversation history for outcomes; advisory calculations are not execution results.'}


def generate_oneshot(agent, ordinary, message, state):
    plan = agent.oneshot_plan
    if isinstance(message, UserMessage):
        # User language is handled in the usual model turn. Keep the graph;
        # do not infer cancellation from arbitrary text or ask for an extra ack.
        plan.retain()
        plan.last_completed_call_id = None
    advice = None
    if isinstance(message, ToolMessage):
        call = agent._find_call(state, message.id)
        completed = message.id == plan.last_completed_call_id and plan.last_completed_call_id is not None
        observed = (message.id == plan.active_read_id or
            (call is not None and call.name in agent.tool_manifest.manifest['tools']))
        plan.last_completed_call_id = None
        if completed:
            plan.tried_reads.clear()  # A real write can require re-observation.
        c = plan.controller or plan.retained_controller
        if c is not None and not message.error and observed:
            from .tau_plan_evidence import ground_collections
            ground_collections(c)
        has_pending = c is not None and any(g.status == 'pending' for g in c.goals.values())
        if (not message.error and has_pending and observed
                and (plan.auto_advance_ready or plan.auto_reads)):
            plan._activate()
            advice, read = plan.analyze()
            if read:
                state.messages.append(message)
                return plan.read_message(read)
            ready = plan.select_ready_write_action(advice)
            if ready is not None:
                gid, tool_name, args = ready
                plan.retain()
                state.messages.append(message)
                return plan.write_message(gid, tool_name, args,
                    trigger='post_write' if completed else 'post_read')
            plan.retain()
        elif message.error:
            plan.retain()
    feedback = message
    auth_call = agent._find_call(state, message.id) if isinstance(message, ToolMessage) else None
    if (auth_call is not None and auth_call.name in {'find_user_id_by_email', 'find_user_id_by_name_zip'}
            and not message.error and agent.presented_user_id and not plan.authentication_handoff_sent):
        # One reminder at the existing model turn, appended at the conversation tail.
        # Single concrete-action requests retain the native path.
        plan.authentication_handoff_sent = True
        feedback = message.model_copy(deep=True)
        feedback.content = str(message.content) + '\nACG handoff: Authentication succeeded. For multiple requested writes or an all-matching-orders/search-for-order request, submit analyze_actions as soon as each action has its target resource ID or a supported collection scope. Use necessary native queries to identify targets first; then hand off before remaining evidence/product queries. Omit unknown execution arguments. Never replace a selective request with an all-orders scope. For one already identified concrete write, continue the native path. This is not approval.'
        agent._append_audit(dict(decision='oneshot_authentication_handoff', call_id=message.id,
                                 prior_submissions=plan.submission))
    if advice is not None:
        feedback = message.model_copy(deep=True)
        feedback.content = str(message.content) + '\nACG analysis (advisory): ' + json.dumps(
            compact_advice(advice), ensure_ascii=False, separators=(',', ':'))
    candidate = ordinary(feedback, state)
    agent._append_audit(dict(decision='main_model_generation'))
    return _resolve_candidate(agent, ordinary, candidate, state)


def _resolve_candidate(agent, ordinary, candidate, state, depth=0, previous_analysis=None):
    from .tau_retail import _merge_generation_accounting
    plan = agent.oneshot_plan
    calls = candidate.tool_calls or []
    if not any(c.name == 'analyze_actions' for c in calls):
        writes = [c for c in calls if c.name in agent.mutating_tool_names]
        if not calls and candidate.content and re.search(r'\bCONFIRM\b|TRUSTED ACTION CONFIRMATION', candidate.content):
            # No model-authored message is a trusted form. Keep the explanation
            # and remove any instruction to send the reserved approval token.
            parts = re.split(r'(?<=[.!?]) +|\n', candidate.content)
            text = '\n'.join(p for p in parts if not re.search(r'\bCONFIRM\b|TRUSTED ACTION CONFIRMATION', p))
            note = ('There is no active approval form. You can ask to review the action '
                    'again before deciding. Each change requires its own form.')
            agent._append_audit(dict(decision='oneshot_unbound_confirmation_prevented'))
            return candidate.model_copy(update={'content': (text.strip() + '\n' + note).strip()})
        if writes and plan.paused_call:
            gid, held, _ = plan.paused_call
            if any(plan._proposal_key(gid, w.name, w.arguments) ==
                   plan._proposal_key(gid, held.name, held.arguments) for w in writes):
                agent._append_audit(dict(decision='oneshot_immediate_reproposal_held', goal_id=gid))
                return _merge_generation_accounting(candidate, AssistantMessage.text(
                    'That change is on hold. Nothing was approved by your last message. '
                    'Each action is reviewed separately. What would you like to clarify or change?'))
            plan.paused_call = None
        conflict = plan.before_write(writes) if writes else None
        if conflict:
            state.messages.append(candidate)
            for call in calls:
                state.messages.append(ToolMessage(id=call.id, role='tool', requestor='assistant',
                                                   content=conflict, error=True))
            if depth >= 2:
                return _merge_generation_accounting(candidate, AssistantMessage.text(
                    'The remaining action needs prerequisites or an unambiguous update before confirmation.'))
            feedback = state.messages.pop()
            reply = ordinary(feedback, state)
            agent._append_audit(dict(decision='main_model_generation'))
            return _merge_generation_accounting(candidate,
                _resolve_candidate(agent, ordinary, reply, state, depth + 1))
        return candidate
    # Resolve locally, pairing every call ID. Mixed batches execute nothing.
    state.messages.append(candidate)
    read = None
    try:
        if len(calls) != 1:
            raise ValueError('Call analyze_actions alone; no business tools in this response were executed')
        if previous_analysis is not None and calls[0].arguments == previous_analysis[0]:
            # Same model turn, no intervening user/observation. Never repeat an
            # explicit add, a read or a maintenance call on a transport retry.
            advice = previous_analysis[1]
            agent._append_audit(dict(decision='oneshot_analysis_reused', submission=plan.submission))
        else:
            plan.submit(calls[0].arguments)
            advice, read = plan.analyze()
        error = False
    except HandoffNotReady as exc:
        advice, error = json.loads(str(exc)), False
        advice['error'] = 'Targets are not yet identified; continue target discovery.'
        agent._append_audit(dict(decision='oneshot_target_discovery_required', details=advice))
    except (ValueError, TypeError, KeyError, ValidationError) as exc:
        plan.retain()
        advice, error = {'error': str(exc), 'instruction': 'No authorization granted. Correct only the failed edit or continue with native tools.'}, True
        agent._append_audit(dict(decision='oneshot_interface_error', error=str(exc),
            calls=[{'tool': call.name, 'arguments': copy.deepcopy(call.arguments)} for call in calls]))
    for call in calls:
        state.messages.append(ToolMessage(id=call.id, role='tool', requestor='assistant',
            content=json.dumps({'status': 'reading evidence'} if read else compact_advice(advice), ensure_ascii=False, separators=(',', ':')), error=error))
    if read:
        return _merge_generation_accounting(candidate, plan.read_message(read))
    if not error:
        ready = plan.select_ready_write_action(advice)
        if ready is not None:
            gid, tool_name, args = ready
            plan.retain()
            return _merge_generation_accounting(candidate, plan.write_message(gid, tool_name, args, trigger='post_analysis'))
    plan.retain()
    # Fixed schema across calls preserves the prefix. Bound a repeated internal
    # request locally rather than dispatching it to the environment.
    if depth >= 1 and (error or previous_analysis is not None or depth >= 2):
        if advice.get('status') == 'needs_target_discovery':
            return _merge_generation_accounting(candidate, AssistantMessage.text(
                'I still need to identify the requested orders before proceeding. Which orders should I check?'))
        if not error:
            missing = sorted({x['argument'] for x in advice.get('missing_inputs', [])})
            question = ('Please provide the remaining details for ' + ', '.join(missing) + '.'
                        if missing else 'Which action would you like to review next?')
            return _merge_generation_accounting(candidate, AssistantMessage.text(
                'Your plan is saved. No action was approved. ' + question))
        return _merge_generation_accounting(candidate, AssistantMessage.text(
            'I could not complete the action analysis. No write was authorized or executed.'))
    feedback = state.messages.pop()
    reply = ordinary(feedback, state)
    agent._append_audit(dict(decision='main_model_generation'))
    previous = None if error else (copy.deepcopy(calls[0].arguments), advice)
    return _merge_generation_accounting(candidate, _resolve_candidate(agent, ordinary, reply, state, depth+1, previous))
