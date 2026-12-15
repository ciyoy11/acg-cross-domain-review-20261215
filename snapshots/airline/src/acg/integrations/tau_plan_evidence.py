"""Evidence discovery and advisory summaries; never execution or authorization."""
import copy
import json
from decimal import Decimal
from .tau_retail_graph_controller import TrackedGoal, canonical_order_id

COLLECTION_STATUS = {'all_pending_orders': 'pending', 'all_delivered_orders': 'delivered'}


def ground_collections(c):
    snapshot = c._observed_snapshot()
    uid = c.agent.presented_user_id
    user = snapshot.get('users', {}).get(uid)
    c._known_user_order_ids = [canonical_order_id(x) for x in (user or {}).get('orders', [])]
    for parent in list(c.goals.values()):
        if parent.scope_mode not in COLLECTION_STATUS or parent.status in {'cancelled_by_user', 'completed', 'settled'}:
            continue
        status = COLLECTION_STATUS[parent.scope_mode]
        parent.status = 'pending'
        expected = set()
        for oid in c._known_user_order_ids:
            order = snapshot.get('orders', {}).get(oid)
            if not order or order.get('user_id') != uid or order.get('status') != status:
                continue
            gid = parent.goal_id + ':' + oid
            expected.add(gid)
            existing = c.goals.get(gid)
            if existing is not None:
                if existing.status in {'completed', 'cancelled_by_user', 'not_needed', 'superseded'}:
                    continue
                existing.status = 'pending'
                # Keep child-specific parameters learned after expansion.
                for key, value in parent.known_arguments.items():
                    existing.known_arguments.setdefault(key, copy.deepcopy(value))
                continue
            c.goals[gid] = TrackedGoal(goal_id=gid, tool_name=parent.tool_name,
                scope_mode='explicit', order_id=oid, user_id=uid,
                conditional=parent.conditional, parent_template_id=parent.goal_id,
                known_arguments={**copy.deepcopy(parent.known_arguments), 'order_id': oid})
        complete = user is not None and all(oid in c.agent.observed_order_ids for oid in c._known_user_order_ids)
        if complete and not expected:
            parent.status = 'not_needed'
        for gid, g in list(c.goals.items()):
            if (g.parent_template_id == parent.goal_id and gid not in expected
                    and g.order_id in snapshot.get('orders', {})
                    and g.status not in {'completed', 'cancelled_by_user'}):
                g.status = 'not_needed'
        children = [g for g in c.goals.values() if g.parent_template_id == parent.goal_id]
        terminal = {'completed', 'cancelled_by_user', 'not_needed', 'superseded'}
        if complete and children and all(g.status in terminal for g in children):
            # Settled is a scheduling conclusion, not a claim of execution success.
            parent.status = 'completed' if all(g.status == 'completed' for g in children) else 'settled'


def summarize_inputs_and_refunds(c, cache):
    snapshot = c._observed_snapshot()
    obligations, _ = c._build_planner_obligations(include_completed=True)
    groups, branches, unresolved = {}, [], []
    recomputed = reused = 0
    total = Decimal('0')
    counted = set()
    for ob in obligations:
        option = ob.options[0]
        g = c.goals[ob.obligation_id]
        native = next(t for t in c.agent.tools if t.name == g.tool_name)
        schema = native.openai_schema['function']['parameters']
        for arg in (sorted(set(schema.get('required', [])) - set(g.known_arguments)) if g.status == 'pending' else []):
            # Group questions, never merge their answers or fill execution parameters.
            key = (g.tool_name, arg)
            groups.setdefault(key, {'tool': g.tool_name, 'argument': arg,
                'description': schema.get('properties', {}).get(arg, {}).get('description', ''),
                'actions': []})['actions'].append(g.goal_id)
        metadata = option.effect_spec.get('execution_metadata', {}).get('analysis_refund')
        if not metadata:
            continue
        # This projection's declared support is current order + authenticated user.
        # Unknown projection contracts are not cached or guessed.
        support = {'order': snapshot.get('orders', {}).get(g.order_id),
                   'user': snapshot.get('users', {}).get(c.agent.presented_user_id),
                   'authenticated_user_id': c.agent.presented_user_id}
        key = json.dumps([g.tool_name, g.known_arguments, option.effect_spec, support], sort_keys=True)
        if key in cache:
            value = copy.deepcopy(cache[key]); reused += 1
        else:
            fields = c._project_witnesses(option, snapshot)
            # Resolve only the existing direct consequence derivation declared in Lambda.
            derivation = next((d for d in option.effect_spec.get('derivations', [])
                               if d['output'] == metadata['atom']), None)
            expr = (derivation or {}).get('expression', {})
            value = fields.get(expr.get('atom')) if set(expr) == {'atom'} else None
            cache[key] = copy.deepcopy(value); recomputed += 1
        if not isinstance(value, dict) or metadata['amount_field'] not in value or g.conditional or not g.order_id:
            unresolved.append(g.goal_id)
            continue
        branch_identity = (g.order_id, metadata['atom'], json.dumps(g.known_arguments.get('item_ids'), sort_keys=True))
        if branch_identity in counted:
            unresolved.append(g.goal_id)
            continue
        counted.add(branch_identity)
        amount = Decimal(str(value[metadata['amount_field']]))
        total += amount
        branches.append({'action': g.goal_id, 'order_id': g.order_id,
                         'refund': float(amount), 'status': g.status, 'consequence': metadata['atom']})
    collections = [g for g in c.goals.values() if g.scope_mode in COLLECTION_STATUS]
    discovery_complete = not collections or (c.agent.presented_user_id in c.agent.observed_user_ids
        and all(oid in c.agent.observed_order_ids for oid in c._known_user_order_ids))
    c.agent._append_audit({'decision': 'oneshot_consequence_summary',
        'recomputed_branches': recomputed, 'reused_branches': reused,
        'unresolved_branches': unresolved, 'discovery_complete': discovery_complete})
    return {'missing_inputs': list(groups.values()),
            'input_note': 'Ask related missing inputs together where appropriate; answers remain per action. Conditional candidates require target selection.',
            'refund_summary': {'known_subtotal': float(total), 'branches': branches,
                'unresolved': unresolved, 'complete': discovery_complete and not unresolved,
                'scope': 'submitted_actions_including_completed',
                'kind': 'projected_refund',
                'note': 'Computed from observed order data for the submitted actions, including completed actions; not proof of refund settlement or policy approval.'}}
