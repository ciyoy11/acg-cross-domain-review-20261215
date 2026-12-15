"""Readiness is a target contract, not full execution-argument validation."""
import copy
import pytest
from test_tau_oneshot_plan import make_agent, observe, actions
from acg.integrations.tau_oneshot_plan import HandoffNotReady


def test_explicit_target_allows_missing_execution_parameters(tmp_path):
    a, db = make_agent(tmp_path); observe(a, db)
    a.oneshot_plan.submit(actions())
    c = a.oneshot_plan.controller
    assert c.goals['a1'].known_arguments == {'order_id': '#W1'}


def test_authenticated_collection_can_discover_orders(tmp_path):
    a, db = make_agent(tmp_path); observe(a, db, orders=False)
    a.oneshot_plan.submit({'actions': [{'tool': 'cancel_pending_order', 'known_args': {}, 'scope': 'all_pending_orders'}]})
    _, read = a.oneshot_plan.analyze()
    assert read is not None


def test_empty_same_tool_actions_remain_target_discovery_not_graph_nodes(tmp_path):
    a, db = make_agent(tmp_path); observe(a, db)
    with pytest.raises(HandoffNotReady, match='needs_target_discovery'):
        a.oneshot_plan.submit({'actions': [{'tool': 'exchange_delivered_order_items', 'known_args': {}},
                                         {'tool': 'exchange_delivered_order_items', 'known_args': {}}]})
    assert a.oneshot_plan.controller is None and a.oneshot_plan.submission == 0


def test_failed_handoff_preserves_existing_graph_and_can_be_corrected(tmp_path):
    a, db = make_agent(tmp_path); observe(a, db)
    a.oneshot_plan.submit(actions()); c = a.oneshot_plan.controller; old = copy.deepcopy(c.goals)
    with pytest.raises(HandoffNotReady):
        a.oneshot_plan.submit({'actions': [{'tool': 'exchange_delivered_order_items', 'known_args': {}}]})
    assert a.oneshot_plan.controller is c and c.goals == old
    a.oneshot_plan.submit({'actions': [{'tool': 'exchange_delivered_order_items', 'known_args': {'order_id': '#W2'}, 'conditional': True}]})
    assert len(c.goals) == 3


def test_update_by_id_reuses_existing_target(tmp_path):
    a, db = make_agent(tmp_path); observe(a, db); a.oneshot_plan.submit(actions())
    a.oneshot_plan.submit({'actions': [{'tool': 'modify_pending_order_address', 'action_id': 'a1', 'known_args': {'address1': 'New'}}]})
    assert a.oneshot_plan.controller.goals['a1'].known_arguments['order_id'] == '#W1'


def test_new_action_cannot_borrow_an_existing_actions_target(tmp_path):
    a, db = make_agent(tmp_path); observe(a, db)
    a.oneshot_plan.submit(actions())
    c = a.oneshot_plan.controller; before = copy.deepcopy(c.goals)
    with pytest.raises(HandoffNotReady):
        a.oneshot_plan.submit({'actions': [{'tool': 'modify_pending_order_address',
            'operation': 'add', 'known_args': {}}]})
    assert c.goals == before


def test_unidentified_missing_tool_does_not_start_lambda_construction(tmp_path):
    from test_unified_retail import build_host, ADDRESS
    a, db, builds, reviews, _ = build_host(tmp_path)
    observe(a, db)
    with pytest.raises(HandoffNotReady):
        a.oneshot_plan.submit({'actions': [{'tool': ADDRESS, 'known_args': {}}]})
    assert not builds and not reviews
    assert a.oneshot_plan.controller is None
    a.oneshot_plan.submit(actions())
    assert builds and reviews
    assert a.oneshot_plan.controller.goals['a1'].order_id == '#W1'


def test_collection_requires_authenticated_scope(tmp_path):
    a, _ = make_agent(tmp_path)
    with pytest.raises(HandoffNotReady):
        a.oneshot_plan.submit({'actions': [{'tool': 'cancel_pending_order',
            'known_args': {}, 'scope': 'all_pending_orders'}]})
    assert a.oneshot_plan.controller is None
