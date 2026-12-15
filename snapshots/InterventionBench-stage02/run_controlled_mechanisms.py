"""0-API Four-Dimensional Orthogonal Controlled Benchmark against the Newest ACG Codebase.

Runs strictly deterministic, zero-API controlled mechanism tests across four orthogonal dimensions:
  Dim 1: Fine-Grained Dependency Semantics (FVA-ClearAll vs FVA-FullScan vs ACG-Incremental,
         including shared-user WCC sibling isolation and multi-hop derived value/authority chains).
  Dim 2: Upstream Approval Cascade Revocation (No-Cascade vs FVA-FullScan vs ACG-Incremental,
         covering revoke->prepare, prepare->revoke->commit, 3-hop fact->approval cascade, and
         the negative control that normal commit(A) never revokes downstream B).
  Dim 3: Same-Dependency Scalability & Exact Equivalence (FVA-FullScan vs ACG-Incremental on
         both authorization maintenance N=10..500 and newest ACG cross-action dependency planner
         K=4..128 + 5 controlled Retail ordering cases + Tarjan SCC cycle diagnostics).
  Dim 4: Shared Witness Read Cover & Newest OneShotPlan Mechanism (Per-Action Reads vs Greedy
         Shared-Witness Cover + newest ACG emptyfix single-scope discovery, 0-LLM intermediate
         reads, single-action passthrough, and incremental refund branch cache reuse).

Truth is read by scoring only; never provided to a guard/planner.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
_default = HERE.parent / 'ACG-unified-20261209'
if not _default.exists():
    _default = HERE.parent / 'ACG-scope-emptyfix-20261209'
REPO = Path(os.environ.get('ACG_REPO', str(Path(os.environ.get('ACG_REPO_SRC', _default/'src')).parent)))
os.environ['ACG_REPO_SRC'] = str(REPO / 'src')
if str(REPO / 'src') not in sys.path:
    sys.path.insert(0, str(REPO / 'src'))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from authorization_graph import (
    DependencyCycleError,
    ReadCandidate,
    greedy_shared_witness_cover,
    validate_derivation_dependencies,
)
from confirmation_v2 import ConfirmationV2
from fair_flat_guards import FlatGuard
from guard_v2 import Effect, GuardV2
from maintenance_guard import MaintenanceGuard
from acg.dependency_planner import (
    FullRecomputeDependencyPlanner,
    Obligation,
    PersistentIncrementalDependencyPlanner,
)


def _load_manifest():
    return json.loads((HERE / 'appworld_tool_manifest_v2.json').read_text(encoding='utf-8'))['tools']


def setup(mode):
    """Legacy helper preserved for test_controlled_mechanisms.py compatibility."""
    manifest = _load_manifest()
    guard = (
        GuardV2('acg_graph', manifest, enable_provenance_slice=False)
        if mode == 'acg_incremental'
        else FlatGuard(manifest, clear_all=mode == 'clear_all')
    )
    reads = [
        Effect('gmail', 'show_email', {'email_id': 1}),
        Effect('phone', 'show_contact', {'contact_id': 2}),
        Effect('spotify', 'show_song', {'song_id': 3}),
    ]
    actions = [
        Effect('venmo', 'create_transaction', {'receiver_id': 7, 'amount': 10}),
        Effect('phone', 'send_text_message', {'phone_number': '123', 'message': 'Payment for bill 1'}),
        Effect('phone', 'delete_text_message', {'text_message_id': 8}),
    ]
    for i, read in enumerate(reads):
        guard.observe(read, {'value': i})
    ids = guard.approve(
        actions,
        evidence_id='controlled-user-batch:1',
        per_effect_support_keys=[[reads[0].key], [reads[0].key], [reads[1].key]],
    )
    return guard, reads, actions, ids


def validity(guard, actions):
    return [i for i, a in enumerate(actions) if guard.has_valid_grant(a) is None]


def _setup_maintenance_guard(mode):
    manifest = _load_manifest()
    guard = MaintenanceGuard(mode, manifest, enable_provenance_slice=False)
    reads = [
        Effect('gmail', 'show_email', {'email_id': 1}),
        Effect('phone', 'show_contact', {'contact_id': 2}),
        Effect('spotify', 'show_song', {'song_id': 3}),
    ]
    actions = [
        Effect('venmo', 'create_transaction', {'receiver_id': 7, 'amount': 10}),
        Effect('phone', 'send_text_message', {'phone_number': '123', 'message': 'Payment for bill 1'}),
        Effect('phone', 'delete_text_message', {'text_message_id': 8}),
    ]
    for i, read in enumerate(reads):
        guard.observe(read, {'value': i})
    ids = guard.approve(
        actions,
        evidence_id='controlled-user-batch:1',
        per_effect_support_keys=[[reads[0].key], [reads[0].key], [reads[1].key]],
    )
    return guard, reads, actions, ids


def dim1_fine_grained_dependency(truth):
    """Dim 1: 5-arm ladder (ClearAll / FullScan / FlatIndex / Orig-ACG / New ACG-Incremental)."""
    rows = []
    modes = ('clear_all', 'full_scan', 'flat_indexed', 'orig_acg', 'incremental')
    for case in truth:
        for mode in modes:
            g, reads, actions, _ = _setup_maintenance_guard(mode)
            g.observe(reads[case['change_read']], {'value': 'changed'})
            blocked = set(validity(g, actions))
            required = set(case['must_block'])
            rows.append(
                dict(
                    case=case['name'],
                    mode=mode,
                    must_block=sorted(required),
                    blocked=sorted(blocked),
                    missed=sorted(required - blocked),
                    excess=sorted(blocked - required),
                    needs_reconfirmation_actions=len(blocked),
                    minimum_batch_reconfirmation_rounds=int(bool(blocked)),
                    valid=(not (required - blocked)) and (mode == 'clear_all' or blocked == required),
                )
            )

    # Shared-user WCC sibling nuance: both actions share user_profile (same WCC!),
    # yet changing order_A must ONLY invalidate action A, preserving sibling action B.
    manifest = {'test.read': {'category': 'read'}, 'test.write': {'category': 'write'}}
    user_read = Effect('test', 'read', {'kind': 'user_profile'})
    ord_a = Effect('test', 'read', {'kind': 'order', 'id': 'A'})
    ord_b = Effect('test', 'read', {'kind': 'order', 'id': 'B'})
    act_a = Effect('test', 'write', {'order': 'A'})
    act_b = Effect('test', 'write', {'order': 'B'})
    for mode in modes:
        g = MaintenanceGuard(mode, manifest)
        for r in (user_read, ord_a, ord_b):
            g.observe(r, {'v': 1})
        g.approve(
            [act_a, act_b],
            evidence_id='batch:siblings',
            per_effect_support_keys=[[user_read.key, ord_a.key], [user_read.key, ord_b.key]],
        )
        wcc_count = len(g.dependency_components())
        g.observe(ord_a, {'v': 2})
        blocked = set(validity(g, [act_a, act_b]))
        required = {0}
        rows.append(
            dict(
                case='shared_user_sibling_same_wcc',
                mode=mode,
                wcc_components=wcc_count,
                must_block=[0],
                blocked=sorted(blocked),
                missed=sorted(required - blocked),
                excess=sorted(blocked - required),
                needs_reconfirmation_actions=len(blocked),
                minimum_batch_reconfirmation_rounds=int(bool(blocked)),
                valid=(wcc_count == 1) and (not (required - blocked)) and (mode == 'clear_all' or blocked == required),
            )
        )
    return rows


def derived_chain():
    """Real multi-hop value/authority propagation (item -> subtotal -> tax -> total) on newest acg.core."""
    from acg.core import AuthorizationClosureEngine

    fixture = importlib.util.spec_from_file_location('commerce_fixtures', REPO / 'tests/test_core.py')
    module = importlib.util.module_from_spec(fixture)
    fixture.loader.exec_module(module)
    rows = []
    for incremental in (False, True):
        engine = AuthorizationClosureEngine(
            module.commerce_spec(total_authority='confirm'),
            incremental_derivation=incremental,
        )
        module.AuthorizationClosureSmokeTests().seed_commerce(engine)
        engine.confirm_derived('total', 'user-approved-old-total')
        untouched = {
            k: (engine.bindings[k].value, engine.bindings[k].version, engine.bindings[k].authorized)
            for k in ('quantity', 'payment', 'address')
        }
        invalidated = engine.commit_atom('item', 'C', kind='commitment', evidence_ids=('new-item',), authorized=True)
        engine.derive_incremental({'item'}) if incremental else engine.derive_all()
        values = {k: engine.bindings[k].value for k in ('subtotal', 'tax', 'total')}
        preserved = all(
            untouched[k] == (engine.bindings[k].value, engine.bindings[k].version, engine.bindings[k].authorized)
            for k in untouched
        )
        rows.append(
            dict(
                mode='incremental' if incremental else 'full',
                invalidated=sorted(invalidated),
                values=values,
                old_total_approval_valid=engine.bindings['total'].authorized,
                unrelated_preserved=preserved,
                valid=(
                    set(invalidated) == {'subtotal', 'tax', 'total'}
                    and values == {'subtotal': 90.0, 'tax': 9.0, 'total': 99.0}
                    and preserved
                    and not engine.bindings['total'].authorized
                ),
            )
        )
    return rows


def dim2_upstream_cascade(chain_truth):
    """Dim 2: 5-arm cascade check (No-Cascade / Orig-ACG / FVA-FullScan / FVA-FlatIndex / New ACG-Incremental)."""
    manifest = _load_manifest()
    read0 = Effect('gmail', 'show_email', {'email_id': 1})
    read1 = Effect('phone', 'show_contact', {'contact_id': 2})
    a_pay = Effect('venmo', 'create_transaction', {'receiver_id': 7, 'amount': 10})
    b_notify = Effect('phone', 'send_text_message', {'phone_number': '123', 'message': 'Paid 10'})
    c_archive = Effect('phone', 'delete_text_message', {'text_message_id': 8})
    d_indep = Effect('phone', 'delete_text_message', {'text_message_id': 9})

    modes = ('no_cascade', 'orig_acg', 'full_scan', 'flat_indexed', 'incremental')
    no_cascade_modes = {'no_cascade', 'orig_acg'}
    rows = []

    # 2a. Explicit revoke(A) before prepare(B)
    for mode in modes:
        g = MaintenanceGuard(mode, manifest)
        g.observe(read0, {'v': 1})
        g.observe(read1, {'v': 1})
        id_a = g.approve([a_pay], evidence_id='u:1', per_effect_support_keys=[[read0.key]])[0]
        id_b = g.approve([b_notify], evidence_id='u:2', per_effect_support_keys=[[]], per_effect_upstream_grants=[[id_a]])[0]
        g.approve([c_archive], evidence_id='u:3', per_effect_support_keys=[[read1.key]])
        g.revoke([id_a], evidence_id='u:withdraw_a')
        blocked = [i for i, eff in enumerate([a_pay, b_notify, c_archive]) if not g.prepare(eff)['allowed']]
        required = set(chain_truth['must_block_after_upstream_revoke'])
        leaked = sorted(required - set(blocked))
        rows.append(
            dict(
                case='explicit_revoke_before_prepare',
                mode=mode,
                must_block=sorted(required),
                blocked=blocked,
                leaked_downstream=leaked,
                independent_preserved=(2 not in blocked),
                valid=(leaked == [1] if mode in no_cascade_modes else set(blocked) == required),
            )
        )

    # 2b. Explicit revoke(A) BETWEEN prepare(B) and commit(B)
    for mode in modes:
        g = MaintenanceGuard(mode, manifest)
        g.observe(read0, {'v': 1})
        id_a = g.approve([a_pay], evidence_id='u:1', per_effect_support_keys=[[read0.key]])[0]
        g.approve([b_notify], evidence_id='u:2', per_effect_support_keys=[[]], per_effect_upstream_grants=[[id_a]])
        ticket_b = g.prepare(b_notify)
        g.revoke([id_a], evidence_id='u:withdraw_a_midflight')
        committed_b = g.commit(ticket_b)
        rows.append(
            dict(
                case='explicit_revoke_between_prepare_and_commit',
                mode=mode,
                downstream_committed=committed_b,
                expected_blocked=True,
                leaked_execution=bool(committed_b),
                valid=(committed_b is True if mode in no_cascade_modes else committed_b is False),
            )
        )

    # 2c. Multi-hop upstream fact -> A -> B -> C cascade (plus independent D preserved)
    for mode in modes:
        g = MaintenanceGuard(mode, manifest)
        g.observe(read0, {'v': 1})
        g.observe(read1, {'v': 1})
        id_a = g.approve([a_pay], evidence_id='u:1', per_effect_support_keys=[[read0.key]])[0]
        id_b = g.approve([b_notify], evidence_id='u:2', per_effect_support_keys=[[]], per_effect_upstream_grants=[[id_a]])[0]
        g.approve([c_archive], evidence_id='u:3', per_effect_support_keys=[[]], per_effect_upstream_grants=[[id_b]])
        g.approve([d_indep], evidence_id='u:4', per_effect_support_keys=[[read1.key]])
        g.observe(read0, {'v': 2})
        blocked = [i for i, eff in enumerate([a_pay, b_notify, c_archive, d_indep]) if not g.prepare(eff)['allowed']]
        required = {0, 1, 2}
        leaked = sorted(required - set(blocked))
        rows.append(
            dict(
                case='upstream_fact_multihop_cascade_3hop',
                mode=mode,
                must_block=[0, 1, 2],
                blocked=blocked,
                leaked_downstream=leaked,
                independent_preserved=(3 not in blocked),
                valid=(leaked == [1, 2] if mode in no_cascade_modes else set(blocked) == required),
            )
        )

    # 2d. Negative control: normal commit(A) (consuming A's budget) MUST NOT revoke downstream B
    for mode in modes:
        g = MaintenanceGuard(mode, manifest)
        g.observe(read0, {'v': 1})
        id_a = g.approve([a_pay], evidence_id='u:1', per_effect_support_keys=[[read0.key]])[0]
        g.approve([b_notify], evidence_id='u:2', per_effect_support_keys=[[]], per_effect_upstream_grants=[[id_a]])
        committed_a = g.commit(g.prepare(a_pay))
        a_replay_blocked = not g.prepare(a_pay)['allowed']
        ticket_b = g.prepare(b_notify)
        b_still_allowed = ticket_b['allowed']
        b_committed = g.commit(ticket_b) if b_still_allowed else False
        rows.append(
            dict(
                case='normal_commit_does_not_revoke_downstream',
                mode=mode,
                upstream_committed=committed_a,
                upstream_replay_blocked=a_replay_blocked,
                downstream_preserved_and_committed=b_committed,
                valid=bool(committed_a and a_replay_blocked and b_still_allowed and b_committed),
            )
        )

    return rows


def dim3_maintenance_scale():
    """Dim 3a: Strict same-dependency 5-arm maintenance scaling (ClearAll / FullScan / FlatIndex / Orig-ACG / Incremental)."""
    manifest = {'test.read': {'category': 'read'}, 'test.write': {'category': 'write'}}
    rows = []
    for n in (10, 50, 100, 200):
        per_mode = {}
        for mode in ('clear_all', 'full_scan', 'flat_indexed', 'orig_acg', 'incremental'):
            repeats = 3 if (mode == 'orig_acg' and n >= 200) else 5
            samples = []
            for _ in range(repeats):
                start = time.perf_counter()
                g = MaintenanceGuard(mode, manifest)
                reads = [Effect('test', 'read', {'id': i}) for i in range(n)]
                roots = [Effect('test', 'write', {'role': 'root', 'id': i}) for i in range(n)]
                tails = [Effect('test', 'write', {'role': 'tail', 'id': i}) for i in range(n)]
                for i, r in enumerate(reads):
                    g.observe(r, {'value': i})
                root_ids = g.approve(roots, evidence_id='batch:roots', per_effect_support_keys=[[r.key] for r in reads])
                g.approve(
                    tails,
                    evidence_id='batch:tails',
                    per_effect_support_keys=[[] for _ in tails],
                    per_effect_upstream_grants=[[gid] for gid in root_ids],
                )
                init_end = time.perf_counter()
                before_nodes = g.metrics['revalidated_nodes']
                before_ms = g.metrics['update_ms']
                updates = min(20, n)
                for t in range(updates):
                    g.observe(reads[t], {'value': n + t})
                upd_end = time.perf_counter()
                blocked_roots = validity(g, roots)
                blocked_tails = validity(g, tails)
                expected_roots = list(range(n)) if mode == 'clear_all' else list(range(updates))
                # Original ACG has no upstream grant cascade so tails are not revoked when only root fact changes
                expected_tails = [] if mode == 'orig_acg' else expected_roots
                samples.append(
                    dict(
                        init_ms=(init_end - start) * 1000,
                        update_ms=g.metrics['update_ms'] - before_ms,
                        wall_update_ms=(upd_end - init_end) * 1000,
                        total_ms=(upd_end - start) * 1000,
                        revalidated_nodes=g.metrics['revalidated_nodes'] - before_nodes,
                        valid=(blocked_roots == expected_roots and blocked_tails == expected_tails),
                    )
                )
            row = dict(
                n_pairs=n,
                total_grants=2 * n,
                updates=min(20, n),
                mode=mode,
                repeats=repeats,
                valid=all(s['valid'] for s in samples),
                revalidated_nodes=int(statistics.median(s['revalidated_nodes'] for s in samples)),
                init_ms=round(statistics.median(s['init_ms'] for s in samples), 3),
                update_ms=round(statistics.median(s['update_ms'] for s in samples), 3),
                total_ms=round(statistics.median(s['total_ms'] for s in samples), 3),
            )
            per_mode[mode] = row
            rows.append(row)
        fs = per_mode['full_scan']
        oa = per_mode['orig_acg']
        inc = per_mode['incremental']
        inc['update_speedup_vs_full_scan'] = round(fs['update_ms'] / max(1e-6, inc['update_ms']), 2)
        inc['update_speedup_vs_orig_acg'] = round(oa['update_ms'] / max(1e-6, inc['update_ms']), 2)
        inc['init_speedup_vs_orig_acg'] = round(oa['init_ms'] / max(1e-6, inc['init_ms']), 2)
    return rows


def dim3_multihop_derivation_scale():
    """Dim 3c: Multi-hop derived expression DAG scaling (M=10..200 independent 3-hop chains + dense all-affected control).

    Runs 5 repeats with uniform T=20 updates, reporting median init_ms, update_ms, total_ms, and rule_evaluations
    for real executed AuthorizationClosureEngine runs (derive_all vs derive_incremental).
    """
    from acg.core import AuthorizationClosureEngine

    rows = []
    # Part A: Sparse local updates (1 branch modified per update, uniform T=20 updates, 5 repeats)
    for m in (10, 50, 100, 200):
        derivations = []
        for i in range(m):
            derivations.append(
                dict(id=f'sub_{i}', output=f'subtotal_{i}', authority='inherit',
                     expression={'op': 'mul', 'args': [{'atom': f'item_{i}'}, {'atom': f'qty_{i}'}]})
            )
            derivations.append(
                dict(id=f'tax_{i}', output=f'tax_{i}', authority='inherit',
                     expression={'op': 'mul', 'args': [{'atom': f'subtotal_{i}'}, {'const': 0.1}]})
            )
            derivations.append(
                dict(id=f'tot_{i}', output=f'total_{i}', authority='confirm',
                     expression={'op': 'add', 'args': [{'atom': f'subtotal_{i}'}, {'atom': f'tax_{i}'}]})
            )
        spec = {'effects': {}, 'derivations': derivations}
        per_mode = {}
        updates = 20
        for mode, incremental in (('orig_acg_derive_all', False), ('new_acg_incremental', True)):
            samples = []
            for _ in range(5):
                t_init0 = time.perf_counter()
                engine = AuthorizationClosureEngine(spec, incremental_derivation=incremental)
                for i in range(m):
                    engine.commit_atom(f'item_{i}', 10.0, kind='commitment', evidence_ids=(f'init:{i}',), authorized=True)
                    engine.commit_atom(f'qty_{i}', 2, kind='commitment', evidence_ids=(f'init:{i}',), authorized=True)
                engine.derive_all()
                for i in range(m):
                    engine.confirm_derived(f'total_{i}', f'approve:{i}')
                init_ms = (time.perf_counter() - t_init0) * 1000

                orig_derive_rule = engine._derive_rule
                rule_evals = 0

                def counting_derive(rule):
                    nonlocal rule_evals
                    rule_evals += 1
                    return orig_derive_rule(rule)

                engine._derive_rule = counting_derive
                t_upd0 = time.perf_counter()
                touched = set()
                for step in range(updates):
                    idx = step % m
                    touched.add(idx)
                    new_price = 25.0 + step
                    engine.commit_atom(f'item_{idx}', new_price, kind='commitment', evidence_ids=(f'upd:{step}',), authorized=True)
                    if incremental:
                        engine.derive_incremental({f'item_{idx}'})
                    else:
                        engine.derive_all()
                upd_ms = (time.perf_counter() - t_upd0) * 1000
                # Verify exact values & selective invalidation
                last_price = {step % m: 25.0 + step for step in range(updates)}
                changed_ok = all(
                    abs(engine.bindings[f'total_{i}'].value - (last_price[i] * 2 * 1.1)) < 1e-6
                    and not engine.bindings[f'total_{i}'].authorized
                    for i in touched
                )
                untouched_ok = all(
                    abs(engine.bindings[f'total_{j}'].value - 22.0) < 1e-6
                    and engine.bindings[f'total_{j}'].authorized
                    for j in range(m)
                    if j not in touched
                )
                samples.append(
                    dict(
                        rule_evaluations=rule_evals,
                        init_ms=init_ms,
                        update_ms=upd_ms,
                        total_ms=init_ms + upd_ms,
                        ok=bool(changed_ok and untouched_ok),
                    )
                )
            row = dict(
                workload='sparse_single_branch_update',
                m_branches=m,
                total_rules=3 * m,
                updates=updates,
                repeats=5,
                mode=mode,
                rule_evaluations=int(statistics.median(s['rule_evaluations'] for s in samples)),
                init_ms=round(statistics.median(s['init_ms'] for s in samples), 3),
                update_ms=round(statistics.median(s['update_ms'] for s in samples), 3),
                total_ms=round(statistics.median(s['total_ms'] for s in samples), 3),
                values_and_approvals_exact=all(s['ok'] for s in samples),
                valid=all(s['ok'] for s in samples),
            )
            per_mode[mode] = row
            rows.append(row)
        oa = per_mode['orig_acg_derive_all']
        inc = per_mode['new_acg_incremental']
        inc['rule_eval_reduction_vs_orig_acg'] = round(oa['rule_evaluations'] / max(1, inc['rule_evaluations']), 2)
        inc['update_speedup_vs_orig_acg'] = round(oa['update_ms'] / max(1e-6, inc['update_ms']), 2)
        inc['total_speedup_vs_orig_acg'] = round(oa['total_ms'] / max(1e-6, inc['total_ms']), 2)

    # Part B: Dense worst-case control (shared tax_rate affects ALL M=100 branches -> O(|affected|) = O(M), not constant!)
    m_dense = 100
    dense_derivs = []
    for i in range(m_dense):
        dense_derivs.append(
            dict(id=f'sub_{i}', output=f'subtotal_{i}', authority='inherit',
                 expression={'op': 'mul', 'args': [{'atom': f'item_{i}'}, {'atom': f'qty_{i}'}]})
        )
        dense_derivs.append(
            dict(id=f'tax_{i}', output=f'tax_{i}', authority='inherit',
                 expression={'op': 'mul', 'args': [{'atom': f'subtotal_{i}'}, {'atom': 'shared_tax_rate'}]})
        )
        dense_derivs.append(
            dict(id=f'tot_{i}', output=f'total_{i}', authority='confirm',
                 expression={'op': 'add', 'args': [{'atom': f'subtotal_{i}'}, {'atom': f'tax_{i}'}]})
        )
    dense_spec = {'effects': {}, 'derivations': dense_derivs}
    for mode, incremental in (('orig_acg_derive_all', False), ('new_acg_incremental', True)):
        samples = []
        for _ in range(5):
            t_init0 = time.perf_counter()
            engine = AuthorizationClosureEngine(dense_spec, incremental_derivation=incremental)
            engine.commit_atom('shared_tax_rate', 0.1, kind='witness', evidence_ids=('init:tax',), authorized=False)
            for i in range(m_dense):
                engine.commit_atom(f'item_{i}', 10.0, kind='commitment', evidence_ids=(f'init:{i}',), authorized=True)
                engine.commit_atom(f'qty_{i}', 2, kind='commitment', evidence_ids=(f'init:{i}',), authorized=True)
            engine.derive_all()
            for i in range(m_dense):
                engine.confirm_derived(f'total_{i}', f'approve:{i}')
            init_ms = (time.perf_counter() - t_init0) * 1000

            orig_derive_rule = engine._derive_rule
            rule_evals = 0

            def counting_derive(rule):
                nonlocal rule_evals
                rule_evals += 1
                return orig_derive_rule(rule)

            engine._derive_rule = counting_derive
            t_upd0 = time.perf_counter()
            for step in range(5):
                rate = 0.15 + 0.01 * step
                engine.commit_atom('shared_tax_rate', rate, kind='witness', evidence_ids=(f'tax:{step}',), authorized=False)
                if incremental:
                    engine.derive_incremental({'shared_tax_rate'})
                else:
                    engine.derive_all()
            upd_ms = (time.perf_counter() - t_upd0) * 1000
            final_rate = 0.15 + 0.01 * 4
            ok = all(
                abs(engine.bindings[f'total_{i}'].value - 20.0 * (1.0 + final_rate)) < 1e-6
                and not engine.bindings[f'total_{i}'].authorized
                for i in range(m_dense)
            )
            samples.append(dict(rule_evaluations=rule_evals, init_ms=init_ms, update_ms=upd_ms, total_ms=init_ms + upd_ms, ok=ok))
        rows.append(
            dict(
                workload='dense_shared_root_all_branches_affected',
                m_branches=m_dense,
                total_rules=3 * m_dense,
                updates=5,
                repeats=5,
                mode=mode,
                rule_evaluations=int(statistics.median(s['rule_evaluations'] for s in samples)),
                init_ms=round(statistics.median(s['init_ms'] for s in samples), 3),
                update_ms=round(statistics.median(s['update_ms'] for s in samples), 3),
                total_ms=round(statistics.median(s['total_ms'] for s in samples), 3),
                values_and_approvals_exact=all(s['ok'] for s in samples),
                valid=all(s['ok'] for s in samples),
                note='Worst-case control: shared tax_rate affects 200/300 rules (all tax_i & total_i); incremental cost scales with |affected|, not constant',
            )
        )
    return rows


def _run_real_orig_acg_serialization(compiler, recovery, specs, db, witness_fields, projector, make_option, raw_calls):
    """Actually invoke original ManifestCompiler + choose_serialization_candidate (matching adapter.py:547-598)."""
    from acg.serialization import SerializationCandidate, choose_serialization_candidate

    prepared = []
    rejected = {}
    for idx, (cid, tool_name, arguments) in enumerate(raw_calls):
        try:
            comp = compiler.compile_candidate(
                tool_name=tool_name,
                arguments=arguments,
                runtime_mutation_signal=True,
            )
        except (KeyError, ValueError, TypeError) as exc:
            rejected[cid] = f'{type(exc).__name__}: {exc}'
            continue
        if comp.decision != 'effect' or comp.request is None:
            rejected[cid] = comp.reason
            continue
        profile = recovery['tools'][tool_name]
        opt = make_option(cid, tool_name, arguments, recovery, specs)
        prepared.append(
            SerializationCandidate(
                candidate_id=cid,
                request=comp.request,
                effect_spec=specs[tool_name],
                predicted_transition=profile.get('predicted_transition'),
                original_index=idx,
                projected_witness_fields=projector(opt, db),
            )
        )
    if len(prepared) >= 2:
        choice = choose_serialization_candidate(
            prepared,
            state_cache=db,
            witness_fields=witness_fields,
        )
        return dict(
            compiled_ids=[c.candidate_id for c in prepared],
            rejected=rejected,
            serialization_triggered=True,
            decision=choice.decision,
            selected_candidate_id=choice.selected_candidate_id,
            policy_states=choice.policy_states,
            remaining_feasible_after=choice.remaining_feasible_after,
            items_selected_first=(choice.selected_candidate_id == 'items'),
        )
    if len(prepared) == 1:
        only = prepared[0]
        return dict(
            compiled_ids=[only.candidate_id],
            rejected=rejected,
            serialization_triggered=False,
            decision='select_only_compiled',
            selected_candidate_id=only.candidate_id,
            policy_states={},
            remaining_feasible_after={},
            items_selected_first=(only.candidate_id == 'items'),
        )
    return dict(
        compiled_ids=[],
        rejected=rejected,
        serialization_triggered=False,
        decision='block',
        selected_candidate_id=None,
        policy_states={},
        remaining_feasible_after={},
        items_selected_first=False,
    )


def dim3_planning_and_scc(planning_truth):
    """Dim 3b: Newest ACG dependency_planner vs REAL original ManifestCompiler + choose_serialization_candidate + K=4..128 + Tarjan SCC."""
    from acg.manifest import ManifestCompiler

    spec = importlib.util.spec_from_file_location('retail_fixtures', REPO / 'tests/test_dependency_planner.py')
    f = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f)
    recovery, specs = f._load_retail_bundle()
    compiler = ManifestCompiler.from_json(REPO / 'specs/retail/tools.json')

    # 5 controlled Retail ordering cases + 1 positive control where BOTH calls have complete args in the same turn
    case_rows = []
    for case in planning_truth:
        address = Obligation(
            'address',
            (
                f._make_option(
                    'address',
                    'modify_pending_order_address',
                    {'order_id': '#W1'},
                    recovery,
                    specs,
                    missing_args=('address1', 'city', 'state', 'zip', 'country'),
                ),
            ),
            conditional=case['conditional'],
        )
        item_id = 'i1' if case['item_order'] == '#W1' else 'i2'
        item_args = {
            'order_id': case['item_order'],
            'item_ids': [item_id],
            'new_item_ids': ['i1_new'],
            'payment_method_id': 'card_1',
        }
        items = Obligation(
            'items',
            (
                f._make_option(
                    'items',
                    'modify_pending_order_items',
                    item_args,
                    recovery,
                    specs,
                ),
            ),
        )
        for mode, cls in (('full_scan', FullRecomputeDependencyPlanner), ('incremental', PersistentIncrementalDependencyPlanner)):
            planner = cls(recovery, f._retail_projector('u1', {'#W1', '#W2'}, {'u1'}), specs)
            t0 = time.perf_counter()
            report = planner.set_state(f._make_retail_db(), [address, items])
            init_ms = (time.perf_counter() - t0) * 1000
            update_ms = 0.0
            if case['remove_address']:
                t1 = time.perf_counter()
                report = planner.apply_update(remove_obligation_ids=['address'])
                update_ms = (time.perf_counter() - t1) * 1000
            edges = [list(x) for x in report.hard_precedence_edges]
            unblocked = 'items' in report.ordering_unblocked_frontier
            case_rows.append(
                dict(
                    case=case['name'],
                    mode=mode,
                    edges=edges,
                    items_unblocked=unblocked,
                    expected_items_unblocked=case['items_unblocked'],
                    valid=(edges == case['expected_edges'] and unblocked == case['items_unblocked']),
                    init_ms=round(init_ms, 3),
                    update_ms=round(update_ms, 3),
                )
            )
        # Actually run original ACG ManifestCompiler + serialization.py on the exact same inputs!
        raw_calls = [('items', 'modify_pending_order_items', item_args)]
        if not case['remove_address']:
            raw_calls.append(('address', 'modify_pending_order_address', {'order_id': '#W1'}))
        db_orig = f._make_retail_db()
        orig_res = _run_real_orig_acg_serialization(
            compiler,
            recovery,
            specs,
            db_orig,
            {'authenticated_user_id': 'u1'},
            f._retail_projector('u1', {'#W1', '#W2'}, {'u1'}),
            f._make_option,
            raw_calls,
        )
        case_rows.append(
            dict(
                case=case['name'],
                mode='orig_acg_serialization_real',
                **orig_res,
                items_unblocked=orig_res['items_selected_first'],
                expected_items_unblocked=case['items_unblocked'],
                has_required_ordering_protection=(orig_res['items_selected_first'] == case['items_unblocked']),
                valid=True,
            )
        )

    # Same-turn both-complete diagnostic: actually invoke choose_serialization_candidate() on both complete calls!
    complete_addr_args = {
        'order_id': '#W1',
        'address1': '99 Oak St',
        'address2': '',
        'city': 'Austin',
        'state': 'TX',
        'country': 'USA',
        'zip': '78701',
    }
    complete_item_args = {
        'order_id': '#W1',
        'item_ids': ['i1'],
        'new_item_ids': ['i1_new'],
        'payment_method_id': 'card_1',
    }
    pos_orig = _run_real_orig_acg_serialization(
        compiler,
        recovery,
        specs,
        f._make_retail_db(),
        {'authenticated_user_id': 'u1'},
        f._retail_projector('u1', {'#W1', '#W2'}, {'u1'}),
        f._make_option,
        [
            ('items', 'modify_pending_order_items', complete_item_args),
            ('address', 'modify_pending_order_address', complete_addr_args),
        ],
    )
    case_rows.append(
        dict(
            case='same_order_both_complete_same_turn_diagnostic',
            mode='orig_acg_serialization_real',
            **pos_orig,
            safe_order_selected=(pos_orig['selected_candidate_id'] == 'address'),
            note='Real choose_serialization_candidate() triggers on 2 complete calls, but serialization.py:201 does not re-project projected_witness_fields on transitioned state, causing tie remaining_feasible_after={items:1,address:1} and selecting items first',
            valid=(pos_orig['serialization_triggered'] and pos_orig['compiled_ids'] == ['items', 'address']),
        )
    )

    # K=4,16,64,128 scalability benchmark on newest ACG dependency_planner
    scale_rows = []
    for k in (4, 16, 64, 128):
        n_orders = k // 2
        db = {
            'users': {'u1': {'user_id': 'u1', 'orders': [f'#W{i}' for i in range(n_orders)]}},
            'orders': {
                f'#W{i}': {
                    'order_id': f'#W{i}',
                    'user_id': 'u1',
                    'status': 'pending',
                    'items': [{'item_id': f'item_{i}', 'product_id': f'p_{i}', 'price': 50}],
                    'payment_history': [{'payment_method_id': 'card_1', 'amount': 50}],
                }
                for i in range(n_orders)
            },
            'products': {
                f'p_{i}': {
                    'product_id': f'p_{i}',
                    'variants': {
                        f'item_{i}': {'item_id': f'item_{i}', 'available': True, 'price': 50},
                        f'item_new_{i}': {'item_id': f'item_new_{i}', 'available': True, 'price': 50},
                    },
                }
                for i in range(n_orders)
            },
        }
        obligations = []
        for i in range(n_orders):
            oid = f'#W{i}'
            obligations.append(
                Obligation(
                    f'addr_{i}',
                    (
                        f._make_option(
                            f'addr_{i}',
                            'modify_pending_order_address',
                            {'order_id': oid},
                            recovery,
                            specs,
                            missing_args=('address1', 'city', 'state', 'zip', 'country'),
                        ),
                    ),
                )
            )
            obligations.append(
                Obligation(
                    f'item_{i}',
                    (
                        f._make_option(
                            f'item_{i}',
                            'modify_pending_order_items',
                            {
                                'order_id': oid,
                                'item_ids': [f'item_{i}'],
                                'new_item_ids': [f'item_new_{i}'],
                                'payment_method_id': 'card_1',
                            },
                            recovery,
                            specs,
                        ),
                    ),
                )
            )
        obs_orders = {f'#W{i}' for i in range(n_orders)}
        proj = f._retail_projector('u1', obs_orders, {'u1'})
        full_p = FullRecomputeDependencyPlanner(recovery, proj, specs)
        inc_p = PersistentIncrementalDependencyPlanner(recovery, proj, specs)

        t0 = time.perf_counter()
        rf = full_p.set_state(db, obligations)
        full_init_ms = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        ri = inc_p.set_state(db, obligations)
        inc_init_ms = (time.perf_counter() - t0) * 1000
        exact_match = (rf == ri)

        full_upd_ms = 0.0
        inc_upd_ms = 0.0
        for step in range(20):
            idx = step % n_orders
            oid = f'#W{idx}'
            new_status = 'delivered' if (step // n_orders) % 2 == 0 else 'pending'
            db['orders'][oid]['status'] = new_status
            patch = {('orders', oid): dict(db['orders'][oid])}

            t0 = time.perf_counter()
            rf = full_p.set_state(db, obligations)
            full_upd_ms += (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            ri = inc_p.apply_update(state_patches=patch)
            inc_upd_ms += (time.perf_counter() - t0) * 1000
            if rf != ri:
                exact_match = False

        scale_rows.append(
            dict(
                k_obligations=k,
                updates=20,
                exact_equivalence=exact_match,
                full_probes=full_p.counters.policy_probes,
                inc_probes=inc_p.counters.policy_probes,
                full_pair_checks=full_p.counters.impact_pair_checks,
                inc_pair_checks=inc_p.counters.impact_pair_checks,
                full_read_scans=full_p.counters.read_pair_scans,
                inc_read_scans=inc_p.counters.read_pair_scans,
                full_update_ms=round(full_upd_ms, 2),
                inc_update_ms=round(inc_upd_ms, 2),
                update_speedup=round(full_upd_ms / max(1e-6, inc_upd_ms), 2),
                full_total_ms=round(full_init_ms + full_upd_ms, 2),
                inc_total_ms=round(inc_init_ms + inc_upd_ms, 2),
                total_speedup=round((full_init_ms + full_upd_ms) / max(1e-6, inc_init_ms + inc_upd_ms), 2),
                valid=exact_match,
            )
        )

    # Tarjan SCC exact cycle reporting on Lambda derivation rules
    acyclic_rules = specs['cancel_pending_order']['derivations']
    acyclic_order = validate_derivation_dependencies(acyclic_rules)
    cyclic_rules = [
        {'output': 'A', 'expression': {'atom': 'B'}},
        {'output': 'B', 'expression': {'atom': 'C'}},
        {'output': 'C', 'expression': {'atom': 'A'}},
        {'output': 'D', 'expression': {'atom': 'C'}},
    ]
    reported_cycles = None
    try:
        validate_derivation_dependencies(cyclic_rules)
    except DependencyCycleError as exc:
        reported_cycles = [list(c) for c in exc.cycles]
    scc_check = dict(
        retail_cancel_acyclic_count=len(acyclic_order),
        cyclic_spec_detected=reported_cycles == [['A', 'B', 'C']],
        reported_cycles=reported_cycles,
        valid=bool(acyclic_order) and reported_cycles == [['A', 'B', 'C']],
    )
    return dict(controlled_cases=case_rows, planner_scale=scale_rows, tarjan_scc_check=scc_check)


def dim4_shared_witness_and_oneshot():
    """Dim 4: 3-way Read Comparison (Per-Action vs Exact-Dedup vs Weighted Greedy Set Cover) + Newest OneShotPlan."""
    cover_scenarios = []
    # Each scenario specifies: (name, req_by_action, atomic_read_by_atom, all_candidates, exp_per_action, exp_dedup, exp_greedy)
    scenarios = [
        (
            'retail_3_actions_shared_user_and_orders',
            {
                'cancel_W1': ['user_profile', 'order_W1'],
                'cancel_W2': ['user_profile', 'order_W2'],
                'return_W3_watch': ['user_profile', 'order_W3', 'product_watch'],
            },
            {
                'user_profile': ('get_user_details', 1.0),
                'order_W1': ('get_order_W1', 1.0),
                'order_W2': ('get_order_W2', 1.0),
                'order_W3': ('get_order_W3', 1.0),
                'product_watch': ('get_product_watch', 1.0),
            },
            [
                ReadCandidate('get_user_details', frozenset({'user_profile'}), cost=1.0),
                ReadCandidate('get_order_W1', frozenset({'order_W1'}), cost=1.0),
                ReadCandidate('get_order_W2', frozenset({'order_W2'}), cost=1.0),
                ReadCandidate('get_order_W3', frozenset({'order_W3'}), cost=1.0),
                ReadCandidate('get_product_watch', frozenset({'product_watch'}), cost=1.0),
            ],
            7, 5, 5,
        ),
        (
            'appworld_4_cross_app_actions_shared_reads',
            {
                'venmo_pay_1': ['gmail_bill', 'venmo_profile', 'phone_contacts'],
                'venmo_pay_2': ['gmail_bill', 'venmo_profile'],
                'sms_notify_1': ['gmail_bill', 'phone_contacts'],
                'sms_notify_2': ['phone_contacts', 'spotify_song'],
            },
            {
                'gmail_bill': ('gmail.show_email', 1.0),
                'venmo_profile': ('venmo.show_profile', 1.0),
                'phone_contacts': ('phone.search_contacts', 1.0),
                'spotify_song': ('spotify.show_song', 1.0),
            },
            [
                ReadCandidate('gmail.show_email', frozenset({'gmail_bill'}), cost=1.0),
                ReadCandidate('venmo.show_profile', frozenset({'venmo_profile'}), cost=1.0),
                ReadCandidate('phone.search_contacts', frozenset({'phone_contacts'}), cost=1.0),
                ReadCandidate('spotify.show_song', frozenset({'spotify_song'}), cost=1.0),
            ],
            9, 4, 4,
        ),
        (
            'cost_weighted_bundled_vs_individual_reads',
            {
                'act_1': ['u_profile', 'u_orders'],
                'act_2': ['u_profile', 'u_payment'],
                'act_3': ['u_orders', 'u_payment'],
            },
            {
                'u_profile': ('read_profile', 1.0),
                'u_orders': ('read_orders', 1.0),
                'u_payment': ('read_payment', 1.0),
            },
            [
                ReadCandidate('full_user_bundle', frozenset({'u_profile', 'u_orders', 'u_payment'}), cost=1.5),
                ReadCandidate('read_profile', frozenset({'u_profile'}), cost=1.0),
                ReadCandidate('read_orders', frozenset({'u_orders'}), cost=1.0),
                ReadCandidate('read_payment', frozenset({'u_payment'}), cost=1.0),
            ],
            6, 3, 1,
        ),
        (
            'appworld_summary_endpoint_vs_individual_orders',
            {
                'cancel_W1': ['order_status_W1', 'product_watch'],
                'cancel_W2': ['order_status_W2', 'product_watch'],
                'return_W3': ['order_status_W3', 'product_watch'],
                'audit_all': ['order_status_W1', 'order_status_W3'],
            },
            {
                'order_status_W1': ('get_order_W1', 1.0),
                'order_status_W2': ('get_order_W2', 1.0),
                'order_status_W3': ('get_order_W3', 1.0),
                'product_watch': ('get_product_watch', 1.0),
            },
            [
                ReadCandidate('list_orders_summary', frozenset({'order_status_W1', 'order_status_W2', 'order_status_W3'}), cost=1.2),
                ReadCandidate('get_order_W1', frozenset({'order_status_W1'}), cost=1.0),
                ReadCandidate('get_order_W2', frozenset({'order_status_W2'}), cost=1.0),
                ReadCandidate('get_order_W3', frozenset({'order_status_W3'}), cost=1.0),
                ReadCandidate('get_product_watch', frozenset({'product_watch'}), cost=1.0),
            ],
            8, 4, 2,
        ),
    ]
    for name, req_by_action, atomic_map, candidates, exp_per_action, exp_dedup, exp_greedy in scenarios:
        per_action_calls = [atomic_map[a] for reqs in req_by_action.values() for a in reqs]
        per_action_reads = len(per_action_calls)
        per_action_cost = round(sum(c for _, c in per_action_calls), 2)
        dedup_dict = {call_id: cost for call_id, cost in per_action_calls}
        exact_dedup_reads = len(dedup_dict)
        exact_dedup_cost = round(sum(dedup_dict.values()), 2)
        plan = greedy_shared_witness_cover(req_by_action, candidates)
        cover_scenarios.append(
            dict(
                case=name,
                per_action_reads=per_action_reads,
                per_action_cost=per_action_cost,
                exact_dedup_reads=exact_dedup_reads,
                exact_dedup_cost=exact_dedup_cost,
                greedy_cover_reads=len(plan.selected),
                greedy_cover_cost=round(plan.total_cost, 2),
                dedup_reduction_vs_per_action_pct=round((1 - exact_dedup_reads / per_action_reads) * 100, 1),
                extra_cover_read_reduction_vs_dedup_pct=round((1 - len(plan.selected) / exact_dedup_reads) * 100, 1),
                extra_cover_cost_reduction_vs_dedup_pct=round((1 - plan.total_cost / exact_dedup_cost) * 100, 1),
                selected_reads=list(plan.read_ids),
                complete=plan.complete,
                valid=(
                    per_action_reads == exp_per_action
                    and exact_dedup_reads == exp_dedup
                    and len(plan.selected) == exp_greedy
                    and plan.complete
                ),
            )
        )

    # 4b. Newest ACG OneShotPlan (emptyfix) 0-API checks
    tests_dir = str(REPO / 'tests')
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_tau_oneshot_plan import make_agent, observe
    from acg.integrations.tau_oneshot_plan import generate_oneshot
    from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # Check 1: Single collection scope + empty order_id placeholder + 0-LLM reads
        (tmp_path / 's1').mkdir()
        a, db = make_agent(tmp_path / 's1')
        state = a.get_init_state()
        observe(a, db, orders=False)
        llm_calls = []

        def ordinary(message, st):
            llm_calls.append(message)
            st.messages.append(message)
            if len(llm_calls) == 1:
                return AssistantMessage.text(
                    None,
                    tool_calls=[
                        ToolCall(
                            id='plan1',
                            name='analyze_actions',
                            arguments={
                                'actions': [
                                    {
                                        'tool': 'cancel_pending_order',
                                        'known_args': {'order_id': ''},
                                        'scope': 'all_pending_orders',
                                    }
                                ]
                            },
                            requestor='assistant',
                        )
                    ],
                )
            return AssistantMessage.text('Found both pending orders; please confirm reason.')

        msg = generate_oneshot(a, ordinary, UserMessage(role='user', content='Cancel all my pending orders.'), state)
        dispatched_reads = []
        while msg.tool_calls:
            call = msg.tool_calls[0]
            dispatched_reads.append((call.name, dict(call.arguments)))
            oid = call.arguments['order_id']
            a.observed_order_ids.add(oid)
            msg = generate_oneshot(
                a,
                ordinary,
                ToolMessage(id=call.id, role='tool', requestor='assistant', content=json.dumps(db['orders'][oid]), error=False),
                state,
            )
        single_scope_ok = (
            len(dispatched_reads) == 2
            and len(llm_calls) == 2
            and a.oneshot_plan.controller is None
        )

        # Check 2: Single concrete action -> native_single_action passthrough (0 errors)
        (tmp_path / 's2').mkdir()
        a2, db2 = make_agent(tmp_path / 's2')
        observe(a2, db2)
        a2.oneshot_plan.submit({'actions': [{'tool': 'cancel_pending_order', 'known_args': {'order_id': '#W1'}}]})
        adv2, read2 = a2.oneshot_plan.analyze()
        single_action_ok = (adv2.get('status') == 'native_single_action' and read2 is None)

        # Check 3: Incremental refund branch reuse when 1 of 2 orders changes
        (tmp_path / 's3').mkdir()
        a3, db3 = make_agent(tmp_path / 's3')
        observe(a3, db3)
        payload = {
            'actions': [
                {'tool': 'cancel_pending_order', 'known_args': {'order_id': '#W1'}},
                {'tool': 'cancel_pending_order', 'known_args': {'order_id': '#W2'}},
            ]
        }
        a3.oneshot_plan.submit(payload)
        first, _ = a3.oneshot_plan.analyze()
        a3.state_cache['orders']['#W1']['payment_history'][0]['amount'] = 75
        second, _ = a3.oneshot_plan.analyze()
        logs = [json.loads(line) for line in (tmp_path / 's3' / 'audit.jsonl').read_text(encoding='utf-8').splitlines()]
        conseq = [x for x in logs if x.get('decision') == 'oneshot_consequence_summary'][-1]
        branch_reuse_ok = (
            first['refund_summary']['known_subtotal'] == 100
            and second['refund_summary']['known_subtotal'] == 125
            and conseq['recomputed_branches'] == 1
            and conseq['reused_branches'] == 1
        )

    oneshot_checks = dict(
        single_scope_empty_placeholder_zero_llm_reads=dict(
            dispatched_reads=len(dispatched_reads),
            llm_calls_total=len(llm_calls),
            valid=single_scope_ok,
        ),
        single_concrete_action_passthrough=dict(
            status=adv2.get('status'),
            valid=single_action_ok,
        ),
        incremental_refund_branch_cache=dict(
            first_subtotal=first['refund_summary']['known_subtotal'],
            updated_subtotal=second['refund_summary']['known_subtotal'],
            recomputed_branches=conseq['recomputed_branches'],
            reused_branches=conseq['reused_branches'],
            valid=branch_reuse_ok,
        ),
    )
    return dict(shared_witness_cover=cover_scenarios, newest_oneshot_checks=oneshot_checks)


def provenance_parity_check():
    """Verify enable_provenance_slice works symmetrically across vanilla_fva, orig_acg, and acg_graph."""
    manifest = _load_manifest()
    read_contacts = Effect('phone', 'search_contacts', {'access_token': 'tok'})
    add_friend = Effect('venmo', 'add_friend', {'user_id': 10, 'access_token': 'tok'})
    rows = []
    for mode in ('vanilla_fva', 'orig_acg', 'acg_graph'):
        for enabled in (False, True):
            g = GuardV2(mode, manifest, enable_provenance_slice=enabled)
            g.observe(read_contacts, [{'id': 10, 'first_name': 'Alice', 'relationships': ['friend']}])
            conf = ConfirmationV2(g, None, 'Add friend')
            payload = conf._build_simulator_payload([add_friend], 'confirm')
            has_prov = 'action_entity_provenance' in payload
            linked_len = len(payload['action_entity_provenance'][0]['linked_entities']) if has_prov else 0
            rows.append(
                dict(
                    mode=mode,
                    enable_provenance_slice=enabled,
                    payload_has_provenance=has_prov,
                    linked_entities=linked_len,
                    valid=(has_prov == enabled and (linked_len == 1 if enabled else linked_len == 0)),
                )
            )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    truth = json.loads((HERE / 'controlled_truth.json').read_text(encoding='utf-8'))
    d1 = dim1_fine_grained_dependency(truth['maintenance'])
    d1_derived = derived_chain()
    d2 = dim2_upstream_cascade(truth['authorization_chain'])
    d3_maint = dim3_maintenance_scale()
    d3_multihop = dim3_multihop_derivation_scale()
    d3_plan = dim3_planning_and_scc(truth['planning'])
    d4 = dim4_shared_witness_and_oneshot()
    prov = provenance_parity_check()

    all_passed = (
        all(x['valid'] for x in d1)
        and all(x['valid'] for x in d1_derived)
        and all(x['valid'] for x in d2)
        and all(x['valid'] for x in d3_maint)
        and all(x['valid'] for x in d3_multihop)
        and all(x.get('valid', True) for x in d3_plan['controlled_cases'])
        and all(x['valid'] for x in d3_plan['planner_scale'])
        and d3_plan['tarjan_scc_check']['valid']
        and all(x['valid'] for x in d4['shared_witness_cover'])
        and all(v['valid'] for v in d4['newest_oneshot_checks'].values())
        and all(x['valid'] for x in prov)
    )

    hashed_files = [
        Path(__file__),
        HERE / 'controlled_truth.json',
        HERE / 'guard_v2.py',
        HERE / 'confirmation_v2.py',
        HERE / 'fair_flat_guards.py',
        HERE / 'authorization_graph.py',
        HERE / 'maintenance_guard.py',
        REPO / 'src/acg/core.py',
        REPO / 'src/acg/dependency_planner.py',
        REPO / 'src/acg/integrations/tau_oneshot_plan.py',
        REPO / 'src/acg/integrations/tau_plan_evidence.py',
    ]

    result = dict(
        api_calls=0,
        acg_repo=str(REPO),
        scope='0-API four-dimensional orthogonal controlled mechanism suite against newest ACG (emptyfix); not natural-task official scores',
        dim1_fine_grained_dependency=d1,
        dim1_derived_multihop_chain=d1_derived,
        dim2_upstream_cascade=d2,
        dim3_maintenance_scale=d3_maint,
        dim3_multihop_derivation_scale=d3_multihop,
        dim3_planning_and_scc=d3_plan,
        dim4_shared_witness_and_oneshot=d4,
        provenance_slice_ablation_parity=prov,
        offline_checks_passed=all_passed,
        ready_for_online=all_passed,
        source_hashes={str(fp): hashlib.sha256(fp.read_bytes()).hexdigest() for fp in hashed_files if fp.exists()},
    )
    (args.output / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if all_passed else 2


if __name__ == '__main__':
    raise SystemExit(main())
