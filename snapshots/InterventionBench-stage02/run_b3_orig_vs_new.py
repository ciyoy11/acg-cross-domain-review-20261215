"""0-API B3 Benchmark: Real Orig-ACG (choose_serialization_candidate) vs New ACG Full vs New ACG Incremental.

All three methods receive identical complete-argument Retail obligations (K = 4, 16, 64, 128)
and the same T = 20 state updates (1 order toggled per update).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / 'ACG-scope-emptyfix-20261209'
sys.path.insert(0, str(REPO / 'src'))

from acg.dependency_planner import (
    FullRecomputeDependencyPlanner,
    Obligation,
    PersistentIncrementalDependencyPlanner,
)
from acg.manifest import ManifestCompiler
from acg.serialization import SerializationCandidate, choose_serialization_candidate


def main():
    out_dir = HERE / 'runs' / 'b3_orig_vs_new_20261209'
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = importlib.util.spec_from_file_location('retail_fixtures', REPO / 'tests/test_dependency_planner.py')
    f = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f)
    recovery, specs = f._load_retail_bundle()
    compiler = ManifestCompiler.from_json(REPO / 'specs/retail/tools.json')

    rows = []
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
        obs_orders = {f'#W{i}' for i in range(n_orders)}
        proj = f._retail_projector('u1', obs_orders, {'u1'})

        obligations = []
        raw_calls = []
        options_for_orig = []
        for i in range(n_orders):
            oid = f'#W{i}'
            item_args = {
                'order_id': oid,
                'item_ids': [f'item_{i}'],
                'new_item_ids': [f'item_new_{i}'],
                'payment_method_id': 'card_1',
            }
            addr_args = {
                'order_id': oid,
                'address1': f'{100 + i} Oak St',
                'address2': '',
                'city': 'Austin',
                'state': 'TX',
                'country': 'USA',
                'zip': '78701',
            }
            opt_item = f._make_option(f'item_{i}', 'modify_pending_order_items', item_args, recovery, specs)
            opt_addr = f._make_option(f'addr_{i}', 'modify_pending_order_address', addr_args, recovery, specs)
            obligations.append(Obligation(f'item_{i}', (opt_item,)))
            obligations.append(Obligation(f'addr_{i}', (opt_addr,)))
            raw_calls.append((f'item_{i}', 'modify_pending_order_items', item_args, opt_item))
            raw_calls.append((f'addr_{i}', 'modify_pending_order_address', addr_args, opt_addr))

        # Precompile manifest EffectRequests once (matching adapter.py)
        compiled_templates = []
        for idx, (cid, tool_name, args, opt) in enumerate(raw_calls):
            comp = compiler.compile_candidate(
                tool_name=tool_name,
                arguments=args,
                runtime_mutation_signal=True,
            )
            assert comp.decision == 'effect' and comp.request is not None
            compiled_templates.append((idx, cid, tool_name, comp.request, opt))

        def build_orig_candidates(cur_db):
            return [
                SerializationCandidate(
                    candidate_id=cid,
                    request=req,
                    effect_spec=specs[tool_name],
                    predicted_transition=recovery['tools'][tool_name].get('predicted_transition'),
                    original_index=idx,
                    projected_witness_fields=proj(opt, cur_db),
                )
                for idx, cid, tool_name, req, opt in compiled_templates
            ]

        witness_fields = {'authenticated_user_id': 'u1'}

        # 1. Orig-ACG init
        t0 = time.perf_counter()
        orig_choice_init = choose_serialization_candidate(
            build_orig_candidates(db),
            state_cache=db,
            witness_fields=witness_fields,
        )
        orig_init_ms = (time.perf_counter() - t0) * 1000

        # 2. New ACG Full init
        full_p = FullRecomputeDependencyPlanner(recovery, proj, specs)
        t0 = time.perf_counter()
        rf = full_p.set_state(db, obligations)
        full_init_ms = (time.perf_counter() - t0) * 1000

        # 3. New ACG Incremental init
        inc_p = PersistentIncrementalDependencyPlanner(recovery, proj, specs)
        t0 = time.perf_counter()
        ri = inc_p.set_state(db, obligations)
        inc_init_ms = (time.perf_counter() - t0) * 1000
        exact_match = (rf == ri)
        init_edges = len(ri.hard_precedence_edges)

        # Apply T = 20 identical state updates across all three
        orig_upd_ms = 0.0
        full_upd_ms = 0.0
        inc_upd_ms = 0.0
        orig_selected_item_first = 0
        for step in range(20):
            idx = step % n_orders
            oid = f'#W{idx}'
            new_status = 'delivered' if (step // n_orders) % 2 == 0 else 'pending'
            db['orders'][oid]['status'] = new_status
            patch = {('orders', oid): dict(db['orders'][oid])}

            t0 = time.perf_counter()
            ch = choose_serialization_candidate(
                build_orig_candidates(db),
                state_cache=db,
                witness_fields=witness_fields,
            )
            orig_upd_ms += (time.perf_counter() - t0) * 1000
            if ch.selected_candidate_id and ch.selected_candidate_id.startswith('item_'):
                orig_selected_item_first += 1

            t0 = time.perf_counter()
            rf = full_p.set_state(db, obligations)
            full_upd_ms += (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            ri = inc_p.apply_update(state_patches=patch)
            inc_upd_ms += (time.perf_counter() - t0) * 1000
            if rf != ri:
                exact_match = False

        orig_tot = orig_init_ms + orig_upd_ms
        full_tot = full_init_ms + full_upd_ms
        inc_tot = inc_init_ms + inc_upd_ms
        rows.append(
            dict(
                k_obligations=k,
                updates=20,
                exact_full_inc_match=exact_match,
                init_hard_precedence_edges=init_edges,
                orig_acg_init_selected=orig_choice_init.selected_candidate_id,
                orig_acg_selected_item_first_count=orig_selected_item_first,
                orig_acg_update_ms=round(orig_upd_ms, 2),
                orig_acg_total_ms=round(orig_tot, 2),
                new_full_update_ms=round(full_upd_ms, 2),
                new_full_total_ms=round(full_tot, 2),
                new_inc_update_ms=round(inc_upd_ms, 2),
                new_inc_total_ms=round(inc_tot, 2),
                inc_update_speedup_vs_orig_acg=round(orig_upd_ms / max(1e-6, inc_upd_ms), 2),
                inc_total_speedup_vs_orig_acg=round(orig_tot / max(1e-6, inc_tot), 2),
                inc_update_speedup_vs_new_full=round(full_upd_ms / max(1e-6, inc_upd_ms), 2),
                inc_total_speedup_vs_new_full=round(full_tot / max(1e-6, inc_tot), 2),
                new_full_pair_checks=full_p.counters.impact_pair_checks,
                new_inc_pair_checks=inc_p.counters.impact_pair_checks,
            )
        )
        print(f"Done K={k}: orig_upd={orig_upd_ms:.1f}ms, full_upd={full_upd_ms:.1f}ms, inc_upd={inc_upd_ms:.1f}ms", flush=True)

    payload = dict(
        api_calls=0,
        acg_repo=str(REPO),
        scope='Complete-argument Retail K=4..128, T=20 updates: real Orig-ACG choose_serialization_candidate vs New Full vs New Incremental',
        rows=rows,
        source_hashes={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                REPO / 'src/acg/serialization.py',
                REPO / 'src/acg/dependency_planner.py',
                REPO / 'src/acg/manifest.py',
            ]
        },
    )
    (out_dir / 'results.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
