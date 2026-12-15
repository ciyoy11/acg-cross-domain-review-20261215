"""Local deterministic smoke and scaling; no model endpoints imported."""
import json
import sys
from pathlib import Path
from time import perf_counter
from maintenance_guard import MaintenanceGuard
from guard_v2 import Effect

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=False)
rows = []
try:
    for n in (10, 20, 50, 100, 200):
        for mode in ('clear_all', 'full_scan', 'no_cascade', 'incremental'):
            start = perf_counter()
            g = MaintenanceGuard(mode, {'test.read': {'category': 'read'}, 'test.write': {'category': 'write'}})
            reads = [Effect('test','read',{'id': i}) for i in range(n)]
            actions = [Effect('test','write',{'id': i}) for i in range(n)]
            for r in reads: g.observe(r, {'value': 0})
            ids = g.approve(actions, evidence_id='fixture:batch', per_effect_support_keys=[[r.key] for r in reads])
            tail = Effect('test','write',{'id':'dependent'})
            g.approve([tail], evidence_id='fixture:dependent', support_keys=[], per_effect_upstream_grants=[[ids[0]]])
            ticket = g.prepare(tail)
            before = dict(g.metrics)
            g.revoke([ids[0]], evidence_id='fixture:withdraw')
            committed = g.commit(ticket)
            assert committed == (mode == 'no_cascade')
            blocked = [i for i,a in enumerate(actions) if g.has_valid_grant(a) is None]
            assert blocked == (list(range(n)) if mode == 'clear_all' else [0])
            rows.append(dict(n=n, mode=mode, blocked=blocked, downstream_commit=committed,
                             update_ms=g.metrics['update_ms']-before['update_ms'],
                             checked=g.metrics['revalidated_nodes']-before['revalidated_nodes'],
                             total_ms=(perf_counter()-start)*1000))
    (out/'results.json').write_text(json.dumps({'api_calls':0,'scope':'initial controlled smoke, not complete agreed suite','rows':rows},indent=2),encoding='utf-8')
except Exception:
    import traceback
    (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
    raise
