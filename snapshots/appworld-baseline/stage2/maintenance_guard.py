"""Explicit grant-instance dependencies; no inference or model calls."""
from collections import defaultdict, deque
from time import perf_counter
from guard_v2 import GuardV2
from authorization_graph import greedy_shared_witness_cover, weakly_connected_components


class MaintenanceGuard(GuardV2):
    def __init__(self, mode, manifest, *, enable_provenance_slice: bool = False):
        if mode not in {'incremental', 'full_scan', 'flat_indexed', 'orig_acg', 'clear_all', 'no_cascade'}:
            raise ValueError(mode)
        guard_mode = (
            'acg_graph' if mode == 'incremental'
            else ('orig_acg' if mode == 'orig_acg' else 'vanilla_fva')
        )
        super().__init__(guard_mode, manifest, enable_provenance_slice=enable_provenance_slice)
        self.maintenance_mode = mode
        indexed = mode in {'incremental', 'flat_indexed'}
        self.children = defaultdict(set) if indexed else None
        self.readers = defaultdict(set) if indexed else None
        self.metrics = dict(update_ms=0., revalidated_nodes=0)

    def approve(self, effects, *, evidence_id, support_keys=None,
                per_effect_support_keys=None, per_effect_upstream_grants=None):
        if not effects or len({e.key for e in effects}) != len(effects) or not evidence_id:
            raise ValueError('distinct actions and approval evidence required')
        parents = per_effect_upstream_grants if per_effect_upstream_grants is not None else [[] for _ in effects]
        supports = per_effect_support_keys if per_effect_support_keys is not None else [self._sound_support_keys(support_keys) for _ in effects]
        if len(parents) != len(effects) or len(supports) != len(effects):
            raise ValueError('one dependency declaration per action required')
        for effect, keys, upstream in zip(effects, supports, parents):
            if not isinstance(keys, list) or not isinstance(upstream, list):
                raise ValueError('dependencies must be lists')
            if self.classify(effect) != 'write' or any(k not in self.observations for k in keys):
                raise ValueError('write actions and observed witnesses required')
            if any(p not in self.grants or self.grants[p]['revoked'] for p in upstream):
                raise ValueError('upstream must identify an existing valid approval instance')
        ids = []
        for effect, keys, upstream in zip(effects, supports, parents):
            gid = super().approve([effect], evidence_id=evidence_id, support_keys=keys)[0]
            self.grants[gid]['upstream_grants'] = tuple(upstream)
            ids.append(gid)
            if self.children is not None:
                for p in upstream: self.children[p].add(gid)
                for key in keys: self.readers[key].add(gid)
        return ids

    def _invalidate(self, seeds, changed_key=None):
        if self.maintenance_mode in {'incremental', 'flat_indexed'}:
            queue = deque(set(seeds) | set(self.readers.get(changed_key, ())))
            visited = set()
            while queue:
                gid = queue.popleft()
                if gid in visited: continue
                visited.add(gid)
                queue.extend(self.children.get(gid, ()))
            invalid = visited
            self.metrics['revalidated_nodes'] += len(visited)
        elif self.maintenance_mode == 'orig_acg':
            # Original ACG: full derive_all() already ran in super().observe(); no upstream grant cascade.
            invalid = set(seeds)
            if changed_key is not None and self.engine is not None:
                self.metrics['revalidated_nodes'] += len(self.engine.spec['derivations'])
                for gid, grant in self.grants.items():
                    if any(self.observations[k]['version'] != v for k, v in grant['supporting_fact_versions'].items()):
                        invalid.add(gid)
            elif seeds:
                self.metrics['revalidated_nodes'] += len(seeds)
        else:
            invalid = set(seeds)
            changed = True
            while changed:
                changed = False
                for gid, grant in self.grants.items():
                    self.metrics['revalidated_nodes'] += 1
                    if gid in invalid:
                        continue
                    stale = any(self.observations[k]['version'] != v for k, v in grant['supporting_fact_versions'].items())
                    cascade = self.maintenance_mode != 'no_cascade' and any(
                        p in invalid or self.grants[p]['revoked'] for p in grant['upstream_grants'])
                    if self.maintenance_mode == 'clear_all' or stale or cascade:
                        invalid.add(gid)
                        changed = True
                if self.maintenance_mode in {'clear_all', 'no_cascade'}:
                    break
        for gid in invalid:
            grant = self.grants[gid]
            if not grant['revoked']:
                grant['revoked'] = True
                if self.engine is not None:
                    self.engine.revoke_group_child(grant['engine_group'], grant['exact_key'], 'dependency-invalidated')

    def observe(self, effect, result):
        start = perf_counter()
        before = self.observations.get(effect.key, {}).get('version')
        super().observe(effect, result)
        if self.observations[effect.key]['version'] != before and effect.app != 'api_docs':
            self._invalidate([], effect.key)
        self.metrics['update_ms'] += (perf_counter() - start) * 1000

    def revoke(self, grant_ids, *, evidence_id):
        start = perf_counter()
        if not evidence_id or any(g not in self.grants for g in grant_ids):
            raise ValueError('known grants and revocation evidence required')
        self._invalidate(grant_ids)
        self.metrics['update_ms'] += (perf_counter() - start) * 1000

    def commit(self, ticket):
        gid = ticket.get('grant_id')
        if gid and self.grants[gid]['revoked']:
            if self.engine is not None and ticket.get('reservation'):
                self.engine.abort(ticket['reservation'])
            return False
        return super().commit(ticket)

    def abort(self, ticket):
        if self.engine is not None and ticket.get('reservation'):
            self.engine.abort(ticket['reservation'])

    def dependency_components(self):
        dependencies = {gid: list(g['upstream_grants']) + ['read:' + k for k in g['supporting_fact_versions']]
                        for gid, g in self.grants.items()}
        return weakly_connected_components(dependencies)

    def plan_witness_reads(self, required_by_action, candidates):
        # The caller supplies specification-backed requirements and concrete reads.
        # Returned cover is a plan, never an authorization or success assertion.
        return greedy_shared_witness_cover(required_by_action, candidates)
