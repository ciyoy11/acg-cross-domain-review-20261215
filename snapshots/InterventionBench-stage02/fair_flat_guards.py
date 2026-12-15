"""Flat controls with compiled dependency snapshots, no persistent graph.

Exact/version-bound approvals only. These controls do not infer dependencies.
"""
from guard_v2 import GuardV2
from time import perf_counter


class FlatGuard(GuardV2):
    def __init__(self, manifest, *, clear_all=False):
        super().__init__('vanilla_fva', manifest, enable_provenance_slice=False)
        self.clear_all = clear_all
        self.fact_comparisons = 0

    def observe(self, effect, result):
        start = perf_counter()
        before = self.observations.get(effect.key, {}).get('version')
        super().observe(effect, result)
        after = self.observations.get(effect.key, {}).get('version')
        if before == after or effect.app == 'api_docs':
            return
        for grant in self.grants.values():
            if grant['revoked'] or grant['remaining_budget'] <= 0:
                continue
            stale = self.clear_all
            for key, version in grant['supporting_fact_versions'].items():
                self.fact_comparisons += 1
                stale |= self.observations.get(key, {}).get('version') != version
            if stale:
                grant['revoked'] = True
        if self.audit and self.audit[-1].get('event') == 'observation_changed':
            self.audit[-1]['guard_ms'] = (perf_counter() - start) * 1000

    def approve(self, effects, *, evidence_id, support_keys=None, per_effect_support_keys=None):
        start = perf_counter()
        if not evidence_id or not effects or len({e.key for e in effects}) != len(effects):
            raise ValueError('Distinct nonempty effects and approval evidence required')
        if per_effect_support_keys is not None and len(per_effect_support_keys) != len(effects):
            raise ValueError('Dependency declaration length mismatch')
        supports = [self._sound_support_keys(per_effect_support_keys[i] if per_effect_support_keys is not None
                    else support_keys) for i in range(len(effects))]
        for effect, keys in zip(effects, supports):
            if self.classify(effect) != 'write' or any(k not in self.observations for k in keys):
                raise ValueError('Write and observed dependencies required')
        # A single caller approval can cover many exact actions. Internal grant IDs
        # are not simulator calls or user turns, and are never scored as such.
        self.sequence += 1
        group = f'batch:{self.sequence}'
        ids = []
        for index, (effect, keys) in enumerate(zip(effects, supports)):
            grant_id = group + ':' + effect.key
            self.grants[grant_id] = dict(
                effect=effect.payload(), exact_key=effect.key,
                supporting_fact_versions={k: self.observations[k]['version'] for k in keys},
                remaining_budget=1, revoked=False, group=group, engine_group=group,
                schema=f'effect:{self.sequence}:{index}', proof_atom=f'approval:{self.sequence}:{index}',
                evidence_id=evidence_id,
            )
            ids.append(grant_id)
        self.emit('batch_approved', group=group, members=[e.payload() for e in effects],
                  support_sizes=[len(keys) for keys in supports], evidence_id=evidence_id,
                  guard_ms=(perf_counter()-start)*1000)
        return ids
