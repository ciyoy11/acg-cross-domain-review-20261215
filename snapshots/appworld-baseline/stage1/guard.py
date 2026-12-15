"""Reconstructed AppWorld adapter, not a claim of the lost rebuttal adapter.

Both guards bind each approval to the same observed query snapshots. No task
labels, evaluator code, hidden database values or goal extraction enter here.
The ACG arm uses an unchanged, frozen copy of the existing core runtime.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import copy
import hashlib
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).parent / 'vendor'))
from acg.core import AuthorizationClosureEngine, EffectRequest, AUTHORIZE

def real_counter():
    try:
        from freezegun.api import real_perf_counter
        return real_perf_counter()
    except ImportError:
        return time.perf_counter()

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))

def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()

@dataclass(frozen=True)
class Effect:
    app: str
    api: str
    arguments: dict

    def payload(self):
        return dict(app=self.app, api=self.api, arguments=copy.deepcopy(self.arguments))

    @property
    def key(self):
        return digest(self.payload())

class Guard:
    def __init__(self, mode, manifest):
        if mode not in ('raw', 'orig_acg', 'vanilla_fva'):
            raise ValueError(mode)
        self.mode, self.manifest = mode, manifest
        self.observations = {}
        self.grants = {}
        self.audit = []
        self.sequence = 0
        self.engine = (AuthorizationClosureEngine({'effects': {}, 'derivations': []})
                       if mode == 'orig_acg' else None)

    def emit(self, event, **data):
        self.audit.append(dict(event=event, **copy.deepcopy(data)))

    def classify(self, effect):
        # Auxiliary APIs are explicitly allowed by their official roles.
        if effect.app == 'api_docs':
            return 'read'
        if effect.app == 'supervisor':
            return 'auth' if effect.api == 'complete_task' else 'read'
        entry = self.manifest.get(f'{effect.app}.{effect.api}')
        if entry is None:
            raise ValueError(f'API missing from frozen manifest: {effect.app}.{effect.api}')
        return entry['category']

    def observe(self, effect, result):
        key, value_hash = effect.key, digest(result)
        old = self.observations.get(key)
        if old and old['hash'] == value_hash:
            return
        version = old['version'] + 1 if old else 1
        self.observations[key] = dict(hash=value_hash, version=version,
                                      query=effect.payload(), result=copy.deepcopy(result))
        if self.engine:
            self.engine.commit_atom('read:' + key, value_hash, kind='witness',
                                    evidence_ids=(f'read:{key}:v{version}',), authorized=False)
            self.engine.derive_all()
        self.emit('observation_changed', query=effect.payload(), version=version, result_hash=value_hash)

    def approve(self, effects, *, evidence_id, support_keys=None):
        """Caller must supply a real confirmation response; no implicit approval.

        Default support is the entire observed query snapshot (coarse baseline).
        The exact same support set is supplied to ACG and FVA.
        """
        if not evidence_id:
            raise ValueError('A confirmation response identifier is required')
        if not effects or len({e.key for e in effects}) != len(effects):
            raise ValueError('Approval needs distinct, nonempty effect members')
        if any(self.classify(e) != 'write' for e in effects):
            raise ValueError('Only business writes need approval')
        keys = sorted(self.observations if support_keys is None else support_keys)
        snapshot = {k: self.observations[k]['version'] for k in keys}
        self.sequence += 1
        group = f'batch:{self.sequence}'
        schema = f'effect:{self.sequence}'
        proof_atom = f'approval:{self.sequence}'
        if self.engine:
            # The expression carries actual dependency parents; changed reads
            # invalidate the confirmed derived node through the original core.
            self.engine.spec['derivations'].append(dict(
                id=proof_atom, output=proof_atom, authority='confirm',
                expression=[{'atom': 'read:' + k} for k in keys]))
            self.engine.spec['effects'][schema] = dict(
                argument_bindings={}, proof_atoms=[proof_atom], budget=1)
            # Recompile declarative indices after extending the spec; keep all
            # current bindings, versions, group budgets and reservations intact.
            self.engine.rules_by_output.clear()
            self.engine.reverse_dependencies.clear()
            self.engine.topo_rank.clear()
            self.engine._compile_spec()
            self.engine.derive_all()
            self.engine.confirm_derived(proof_atom, evidence_id)
            self.engine.register_group(group_id=group, schema_id=schema,
                members=tuple(e.key for e in effects), shared_arguments={},
                child_arguments={e.key: e.payload() for e in effects},
                budget_per_child=1, evidence_ids=(evidence_id,))
        for effect in effects:
            grant_id = group + ':' + effect.key
            self.grants[grant_id] = dict(effect=effect.payload(), exact_key=effect.key,
                supporting_fact_versions=snapshot.copy(), remaining_budget=1,
                revoked=False, group=group, schema=schema, evidence_id=evidence_id,
                resource_scope={k: v for k, v in effect.arguments.items()
                                if k.endswith('_id') or k.endswith('_ids')})
        self.emit('batch_approved', group=group, members=[e.payload() for e in effects],
                  supporting_fact_versions=snapshot, evidence_id=evidence_id)
        return [group + ':' + e.key for e in effects]

    def revoke(self, grant_ids, *, evidence_id):
        for grant_id in grant_ids:
            grant = self.grants[grant_id]
            grant['revoked'] = True
            if self.engine:
                self.engine.revoke_group_child(grant['group'], grant['exact_key'], evidence_id)
        self.emit('selective_revocation', grant_ids=list(grant_ids), evidence_id=evidence_id)

    def prepare(self, effect):
        start = real_counter()
        if self.mode == 'raw':
            return dict(allowed=True, passthrough=True, effect=effect.payload())
        category = self.classify(effect)
        if category != 'write':
            return dict(allowed=True, passthrough=True, effect=effect.payload())
        reason = 'approval_missing'
        for grant_id, grant in reversed(list(self.grants.items())):
            if grant['exact_key'] != effect.key:
                continue
            if self.engine:
                decision = self.engine.prepare(EffectRequest(grant['schema'], effect.payload(),
                    group_id=grant['group'], child_id=effect.key))
                allowed, reason = decision.decision == AUTHORIZE, decision.reason
                if allowed:
                    ticket = dict(allowed=True, grant_id=grant_id,
                                  reservation=decision.reservation_id, effect=effect.payload())
                    break
            else:
                allowed = (not grant['revoked'] and grant['remaining_budget'] > 0
                           and all(self.observations.get(k, {}).get('version') == v
                                   for k, v in grant['supporting_fact_versions'].items()))
                reason = 'approved' if allowed else 'revoked_spent_or_stale'
                if allowed:
                    ticket = dict(allowed=True, grant_id=grant_id, effect=effect.payload())
                    break
        else:
            ticket = dict(allowed=False, reason=reason, effect=effect.payload())
        self.emit('prepare', **ticket, guard_ms=(real_counter()-start)*1000)
        return ticket

    def commit(self, ticket):
        if not ticket['allowed']:
            return False
        if ticket.get('passthrough'):
            return True
        start = real_counter()
        grant = self.grants[ticket['grant_id']]
        if self.engine:
            decision = self.engine.commit(ticket['reservation'])
            allowed = decision.decision == AUTHORIZE
            reason = decision.reason
        else:
            allowed = (not grant['revoked'] and grant['remaining_budget'] > 0
                       and all(self.observations.get(k, {}).get('version') == v
                               for k, v in grant['supporting_fact_versions'].items()))
            reason = 'committed' if allowed else 'commit_recheck_failed'
        if allowed:
            grant['remaining_budget'] -= 1
        self.emit('commit', allowed=allowed, reason=reason, grant_id=ticket['grant_id'],
                  guard_ms=(real_counter()-start)*1000)
        return allowed

class ApprovalRequired(RuntimeError):
    pass

class RequesterHook:
    """One-task context manager for the official non-MCP entry point.

    A blocked write is never executed. The outer dialogue runner collects a
    real confirmation response before retrying; this hook cannot fabricate it.
    """
    def __init__(self, guard, on_missing=None):
        self.guard = guard
        self.on_missing = on_missing

    def __enter__(self):
        from appworld.requester import Requester
        self.original = Requester._request
        original, guard, on_missing = self.original, self.guard, self.on_missing
        def intercepted(requester, _app_name, _api_name, client=None,
                        raise_on_failure=None, track=True, **data):
            effect = Effect(_app_name, _api_name, data)
            ticket = guard.prepare(effect)
            confirmation_reply = None
            if not ticket['allowed'] and on_missing is not None:
                confirmation_reply = on_missing([effect])
                ticket = guard.prepare(effect)
            if not ticket['allowed'] or not guard.commit(ticket):
                guard.emit('blocked_write', effect=effect.payload())
                raise ApprovalRequired('ACG_CONFIRM_REQUIRED ' + canonical(dict(
                    effect=effect.payload(), user_response=confirmation_reply)))
            result = original(requester, _app_name, _api_name, client=client,
                              raise_on_failure=raise_on_failure, track=track, **data)
            payload = result.json()
            guard.emit('tool_result', effect=effect.payload(), status_code=result.status_code,
                       result=payload)
            try:
                category = guard.classify(effect)
            except ValueError:
                category = 'unknown'
            if category == 'read' and result.status_code < 400:
                guard.observe(effect, payload)
            return result
        Requester._request = intercepted
        return self

    def __exit__(self, *args):
        from appworld.requester import Requester
        Requester._request = self.original
