"""Transactional Lambda maintenance for the experimental runtime.

The trusted validator is supplied by the application. A Boolean acceptance here
is only as strong as that validator's policy coverage, not a correctness proof.
"""
import copy
import hashlib
import json
import uuid
from acg.core import Decision

from migration import migrate
from run import patch_spec


class MaintenanceSession:
    def __init__(self, engine, validator):
        self.engine = copy.deepcopy(engine)
        self.validator = validator
        self.revision = 0
        self.history = []
        self.pending_review = {}
        self.pending_decisions = set()
        self.alternative = None

    def _fingerprint(self, effects):
        payload={}
        for effect in effects:
            schema=self.engine.spec['effects'][effect]
            roots=set(schema.get('argument_bindings',{}).values()) | set(schema.get('proof_atoms',[])) | self.engine._policy_atoms(schema)
            nodes={}
            versions=self.engine._proof_closure(roots,nodes)
            atoms=roots | set(versions)
            payload[effect]=dict(schema=schema,bindings={atom:vars(self.engine.bindings[atom]) if atom in self.engine.bindings else None for atom in atoms},
                                 rules={atom:self.engine.rules_by_output[atom] for atom in atoms if atom in self.engine.rules_by_output})
            payload[effect]['groups']={key:{**vars(group),'revoked_children':sorted(group.revoked_children)}
                                      for key,group in self.engine.groups.items() if group.schema_id==effect}
        return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()

    def propose_alternative(self, effect_names, text):
        effects=sorted(set(effect_names))
        if not effects or not text: raise ValueError('affected effects and concrete alternative required')
        fingerprint=self._fingerprint(effects)
        ticket=dict(proposal_id=uuid.uuid4().hex,effects=effects,alternative=text,fingerprint=fingerprint)
        actions=[]
        for effect in effects:
            schema=self.engine.spec['effects'][effect]
            value=lambda atom:copy.deepcopy(self.engine.bindings[atom].value) if atom in self.engine.bindings and self.engine.bindings[atom].active else 'UNKNOWN'
            actions.append(dict(effect=effect,arguments={arg:value(atom) for arg,atom in schema.get('argument_bindings',{}).items()},
                                consequences={atom:value(atom) for atom in schema.get('proof_atoms',[])}))
        ticket['disclosure']=json.dumps(dict(alternative=text,actions=actions),ensure_ascii=False,sort_keys=True)
        self.pending_decisions.update(effects)
        self.alternative=copy.deepcopy(ticket)
        return copy.deepcopy(ticket)

    def respond_to_alternative(self, *, proposal_id, user_text, latest_visible_disclosure):
        # Trusted application entry, never populated from a model's claimed consent.
        ticket=self.alternative
        if not ticket or ticket['proposal_id']!=proposal_id or ticket['disclosure']!=latest_visible_disclosure:
            raise ValueError('alternative confirmation does not match visible proposal')
        if user_text!='CONFIRM': raise ValueError('explicit alternative confirmation required')
        if self._fingerprint(ticket['effects'])!=ticket['fingerprint']:
            raise ValueError('authorization conditions changed; disclose a new alternative')
        self.pending_decisions.difference_update(ticket['effects'])
        self.history.append(dict(event='alternative_accepted',proposal_id=proposal_id,effects=ticket['effects']))
        self.alternative=None

    def mark_issue(self, effect_names, reason):
        """Called on trusted policy changes/counterexamples, not model guesses."""
        for name in effect_names:
            self.pending_review[name] = reason
        self.revision += 1

    def prepare(self, request):
        if request.schema_id in self.pending_review:
            return Decision('block', 'specification_review_required')
        if request.schema_id in self.pending_decisions:
            return Decision('ask', 'alternative_acceptance_required')
        if request.schema_id not in self.engine.spec.get('effects',{}):
            return Decision('block', 'tool_not_covered_propose_extension')
        return self.engine.prepare(request)

    def commit(self, reservation_id):
        reservation = self.engine.reservations[reservation_id]
        if reservation['proof']['effect_schema'] in self.pending_review:
            self.engine.abort(reservation_id)
            return Decision('block', 'specification_review_required')
        if reservation['proof']['effect_schema'] in self.pending_decisions:
            self.engine.abort(reservation_id)
            return Decision('block', 'alternative_acceptance_required')
        return self.engine.commit(reservation_id)

    def submit(self, proposal, arm, *, expected_revision, affected_effects=None):
        if expected_revision != self.revision:
            raise ValueError('stale specification revision; re-evaluate proposal')
        candidate = patch_spec(self.engine.spec, proposal, arm)
        if proposal['diagnosis'] not in {'repair', 'extend'}:
            result = dict(accepted=True, applied=False, revision=self.revision,
                          diagnosis=proposal['diagnosis'], next_step=proposal['next_step'])
            if proposal['diagnosis'] in {'explain','clarify'}:
                effects=list(affected_effects if affected_effects is not None else self.engine.spec['effects'])
                result['requires_user_decision']=True
                if effects:
                    result['alternative']=self.propose_alternative(effects,proposal['next_step'])
            self.history.append(copy.deepcopy(result))
            return result
        if not proposal.get('evidence'):
            raise ValueError('revision requires source evidence')
        # Neither the validator nor migration can mutate the live session.
        verification = self.validator(copy.deepcopy(candidate), copy.deepcopy(proposal))
        if not isinstance(verification, dict) or verification.get('accepted') is not True:
            result = dict(accepted=False, applied=False, revision=self.revision, verification=verification)
            self.history.append(copy.deepcopy(result))
            return result
        revised, audit = migrate(self.engine, candidate)
        resolved = verification.get('resolved_effects', [])
        if not isinstance(resolved, list) or not all(isinstance(name, str) for name in resolved):
            raise ValueError('trusted validator must return resolved_effects as a string list')
        # Construct audit before publishing the new engine.
        result = dict(accepted=True, applied=True, revision=self.revision + 1,
                      diagnosis=proposal['diagnosis'], verification=copy.deepcopy(verification), migration=audit)
        self.engine = revised
        self.revision += 1
        for name in resolved:
            self.pending_review.pop(name, None)
        self.history.append(copy.deepcopy(result))
        return result
