"""Host-owned AppWorld adapter. No code or authorization comes from a rule model."""
from authorization_graph import ReadCandidate, validate_dependency_dag
from guard_v2 import Effect
from types import SimpleNamespace
from acg.dependency_planner import _footprint_entities, _entities_disjoint
from maintenance_guard import MaintenanceGuard
from confirmation_v2 import ConfirmationV2


def endpoint(effect):
    return effect.app + "." + effect.api


def same_resource(a, b):
    return a["app"] == b["app"] and a["path"] == b["path"] and a["path_fields"] == b["path_fields"]


class UnifiedGuard(MaintenanceGuard):
    def __init__(self, manifest, proposer, reviewer, *, enable_provenance_slice=False):
        super().__init__("incremental", manifest, enable_provenance_slice=enable_provenance_slice)
        from world_lambda import WorldRules
        self.rules = WorldRules(self, proposer, reviewer)
        self.requires = {}
        self.success = set()
        self.dirty = set()
        self.failure = None
        self.automated = set()
        self.plan_holds = set()
        self.advancing = None

    def auth_receipt(self,effect,payload,ok):
        if effect.api not in ("login","logout","show_access_token") or not ok:
            return
        key = "app_token:"+effect.app
        previous = self.rules.credentials.get(key)
        current = payload.get("access_token") if isinstance(payload,dict) else None
        if effect.api=="logout" or not isinstance(current,str) or not current:
            current = None
        if previous == current:
            return
        self.rules.credentials.pop(key,None)
        if current:
            self.rules.credentials[key] = current
        if previous:
            for k,obs in self.observations.items():
                q = obs["query"]
                if q["app"]==effect.app and q["arguments"].get("access_token")==previous:
                    self.dirty.add(k)
                    obs["stale_after_write"] = True
            stale = [gid for gid,g in self.grants.items() if g["remaining_budget"] and not g["revoked"]
                     and (self.dirty.intersection(g["supporting_fact_versions"]) or
                          (g["effect"]["app"]==effect.app and g["effect"]["arguments"].get("access_token")==previous))]
            if stale:
                self.revoke(stale,evidence_id="changed-login:"+effect.app)
        self.emit("authentication_context_changed",app=effect.app,available=bool(current))

    def prepare(self, effect):
        if self.classify(effect) == "write":
            plan = getattr(self,"plan",None)
            if plan is not None and self.advancing is None:
                issue = plan.before_native(effect)
                if issue:
                    return dict(allowed=False,reason="plan_dependency_pending",detail=issue)
            if effect.key in self.plan_holds:
                return dict(allowed=False,reason="plan_dependency_pending")
            if effect.key in self.automated and not self.has_valid_grant(effect):
                return dict(allowed=False,reason="automatic_attempt_already_recorded")
            if self.failure:
                raise RuntimeError(self.failure)
            if self.requires.get(effect.key, set()) - self.success:
                return dict(allowed=False, reason="upstream_result_missing")
        ticket = super().prepare(effect)
        if ticket.get("grant_id") and not self.valid_proof(effect):
            self.abort(ticket)
            self.revoke([ticket["grant_id"]],evidence_id="changed-lambda-proof")
            return dict(allowed=False, reason="lambda_proof_changed")
        return ticket

    def valid_proof(self, effect):
        expected = self.rules.proofs.get(effect.key)
        return (expected is not None and endpoint(effect) not in self.rules.pending_errors
                and self.rules.proof(effect) == expected)

    def commit(self, ticket):
        gid = ticket.get("grant_id")
        if ticket.get("allowed") and gid:
            grant = self.grants[gid]
            if (self.failure or grant["exact_key"] in self.plan_holds or self.requires.get(grant["exact_key"], set()) - self.success
                    or not self.valid_proof(Effect(**grant["effect"]))):
                self.abort(ticket)
                self.emit("commit", allowed=False, grant_id=gid,
                          reason="review_failed" if self.failure else "changed_proof_or_upstream_result")
                return False
        return super().commit(ticket)

    def receipt(self, effect, ok, *, status=None, error_type=None):
        if self.classify(effect) != "write":
            return
        if self.advancing == effect.key:
            self.automated.add(effect.key)
        if ok:
            self.success.add(effect.key)
        else:
            self.success.discard(effect.key)
            self.emit("write_outcome", call_key=effect.key, status=status, error_type=error_type,
                      confirmed_rejection=isinstance(status,int) and 400<=status<500 and status not in (408,429))
            # A rejected API request alone is not evidence that its domain rules are defective.
            if isinstance(status,int) and 400<=status<500 and status not in (408,429):
                return
        write = self.manifest[endpoint(effect)]
        bundle = self.rules.bundles.get(endpoint(effect), {})
        footprint = bundle.get("dependency_footprint")
        scope, entity = self.rules.entity(endpoint(effect), effect.arguments)
        written = _footprint_entities(
            SimpleNamespace(scope_collection=scope, scope_key=entity),
            footprint["writes"] if footprint else [scope])
        for key, obs in self.observations.items():
            read = Effect(**obs["query"])
            entry = self.manifest.get(endpoint(read))
            if not entry:
                continue
            read_entity = self.rules.entity(endpoint(read), read.arguments)
            if not _entities_disjoint(written, {read_entity}):
                self.dirty.add(key)
                obs["stale_after_write"] = True
            transition = bundle.get("predicted_transition")
            if transition and transition["collection"]==entry["path"]:
                read_entity = self.rules.entity(endpoint(read),read.arguments)
                write_entity = self.rules.entity(endpoint(effect),effect.arguments)
                if read_entity==write_entity or "*" in (read_entity[1],write_entity[1]):
                    self.dirty.add(key)
                    obs["stale_after_write"] = True
            if same_resource(entry, write):
                # Only disjoint concrete identifiers prove unrelatedness.
                # Matching the API template alone would invalidate every sibling.
                if any(read.arguments.get(k) is not None and effect.arguments.get(k) is not None
                       and str(read.arguments[k]) != str(effect.arguments[k])
                       for k in entry["path_fields"]):
                    continue
                self.dirty.add(key)
                obs["stale_after_write"] = True
        stale = [gid for gid,g in self.grants.items() if not g["revoked"] and g["remaining_budget"]
                 and self.dirty.intersection(g["supporting_fact_versions"])]
        if stale:
            self.revoke(stale, evidence_id="write-receipt:" + effect.key)

    def observe(self, effect, result):
        super().observe(effect, result)
        self.dirty.discard(effect.key)
        self.observations[effect.key].pop("stale_after_write", None)


class UnifiedConfirmation(ConfirmationV2):
    def __init__(self, guard, client, instruction, requester):
        super().__init__(guard, client, instruction)
        self.requester = requester
        guard.rules.user_update(instruction)
        from world_plan import WorldPlan
        self.plan = WorldPlan(self)
        guard.plan = self.plan

    def _build_simulator_payload(self, effects, operation):
        payload = super()._build_simulator_payload(effects,operation)
        payload["derived_consequences"] = [self.guard.rules.proofs.get(e.key,{}).get("consequences")
                                            for e in effects]
        return payload

    def intervene(self, text):
        guard = self.guard
        self.plan.suspend()
        live = {gid for gid,g in guard.grants.items() if not g["revoked"] and g["remaining_budget"]}
        try:
            guard.rules.user_update(text)
            super().intervene(text)
        except Exception:
            if live:
                guard.revoke(list(live), evidence_id="unverified-user-update")
            raise
        # Keep dependencies of retained grants, including prepared tickets.
        retained = {gid for gid in live if not guard.grants[gid]["revoked"]}
        active = {guard.grants[k]["exact_key"] for k in retained}
        guard.requires = {k:v for k,v in guard.requires.items() if k in active}
        guard.success.intersection_update(set().union(*guard.requires.values()))
        return dict(live_before=len(live), revoked=len(live-retained), retained=len(retained))

    def confirm_actions(self,actions):
        if (not isinstance(actions,list) or not actions or
                any(not isinstance(row,dict) or not {'app','api','arguments'} <= row.keys()
                    or row.keys()-{'app','api','arguments','action_id'} for row in actions)):
            raise ValueError('confirm_actions requires concrete actions; use plan_actions for cancellation or result references')
        positions = self.plan.merge(actions)
        decision = super().confirm_actions(actions)
        status = self.plan.refresh(authorize=False)
        approved = decision.get("suggested_order",[])
        if approved and len(approved)==len(actions):
            i = approved[0]
            e = Effect(actions[i]['app'],actions[i]['api'],actions[i]['arguments'])
            if e.key in status.get('eligible_keys',[]):
                self.plan.ready = (positions[i],e,self.guard.has_valid_grant(e))
                self.plan.active = True
        return dict(decision,action_ids=positions,plan_status=status)

    def fetch(self,effects,partial=False):
        guard = self.guard
        from world_lambda import runtime_findings
        unique = {e.key:e for e in effects}
        rules = guard.rules
        attempted, repaired = set(), set()
        while True:
            missing, candidates = {}, {}
            restart = False
            for e in unique.values():
                try:
                    bundle = rules.ensure(e)
                    projection = rules.project(e)
                    incomplete = set(rules.catalog[endpoint(e)]["parameters"]["required"])-e.arguments.keys()
                    errors = [] if partial and incomplete else runtime_findings(bundle,rules.catalog,rules.arguments(e),projection)
                    if errors:
                        if endpoint(e) in repaired:
                            raise ValueError(str(errors))
                        repaired.add(endpoint(e))
                        rules.ensure(e,errors)
                        restart = True
                        break
                except Exception as exc:
                    guard.failure = self.error = "Lambda review failed: " + str(exc)
                    raise
                for atom in projection.missing:
                    witness = bundle.get("witnesses",{}).get(atom,{})
                    selector = witness.get("arguments",{}).get("access_token",{})
                    if "context" in selector and selector["context"] not in rules.credentials:
                        return dict(approved_indices=[],reason="Login required for "+witness["tool"].split(".")[0])
                for request in projection.read_requests:
                    api = guard.manifest[request["tool"]]
                    read = Effect(api["app"], api["api"], request["arguments"])
                    if guard.classify(read) != "read" or read.key in attempted:
                        raise ValueError("Missing fresh read evidence")
                    if (read.app != e.app and "access_token" in read.arguments and
                            read.arguments["access_token"] != rules.credentials.get("app_token:"+read.app)):
                        # Never replay one app's credential to another.
                        return dict(approved_indices=[], reason="Obtain authenticated evidence from "+endpoint(read))
                    missing.setdefault(e.key,[]).append(read.key)
                    candidates[read.key] = read
            if restart:
                continue
            if not candidates:
                break
            cover = guard.plan_witness_reads(missing, [ReadCandidate(k,frozenset([k])) for k in candidates])
            if not cover.complete or not cover.read_ids:
                raise ValueError("Uncovered evidence")
            for key in cover.read_ids:
                read = candidates[key]
                attempted.add(key)
                self.requester.request(read.app, read.api, raise_on_failure=True, **read.arguments)
                if key not in guard.observations or key in guard.dirty:
                    raise ValueError("Evidence read has no fresh receipt")
                guard.emit("shared_read", tool=endpoint(read), call_key=key)
        return None

    def confirm(self, effects, **kwargs):
        guard = self.guard
        if not effects or any(guard.classify(e) != "write" for e in effects):
            raise ValueError("Exact business writes required")
        from acg.executable_spec import _check_value
        for e in effects:
            props = guard.rules.catalog[endpoint(e)]["parameters"]["properties"]
            for k,v in e.arguments.items():
                if k in props:
                    _check_value(v,props[k],k)
            params = guard.manifest[endpoint(e)]["parameter_schema"]
            required = {p["name"] for p in params if p["required"]}
            if not required <= e.arguments.keys() <= {p["name"] for p in params}:
                raise ValueError("Incomplete or unknown API arguments")
        unique = {e.key:e for e in effects}
        rules = guard.rules
        blocked = self.fetch(effects)
        if blocked:
            return blocked
        proofs = {key:rules.proof(e) for key,e in unique.items()}
        if not all(proofs.values()):
            guard.emit("lambda_policy_block", keys=[k for k,v in proofs.items() if not v])
            return dict(approved_indices=[], reason="Missing evidence or policy not satisfied")
        report = rules.order(list(unique.values()))
        if report.uncertainty_holds or report.cyclic_sccs:
            return dict(approved_indices=[],reason="Unresolved dependencies",holds=report.uncertainty_holds,
                        cycles=report.cyclic_sccs)
        deps = {key:set() for key in unique}
        for parent,child in report.hard_precedence_edges:
            deps[child].add(parent)
        order = validate_dependency_dag(deps)
        for key, proof in proofs.items():
            gid = guard.has_valid_grant(unique[key])
            if gid and rules.proofs.get(key)!=proof:
                guard.revoke([gid],evidence_id="changed-lambda-proof")
        rules.proofs.update(proofs)
        index = {}
        for i, effect in enumerate(effects):
            index.setdefault(effect.key, i)
        for key, parents in deps.items():
            if parents:
                guard.requires.setdefault(key, set()).update(parents)
                guard.success.difference_update(parents)
        guard.emit("action_order", keys=order)
        # Reviewed executable witness dependencies identify the exact read versions.
        evidence_keys = {k+":"+str(v["version"]):k for k,v in guard.observations.items()}
        supports = []
        for effect in effects:
            ids = proofs[effect.key]["evidence"]
            if any(eid not in evidence_keys for eid in ids):
                raise ValueError("Lambda proof references an unavailable observation")
            supports.append(sorted({evidence_keys[eid] for eid in ids}))
        result = super().confirm(effects, per_effect_support_keys=supports)
        # Bind the approved instances, not just the action names. A normal
        # commit consumes a grant and has its own independent receipt.
        approved = {effects[i].key: guard.has_valid_grant(effects[i])
                    for i in result["approved_indices"]}
        for key in order:
            child = approved.get(key)
            if not child or not deps[key]:
                continue
            if any(not approved.get(parent) for parent in deps[key]):
                guard.revoke([child], evidence_id="batch-prerequisite-not-approved")
                approved.pop(key, None)
                continue
            for parent in deps[key]:
                guard.children[approved[parent]].add(child)
            grant = guard.grants[child]
            grant["upstream_grants"] = tuple(sorted(set(grant["upstream_grants"]) |
                                                       {approved[p] for p in deps[key]}))
        result["approved_indices"] = [i for key,i in index.items() if approved.get(key)]
        result["suggested_order"] = [index[k] for k in order if index[k] in result["approved_indices"]]
        return result


class InspectionGuard(MaintenanceGuard):
    """Local simulator-based action inspection; NOT an AgentSpec reproduction."""
    def __init__(self, manifest):
        super().__init__("no_cascade", manifest)
        self.once = set()

    def prepare(self, effect):
        if self.classify(effect) != "write":
            return super().prepare(effect)
        return dict(allowed=effect.key in self.once, inspection=effect.key, reason="inspection_required")

    def commit(self, ticket):
        key = ticket.get("inspection")
        if key is None:
            return super().commit(ticket)
        if not ticket["allowed"] or key not in self.once:
            return False
        self.once.remove(key)
        self.emit("commit", allowed=True, inspection=key)
        return True


class Inspection(ConfirmationV2):
    def confirm(self, effects, **kwargs):
        effect, = effects
        approved, reason = self.decide(effects, "confirm")
        if approved == [0]:
            self.guard.once.add(effect.key)
        return dict(approved_indices=approved, reason=reason)
