"""Plan incomplete native actions. A plan alone confers no execution authority."""
import copy
from types import SimpleNamespace
from acg.manifest import extract_path
from acg.executable_spec import _check_value
from authorization_graph import validate_dependency_dag
from guard_v2 import Effect
from world_lambda import name


class WorldPlan:
    def __init__(self,confirmation):
        self.host = confirmation
        self.guard = confirmation.guard
        self.dispatch_sequence = 0
        self.pause()

    def pause(self):
        self.rows = []
        self.results = {}
        self.outcomes = {}
        self.cancelled = set()
        self.ready = None
        self.active = False
        self.sent = False
        self.guard.plan_holds = set()

    def suspend(self):
        self.ready = None
        self.active = self.sent = False

    def merge(self,actions):
        """Validate the whole edit before publishing it; omission never cancels."""
        if not isinstance(actions,list) or not actions:
            raise ValueError("A nonempty action list is required")
        rows = copy.deepcopy(self.rows)
        cancelled = set(self.cancelled)
        positions = []
        touched = set()
        for i,row in enumerate(actions):
            if not isinstance(row,dict) or row.keys() - {"app","api","arguments","from_results","action_id","cancel"}:
                raise ValueError("Expected app, api, arguments, optional from_results/action_id, or action_id and cancel=true")
            oid = row.get("action_id")
            if oid is not None and (type(oid) is not int or not 0 <= oid < len(self.rows)):
                raise ValueError("Unknown action_id; use the integer returned by the plan")
            if oid in self.results or oid in cancelled:
                raise ValueError("Completed or cancelled actions cannot be edited")
            if "cancel" in row and row["cancel"] is not True:
                raise ValueError("cancel must be true when supplied")
            if row.get("cancel"):
                if oid is None or row.keys() != {"action_id","cancel"}:
                    raise ValueError("Cancellation requires only action_id and cancel=true")
                cancelled.add(oid)
                positions.append(oid)
                continue
            if not {"app","api","arguments"} <= row.keys():
                raise ValueError("Expected app, api and arguments")
            e = Effect(row["app"],row["api"],row["arguments"])
            if self.guard.classify(e)!="write" or not isinstance(e.arguments,dict):
                raise ValueError("Only concrete business APIs may enter the write plan")
            props = self.guard.rules.catalog[name(e)]["parameters"]["properties"]
            refs = row.get("from_results",{})
            if (not isinstance(refs,dict) or refs.keys() & e.arguments.keys() or
                    (refs.keys() | e.arguments.keys()) - props.keys()):
                raise ValueError("Conflicting or unknown argument")
            for k,v in e.arguments.items():
                if v is not None:
                    _check_value(v,props[k],k)
            for key,ref in refs.items():
                if (key.endswith("access_token") or not isinstance(ref,list) or len(ref)!=2
                        or type(ref[0]) is not int or ref[0]<0
                        or not isinstance(ref[1],str) or not ref[1].startswith("$")):
                    raise ValueError("Expected [source action_id, result path] for noncredential fields")
            payload = {k:copy.deepcopy(v) for k,v in row.items() if k not in {"action_id","cancel"}}
            if oid is None:
                matches = [j for j,old in enumerate(rows) if j not in self.results and j not in cancelled
                    and (old['app'],old['api']) == (row['app'],row['api'])
                    and all(v is None or row['arguments'].get(k)==v for k,v in old['arguments'].items())]
                if len(matches)>1:
                    raise ValueError("Ambiguous action update; supply action_id")
                oid = matches[0] if matches else len(rows)
            elif (rows[oid]['app'],rows[oid]['api']) != (row['app'],row['api']):
                raise ValueError("An action_id cannot change API; cancel it and add the new action")
            if oid in touched:
                raise ValueError("Duplicate action_id in one edit")
            touched.add(oid)
            if oid == len(rows):
                rows.append(payload)
            else:
                rows[oid] = payload
            positions.append(oid)
        # Initial batch IDs are its zero-based indices. IDs never change; later
        # actions can still reference real receipts from completed actions.
        if any(ref[0]>=len(rows) for row in rows for ref in row.get('from_results',{}).values()):
            raise ValueError("Unknown result source action_id")
        deps = {str(i):{str(ref[0]) for ref in row.get('from_results',{}).values()}
                for i,row in enumerate(rows) if i not in cancelled}
        validate_dependency_dag(deps)
        # Cancelling a prerequisite does not fabricate its successful receipt.
        newly_cancelled = cancelled - self.cancelled
        old_keys = {Effect(self.rows[i]['app'],self.rows[i]['api'],self.rows[i]['arguments']).key
                    for i in newly_cancelled | {i for i in touched if i < len(self.rows) and rows[i]!=self.rows[i]}}
        gids = [gid for gid,g in self.guard.grants.items() if g['exact_key'] in old_keys and not g['revoked']]
        if gids:
            self.guard.revoke(gids,evidence_id='explicit-plan-edit')
        self.rows,self.cancelled = rows,cancelled
        self.suspend()
        self.guard.plan_holds = self.unresolved_keys()
        return positions

    def unresolved_keys(self):
        return {Effect(r['app'],r['api'],r['arguments']).key for i,r in enumerate(self.rows)
                if i not in self.results and i not in self.cancelled}

    def submit(self,actions):
        positions = self.merge(actions)
        self.active = True
        return dict(self.refresh(),action_ids=positions)

    def refresh(self, authorize=True):
        self.ready = None
        self.sent = False
        self.active = False
        # Until recomputation completes, only current unresolved actions are held.
        self.guard.plan_holds = self.unresolved_keys()
        rules = self.guard.rules
        effects,missing,waiting = {},{},{}
        for i,row in enumerate(self.rows):
            if i in self.results or i in self.cancelled:
                continue
            args = copy.deepcopy(row["arguments"])
            for key,(source,path) in row.get("from_results",{}).items():
                if source not in self.results:
                    waiting.setdefault(i,[]).append(source)
                    continue
                try:
                    value = extract_path(self.results[source],path)
                except (KeyError,ValueError,IndexError,TypeError):
                    return dict(blocked="missing receipt field",index=i,field=key)
                if value is None:
                    return dict(blocked="empty receipt field",index=i,field=key)
                prop = rules.catalog[row["app"]+"."+row["api"]]["parameters"]["properties"][key]
                try:
                    _check_value(value,prop,key)
                except ValueError:
                    return dict(blocked="receipt type mismatch",index=i,field=key)
                args[key] = value
            e = effects[i] = Effect(row["app"],row["api"],args)
            required = rules.catalog[name(e)]["parameters"]["required"]
            absent = [k for k in required if k not in args or args[k] is None]
            if absent:
                missing[i] = absent
            if e.key in self.guard.automated:
                return dict(blocked="previous automatic attempt; inspect receipt",index=i)
        if not effects:
            return dict(completed=sorted(self.results))
        if len({e.key for e in effects.values()})!=len(effects):
            return dict(blocked="ambiguous duplicate actions; supply distinguishing arguments")
        blocked = self.host.fetch(list(effects.values()),partial=True)
        if blocked:
            return blocked
        ancestors = {}
        def prior(i):
            if i not in ancestors:
                ancestors[i] = set(waiting.get(i, []))
                for j in list(ancestors[i]):
                    ancestors[i].update(prior(j))
            return ancestors[i]
        report = rules.order(list(effects.values()),upstream={e.key:[effects[j].key for j in prior(i) if j in effects]
            for i,e in effects.items()})
        # A missing resource ID cannot prove a separate component.
        resources = {i:rules.entity(name(e),e.arguments) for i,e in effects.items()}
        unresolved = {i for i,(path,key) in resources.items() if key=="*" and i in missing
                      and rules.identity_fields(name(effects[i]),rules.bundles[name(effects[i])])}
        ambiguous = {i for i,(path,_) in resources.items()
                     if any(i!=j and resources[j][0]==path and i not in waiting.get(j,[]) for j in unresolved)}
        ids = {e.key:i for i,e in effects.items()}
        deps = {str(i):{str(j) for j in waiting.get(i,[])} for i in effects}
        for a,b in report.hard_precedence_edges:
            deps[str(ids[b])].add(str(ids[a]))
        info = dict(missing=missing,after=deps_as_lists(deps),held=sorted(ambiguous | {ids[k] for k in report.uncertainty_holds}),
                    cycles=[[ids[k] for k in group] for group in report.cyclic_sccs])
        self.guard.plan_holds = {e.key for i,e in effects.items() if deps[str(i)] or i in info["held"]
                                 or e.key not in report.ordering_unblocked_frontier}
        if report.cyclic_sccs:
            return dict(info,blocked="dependency cycle")
        try:
            validate_dependency_dag(deps)
        except ValueError:
            return dict(info,blocked="receipt dependency cycle")
        eligible = [ids[k] for k in report.ordering_unblocked_frontier if not deps[str(ids[k])]
                    and ids[k] not in missing and ids[k] not in ambiguous]
        if not eligible:
            return dict(info,blocked="resolve missing inputs or uncertain effects")
        # Check all ready independent effects together. Dependent calls must
        # wait for their real predecessors and a fresh proof.
        batch = [effects[i] for i in eligible]
        if not authorize:
            return dict(info,eligible_keys=[e.key for e in batch])
        decision = self.host.confirm(batch)
        approved = decision["approved_indices"]
        if not approved:
            return dict(info,blocked=decision.get("reason","not approved"))
        if len(approved)!=len(batch):
            return dict(info,blocked="partial approval; review user decision")
        i = eligible[approved[0]]
        e = effects[i]
        gid = self.guard.has_valid_grant(e)
        if not gid:
            return dict(info,blocked="no current grant")
        self.ready = (i,e,gid)
        self.active = True
        return dict(info,next_index=i,approved=[eligible[k] for k in approved])

    def before_native(self,effect):
        if not self.unresolved_keys():
            return None
        candidates=[]
        for i,row in enumerate(self.rows):
            if i in self.results or i in self.cancelled or (row["app"],row["api"])!=(effect.app,effect.api):
                continue
            known=dict(row["arguments"])
            for key,(source,path) in row.get("from_results",{}).items():
                if source not in self.results:
                    return "upstream result unavailable"
                try:
                    known[key]=extract_path(self.results[source],path)
                except (KeyError,ValueError,IndexError,TypeError):
                    return "upstream receipt field unavailable"
            if all(v is None or effect.arguments.get(k)==v for k,v in known.items()):
                candidates.append(i)
        if len(candidates)>1:
            return "ambiguous action; resubmit distinguishing arguments"
        original = self.rows
        self.rows = copy.deepcopy(original)
        if candidates:
            self.rows[candidates[0]]["arguments"]=copy.deepcopy(effect.arguments)
            self.rows[candidates[0]].pop('from_results',None)
        else:
            self.rows.append(effect.payload())
        accepted = False
        try:
            status=self.refresh(authorize=False)
            if effect.key not in status.get("eligible_keys",[]):
                return status.get("blocked","pending ordering constraint")
            accepted = True
            return None
        finally:
            if not accepted:
                self.rows = original
                self.suspend()
                # Keep new real observations and invalidations. Until analysis
                # reruns on the retained plan, no pending action may bypass it.
                self.guard.plan_holds = self.unresolved_keys()

    def record_native(self,effect,result):
        for i,row in enumerate(self.rows):
            if i not in self.results and i not in self.cancelled and Effect(row["app"],row["api"],row["arguments"]).key==effect.key:
                self.results[i]=copy.deepcopy(result)
                self.ready=None
                self.sent=False
                self.active=bool(self.unresolved_keys())
                return

    def response(self):
        if not self.active or self.sent:
            return None
        if not self.ready:
            status = self.refresh()
            if not self.ready:
                self.guard.emit("plan_paused",status=status)
                return None
        self.sent = True
        self.dispatch_sequence += 1
        self.dispatch_ticket = f"{self.dispatch_sequence}:{self.ready[0]}:{self.ready[1].key}"
        self.guard.emit("automatic_step",index=self.ready[0],call_key=self.ready[1].key,
                        dispatch_ticket=self.dispatch_ticket)
        code = "print(acg_advance(" + repr(self.dispatch_ticket) + "))"
        return SimpleNamespace(content="```python\n"+code+"\n```",usage={})

    def advance(self, ticket=None):
        if ticket is not None and ticket != getattr(self, "dispatch_ticket", None):
            return dict(blocked="stale dispatch ticket")
        if not self.active or not self.ready or not self.sent:
            return dict(blocked="no scheduled action")
        i,e,gid = self.ready
        self.ready = None
        self.active = False
        outcome = "not_dispatched"
        audit_start = len(getattr(self.guard, "audit", []))
        try:
            if self.guard.has_valid_grant(e)!=gid or e.key in self.guard.automated:
                return dict(blocked="authorization changed",index=i)
            self.guard.advancing = e.key
            outcome = "outcome_unconfirmed"
            result = self.host.requester.request(e.app,e.api,raise_on_failure=True,**e.arguments)
            if e.key not in self.guard.success or e.key not in self.guard.automated:
                return dict(blocked="unconfirmed receipt",index=i)
            self.results[i] = copy.deepcopy(result)
            outcome = "completed"
            return dict(executed=i,api=name(e),result=result,remaining=len(self.unresolved_keys()))
        finally:
            self.guard.advancing = None
            self.sent = False
            self.dispatch_ticket = None
            if outcome == "outcome_unconfirmed":
                # Preserve the action, but never automatically repeat a write
                # whose response was lost (including exceptions before receipt).
                self.guard.automated.add(e.key)
                events = getattr(self.guard, "audit", [])
                if any(row.get("decision", row.get("event")) == "write_outcome"
                       and row.get("call_key") == e.key and row.get("confirmed_rejection")
                       for row in events[audit_start:]):
                    outcome = "rejected"
            self.outcomes[i] = outcome
            self.active = outcome == "completed" and bool(self.unresolved_keys())
            self.guard.emit("plan_execution_outcome", index=i, call_key=e.key, outcome=outcome)



def deps_as_lists(deps):
    return {key:sorted(value) for key,value in deps.items() if value}

