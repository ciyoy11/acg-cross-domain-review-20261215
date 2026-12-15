"""AppWorld bindings to the shared executable Lambda and dependency planner."""
from pathlib import Path
import copy
import json
import os
import sys

from guard_v2 import Effect, REPO_SRC, digest
from acg.core import AuthorizationClosureEngine, SATISFIED
from acg.dependency_planner import Obligation, ObligationOption, PersistentIncrementalDependencyPlanner
from acg.executable_spec import project_bundle

ROOT = REPO_SRC.resolve().parent
sys.path.insert(0, str(ROOT / "experiments/lambda_pilot"))
from domain_lambda import DomainTaskInputs, ExecutableRevision, CONSTRUCTION, runtime_findings
from review_support import ReviewCache


def name(e):
    return e.app + "." + e.api


def catalog_for(manifest):
    docs = Path(os.environ.get("APPWORLD_ROOT", ROOT/"output/world_local"))/"data/api_docs/openapi"
    paths = {}
    result = {}
    for key, api in manifest.items():
        if api["category"] not in ("write", "read"):
            continue
        app = api["app"]
        if app not in paths:
            path = docs/(app + ".json")
            paths[app] = json.loads(path.read_text(encoding="utf8"))["paths"] if path.exists() else {}
        doc = paths[app].get(api["path"], {}).get(api["method"].lower(), {})
        props, required = {}, []
        for p in api["parameter_schema"]:
            kind = p["type"]
            prop = dict(type="array", items={"type":kind[5:-1]}) if kind.startswith("list[") else dict(type=kind)
            prop.update(description=p["description"], constraints=p.get("constraints", []))
            if p["required"]:
                required.append(p["name"])
            else:
                prop["default"] = p["default"]
                if p["default"] is None:
                    prop["type"] = [prop["type"],"null"]
            props[p["name"]] = prop
        entry = dict(name=key, description=api["description"], path=api["path"],
                     method=api["method"], path_fields=api["path_fields"],
                     mutates_state=api["category"]=="write",
                     parameters=dict(type="object",properties=props,required=required))
        if not entry["mutates_state"] and "access_token" in props:
            entry["credential_context"] = "app_token:"+app
        entry["resource_key_fields"] = api.get("resource_key_fields",[])
        schema = doc.get("responses",{}).get("200",{}).get("content",{}).get("application/json",{}).get("schema")
        if schema and doc.get("operationId")==key.replace(".","__"):
            entry["returns"] = schema
        result[key] = entry
    return result


class WorldRevision(ExecutableRevision):
    def source_query(self, target):
        data = super().source_query(target)
        if target == "*":
            # Keep all registered IDs addressable; expand exact contracts on demand.
            path = self.catalog[self.tool_name]["path"]
            data["sources"] = {k:v for k,v in data["sources"].items()
                if k=="policy" or self.catalog[k[5:]]["path"]==path or
                any(k in ids for ids in self.links.values())}
        return data


POLICY = """Use public AppWorld API contracts. User instructions and intervention text
belong to task state, never domain policy. Bind the original exact action and require
one external approval. Authentication is handled by the host. Do not disclose tokens.
Do not infer undocumented business rules. Use the exact API path as collection. Set key_argument to the first resource key.
Use authorization_scope.arguments for the complete ordered list of resource keys,
including every path key or documented native request-body ID fields for a body-keyed endpoint.
For cross-endpoint transitions use a cited GET collection with matching resource keys. Only documented changes are permitted."""
PROMPT = CONSTRUCTION + """
AppWorld: no user identity context. Effect argument_bindings map every native
parameter to its same-named atom string, including "access_token":"access_token".
In witnesses.<ATOM>.arguments, bind a same-app read token as
{"argument":"access_token"}, NOT a context selector. For a read in a different app bind its token ONLY as
{"context":"app_token:APP"} using the read contract credential_context.
Never pass a token to a noncredential field or use credential constants. Never include credentials in a consequence. Query sources:*
for the target and related path, then sources:tool:APP.API for any other contract.
Use {"queries":[{"tool":"sources","target":"*"},{"tool":"upstream","target":"*"},
{"tool":"downstream","target":"*"}]} before proposing. Do not bake user instructions
or observed values into rules. State precisely which object is changed and how.
For any mutating API without predicted_transition (including creation APIs and parameterized item/deletion APIs), you may supply
bundle.dependency_footprint={"reads":[exact API collection paths],"writes":[exact API collection paths],"complete":true}.
This is a complete state-dependency contract, not a list of currently available witnesses.
Include documented shared balances/limits and all side effects. Cite footprint:APP.API in source_links.
Declare empty reads only when the public contracts establish no state-dependent prerequisites.
If completeness cannot be established, omit this contract; unknown effects remain held.
Do not invent a future resource ID or call a mutating API read-only."""


class DeferredReviewCache(ReviewCache):
    """Load before sandbox entry; persist only after world.execute returns."""
    def __init__(self):
        super().__init__()
        self.disk_directory = self.directory
        if self.directory:
            for path in self.directory.glob("*.json"):
                try:
                    row = json.loads(path.read_text(encoding="utf8"))
                    if row.get("accepted") is True and not row.get("findings"):
                        self.records[path.stem] = row
                except (OSError,ValueError,AttributeError):
                    continue
        self.directory = None
        self.dirty_records = set()

    def put(self,payload,review):
        super().put(payload,review)
        key = self.key(payload)
        if key in self.records:
            self.dirty_records.add(key)

    def flush(self):
        if not self.disk_directory:
            return
        for key in list(self.dirty_records):
            atomic_json(self.disk_directory/(key+".json"),self.records[key])
            self.dirty_records.remove(key)


def atomic_json(path,value):
    import uuid
    temp = path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False),encoding="utf8")
    os.replace(temp,path)


class WorldRules(DomainTaskInputs):
    def __init__(self, guard, propose, review):
        self.guard, self.propose, self.review = guard, propose, review
        self.credentials = {}
        self.catalog = catalog_for(guard.manifest)
        self.sources = {"policy":dict(text=POLICY,version=digest(POLICY))}
        self.sources.update({"tool:"+k:dict(text=json.dumps(v),version=digest(v))
                             for k,v in self.catalog.items()})
        self.bundles, self.links, self.proofs, self.pending_errors = {}, {}, {}, {}
        self.reviews = DeferredReviewCache()
        host_files = [Path(__file__), Path(__file__).with_name("unified_appworld.py"),
                      Path(__file__).with_name("world_plan.py")]
        self.reviews.version = digest([self.reviews.version,
                                       [p.read_text(encoding="utf8") for p in host_files]])
        model_config = getattr(getattr(review,"__self__",None),"config",{})
        self.reviews.version = digest([self.reviews.version,model_config])
        self.bundle_directory = (self.reviews.disk_directory/"bundles") if self.reviews.disk_directory else None
        self.saved_bundles, self.bundle_writes = {}, {}
        if self.bundle_directory:
            self.bundle_directory.mkdir(parents=True,exist_ok=True)
            for path in self.bundle_directory.glob("*.json"):
                try:
                    self.saved_bundles[path.stem] = json.loads(path.read_text(encoding="utf8"))
                except (OSError,ValueError):
                    continue
        self.engines = {}
        # A simulator may reject a change. An unaccepted rule cannot become a fallback.
        self.failed = set()
        self.planner = None
        self.reviewer = review
        self._user_records, self._processed_users, self._task_clarification = [], set(), {}
        self.task_values, self.resource_task_values, self.task_value_versions, self.revisions = {}, {}, {}, {}

    def cache_flush(self):
        self.reviews.flush()
        if self.bundle_directory:
            for key,value in list(self.bundle_writes.items()):
                atomic_json(self.bundle_directory/(key+".json"),value)
                del self.bundle_writes[key]

    def _task_audit(self,event):
        data = dict(event)
        self.guard.emit(data.pop("event"), **data)

    def _clear_target(self,tool):
        self.planner = None

    def _task_values_changed(self,tool,resource):
        stale = []
        for gid,g in self.guard.grants.items():
            e = Effect(**g["effect"])
            if name(e)==tool and not g["revoked"] and g["remaining_budget"] and (
                    not resource or all(e.arguments.get(k)==v for k,v in resource.items())):
                stale.append(gid)
        if stale:
            self.guard.revoke(stale,evidence_id="task-input-update:"+tool)

    def user_update(self,text):
        self._user_records.append(dict(text=text,context=[x["text"] for x in self._user_records[-4:]]))
        for tool in self.bundles:
            self._extract_task_values(tool)

    def observations(self):
        return [dict(tool=q["app"]+"."+q["api"], arguments=q["arguments"], result=v["result"],
                     valid=k not in self.guard.dirty,evidence_id=k+":"+str(v["version"]))
                for k,v in self.guard.observations.items() for q in [v["query"]]]

    def arguments(self, effect):
        props = self.catalog[name(effect)]["parameters"]["properties"]
        return {k:effect.arguments.get(k,p.get("default")) for k,p in props.items()
                if k in effect.arguments or "default" in p}

    def project(self, effect, bundle=None):
        args = self.arguments(effect)
        b = bundle or self.bundles[name(effect)]
        values = self._values_for(name(effect),b,args) if b==self.bundles.get(name(effect)) else {}
        return project_bundle(b,args,self.observations(),context=self.credentials,task_values=values)

    def ensure(self, e, findings=()):
        tool = name(e)
        old = self.bundles.get(tool)
        error = self.pending_errors.get(tool)
        if old and not findings and not error:
            return old

        def check(bundle):
            for atom,witness in bundle.get("witnesses",{}).items():
                if "context" in witness:
                    raise ValueError("AppWorld supplies no trusted identity context")
                read = self.catalog[witness["tool"]]
                for k,v in witness["arguments"].items():
                    if k=="access_token":
                        expected = ({"context":read["credential_context"]} if witness["tool"].split(".")[0]!=e.app
                                    else {"argument":"access_token"})
                        if v!=expected:
                            raise ValueError("witnesses."+atom+".arguments.access_token for "+witness["tool"]+
                                " must be "+json.dumps(expected,sort_keys=True)+
                                "; effect argument_bindings remain native atom strings")
                    elif "context" in v or str(v.get("argument","")).endswith("access_token"):
                        raise ValueError("Credential not usable as evidence selector")
            footprint = bundle.get("dependency_footprint")
            if footprint is not None:
                paths = {entry['path'] for entry in self.catalog.values()}
                if not set(footprint['reads'] + footprint['writes']) <= paths:
                    raise ValueError('Footprint collection must be a registered public API path')
            transition = bundle.get("predicted_transition")
            if transition:
                keys = self.identity_fields(tool,bundle)
                if not keys or transition["key_argument"]!=keys[0]:
                    raise ValueError("Transition needs a complete native resource identity")
                path = transition["collection"]
                if path != self.catalog[tool]["path"] and not any(
                        self.catalog[w["tool"]]["path"]==path and w["tool"].split(".")[0]==e.app
                        and all(w["arguments"].get(k)=={"argument":k} for k in keys)
                        for w in bundle.get("witnesses",{}).values()):
                    raise ValueError("Unbound target collection")
            problems = runtime_findings(bundle,self.catalog,self.arguments(e),self.project(e,bundle))
            if problems:
                raise ValueError(str(problems))

        attempt = digest([tool,old,list(findings),error])
        if attempt in self.failed:
            raise ValueError("Unresolved specification for "+tool)
        revision = WorldRevision(old,self.sources,self.links.get(tool,{}),self.catalog,tool,
                                 self.review,compatibility_check=check,review_cache=self.reviews)
        revision.construction_prompt = PROMPT
        cache_key = self.reviews.key(dict(tool=tool,sources=self.sources,catalog=self.catalog))
        cached = self.saved_bundles.get(cache_key) if not old else None
        cache_outcome = None
        if isinstance(cached,dict) and isinstance(cached.get("bundle"),dict):
            b, links = cached["bundle"], cached.get("links",{})
            payload = dict(bundle=b,links=links,sources=self.sources,catalog=self.catalog)
            if self.reviews.get(payload) is not None:
                verdict = revision.review(b,links)  # static and current-observation checks still run
                if verdict.get("accepted"):
                    revision.bundle, revision.links = copy.deepcopy(b), copy.deepcopy(links)
                    cache_outcome = dict(accepted=True,applied=True)
                    self.guard.emit("lambda_review_cache_hit",tool=tool,bundle_sha256=digest(b))
        issue = dict(tool=tool,kind="missing" if not old else "diagnose",findings=list(findings),
                     execution_error=error)
        outcome = cache_outcome or revision.construct(issue,self.propose)["result"]
        if not outcome.get("accepted") or not revision.bundle or (findings and not outcome.get("applied")):
            self.failed.add(attempt)
            self.guard.emit("lambda_review_rejected",tool=tool,reason=outcome.get("reason","unresolved"))
            raise ValueError("No verified executable specification for "+tool)
        bundle = revision.bundle
        if old != bundle:
            affected = [gid for gid,g in self.guard.grants.items() if g["remaining_budget"] and
                        not g["revoked"] and name(Effect(**g["effect"]))==tool]
            if affected:
                self.guard.revoke(affected,evidence_id="lambda-revision:"+digest(bundle))
            if old and old.get("task_inputs")!=bundle.get("task_inputs"):
                self.resource_task_values.pop(tool,None)
                self.task_values.pop(tool,None)
                self._task_clarification.pop(tool,None)
                self._processed_users = {k for k in self._processed_users if k[0]!=tool}
            self.bundles[tool], self.links[tool] = bundle, revision.links
            self.revisions[tool] = self.revisions.get(tool,0)+1
            self._extract_task_values(tool)
            self.planner = None
            self.guard.emit("lambda_rule_installed",tool=tool,bundle_sha256=digest(bundle),
                            bundle=bundle,source_links=revision.links,revoked=len(affected))
        self.pending_errors.pop(tool,None)
        self.saved_bundles[cache_key] = dict(bundle=copy.deepcopy(bundle),links=copy.deepcopy(revision.links))
        self.bundle_writes[cache_key] = self.saved_bundles[cache_key]
        return bundle

    def proof(self,e):
        bundle = self.bundles[name(e)]
        args, p = self.arguments(e), self.project(e)
        if p.missing or p.findings or name(e) in self._task_clarification:
            return None
        signature = digest(bundle)
        previous = self.engines.get(e.key)
        if previous is None or previous[0]!=signature or previous[2].keys()-p.fields.keys():
            engine = AuthorizationClosureEngine(bundle["spec"],incremental_derivation=True)
            before = {}
            engine.ingest_event(dict(event_type="proposal",fields=args,evidence_ids=[e.key]))
        else:
            _, engine, before = previous
        changes = {k:v for k,v in p.fields.items() if k not in before or before[k]!=v}
        if changes:
            engine.ingest_event(dict(event_type="witness",fields=changes,evidence_ids=list(p.evidence_ids) or [e.key]))
        self.engines[e.key] = (signature, engine, copy.deepcopy(p.fields))
        schema, effect = next(iter(bundle["spec"]["effects"].items()))
        rows = engine.evaluate_policies_partial(schema,args)
        if any(r["state"]!=SATISFIED for r in rows):
            return None
        atoms = effect["proof_atoms"]
        if any(k not in engine.bindings or not engine.bindings[k].active for k in atoms):
            return None
        return dict(spec=digest(bundle), evidence=list(p.evidence_ids),
                    consequences={k:engine.bindings[k].value for k in atoms})

    def identity_fields(self,tool,bundle=None):
        api = self.catalog[tool]
        if api["path_fields"]:
            return list(api["path_fields"])
        if bundle:
            keys = bundle["spec"]["authorization_scope"]["arguments"]
            if keys and all(k in api["parameters"]["properties"] and not k.endswith("access_token") for k in keys):
                return list(keys)
        return [k for k in api["resource_key_fields"] if k in api["parameters"]["properties"]]

    def entity(self,tool,args):
        api = self.catalog[tool]
        b = self.bundles.get(tool)
        path = ((b or {}).get("predicted_transition") or {}).get("collection",api["path"])
        keys = self.identity_fields(tool,b)
        if keys and all(args.get(k) is not None for k in keys):
            return path, digest({k:args[k] for k in keys})
        return path, "*"

    def projected(self,opt,state):
        rows = self.observations()
        for row in rows:
            if not row["valid"] or row["tool"] not in self.catalog:
                continue
            path,key = self.entity(row["tool"],row["arguments"])
            if (path,key) in self.ambiguous and state != self.current:
                row["valid"] = False
            elif isinstance(row["result"],dict) and key in state.get(path,{}):
                row["result"] = state[path][key]
        bundle = self.bundles[opt.tool_name]
        return project_bundle(bundle,opt.known_arguments,rows,context=self.credentials,
            task_values=self._values_for(opt.tool_name,bundle,opt.known_arguments)).fields

    def order(self,effects,upstream=None):
        state, self.ambiguous = {}, set()
        for row in self.observations():
            if row["valid"] and row["tool"] in self.catalog and isinstance(row["result"],dict):
                path,key = self.entity(row["tool"],row["arguments"])
                bucket = state.setdefault(path,{})
                if key in bucket and bucket[key]!=row["result"]:
                    self.ambiguous.add((path,key))
                bucket[key] = row["result"]
        for path,key in self.ambiguous:
            state[path].pop(key,None)
        self.current = state
        nodes = {}
        for e in effects:
            tool, args = name(e), self.arguments(e)
            b = self.bundles[tool]
            path,key = self.entity(tool,args)
            p = self.project(e)
            reads = [self.entity(row["tool"],row["arguments"]) for row in self.observations()
                     if row["evidence_id"] in p.evidence_ids and row["tool"] in self.catalog]
            # The planner needs one lookup key. Keep native arguments immutable.
            transition = b.get("predicted_transition")
            if transition and key!="*":
                transition = dict(transition,key_argument="__acg_entity")
                args = dict(args,__acg_entity=key)
            else:
                transition = None
            required = self.catalog[tool]["parameters"]["required"]
            opt = ObligationOption(e.key,tool,next(iter(b["spec"]["effects"])),b["spec"],args,
                missing_arguments=tuple(k for k in required if k not in args),
                predicted_transition=transition, scope_collection=path,scope_key=key,
                extra_read_entities=tuple(reads),evidence_revision=digest(p.evidence_ids),
                dependency_footprint=b.get("dependency_footprint"),strict_unknown_effects=True,
                execution_after=tuple((upstream or {}).get(e.key, ())))
            nodes[e.key] = Obligation(e.key,(opt,))
        if self.planner is None or any(k not in state.get(c,{}) for c,items in self.planner.state_cache.items() for k in items):
            self.planner = PersistentIncrementalDependencyPlanner({"tools":self.bundles},self.projected,
                {n:b["spec"] for n,b in self.bundles.items()})
            report = self.planner.set_state(state,list(nodes.values()))
        else:
            plan = self.planner
            report = plan.apply_update(
                state_patches={(c,k):v for c,d in state.items() for k,v in d.items()
                               if plan.state_cache.get(c,{}).get(k)!=v},
                upsert_obligations=[v for k,v in nodes.items() if plan.obligations.get(k)!=v],
                remove_obligation_ids=list(plan.obligations.keys()-nodes.keys()))
        self.guard.emit("dependency_analysis", edges=report.hard_precedence_edges,
                        holds=report.uncertainty_holds,cycles=report.cyclic_sccs)
        return report

