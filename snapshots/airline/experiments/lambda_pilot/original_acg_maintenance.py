"""Maintain original Retail specifications without replacing their execution path.

Existing tools retain repository manifests, witness projection and authorization
semantics. This controller does not turn task parameters into domain policies.
Previously uncovered tools use the existing executable-specification constructor;
their generated connections do not replace the original tools' connections.
"""
import copy
import json
import os
from pathlib import Path

from acg.integrations.tool_catalog import ToolCatalog
from acg.manifest import ManifestCompiler
from acg.domains.retail_interface import original_retail_interface
from autonomous_lambda import LambdaLifecycle
from autonomous_retail import AutonomousRetailMaintenance, _recorded_clients
from retail_task_maintenance import RetailTaskMaintenance
from review_support import MAINTENANCE_UNAVAILABLE, needs_spec_diagnosis


class OriginalACGMaintenance(AutonomousRetailMaintenance):
    generated_only = False
    supports_tool_registration = True

    def __init__(self, agent, config, model, reviewer):
        if config.get('arm', 'full') != 'full':
            raise ValueError('Original baseline uses no maintenance factory; enhanced arm uses full maintenance')
        allowed = {'mode', 'arm', 'spec_overrides', 'uncovered_tools', 'max_build_turns', 'total_build_turns'}
        if set(config) - allowed:
            raise ValueError('Unsupported original-path configuration: ' + str(sorted(set(config) - allowed)))
        self.registry = ToolCatalog([t for t in agent.tools if t.name != 'analyze_actions'])
        catalog = self.registry.snapshot()
        policy = getattr(agent, 'domain_policy', None)
        if not isinstance(policy, str) or not policy.strip():
            raise ValueError('Actual environment policy required')
        self.lifecycles = {}
        self.experiment_config = copy.deepcopy(config)
        self.runtime_feedback, self.seen_messages = [], set()
        self.diagnosed, self.coverage_checked = set(), set()
        sources, links, specs = {}, {}, {}
        overrides = config.get('spec_overrides', {})
        uncovered = set(config.get('uncovered_tools', []))
        if uncovered - set(catalog) or any(not catalog[n]['mutates_state'] for n in uncovered):
            raise ValueError('Coverage removal must name actual mutating tools')
        if uncovered & set(overrides):
            raise ValueError('Cannot override and remove the same specification')
        if uncovered:
            manifest = copy.deepcopy(agent.tool_manifest.manifest)
            recovery = copy.deepcopy(agent.adapter.recovery_manifest)
            for name in uncovered:
                manifest['tools'].pop(name, None)
                recovery['tools'].pop(name, None)
            agent.tool_manifest = ManifestCompiler(manifest)
            agent.adapter.compiler = ManifestCompiler(manifest)
            agent.recovery_manifest = recovery
            agent.adapter.recovery_manifest = copy.deepcopy(recovery)
        for name, profile in agent.tool_manifest.manifest['tools'].items():
            if profile.get('kind') != 'effect' or name not in catalog:
                continue
            original = copy.deepcopy(agent._load_spec(profile, None))
            contract = {
                **copy.deepcopy(catalog[name]),
                **getattr(agent, "maintenance_interface", original_retail_interface)(name),
                'effect_schema': profile['effect_schema'],
                'native_argument_bindings': copy.deepcopy(profile.get('argument_bindings', {})),
            }
            life = LambdaLifecycle(policy, {name: contract}, model, reviewer, audit=agent._append_audit)
            # This is an uncited starting artifact, not a certificate of safety.
            # Review must still detect omissions in the unchanged specification.
            life.spec = copy.deepcopy(overrides.get(name, original))
            life.uncited_reference = copy.deepcopy(life.spec)
            life.pending = False
            self.lifecycles[name] = life
            sources[name], links[name], specs[name] = life.sources, {}, life.spec
        if set(overrides) - set(specs):
            raise ValueError('Specification override for an uncovered tool')
        RetailTaskMaintenance.__init__(self, agent, sources=sources, links=links,
            initial_specs=specs, model=model, review_sources=None,
            validator_factory=lambda name, issue: lambda spec, proposal: self.lifecycles[name].structural_check(spec),
            arm='full')
        from domain_lambda import DomainLambdaMaintenance
        extension_config={'arm':'full',**{k:config[k] for k in ('max_build_turns','total_build_turns') if k in config}}
        self.extensions = DomainLambdaMaintenance(agent, extension_config, model, reviewer,
                                                   preserve_existing=True)

    def load_spec(self, tool_name, default=None):
        extensions = getattr(self, 'extensions', None)
        if extensions is not None and tool_name in extensions.specs:
            return extensions.load_spec(tool_name)
        return super().load_spec(tool_name, default)

    def before_candidate(self, calls, state=None):
        covered = [call for call in calls if call.name in self.lifecycles]
        missing = [call for call in calls if call.name not in self.lifecycles]
        if covered:
            text = super().before_candidate(covered, state)
            if text:
                return text
        if missing:
            return self.extensions.before_candidate(missing, state)
        return None

    def project(self, name, arguments):
        return self.extensions.project(name, arguments)

    def project_candidate(self, candidate):
        return self.extensions.project_candidate(candidate)

    def observe_tool(self, call, result, evidence_id, error=False):
        observed=[{k:copy.deepcopy(v) for k,v in row.items() if k not in {'sequence','evidence_id'}}
                  for row in self.extensions.observations] if error else []
        self.extensions.observe_tool(call, result, evidence_id, error)
        if error and call.name in self.lifecycles:
            # Diagnose first: a business error alone does not invalidate a
            # successful domain review shared with other tasks.
            self.runtime_feedback.append((call.name,dict(type='tool_error',tool=call.name,
                arguments=copy.deepcopy(call.arguments),result=copy.deepcopy(result),
                observations=observed)))

    def format_customer_response(self,text):
        if self.jobs:
            # A failed domain repair is not a missing user parameter. Never
            # ask a customer to restate their request to repair our rules.
            return MAINTENANCE_UNAVAILABLE
        # These are infrastructure failures, not requests for new user facts.
        if text == MAINTENANCE_UNAVAILABLE or text in {
            'The action is paused because its rules have not passed maintenance checks.',
            'The action remains paused because specification maintenance did not finish.'}:
            return MAINTENANCE_UNAVAILABLE
        try:
            return super().format_customer_response(text)
        except Exception as error:
            self.agent._append_audit(dict(event='lambda_customer_response_error',error_type=type(error).__name__))
            return 'I cannot continue this operation right now because the system could not complete its checks.'

    def prepare_candidate_message(self, candidate, state):
        return self.extensions.prepare_candidate_message(candidate, state)

    def take_resumable_candidate(self, message, state):
        return self.extensions.take_resumable_candidate(message, state)

    def register_tool(self, tool):
        if tool.name in self.lifecycles:
            # A changed registered interface is not merely a new missing tool.
            # Do not retain stale source contracts or authorize through them.
            raise ValueError('Replacing a covered tool requires explicit interface migration')
        self.extensions.register_tool(tool)
        self.registry.register(tool)

    def before_turn(self, message, state):
        # Ordinary user requests remain task state; no inspect_user/add_requirement.
        notice = self.extensions.before_turn(message, state)
        if notice:
            return notice
        for name, event in self.runtime_feedback:
            life = self.lifecycles[name]
            key = (self._coverage_key(name), json.dumps(event, sort_keys=True, default=str))
            if key in self.diagnosed:
                continue
            failures=getattr(self,'_diagnosis_failures',set())
            if key in failures:return MAINTENANCE_UNAVAILABLE
            try:
                diagnosis = life.inspect(event)
            except Exception as error:
                failures.add(key);self._diagnosis_failures=failures
                self.agent._append_audit(dict(event='lambda_runtime_diagnosis_error',tool=name,error_type=type(error).__name__))
                return MAINTENANCE_UNAVAILABLE
            self.diagnosed.add(key)
            if diagnosis['kind'] in {'specification_error', 'coverage_gap'}:
                life.review_cache.clear()
                self.coverage_checked={key for key in self.coverage_checked if key[0]!=name}
                self.queue_issue(name, dict(runtime_event=event, diagnosis=diagnosis))
        self.runtime_feedback.clear()
        return RetailTaskMaintenance.before_turn(self, message, state)

    def after_outcome(self, outcome):
        # Filter before either implementation can enqueue a diagnosis or
        # invalidate a cached review. The adapter's decision is unchanged.
        if not needs_spec_diagnosis(outcome):
            if outcome.decision == 'block':
                self.agent._append_audit(dict(event='lambda_diagnosis_skipped',
                    reason=getattr(outcome, 'reason', None), decision_source='adapter'))
            return
        self.extensions.after_outcome(outcome)
        contexts = self.agent.adapter.session.contexts.values()
        selected = next((ctx for ctx in contexts if ctx.candidate.candidate_id == outcome.selected_candidate_id), None)
        names = set(self.current_calls)
        if selected is not None:
            names = {n for n in names if self.agent.tool_manifest.manifest['tools'][n].get('effect_schema')
                     == selected.candidate.request.schema_id}
        for name in names & self.lifecycles.keys():
            self.runtime_feedback.append((name, dict(decision=outcome.decision,
                arguments=[copy.deepcopy(c.arguments) for c in self.current_calls.get(name,[])],
                observations=copy.deepcopy(self.extensions.observations),
                audit_events=copy.deepcopy(list(outcome.audit_events)))))

    def score_dispatch(self, outcome):
        # Scoring belongs to the evaluator, not a task-specific controller.
        return None


def create_maintenance(agent):
    config = json.loads(Path(os.environ['ACG_AUTONOMOUS_LAMBDA_CONFIG']).read_text(encoding='utf-8'))
    if config.get('mode') != 'original_acg':
        raise ValueError('original_acg mode required')
    model, reviewer = _recorded_clients(agent)
    return OriginalACGMaintenance(agent, config, model, reviewer)


create_maintenance.resets_original_manifest = True
