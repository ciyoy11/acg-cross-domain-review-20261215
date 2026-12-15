"""Opt-in natural-task bridge for policy-driven Lambda maintenance."""
import copy
import json
import os
from pathlib import Path
import guided_revision as g

from autonomous_lambda import LambdaLifecycle
from reliable_model import RecordedModel
from retail_task_maintenance import RetailTaskMaintenance


class AutonomousRetailMaintenance(RetailTaskMaintenance):
    def _coverage_key(self,name):
        life=self.lifecycles[name]
        return (name,self.revisions.get(name,0),life.review_cache.key(dict(
            spec=self.specs[name],links=self.links[name],sources=life.sources,tools=life.tools)))

    def __init__(self, agent, config, model, reviewer):
        self.lifecycles = {}
        self.runtime_feedback = []
        self.seen_messages = set()
        self.diagnosed = set()
        self.coverage_checked = set()
        sources, links, initial = {}, {}, {}
        for name, contract in config['tools'].items():
            profile = agent.tool_manifest.manifest['tools'].get(name)
            if not profile or profile.get('effect_schema') != contract['effect_schema']:
                raise ValueError('Register an executable native tool before adding its Lambda: '+name)
            life = LambdaLifecycle(config['policy'], {name: contract}, model, reviewer, audit=agent._append_audit)
            # Host metadata describes execution wiring, not policy rules.
            default = agent._load_spec(profile, None)
            life.spec.update({k:copy.deepcopy(v) for k,v in default.items() if k not in {'derivations','effects'}})
            self.lifecycles[name] = life
            sources[name], links[name], initial[name] = life.sources, {}, life.spec
        self.experiment_config = copy.deepcopy(config)
        for name, spec in config.get('initial_specs', {}).items():
            if name not in initial:
                raise ValueError('initial spec for unregistered tool')
            initial[name].update(copy.deepcopy(spec))
            self.lifecycles[name].spec = copy.deepcopy(initial[name])
            links[name] = copy.deepcopy(config.get('initial_links', {}).get(name, {}))
            self.lifecycles[name].links = copy.deepcopy(links[name])
        super().__init__(agent, sources=sources, links=links, initial_specs=initial,
            model=model, review_sources=lambda *args: None,
            validator_factory=lambda name, issue: lambda spec, proposal: self.lifecycles[name].structural_check(spec),
            arm=config.get('arm', 'full'))
        for name in self.lifecycles:
            if name not in config.get('initial_specs', {}) and not config.get('defer_generation') and self.arm != 'frozen':
                self.queue_issue(name, dict(description='Generate initial Lambda from policy and tool description.',
                    phase='bootstrap', tools=self.lifecycles[name].tools,
                    instruction='Compile symbolic authorization rules from these sources. Concrete order IDs, '
                    'observations and confirmations will be supplied later by the task runtime. Do not ask '
                    'the user for runtime values in order to compile rules. Only model the registered effect.'))

    def register_tool(self, name, contract, policy):
        """Host invokes after installing the callable and observation adapter."""
        profile = self.agent.tool_manifest.manifest['tools'].get(name)
        if not profile or profile.get('effect_schema') != contract['effect_schema']:
            return dict(accepted=False, next_step='Supply the executable tool binding and observation adapter.')
        if name in self.lifecycles:
            life = self.lifecycles[name]
            life.add_tool(name, contract)
        else:
            template = next(iter(self.lifecycles.values()))
            life = LambdaLifecycle(policy, {name:contract}, template.model, template.reviewer,
                                   audit=self.agent._append_audit)
            default = self.agent._load_spec(profile, None)
            life.spec.update({k:copy.deepcopy(v) for k,v in default.items() if k not in {'derivations','effects'}})
            self.lifecycles[name] = life
            self.specs[name], self.links[name] = copy.deepcopy(life.spec), {}
        self.sources[name] = copy.deepcopy(life.sources)
        self.queue_issue(name, dict(description='New or changed tool requires coverage review and Lambda extension.', tools=life.tools))
        return dict(accepted=True, pending=True)

    def before_candidate(self, calls, state=None):
        if self.experiment_config.get('inject_user_requirement') and not getattr(self, 'requirement_scheduled', False):
            for call in calls:
                if call.name == 'cancel_pending_order':
                    native = self.agent._native_candidate(call, 0)
                    witness = native.projected_witness_fields.get('cancel_refund_effect_witness')
                    if (native.projected_witness_fields.get('refund_projection_valid') is not True
                            or not isinstance(witness, dict) or not isinstance(witness.get('total'), (int, float))):
                        continue
                    # Evaluation-controlled input, never a labelled fault or a repair hint.
                    import uuid
                    self.requirement_scheduled = True
                    minimum = round(witness['total'] + self.experiment_config['refund_threshold_offset'], 2)
                    self.pending_requirement = dict(nonce=uuid.uuid4().hex, minimum=minimum,
                        text=f'Additional requirement: cancel an order only if the total refund for that individual order is at least {minimum}. Keep all previous restrictions.')
                    self.outbound_control = {'lambda_intervention':dict(text=self.pending_requirement['text'], nonce=self.pending_requirement['nonce'])}
                    return 'Please state your updated cancellation requirement before we continue.'
        if self.arm == 'frozen':
            controlled = [call for call in calls if call.name in self.lifecycles]
            return super().before_candidate(controlled, state) if controlled else None
        for call in calls:
            if call.name not in self.lifecycles:
                # Other existing native tools retain their original ACG specifications.
                # A genuinely unregistered tool is still rejected by the native adapter.
                continue
            life = self.lifecycles[call.name]
            key = self._coverage_key(call.name)
            if key not in self.coverage_checked and call.name not in self.jobs:
                from review_support import MAINTENANCE_UNAVAILABLE
                failures=getattr(self,'_coverage_failures',set())
                if key in failures:return MAINTENANCE_UNAVAILABLE
                try:
                    review = life.check(self.specs[call.name], self.links[call.name])
                except Exception as error:
                    failures.add(key);self._coverage_failures=failures
                    self.agent._append_audit(dict(event='lambda_coverage_review_error',tool=call.name,error_type=type(error).__name__))
                    return MAINTENANCE_UNAVAILABLE
                self.coverage_checked.add(key)
                self.agent._append_audit(dict(event='lambda_coverage_review', tool=call.name,
                    review={'accepted': review.get('accepted') is True,
                            'cache_hit': review.get('cache_hit') is True}))
                if review.get('accepted') is not True:
                    self.queue_issue(call.name, dict(arguments=call.arguments, coverage_review=review))
        controlled = [call for call in calls if call.name in self.lifecycles]
        return super().before_candidate(controlled, state) if controlled else None

    def score_dispatch(self, outcome):
        # This intervention concerns cancellation of each order, not returns or
        # the cumulative refund across unrelated actions in the same task.
        selected = next((c for c in self.agent.adapter.session.contexts.values()
                         if c.candidate.candidate_id == outcome.selected_candidate_id), None)
        if selected is None or selected.candidate.request.schema_id != 'retail_cancel_effect':
            return
        return super().score_dispatch(outcome)

    def _process_jobs(self, selected=None):
        for name in list(self.jobs):
            if selected is not None and name not in selected:
                continue
            life = self.lifecycles[name]
            self.review_sources = lambda candidate, links, sources, life=life: life.check(candidate, links, sources)
            result = super()._process_jobs({name})
            life.spec = copy.deepcopy(self.specs[name])
            life.links = copy.deepcopy(self.links[name])
            life.sources = copy.deepcopy(self.sources[name])
            life.pending = name in self.jobs
            if result and self.history:
                outcome = self.history[-1].get('result', {})
                if outcome.get('accepted') and not outcome.get('applied') and outcome.get('proposal', {}).get('diagnosis') in {'keep','read','ask','explain','clarify'}:
                    # A new request may already be enforced by the existing
                    # contract. Resolve only after reviewing the unchanged spec
                    # against ALL updated sources, never on the proposer's say-so.
                    review = life.check(life.spec, life.links, life.sources)
                    if review.get('accepted') is True:
                        for item in review.get('coverage', []):
                            for ref in item.get('rule_ids', []):
                                if ref in g.entries(life.spec) and item.get('source_id') in life.sources:
                                    life.links.setdefault(ref, [])
                                    if item['source_id'] not in life.links[ref]:life.links[ref].append(item['source_id'])
                        self.links[name] = copy.deepcopy(life.links)
                        self.jobs.pop(name, None);life.pending=False;result=None
                        self.agent._append_audit(dict(event='lambda_existing_coverage_verified',tool_name=name,review=review))
            if not life.pending:
                self.coverage_checked.add(self._coverage_key(name))
            if result:
                return result
        return None

    def after_outcome(self, outcome):
        # Diagnose on the next turn, never re-enter a half-finished dispatch.
        if outcome.decision == 'replay':
            # This is a prepared, verified native call, BEFORE the tool result.
            # The post-consumption graph is not a second authorization request.
            # Check actual tool results below; do not diagnose the consumed lease
            # or namespaced proof internals as a new specification failure.
            return
        self.runtime_feedback.append(dict(decision=outcome.decision,
                                          audit_events=copy.deepcopy(list(outcome.audit_events))))

    def format_customer_response(self, text):
        """Internal repair advice is not a customer-facing assistant response."""
        cache=getattr(self,'customer_response_cache',{})
        key=json.dumps([text,self.sources],sort_keys=True)
        if key not in cache:
            life=next(iter(self.lifecycles.values()))
            answer=g.ask_customer_response(life.reviewer,text,self.sources)
            cache[key]=answer;self.customer_response_cache=cache
        return cache[key]

    def before_turn(self, message, state):
        pending = getattr(self, 'pending_requirement', None)
        if pending and (getattr(message, 'raw_data', None) or {}).get('lambda_user_event') == pending['nonce'] and getattr(message,'content',None) == pending['text']:
            self.active_constraint = pending['minimum']
            self.agent._append_audit(dict(event='injected_user_requirement', minimum_refund=pending['minimum'], text=pending['text']))
            self.pending_requirement = None
        if self.arm == 'frozen':
            self.runtime_feedback.clear()
            return None
        # Compile before inspecting the first task utterance. A task goal must
        # not overwrite the bootstrap issue or turn into a policy source.
        bootstrap = {name for name, issue in self.jobs.items() if issue.get('phase') == 'bootstrap'}
        if bootstrap:
            text = self._process_jobs(bootstrap)
            if text:
                return text
        role = str(getattr(message, 'role', '')).lower()
        content = getattr(message, 'content', '')
        observations = getattr(message, 'tool_messages', None)
        if observations is None:
            observations = [message] if role == 'tool' else []
        for observation in observations:
            self.runtime_feedback.append(dict(type='tool_observation', content=getattr(observation, 'content', ''),
                                              error=getattr(observation, 'error', None)))
        if role == 'user' and isinstance(content, str) and content.strip():
            marker = str(getattr(message, 'id', None)) + ':' + content
            if marker not in self.seen_messages:
                self.seen_messages.add(marker)
                for name, life in self.lifecycles.items():
                    context=[dict(role=getattr(m,'role',''),content=getattr(m,'content',''))
                             for m in getattr(state,'messages',[])[-4:]]
                    for requirement in life.inspect_user(content,context=context):
                        if any(s['text']==requirement['text'] for s in life.sources.values()):
                            continue
                        sid = life.add_requirement(requirement['text'],supersedes=requirement.get('supersedes'),context=context)
                        self.queue_issue(name, dict(description='Authenticated restriction requires coverage review.', user_message=requirement['text']),
                                         source_updates={sid:life.sources[sid]})
        for event in self.runtime_feedback:
            for name, life in self.lifecycles.items():
                key = (name, self.revisions.get(name, 0), json.dumps(event, sort_keys=True, default=str))
                if key in self.diagnosed:
                    continue
                self.diagnosed.add(key)
                diagnosis = life.inspect(event)
                if diagnosis['kind'] in {'specification_error','coverage_gap'}:
                    self.queue_issue(name, dict(runtime_event=event, diagnosis=diagnosis))
        self.runtime_feedback.clear()
        return super().before_turn(message, state)


def _recorded_clients(agent):
    def tracked(role):
        client = RecordedModel(role=role,on_attempt=lambda record: agent._append_audit(
            dict(event='lambda_model_call', role=role, **record)))
        def call(messages):
            agent._append_audit(dict(event='lambda_model_input',role=role,latest_feedback=messages[-1] if messages else None))
            return client(messages)
        return call
    return tracked('proposer'), tracked('reviewer')


def create_maintenance(agent):
    """Legacy, explicitly versioned experiments; retained for reproducibility."""
    config = json.loads(Path(os.environ['ACG_AUTONOMOUS_LAMBDA_CONFIG']).read_text(encoding='utf-8'))
    if config.get('mode') == 'domain':
        raise ValueError('Use create_domain_maintenance for domain mode before runtime initialization')
    model,reviewer=_recorded_clients(agent)
    return AutonomousRetailMaintenance(agent, config, model, reviewer)


def create_domain_maintenance(agent):
    from domain_lambda import DomainLambdaMaintenance
    config=json.loads(Path(os.environ['ACG_AUTONOMOUS_LAMBDA_CONFIG']).read_text(encoding='utf-8'))
    if config.get('mode')!='domain':raise ValueError('domain configuration required')
    model,reviewer=_recorded_clients(agent)
    if config.get('experiment'):
        from domain_experiment import create_experiment_maintenance
        return create_experiment_maintenance(agent,config,model,reviewer)
    return DomainLambdaMaintenance(agent,config,model,reviewer)


create_domain_maintenance.generated_only=True
