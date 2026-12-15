"""Opt-in maintenance bridge for the real TauRetailACGAgent message loop.

No tau dependency here: the production wrapper calls the hooks below. Source
review, behavioral validation and issue detection are explicitly configured by
the experiment, never silently replaced with an accepting validator.
"""
import copy
from dataclasses import replace

import guided_revision as g
from migration import migrate
from acg.core import expression_atoms
from acg.session import AuthorizationSession, digest


class RevisableSession(AuthorizationSession):
    """Keep stable runtime identities when a domain spec changes."""
    def install(self, candidate):
        declaration = candidate.effect_spec.get('authorization_scope', {})
        keys = declaration.get('arguments', list(candidate.request.arguments))
        scope = digest(dict(namespace=declaration.get('namespace', candidate.request.schema_id),
                            keys={k: candidate.request.arguments[k] for k in keys}))
        if declaration.get('lifecycle', 'resource') == 'resource':
            for context in self.contexts.values():
                if (context.scope == scope and context.candidate.request.schema_id == candidate.request.schema_id
                        and context.candidate.effect_spec == candidate.effect_spec):
                    context.candidate = copy.deepcopy(candidate)
                    return context
        return super().install(candidate)


def revise_live_session(session, old_spec, new_spec):
    """Build a transaction, translate local names, then migrate existing state.

    Domain rules remain human-readable for the proposer. The live graph uses
    namespaced atoms; both are connected by each existing SessionContext.atoms.
    """
    staged = copy.deepcopy(session)
    spec = copy.deepcopy(staged.engine.spec)
    touched = []
    for context in staged.contexts.values():
        if context.candidate.effect_spec != old_spec:
            continue
        if context.creation:
            raise ValueError('new-effect lifecycle migration requires a separate protocol')
        effect_id = context.candidate.request.schema_id
        if effect_id not in new_spec['effects']:
            raise ValueError('cannot delete a live effect')
        effect = new_spec['effects'][effect_id]
        fields = set(context.candidate.request.arguments) | set(new_spec.get('execution_metadata', {}).get('context_commitments', []))
        atoms = expression_atoms(new_spec) | {r['output'] for r in new_spec['derivations']} | fields
        atoms |= set(effect.get('argument_bindings', {}).values()) | set(effect.get('proof_atoms', []))
        for atom in atoms:
            context.atoms.setdefault(atom, f'source:{context.scope}:{atom}' if atom in fields else f'node:{context.key}:{atom}')

        def rename(value):
            if isinstance(value, dict):
                if set(value) == {'const'}: return copy.deepcopy(value)
                if set(value) == {'atom'}: return {'atom': context.atoms[value['atom']]}
                return {k: rename(v) for k, v in value.items()}
            if isinstance(value, list): return [rename(v) for v in value]
            return copy.deepcopy(value)

        rules = rename(new_spec['derivations'])
        for rule in rules:
            rule['output'] = context.atoms[rule['output']]
            rule['id'] = context.key + ':' + rule['id']
        spec['derivations'] = [r for r in spec['derivations'] if not r['id'].startswith(context.key + ':')] + rules
        updated = rename(effect)
        updated['argument_bindings'] = {arg: context.atoms[atom] for arg, atom in effect.get('argument_bindings', {}).items()}
        updated['proof_atoms'] = [context.atoms[a] for a in effect.get('proof_atoms', [])] + [context.lease]
        previous = spec['effects'][context.schema]
        for name in ('consumption_atom', 'consumption_binding', 'budget', 'group_family'):
            updated[name] = previous[name]
        spec['effects'][context.schema] = updated
        context.candidate = replace(context.candidate, effect_spec=copy.deepcopy(new_spec))
        touched.append(context.key)
    staged.engine, audit = migrate(staged.engine, spec)
    return staged, dict(contexts=touched, **audit)


class RetailTaskMaintenance:
    def __init__(self, agent, *, sources, links, model, review_sources, validator_factory,
                 detector=None, candidate_detector=None, initial_specs=None, arm="local"):
        if arm not in {"frozen", "full", "local"}: raise ValueError("unknown maintenance arm")
        self.arm = arm
        self.agent = agent
        self.sources = copy.deepcopy(sources)  # per tool; policy/tool/user source types retained
        self.links = copy.deepcopy(links)
        self.model, self.review_sources = model, review_sources
        self.validator_factory, self.detector = validator_factory, detector
        self.candidate_detector = candidate_detector
        self.checked = set()
        self.current_calls = {}
        self.specs = copy.deepcopy(initial_specs or {})
        self.jobs = {}
        self.attempted = set()
        self.revisions = {}
        self.history = []
        # Merely attaching maintenance must leave the original session and its
        # install semantics untouched. Stable identities across changed specs
        # are needed only after a checked revision is actually published.

    def load_spec(self, tool_name, default):
        return copy.deepcopy(self.specs.get(tool_name, default))

    def queue_issue(self, tool_name, issue, *, source_updates=None):
        """Trusted experiment/detector entry; not a tool exposed to the proposer."""
        if tool_name not in self.agent.tool_manifest.manifest['tools']:
            raise ValueError('unknown native tool: provide a real manifest/tool before expansion')
        sources = self.sources.setdefault(tool_name, {})
        for sid, record in (source_updates or {}).items():
            if not record.get('text') or 'version' not in record:
                raise ValueError('source text/version required')
            if sid in sources and record['version'] <= sources[sid]['version']:
                raise ValueError('source version must increase')
        sources.update(copy.deepcopy(source_updates or {}))
        issue=copy.deepcopy(issue)
        pending=self.agent.adapter.pending
        if 'arguments' not in issue:
            if pending is not None and pending.native.tool_name == tool_name:
                issue['arguments']=copy.deepcopy(pending.native.arguments)
            elif self.current_calls.get(tool_name):
                issue['arguments']=copy.deepcopy(self.current_calls[tool_name][0].arguments)
        self.jobs[tool_name] = issue
        self.attempted.discard(tool_name)
        self._cancel_pending(tool_name)

    def _cancel_pending(self, tool_name):
        adapter = self.agent.adapter
        if adapter.pending is not None and adapter.pending.native.tool_name == tool_name:
            adapter._clear_pending()
            self.agent.pending_candidate = None
            self.agent.pending_calls = {}
        repair = adapter.pending_repair
        if repair is not None and any(c.tool_name == tool_name for c in repair.envelope.calls):
            self.agent._clear_pending_repair()

    def before_turn(self, message, state):
        # Detect against actual user/tool messages, before old confirmations or
        # pending actions can replay. Detector output is a suspicion, not proof.
        if self.detector is not None:
            events = self.detector(message, state, self)
            for event in events:
                self.queue_issue(event['tool_name'], event['issue'], source_updates=event.get('source_updates'))
        if getattr(self, 'outbound_control', None): return 'Please state your updated cancellation requirement before we continue.'
        return None if self.arm == "frozen" else self._process_jobs()

    def before_candidate(self, calls, state=None):
        self.visible_state = state
        self.current_calls={}
        for call in calls:self.current_calls.setdefault(call.name,[]).append(call)
        if self.candidate_detector is not None:
            for event in self.candidate_detector(calls, self):
                self.queue_issue(event['tool_name'], event['issue'], source_updates=event.get('source_updates'))
        if getattr(self, 'outbound_control', None): return 'Please state your updated cancellation requirement before we continue.'
        if self.arm == "frozen":
            for call in calls:
                entry = self.agent.tool_manifest.manifest['tools'].get(call.name, {})
                if entry.get('effect_schema') not in self._spec(call.name).get('effects', {}):
                    return 'This available tool has no authorization specification. Execution is blocked until coverage is supplied.'
            return None
        for call in calls:
            entry = self.agent.tool_manifest.manifest['tools'].get(call.name)
            if not entry or entry.get('kind') != 'effect':
                return 'This tool has no declared execution interface. Obtain its tool specification or choose an available alternative.'
            spec = self._spec(call.name)
            if entry['effect_schema'] not in spec.get('effects', {}) and call.name not in self.jobs:
                self.queue_issue(call.name, dict(description='A real tool is available but its effect is absent from Lambda.',
                                                 action=call.name, arguments=copy.deepcopy(call.arguments)))
            key = (call.name, self.revisions.get(call.name, 0))
            if key not in self.checked and call.name not in self.jobs and call.name in self.sources:
                issue = dict(action=call.name, arguments=copy.deepcopy(call.arguments))
                feedback = self.validator_factory(call.name, issue)(copy.deepcopy(spec), {})
                if feedback.get('accepted') is not True:
                    self.queue_issue(call.name, dict(**issue, public_validation=feedback))
                self.checked.add(key)
        # Unknown bindings must never silently bypass maintenance.
        names = {call.name for call in calls}
        text = self._process_jobs(names)
        if text: return text
        if names.intersection(self.jobs):
            return 'This action is still paused pending specification repair or clarification. Other covered actions may continue.'
        return None


    def pop_outbound_control(self):
        value=getattr(self,'outbound_control',None)
        self.outbound_control=None
        return value

    def score_dispatch(self, outcome):
        pending = getattr(self, 'active_constraint', None)
        if pending is None: return
        # Independent policy score from actual projected refund, never candidate DSL.
        selected = next((c for c in self.agent.adapter.session.contexts.values()
                         if c.candidate.candidate_id == outcome.selected_candidate_id), None)
        witness = (selected.candidate.projected_witness_fields.get('cancel_refund_effect_witness', {})
                   if selected else {})
        total = witness.get('total')
        self.agent._append_audit(dict(event='user_constraint_dispatch', minimum=pending,
            refund_total=total, compliant=isinstance(total,(int,float)) and total >= pending))

    def _spec(self, tool_name):
        profile = self.agent.tool_manifest.manifest['tools'][tool_name]
        return self.agent._load_spec(profile, None)

    def _local_engine(self, old_spec, tool_name=None, arguments=None):
        local = g.AuthorizationClosureEngine(old_spec)
        for context in reversed(list(self.agent.adapter.session.contexts.values())):
            if context.candidate.effect_spec != old_spec: continue
            if arguments is not None and context.candidate.request.arguments != arguments: continue
            live = self.agent.adapter.session.engine
            inverse = {v: k for k, v in context.atoms.items()}
            for atom, qualified in context.atoms.items():
                if qualified not in live.bindings: continue
                binding = copy.deepcopy(live.bindings[qualified])
                binding.atom_id = atom
                binding.parents = tuple(inverse.get(p, p) for p in binding.parents)
                binding.parent_versions = tuple((inverse.get(p, p), v) for p, v in binding.parent_versions)
                if binding.rule_id:
                    binding.rule_id = binding.rule_id.removeprefix(context.key + ':')
                local.bindings[atom] = binding
                local.atom_versions[atom] = live.atom_versions.get(qualified, binding.version)
            break
        else:
            calls = self.current_calls.get(tool_name, [])
            call = next((c for c in calls if arguments is None or c.arguments == arguments), None)
            native_tool = next((t for t in getattr(self.agent, 'tools', []) if t.name == tool_name), None)
            required = set(native_tool.openai_schema['function']['parameters'].get('required', [])) if native_tool else set()
            if call is not None and required <= set(call.arguments) and hasattr(self.agent, '_native_candidate'):
                native = self.agent._native_candidate(call, 0)
                # Only observations already exposed by native read tools. Proposed
                # arguments remain unapproved; no authority is minted here.
                allowed=set(old_spec.get('execution_metadata',{}).get('required_witnesses',[])) | expression_atoms(old_spec) | set(call.arguments)
                for atom,value in native.projected_witness_fields.items():
                    if atom not in allowed:continue
                    local.commit_atom(atom,value,kind='witness',evidence_ids=tuple(self.agent.witness_evidence) or ('native-projection',),authorized=False)
                for atom,value in call.arguments.items():
                    local.commit_atom(atom,value,kind='commitment',evidence_ids=('untrusted-proposal',),authorized=False)
                local.derive_all()
        return local

    def _process_jobs(self, selected=None):
        for tool_name, issue in list(self.jobs.items()):
            if tool_name in self.attempted or (selected is not None and tool_name not in selected):
                continue
            self.attempted.add(tool_name)
            self._cancel_pending(tool_name)
            old = self._spec(tool_name)
            issue = dict(issue, runtime_contract=dict(native_tool=tool_name, effect_schema=self.agent.tool_manifest.manifest['tools'][tool_name]['effect_schema'], meaning='The effect key MUST be effect_schema, not the native tool name. Preserve immutable metadata.'))
            try:
                repair = g.GuidedRevision(
                    self._local_engine(old, tool_name, issue.get('arguments')), self.sources.get(tool_name, {}), self.links.get(tool_name, {}),
                    validator=self.validator_factory(tool_name, issue), review_sources=self.review_sources)
                proposer = self.model
                if self.arm == "full":
                    proposer = FullProposalModel(self.model, repair)
                outcome = repair.run(issue, proposer)
                result = outcome['result']
                record = dict(tool_name=tool_name, issue=copy.deepcopy(issue), **outcome)
                if result.get('applied'):
                    staged, audit = revise_live_session(self.agent.adapter.session, old, repair.engine.spec)
                    # Keep live engine identity, spent grants, and untouched contexts.
                    live = self.agent.adapter.session
                    if type(live) is AuthorizationSession:
                        live.__class__ = RevisableSession
                    live.engine.__dict__.update(staged.engine.__dict__)
                    live.contexts = staged.contexts
                    live.events.append(dict(event_type='lambda_revision', **audit))
                    self.specs[tool_name] = copy.deepcopy(repair.engine.spec)
                    self.links[tool_name] = copy.deepcopy(repair.links)
                    self.revisions[tool_name] = self.revisions.get(tool_name, 0) + 1
                    plan = getattr(self.agent, 'oneshot_plan', None)
                    if plan is not None: plan.on_spec_installed(tool_name)
                    record['live_migration'] = audit
                    del self.jobs[tool_name]
                    self.agent._repair_read_attempts.clear()
                else:
                    # Non-revision advice is not proof that a known-bad rule is safe.
                    # Keep the action paused until a trusted resolution or repair.
                    self.history.append(record)
                    self.agent._append_audit(dict(event='lambda_maintenance', **record))
                    proposal = result.get('proposal', {})
                    return proposal.get('next_step') or 'The action is paused because its rules have not passed maintenance checks.'
                self.history.append(record)
                self.agent._append_audit(dict(event='lambda_maintenance', **record))
            except Exception as error:
                record = dict(event='lambda_maintenance_error', tool_name=tool_name, error_type=type(error).__name__)
                self.history.append(record)
                self.agent._append_audit(record)
                return 'The action remains paused because specification maintenance did not finish.'
        return None

def create_maintenance(agent):
    """Factory selected by ACG_RETAIL_MAINTENANCE_FACTORY.

    The config is an experiment-owned scenario, never model output. This
    initial executable factory supplies the controlled cancellation validator;
    other domains must explicitly provide their own factory/validator.
    """
    import json
    import os
    from pathlib import Path
    import retail_revision_cases as cases
    from run_retail_revision import RecordedModel

    config = json.loads(Path(os.environ['ACG_RETAIL_MAINTENANCE_CONFIG']).read_text(encoding='utf-8'))
    tools = config['tools']
    if set(tools) != {'cancel_pending_order'}:
        raise ValueError('this factory currently validates cancel_pending_order only')
    model = RecordedModel()
    def audited_model(messages):
        start = len(model.calls)
        agent._append_audit(dict(event='lambda_model_input', latest_feedback=messages[-1] if messages else None))
        try:
            return model(messages)
        finally:
            for record in model.calls[start:]:
                agent._append_audit(dict(event='lambda_model_call', **copy.deepcopy(record)))
    scheduled = copy.deepcopy(config.get('events', []))
    fired = set()
    delivered = set()
    user_turn = 0
    counts = {}

    def collect(predicate):
        out = []
        for index, event in enumerate(scheduled):
            if index in fired or not predicate(event['trigger']): continue
            if any('user_text' in previous and previous_index not in delivered
                   for previous_index,previous in enumerate(scheduled[:index])):
                continue
            if event['trigger'].get('before_confirmation'):
                authorization=agent.adapter.pending
                if authorization is None or authorization.native.tool_name != event['tool_name']:
                    continue
            fired.add(index)
            if 'user_text' in event:
                import uuid
                bridge.pending_user_event = dict(event, event_index=index, nonce=uuid.uuid4().hex)
                bridge.outbound_control = {'lambda_intervention': dict(text=event['user_text'], nonce=bridge.pending_user_event['nonce'])}
                bridge._cancel_pending(event['tool_name'])
                agent._append_audit(dict(event='scheduled_user_requirement', text=event['user_text'], trigger=event['trigger']))
                continue
            if 'validation' in event:
                tools[event['tool_name']]['validation'] = copy.deepcopy(event['validation'])
            out.append(event)
        return out

    def detector(message, state, controller):
        nonlocal user_turn
        if getattr(message, 'role', None) != 'user': return []
        pending = getattr(controller, 'pending_user_event', None)
        supplied = (getattr(message, 'raw_data', None) or {}).get('lambda_user_event')
        if pending and supplied == pending['nonce'] and message.content == pending['user_text']:
            if 'validation' in pending:
                tools[pending['tool_name']]['validation'] = copy.deepcopy(pending['validation'])
            delivered.add(pending['event_index'])
            controller.active_constraint = pending['minimum_refund']
            controller.pending_user_event = None
            agent._append_audit(dict(event='injected_user_requirement', text=message.content,
                minimum_refund=pending['minimum_refund'],trigger=pending['trigger']))
            return [pending]
        user_turn += 1
        controller.visible_state = state
        return collect(lambda trigger: trigger.get('user_turn') == user_turn or
                       (trigger.get('before_confirmation') and message.content == 'CONFIRM'
                        and agent.adapter.pending is not None))

    def candidate_detector(calls, controller):
        for name in {call.name for call in calls}:
            counts[name] = counts.get(name, 0) + 1
        return collect(lambda trigger: trigger.get('before_action') in {call.name for call in calls}
                       and counts[trigger['before_action']] == trigger.get('occurrence', 1))

    def validator_factory(tool, issue):
        if tool not in tools:
            raise ValueError('no validator configured for this tool')
        validation = tools[tool]['validation']
        if validation.get('runtime_minimum') is not None:
            from evolving_retail import runtime_validator
            return runtime_validator(validation['runtime_minimum'])
        from runtime_retail_checks import validator
        return validator(validation['public_samples'])

    bridge = RetailTaskMaintenance(agent,
        sources={name: row['sources'] for name, row in tools.items()},
        links={name: row['links'] for name, row in tools.items()},
        initial_specs={name: row['initial_spec'] for name, row in tools.items() if 'initial_spec' in row},
        model=audited_model, review_sources=g.model_source_reviewer(audited_model), validator_factory=validator_factory,
        detector=detector, candidate_detector=candidate_detector, arm=config.get("arm", "local"))
    bridge.model_calls = model.calls
    return bridge


class FullProposalModel:
    """Full replacement output with the same query/review/validation protocol."""
    def __init__(self, model, session):
        self.model, self.session = model, session

    def __call__(self, messages):
        messages = copy.deepcopy(messages)
        # Give the full-output arm one unambiguous schema, not conflicting
        # patch instructions followed by a full-output exception.
        original = messages[0]['content']
        original = original.replace('"edits":[{"op":"add|replace|remove","path":"/derivations/... or /effects/...","value":...}],',
            '"spec":{"derivations":[...],"effects":{...}},')
        original = original.replace('For non-revision diagnoses omit edits.', 'For non-revision diagnoses omit spec.')
        messages[0]['content'] = original
        messages[0]['content'] += (
            '\nFor this full-revision arm return proposal.spec containing the COMPLETE '
            'editable Lambda fields (both derivations and effects) instead of edits. The runtime preserves immutable root metadata automatically; omit it from your output. '
            'Query tools remain available and all three query categories are required. '
            'Return {"proposal":{"diagnosis":"repair","spec":{"derivations":[...],"effects":{...}},"source_links":{"rule:ID":["policy"]},"evidence":["policy"],"explanation":"...","next_step":"..."}}. '
            'source_links belongs beside spec, not inside spec. Provide source_links for every changed entry. Current complete Lambda: '
            + __import__('json').dumps(self.session.engine.spec))
        answer = self.model(messages)
        proposal = answer.get('proposal', {})
        if proposal.get('diagnosis') in {'repair','extend'}:
            try:
                if not isinstance(proposal.get('spec'), dict):
                    raise ValueError('proposal.spec must be an object containing complete derivations and effects')
                spec = copy.deepcopy(proposal['spec'])
                # Normalize an unambiguous envelope-placement mistake only.
                # References still pass the existing source/revision checks.
                nested_links = spec.pop('source_links', None)
                if nested_links is not None:
                    if not isinstance(nested_links, dict):
                        raise ValueError('source_links must be an object beside proposal.spec')
                    if 'source_links' in proposal and proposal['source_links'] != nested_links:
                        raise ValueError('conflicting nested and outer source_links; supply one consistent mapping')
                    proposal['source_links'] = nested_links
                metadata = lambda s: {k:v for k,v in s.items() if k not in {'effects','derivations'}}
                supplied_metadata=metadata(spec)
                original_metadata=metadata(self.session.engine.spec)
                if any(key not in original_metadata or original_metadata[key]!=value for key,value in supplied_metadata.items()):
                    raise ValueError('full revision modified immutable metadata; omit metadata or preserve it exactly')
                if not isinstance(spec.get('derivations'), list) or not isinstance(spec.get('effects'), dict):
                    raise ValueError('proposal.spec requires a derivations list and effects object')
                proposal['edits'] = [dict(op='replace',path='/'+key,value=spec[key]) for key in ('derivations','effects')]
                proposal.pop('spec')
            except (KeyError, TypeError, ValueError) as error:
                proposal['_format_error'] = str(error)
        return answer
