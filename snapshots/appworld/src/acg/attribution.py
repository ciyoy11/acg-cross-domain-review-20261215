"""Opt-in, matched attribution controls; never imported by production factories."""
from dataclasses import replace

from .adapter import AuthorizationAdapter, BLOCK, REPAIR_WITNESS
from .session import AuthorizationSession

ARMS = frozenset({'raw', 'single_step', 'single_step_repair', 'full'})
GENERIC_REJECTION = (
    'THE PROPOSED ACTION CANNOT YET BE AUTHORIZED. Required evidence or context '
    'is missing. Use the available tools or ask the user for relevant information '
    'before proposing an action again. No action has been executed.'
)


class TransactionLocalAdapter(AuthorizationAdapter):
    """Retain a transaction until confirmation, but not its authority afterward.

    Public observations, context proposals, duplicate-frontier suppression and
    the integration's executed-call receipts are intentionally retained.
    Each local graph has its own allowance ledger; no fixed-version collision
    is introduced into a persistent ledger.
    """

    def __init__(self, *, study_arm, **kwargs):
        if study_arm not in {'single_step', 'single_step_repair'}:
            raise ValueError('transaction-local arm required')
        if kwargs.get('ablation') is not None:
            raise ValueError('attribution controls cannot combine old ablations')
        super().__init__(**kwargs)
        self.study_arm = study_arm
        self.transaction_epoch = 0
        self._continuing_repair = False

    def handle_candidate(self, envelope):
        effect = any(self.compiler.manifest['tools'].get(c.tool_name, {}).get('kind') == 'effect'
                     for c in envelope.calls)
        idle = self.pending is None and self._pending_control is None and self.pending_repair is None
        if effect and idle and not self._continuing_repair:
            self.session = AuthorizationSession()
            self.transaction_epoch += 1
        outcome = super().handle_candidate(envelope)
        if self.study_arm == 'single_step' and outcome.decision == REPAIR_WITNESS:
            self.cancel_pending_repair()
            outcome = replace(outcome, decision=BLOCK, reason='generic_evidence_rejection',
                              disclosure=GENERIC_REJECTION, repair=None)
        if outcome.audit_events:
            outcome = replace(outcome, audit_events=tuple(
                dict(row, attribution_arm=self.study_arm, transaction_epoch=self.transaction_epoch)
                for row in outcome.audit_events))
        return outcome

    def retry_pending_repair(self, envelope):
        self._continuing_repair = True
        try:
            return super().retry_pending_repair(envelope)
        finally:
            self._continuing_repair = False


def agent_factory(domain, study_arm):
    """Return an isolated Tau factory without modifying normal module globals."""
    import os
    from pathlib import Path
    if domain == 'airline':
        from .integrations.tau_airline import TauAirlineACGAgent as Base
        audit_env = 'ACG_AUDIT_DIR'
    elif domain == 'retail':
        from .integrations.tau_retail import TauRetailACGAgent as Base
        audit_env = 'ACG_RETAIL_AUDIT_DIR'
    else:
        raise ValueError('unknown domain')
    if study_arm not in {'single_step', 'single_step_repair'}:
        raise ValueError('factory only replaces transaction-local controls')

    class StudyAgent(Base):
        def _new_adapter(self):
            return TransactionLocalAdapter(study_arm=study_arm,
                tool_manifest=self.tool_manifest.manifest,
                recovery_manifest=self.recovery_manifest, effect_spec_loader=self._load_spec,
                state_cache=self.state_cache, witness_fields=self.global_witness_fields,
                witness_evidence=tuple(self.witness_evidence), ablation=None,
                witness_projector=self._project_session_candidate)

    def create(tools, domain_policy, **kwargs):
        db = os.environ.get(f'ACG_{domain.upper()}_DB_PATH')
        if not db:
            raise RuntimeError('official database path is required')
        directory = os.environ.get(audit_env)
        task = kwargs.get('task')
        audit = Path(directory) / f"task_{getattr(task, 'id', 'unknown')}.jsonl" if directory else None
        return StudyAgent(tools=tools, domain_policy=domain_policy, llm=kwargs.get('llm'),
            llm_args=kwargs.get('llm_args'), db_path=Path(db), audit_path=audit, ablation=None)

    return create
