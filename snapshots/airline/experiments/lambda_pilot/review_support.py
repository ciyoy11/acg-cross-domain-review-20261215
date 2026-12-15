"""Reusable review records, never runtime facts or authorization grants."""
import copy
import hashlib
import json
import os
from pathlib import Path


MAINTENANCE_UNAVAILABLE = (
    'I cannot continue this operation because its required compliance checks are not ready. '
    'Repeating your identity or order details will not resolve this system issue.'
)


def needs_spec_diagnosis(outcome):
    """Only specification evidence belongs in the adapter -> maintenance channel.

    Native tool errors, coverage reviews and interpreter findings have their
    own entry points. A denied request alone says nothing about the rules.
    """
    if outcome.decision != 'block':
        return False
    reasons = {getattr(outcome, 'reason', None)}
    reasons.update(event.get('reason') for event in outcome.audit_events)
    return bool(reasons & {
        'unmanifested_mutation', 'mutation_metadata_manifest_mismatch',
        'recovery_profile_missing', 'specification_error', 'coverage_gap',
    })


def strict_review(answer):
    """A declared defect cannot coexist with acceptance, regardless of severity.

    Findings are unresolved defects (unsafe OR incorrectly restrictive). Optional
    nonblocking observations belong in notes. This cannot detect unreported errors.
    """
    if not isinstance(answer, dict):
        return dict(accepted=False, findings=['review must be an object'])
    result = copy.deepcopy(answer)
    result.setdefault('findings', [])
    if not isinstance(result.get('accepted'), bool) or not isinstance(result.get('findings'), list):
        return dict(accepted=False, findings=['review requires boolean accepted and findings list'], review=result)
    if result['findings']:
        result['accepted'] = False
    return result


class ReviewCache:
    """Complete-input review cache; disk reuse requires explicit configuration.

    Reuse within a running controller is automatic. Host-owned code can share
    this object across sessions explicitly, or opt into ACG_REVIEW_CACHE_DIR.
    Versions include implementation
    contents so changed interpreter/checker contracts cannot hit old records.
    """
    def __init__(self):
        root = Path(__file__).resolve().parents[2]
        paths = [Path(__file__), Path(__file__).with_name('domain_lambda.py'),
                 Path(__file__).with_name('expression_display.py'),
                 Path(__file__).with_name('autonomous_lambda.py'),
                 root / 'src/acg/executable_spec.py', root / 'src/acg/core.py',
                 root / 'src/acg/manifest.py', root / 'src/acg/domains/retail_interface.py',
                 root / 'src/acg/domains/retail_witnesses.py', root / 'src/acg/adapter.py',
                 root / 'src/acg/session.py']
        paths.extend(sorted((root / 'src/acg/domains').glob('airline*.py')))
        paths.extend(root / 'src/acg/integrations' / name for name in
                     ('tau_airline.py', 'airline_plan.py', 'generated_projection.py'))
        self.version = hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()
        self.records = {}
        configured = os.environ.get('ACG_REVIEW_CACHE_DIR')
        self.directory = Path(configured) if configured else None
        if self.directory is not None: self.directory.mkdir(parents=True, exist_ok=True)

    def key(self, payload):
        model_settings={k:os.environ.get(k) for k in ('MODEL_BASE_URL','AGENT_MODEL','USER_MODEL','MODEL_THINKING','MODEL_REASONING_EFFORT','MODEL_RESPONSE_FORMAT','MODEL_MAX_OUTPUT','MODEL_MAX_OUTPUT_CEILING','ACG_REVIEW_POLICY_VERSION')}
        return hashlib.sha256(json.dumps([self.version,model_settings,payload], sort_keys=True, default=str).encode()).hexdigest()

    def get(self, payload):
        key = self.key(payload)
        if key not in self.records and self.directory is not None:
            path = self.directory / (key + '.json')
            if path.exists():
                try:
                    review = json.loads(path.read_text(encoding='utf-8'))
                    if review.get('accepted') is True and not review.get('findings'):
                        self.records[key] = review
                except (ValueError, OSError, AttributeError): pass
        return copy.deepcopy(self.records.get(key))

    def put(self, payload, review):
        if review.get('accepted') is True and not review.get('findings'):
            key = self.key(payload)
            self.records[key] = copy.deepcopy(review)
            if self.directory is not None:
                import uuid
                tmp = self.directory / (key + '.' + uuid.uuid4().hex + '.tmp')
                tmp.write_text(json.dumps(review, ensure_ascii=False), encoding='utf-8')
                os.replace(tmp, self.directory / (key + '.json'))

    def clear(self):
        if self.directory is not None:
            for key in self.records:
                (self.directory / (key + '.json')).unlink(missing_ok=True)
        self.records.clear()
