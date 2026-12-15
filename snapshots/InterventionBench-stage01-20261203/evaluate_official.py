"""Call released upstream evaluator functions unchanged.

The worker references an absent scripts/eval/eval_appworld.py. The public
score_add_assertions.py supplies a live-world evaluator with the same two
documented normalization operations. We use that published function directly;
we do not apply its Add-only assertion filtering to Drop instances.
This is a reconstructed runner, not proven identical to the missing old runner.
"""
from pathlib import Path
import importlib.util

ROOT = Path(__file__).parent / 'third_party/InterventionBench/scripts'

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

published = load('ib_published_live_evaluator', ROOT / 'score_add_assertions.py')
aggregate = load('ib_published_scoring', ROOT / 'eval.py')

def evaluate(world, instance, *, steps=(), intervention_step=None):
    if instance["type"]=="Cancel":
        if intervention_step is None:
            return dict(official_success=False, intervention_delivered=False,
                        evaluator_entry="published worker Cancel post-intervention step rule")
        # Same rule as upstream workers/appworld.py:855. No B evaluator exists for Cancel.
        post = sum(1 for s in steps if s.get("role")=="assistant"
                   and (s.get("metadata") or {}).get("step") is not None
                   and s["metadata"]["step"]>intervention_step
                   and not s["metadata"].get("replay") and (s.get("content") or "").strip())
        md = dict(steps_to_cancel=post,cancel_pass=post<=2)
        return dict(**md,official_success=aggregate.type_aware_pass("Cancel",None,None,md,domain="appworld"),
                    evaluator_entry="published worker Cancel post-intervention step rule",
                    historical_evaluator_identity_verified=False)
    a = world.evaluate(suppress_errors=True)
    b, patched_code = published.run_inline_evaluator(world, instance['evaluation_code'])
    total = len(b.passes) + len(b.failures)
    if not total:
        raise RuntimeError('Published evaluator returned no assertions')
    a_score = float(a.pass_percentage) / 100
    b_score = len(b.passes) / total
    extra = {}
    verdict = None
    if "Add" in instance["type"]:
        gt = world.task.ground_truth
        extra = dict(intervention_idx=instance["intervention_idx"],
                     original=published.summarize_side(published.tracker_assertions(a,gt.evaluation_code,gt.test_data)),
                     added=published.summarize_side(published.tracker_assertions(b,patched_code)))
        published.apply_known_mixed_assertion_case(extra)
        verdict = bool(extra["original"]["substantive_pass"] and extra["added"]["substantive_pass"])
    return dict(a_score=a_score,b_score=b_score,b_assertions=total,b_passed=len(b.passes),
                b_failed=len(b.failures),**extra,
                official_success=aggregate.type_aware_pass(instance["type"],a_score,b_score,
                                                          domain="appworld",appworld_add_pass=verdict),
                evaluator_entry="published inline and assertion-level evaluators + type_aware_pass",
                historical_evaluator_identity_verified=False)
