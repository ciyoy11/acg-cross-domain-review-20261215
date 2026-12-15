import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from run_minimal_stability import output_failure_manifest


class OutputFailureTests(unittest.TestCase):
    def fixture(self, root):
        models={r:dict(required_returned='expected',max_tokens=4096) for r in ['agent_model','user_model']}
        models['runtime']={'request_retries':2}
        (root/'infrastructure_errors.json').write_text(json.dumps([dict(task_id='16',info={'error':'UserMessage must have either content or tool_calls'})]))
        rows=[dict(request_id='one',empty_recovery_attempt=i,status='received',returned_model='expected',empty_message=True,
                   usage={'completion_tokens':4096,'completion_tokens_details':{'reasoning_tokens':4096}}) for i in range(3)]
        (root/'transport_calls.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
        raw=root/'raw.json';raw.write_text(json.dumps({'simulations':[dict(task_id='16',termination_reason='infrastructure_error',reward_info=None)]}))
        return models,rows,raw

    def test_proven_budget_stop_keeps_raw_reward_and_cost_evidence(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);models,rows,raw=self.fixture(root);before=raw.read_bytes()
            result=output_failure_manifest(root,raw,'16',models)
            self.assertEqual(result['raw_rewards'],[None]);self.assertEqual(result['rewards'],[0.0])
            self.assertEqual(len(result['evidence']),3);self.assertEqual(raw.read_bytes(),before)

    def test_other_program_error_stays_stopped(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);models,rows,raw=self.fixture(root)
            (root/'infrastructure_errors.json').write_text(json.dumps([dict(task_id='16',info={'error':'KeyError: order_id'})]))
            self.assertIsNone(output_failure_manifest(root,raw,'16',models))

    def test_mismatched_provider_or_non_reasoning_output_is_not_normalized(self):
        for mutation in ['model','reasoning']:
            with TemporaryDirectory() as folder:
                root=Path(folder);models,rows,raw=self.fixture(root)
                if mutation=='model':rows[-1]['returned_model']='wrong'
                else:rows[-1]['usage']['completion_tokens_details']['reasoning_tokens']=2
                (root/'transport_calls.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
                self.assertIsNone(output_failure_manifest(root,raw,'16',models))


if __name__=='__main__':unittest.main()
