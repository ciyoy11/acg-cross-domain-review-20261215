import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from normalize_budget_termination import normalize

class BudgetTerminationTests(unittest.TestCase):
    def fixture(self,root):
        suite=root/'suite';output=suite/'condition';output.mkdir(parents=True)
        data=root/'data';simulation=data/'simulations/suite_condition';simulation.mkdir(parents=True)
        def save(path,value):path.write_text(json.dumps(value))
        save(suite/'suite.json',dict(task_ids=['A','B']))
        save(suite/'models.json',dict(agent_model=dict(max_tokens=4),user_model=dict(max_tokens=4)))
        save(suite/'data.json',dict(data_root=str(data)))
        save(output/'infrastructure_errors.json',[dict(task_id='B',info=dict(error='AssistantMessage must have either content or tool_calls.'))])
        (output/'transport_calls.jsonl').write_text(json.dumps(dict(usage=dict(completion_tokens=4,completion_tokens_details=dict(reasoning_tokens=4)))))
        raw=simulation/'results.json'
        save(raw,dict(simulations=[dict(task_id='A',termination_reason='user_stop',reward_info=dict(reward=1)),
            dict(task_id='B',termination_reason='infrastructure_error',reward_info=None)]))
        return suite,output,raw

    def test_keeps_null_official_grade_and_preserves_original_bytes(self):
        with TemporaryDirectory() as directory:
            suite,output,raw=self.fixture(Path(directory));before=raw.read_bytes()
            result=json.loads(normalize(suite,'condition').read_text())
            self.assertEqual(result['raw_rewards'],[1,None])
            self.assertEqual(result['rewards'],[1,0])
            self.assertEqual(raw.read_bytes(),before)

    def test_no_reclassification_without_matching_budget_evidence(self):
        with TemporaryDirectory() as directory:
            suite,output,raw=self.fixture(Path(directory))
            (output/'transport_calls.jsonl').write_text(json.dumps(dict(usage=dict(completion_tokens=4,completion_tokens_details=dict(reasoning_tokens=2)))))
            self.assertIsNone(normalize(suite,'condition'))

if __name__=='__main__':unittest.main()
