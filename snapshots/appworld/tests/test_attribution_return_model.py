import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from acg import transport
from scripts.evaluation.prepare_attribution_return_cohort import accepted_config

ROOT = Path(__file__).resolve().parents[1]

class FakeResponse:
    def __init__(self, model): self.model=model
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read(self): return json.dumps({'model':self.model,'choices':[{'message':{'content':'OK'}}]}).encode()

class ReturnModelTests(unittest.TestCase):
    def call(self, returned, declaration=None):
        route={'base_url':'https://api.deepseek.com','wire_model':'deepseek-v4-flash','key_env':'DEEPSEEK_API_KEY'}
        if declaration: route['expected_response_model']=declaration
        payload=[]
        def open_request(request, **kwargs):
            payload.append(json.loads(request.data)); return FakeResponse(returned)
        with patch.dict('os.environ', {'DEEPSEEK_API_KEY':'unit-test-placeholder'}), \
             patch.object(transport,'MODEL_ROUTES',{'deepseek-v4-flash':route}), \
             patch.object(transport.urllib.request,'urlopen',open_request), \
             patch.object(transport,'ModelResponse',lambda **raw:raw):
            result=transport.direct_completion(model='openai/deepseek-v4-flash',messages=[{'role':'user','content':'OK'}],num_retries=0)
        self.assertEqual(payload[0]['model'],'deepseek-v4-flash')
        return result

    def test_original_exact_check_remains_default(self):
        self.assertEqual(self.call('deepseek-v4-flash')['model'],'deepseek-v4-flash')
        with self.assertRaises(RuntimeError): self.call('deepseek-flash')

    def test_explicit_acceptance_preserves_original_response(self):
        self.assertEqual(self.call('deepseek-flash','deepseek-flash')['model'],'deepseek-flash')
        with self.assertRaises(RuntimeError): self.call('different-model','deepseek-flash')

    def test_only_required_returned_changes_in_both_configs(self):
        for domain in ['airline','retail']:
            old=json.loads((ROOT/'results/mechanism/attribution_20260910/configs'/f'{domain}.json').read_text())
            before=copy.deepcopy(old); updated=accepted_config(old)
            self.assertEqual(old,before)
            for role in ['agent_model','user_model']:
                self.assertEqual(updated[role]['required_returned'],'deepseek-flash')
                updated[role]['required_returned']=before[role]['required_returned']
            self.assertEqual(updated,before)

if __name__ == '__main__': unittest.main()
