"""CPU-only compatibility checks with every HTTP call mocked."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

path=Path(__file__).resolve().parents[1]/'scripts/run_tau_protocol_recovery.py'
spec=importlib.util.spec_from_file_location('protocol_recovery_checks',path)
recovery=importlib.util.module_from_spec(spec);spec.loader.exec_module(recovery)
from acg import transport

EMPTY={'id':'fixture','created':1,'model':'gemini-3.6-flash','choices':[
    {'index':0,'finish_reason':'stop','message':{'role':'assistant','content':''}}]}

class FakeResponse:
    def __init__(self,data):self.data=data
    def __enter__(self):return self
    def __exit__(self,*a):pass
    def read(self):return json.dumps(self.data).encode()

class NormalizeTests(unittest.TestCase):
    def test_valid_text_is_identical(self):
        value=copy.deepcopy(EMPTY);value['choices'][0]['message']['content']='OK'
        self.assertIs(recovery.normalize_wire(value)[0],value)
    def test_tool_calls_and_opaque_signature_are_identical(self):
        value=copy.deepcopy(EMPTY);value['choices'][0]['message']['tool_calls']=[
            {'id':'call1','type':'function','function':{'name':'read','arguments':'{}'},'extra_content':{'signature':'opaque'}}]
        self.assertIs(recovery.normalize_wire(value)[0],value)
    def test_explicit_refusal_is_preserved_without_mutating_raw(self):
        value=copy.deepcopy(EMPTY);value['choices'][0]['message']['refusal']='Cannot comply'
        result,event=recovery.normalize_wire(value)
        self.assertEqual(result['choices'][0]['message']['content'],'Cannot comply')
        self.assertEqual(value['choices'][0]['message']['content'],'')
        self.assertEqual(event,'explicit_refusal_preserved')
    def test_no_choices_is_rejected(self):
        with self.assertRaises(recovery.EmptyProviderMessage):recovery.normalize_wire({'choices':[]})
    def test_reasoning_is_not_promoted_to_answer(self):
        value=copy.deepcopy(EMPTY);value['choices'][0]['message']['reasoning_content']='private reasoning'
        with self.assertRaises(recovery.EmptyProviderMessage):recovery.normalize_wire(value)

class TransportTests(unittest.TestCase):
    def setUp(self):
        self.original=transport.ModelResponse
        self.env=patch.dict(os.environ,{'OPENAI_API_KEY':'unit-placeholder'})
        self.env.start()
        self.parser=patch.object(transport,'ModelResponse',self.parse);self.parser.start()
        self.delay=patch('time.sleep');self.delay.start()
    def tearDown(self):self.delay.stop();self.parser.stop();self.env.stop()
    def parse(self,**raw):return self.original(**recovery.normalize_wire(raw)[0])
    def call(self):
        return transport.direct_completion(model='openai/gemini-3.6-flash',messages=[{'role':'user','content':'hello'}],
                                           api_base='https://example.invalid',num_retries=2)
    def test_same_request_is_retried_and_first_valid_returned(self):
        good=copy.deepcopy(EMPTY);good['choices'][0]['message']['content']='OK'
        with patch('urllib.request.urlopen',side_effect=[FakeResponse(EMPTY),FakeResponse(good)]) as send:
            self.assertEqual(self.call().choices[0].message.content,'OK')
            self.assertEqual(send.call_count,2)
            self.assertEqual(send.call_args_list[0].args[0].data,send.call_args_list[1].args[0].data)
    def test_existing_request_retry_budget_is_not_increased(self):
        with patch('urllib.request.urlopen',side_effect=[FakeResponse(EMPTY)]*3) as send:
            with self.assertRaisesRegex(RuntimeError,'EmptyProviderMessage'):self.call()
            self.assertEqual(send.call_count,3)
    def test_refusal_does_not_trigger_retry(self):
        refusal=copy.deepcopy(EMPTY);refusal['choices'][0]['message']['refusal']='Cannot comply'
        with patch('urllib.request.urlopen',return_value=FakeResponse(refusal)) as send:
            self.assertEqual(self.call().choices[0].message.content,'Cannot comply')
            self.assertEqual(send.call_count,1)

if __name__=='__main__':unittest.main(verbosity=2)
