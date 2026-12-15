import io
import json
import os
import unittest
from unittest.mock import patch

import run as pilot
from autonomous_retail import _recorded_clients


class ModelControlTests(unittest.TestCase):
    def test_explicit_controls_reach_wire_and_are_audited(self):
        response={'choices':[{'message':{'content':'{}'},'finish_reason':'stop'}],
                  'usage':{'total_tokens':9},'model':'example'}
        with patch.dict(os.environ, {'MODEL_BASE_URL':'https://invalid.example/v1',
                'MODEL_API_KEY':'test-only','AGENT_MODEL':'example','MODEL_THINKING':'enabled',
                'MODEL_REASONING_EFFORT':'low','MODEL_RESPONSE_FORMAT':'json_object'}), \
             patch.object(pilot.urllib.request,'urlopen',return_value=io.BytesIO(json.dumps(response).encode())) as send:
            _,usage,_,_=pilot.ask_model([{'role':'user','content':'JSON'}],32000)
        body=json.loads(send.call_args.args[0].data)
        self.assertEqual(body['reasoning_effort'],'low')
        self.assertEqual(body['response_format'],{'type':'json_object'})
        self.assertEqual(body['max_tokens'],32000)
        self.assertEqual(usage['_requested_controls']['thinking'],{'type':'enabled'})
        self.assertNotIn('test-only',json.dumps(usage))

    def test_invalid_envelope_is_not_a_rule_verdict(self):
        with patch.dict(os.environ, {'MODEL_BASE_URL':'https://invalid.example/v1',
                'MODEL_API_KEY':'test-only','AGENT_MODEL':'example'}), \
             patch.object(pilot.urllib.request,'urlopen',return_value=io.BytesIO(b'{"choices":[]}')):
            with self.assertRaises(pilot.ProviderError):
                pilot.ask_model([],100)

    def test_attempt_log_is_written_before_next_request_without_duplicates(self):
        events=[]
        class Host:
            def _append_audit(self,event):events.append(event)
        def api(messages,limit):
            completed=[r for r in events if r['event']=='lambda_model_call']
            if api.calls==0:
                api.calls+=1
                return '{',{'total_tokens':2,'_finish_reason':'stop'},.01,'example'
            self.assertEqual(len(completed),1)
            self.assertEqual(completed[0]['status'],'invalid_json')
            return '{}',{'total_tokens':2,'_finish_reason':'stop'},.01,'example'
        api.calls=0
        with patch.object(pilot,'ask_model',side_effect=api):
            proposer,_=_recorded_clients(Host())
            self.assertEqual(proposer([{'role':'user','content':'JSON'}]),{})
        self.assertEqual([r['status'] for r in events if r['event']=='lambda_model_call'],['invalid_json','parsed'])


if __name__=='__main__':unittest.main()
