import copy
import unittest
from acg.response_recovery import complete


def reply(content=None,calls=None):
    return dict(model='expected',choices=[dict(message=dict(content=content,tool_calls=calls))],
                usage={'completion_tokens':4096,'total_tokens':5000})


class ResponseRecoveryTests(unittest.TestCase):
    def test_reasoning_only_then_final_records_both_costs(self):
        requests=[];events=[];responses=[reply(),reply('done')]
        kwargs=dict(model='expected',messages=[dict(role='system',content='policy')],max_tokens=4096)
        def provider(**data):requests.append(data);return responses.pop(0)
        result=complete(kwargs,provider,events.append,empty_retries=2)
        self.assertEqual(result['choices'][0]['message']['content'],'done')
        self.assertEqual(sum(e['usage']['total_tokens'] for e in events),10000)
        self.assertEqual([r['max_tokens'] for r in requests],[4096,4096])
        self.assertEqual(kwargs['messages'][0]['content'],'policy')

    def test_valid_tool_call_is_not_retried(self):
        events=[];calls=[]
        def provider(**kwargs):calls.append(kwargs);return reply(calls=[{'id':'one'}])
        complete({'model':'expected'},provider,events.append,empty_retries=2)
        self.assertEqual(len(calls),1)
        self.assertFalse(events[0]['empty_message'])

    def test_recovery_is_bounded_and_preserves_empty_failure(self):
        events=[]
        result=complete({'model':'expected'},lambda **k:reply(),events.append,empty_retries=2)
        self.assertEqual(len(events),3)
        self.assertIsNone(result['choices'][0]['message']['content'])

    def test_transport_error_is_not_silently_classified_as_empty(self):
        events=[]
        def fail(**kwargs):raise RuntimeError('network')
        with self.assertRaises(RuntimeError):complete({},fail,events.append,empty_retries=2)
        self.assertEqual(len(events),1)
        self.assertTrue(events[0]['usage_unknown'])


if __name__=='__main__':unittest.main()
