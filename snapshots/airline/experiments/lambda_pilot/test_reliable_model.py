import copy
import unittest
from unittest.mock import patch
import urllib.error
import reliable_model as r


def reply(content='{}', reason='stop'):
    return content, dict(total_tokens=10, _finish_reason=reason), .1, 'test'


def reasoning_only(limit):
    return None, dict(total_tokens=limit+10, completion_tokens=limit,
                      completion_tokens_details={'reasoning_tokens':limit},
                      _finish_reason='length'), .1, 'test'


class ReliabilityTests(unittest.TestCase):
    def test_reasoning_only_recovers_once_then_surfaces_output_failure(self):
        events=[]
        client=r.RecordedModel(on_attempt=events.append)
        with patch.dict(r.os.environ,{'MODEL_MAX_OUTPUT':'100','MODEL_MAX_OUTPUT_CEILING':'800'}):
            with patch.object(r.pilot,'ask_model',side_effect=[reasoning_only(100),reasoning_only(800)]) as api:
                with self.assertRaises(r.OutputTruncated):
                    client([])
        self.assertEqual([call.args[1] for call in api.call_args_list],[100,100])
        self.assertEqual([event['status'] for event in events],['truncated','truncated'])
        self.assertEqual(events[-1]['failure_code'],'output_truncated_recovery_exhausted')
        self.assertTrue(all(event['reasoning_only'] for event in events))
        self.assertEqual(sum(event['usage']['total_tokens'] for event in events),920)
        self.assertFalse(any('accepted' in event for event in events))

    def test_reasoning_only_initial_ceiling_has_only_one_recovery(self):
        client=r.RecordedModel()
        with patch.dict(r.os.environ,{'MODEL_MAX_OUTPUT':'800','MODEL_MAX_OUTPUT_CEILING':'800'}):
            with patch.object(r.pilot,'ask_model',return_value=reasoning_only(800)) as api:
                with self.assertRaisesRegex(r.OutputTruncated,'output_truncated_recovery_exhausted'):
                    client([])
        self.assertEqual(api.call_count,2)

    def test_increased_reasoning_budget_can_produce_complete_answer(self):
        client=r.RecordedModel()
        with patch.dict(r.os.environ,{'MODEL_MAX_OUTPUT':'100','MODEL_MAX_OUTPUT_CEILING':'800'}):
            with patch.object(r.pilot,'ask_model',side_effect=[reasoning_only(100),reply('{"accepted":false}')]):
                self.assertEqual(client([]),{'accepted':False})
        self.assertEqual([row['status'] for row in client.calls],['truncated','parsed'])

    def test_partial_answer_at_ceiling_can_still_recover(self):
        client=r.RecordedModel()
        with patch.dict(r.os.environ,{'MODEL_MAX_OUTPUT':'100','MODEL_MAX_OUTPUT_CEILING':'100'}):
            with patch.object(r.pilot,'ask_model',side_effect=[reply('{"ok":','length'),reply('{"ok":true}')]):
                self.assertEqual(client([]),{'ok':True})
        self.assertFalse(client.calls[0]['reasoning_only'])

    def test_attempt_callback_is_immediate_complete_and_independent(self):
        events=[]
        client=r.RecordedModel(on_attempt=events.append)
        def provider(messages,limit):
            if not events:
                return reply('{')
            self.assertEqual(len(events),1)
            self.assertEqual(events[0]['status'],'invalid_json')
            self.assertIn('wall_seconds',events[0])
            return reply('{"ok":true}')
        with patch.object(r.pilot,'ask_model',side_effect=provider):
            self.assertEqual(client([]),{'ok':True})
        self.assertEqual([e['status'] for e in events],['invalid_json','parsed'])
        events[0]['usage']['total_tokens']=999
        self.assertEqual(client.calls[0]['usage']['total_tokens'],10)

    def test_callback_records_transport_error_before_backoff(self):
        events=[]
        def backoff(_):
            self.assertEqual([e['status'] for e in events],['transport_error'])
        error=r.pilot.ProviderError(urllib.error.HTTPError('redacted',503,'error',{},None),.1)
        client=r.RecordedModel(on_attempt=events.append,sleep=backoff)
        with patch.object(r.pilot,'ask_model',side_effect=[error,reply()]):
            self.assertEqual(client([]),{})
        self.assertEqual([e['status'] for e in events],['transport_error','parsed'])

    def test_callback_records_unexpected_error_without_started_status(self):
        events=[]
        client=r.RecordedModel(on_attempt=events.append)
        with patch.object(r.pilot,'ask_model',side_effect=ValueError('configuration')):
            with self.assertRaises(ValueError):client([])
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]['status'],'call_error')
        self.assertEqual(events[0]['error_type'],'ValueError')

    def test_invalid_json_feedback_then_success(self):
        messages=[dict(role='user',content='Return JSON')]; original=copy.deepcopy(messages)
        client=r.RecordedModel(sleep=lambda _:None)
        with patch.object(r.pilot,'ask_model',side_effect=[reply('{'),reply('{"ok":true}')]) as api:
            self.assertTrue(client(messages)['ok'])
            self.assertIn('valid JSON',api.call_args_list[1].args[0][-1]['content'])
        self.assertEqual(messages,original)
        self.assertEqual(sum(c['usage']['total_tokens'] for c in client.calls),20)

    def test_truncation_never_accepts_even_parseable_output(self):
        client=r.RecordedModel()
        with patch.dict(r.os.environ,{'MODEL_MAX_OUTPUT':'100','MODEL_MAX_OUTPUT_CEILING':'200'}):
            with patch.object(r.pilot,'ask_model',side_effect=[reply('{"partial":true}','length'),reply()]) as api:
                self.assertEqual(client([]),{})
                self.assertEqual(api.call_args_list[1].args[1],100)
                self.assertNotIn('partial',str(api.call_args_list[1].args[0]))

    def test_transient_retry_but_not_auth_failure(self):
        for status, retry in [(429,True),(503,True),(401,False),(400,False)]:
            with self.subTest(status=status):
                error=r.pilot.ProviderError(urllib.error.HTTPError('redacted',status,'error',{},None),.1)
                client=r.RecordedModel(sleep=lambda _:None)
                with patch.object(r.pilot,'ask_model',side_effect=[error,reply()]) as api:
                    if retry: self.assertEqual(client([]),{})
                    else:
                        with self.assertRaises(r.pilot.ProviderError): client([])
                    self.assertEqual(api.call_count,2 if retry else 1)
                self.assertTrue(client.calls[0]['usage_unknown'])

    def test_empty_and_nonobject_bounded(self):
        client=r.RecordedModel(attempts=2)
        with patch.object(r.pilot,'ask_model',side_effect=[reply(''),reply('[]')]):
            with self.assertRaisesRegex(RuntimeError,'output_recovery_exhausted'): client([])
        self.assertEqual([c['status'] for c in client.calls],['empty_content','invalid_json'])

    def test_extra_brace_reports_location_and_requires_complete_retry(self):
        invalid = '{\n  "proposal": {"diagnosis": "repair", "edits": []}\n}}'
        valid = invalid[:-1]
        messages = [dict(role='system', content='Return {"proposal":{...}}')]
        client = r.RecordedModel(attempts=2)
        with patch.object(r.pilot, 'ask_model', side_effect=[reply(invalid), reply(valid)]) as api:
            result = client(messages)
        self.assertEqual(result['proposal']['diagnosis'], 'repair')
        retry = api.call_args_list[1].args[0]
        self.assertEqual(retry[0], messages[0])
        self.assertEqual(retry[-2], dict(role='assistant', content=invalid))
        feedback = retry[-1]['content']
        self.assertIn('Extra data at line 3, column 2', feedback)
        self.assertIn('extra closing bracket', feedback)
        self.assertIn('complete corrected object', feedback)
        self.assertEqual(client.calls[0]['parse_error'], dict(
            type='JSONDecodeError', message='Extra data', line=3, column=2,
            position=len(invalid)-1))
        # Syntax retries retain the configured output budget.
        self.assertEqual(api.call_args_list[0].args[1], api.call_args_list[1].args[1])

    def test_parseable_prefix_is_never_applied_or_silently_repaired(self):
        for invalid in ['{"ok":true}}', '{"ok":true}{"other":false}', '```json\n{}\n```']:
            with self.subTest(invalid=invalid):
                client = r.RecordedModel(attempts=2)
                with patch.object(r.pilot, 'ask_model', return_value=reply(invalid)) as api:
                    with self.assertRaisesRegex(RuntimeError, 'output_recovery_exhausted'):
                        client([])
                self.assertEqual(api.call_count, 2)
                self.assertEqual([c['status'] for c in client.calls], ['invalid_json'] * 2)

    def test_nonobject_feedback_identifies_actual_top_level_type(self):
        client = r.RecordedModel(attempts=2)
        with patch.object(r.pilot, 'ask_model', side_effect=[reply('[]'), reply('{}')]) as api:
            self.assertEqual(client([]), {})
        self.assertIn('Top-level JSON object required; received list',
                      api.call_args_list[1].args[0][-1]['content'])
        self.assertEqual(client.calls[0]['parse_error']['type'], 'ValueError')


if __name__=='__main__': unittest.main()
