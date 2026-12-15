import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from scripts import recovery_support as override


class HealthTimeoutTests(unittest.TestCase):
    def args(self,mode='text'):
        return dict(endpoint='https://llm-api.net/v1',model='gpt-5.6-terra',key_env='GPT_API_KEY',extra_body={'reasoning_effort':'none'},mode=mode)

    def test_only_probe_timeouts_are_extended(self):
        result=SimpleNamespace(stdout=json.dumps({'model':'gpt-5.6-terra','response':{'content':'OK'}}),stderr='',returncode=0)
        with patch.object(override.subprocess,'run',return_value=result) as run:
            value=override.probe(**self.args())
        command=run.call_args.args[0]
        self.assertEqual(command[-2:],['--timeout','240'])
        self.assertEqual(run.call_args.kwargs['timeout'],250)
        self.assertEqual(command[command.index('--extra-body')+1],'{"reasoning_effort":"none"}')
        self.assertTrue(value['accepted_by_frozen_health_rule'])

    def test_wrong_model_still_rejected(self):
        r=SimpleNamespace(stdout=json.dumps({'model':'wrong','response':{'content':'OK'}}),stderr='',returncode=0)
        with patch.object(override.subprocess,'run',return_value=r),self.assertRaises(RuntimeError):override.probe(**self.args())

    def test_invalid_tool_still_rejected(self):
        r=SimpleNamespace(stdout=json.dumps({'model':'gpt-5.6-terra','valid':False}),stderr='',returncode=0)
        with patch.object(override.subprocess,'run',return_value=r),self.assertRaises(RuntimeError):override.probe(**self.args('tool'))

    def test_error_detail_is_redacted(self):
        r=SimpleNamespace(stdout='',stderr='TimeoutError sk-fixture-only',returncode=1)
        with patch.object(override.subprocess,'run',return_value=r),self.assertRaises(RuntimeError) as caught:override.probe(**self.args())
        self.assertNotIn('sk-fixture-only',str(caught.exception));self.assertIn('TimeoutError',str(caught.exception))


if __name__=='__main__':unittest.main()
