import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from resume_domain_controls import record_output_failure,valid_output_failure


def evidence(folder,status='truncated'):
    rows=[{'event':'lambda_model_input','role':'reviewer'}]+[
        {'event':'lambda_model_call','status':status,'model':'expected','usage':{'total_tokens':10}}
        for _ in range(4)]
    (folder/'audit.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))


class ResumeControlTests(unittest.TestCase):
    def test_failure_is_terminal_but_cannot_be_overwritten_or_relabelled(self):
        with TemporaryDirectory() as directory:
            folder=Path(directory);identity={'family':'late_registered_tool','order_id':'O','arm':'full'}
            evidence(folder);record_output_failure(folder,identity,'RuntimeError: output_recovery_exhausted')
            self.assertTrue(valid_output_failure(folder,identity))
            self.assertFalse(valid_output_failure(folder,{**identity,'arm':'frozen'}))
            with self.assertRaises(RuntimeError):record_output_failure(folder,identity,'again')
            (folder/'audit.jsonl').write_text('')
            self.assertFalse(valid_output_failure(folder,identity))

    def test_provider_failure_or_success_cannot_be_converted_to_output_failure(self):
        with TemporaryDirectory() as directory:
            folder=Path(directory)
            for status in ['transport_error','parsed']:
                evidence(folder,status)
                with self.assertRaises(RuntimeError):record_output_failure(folder,{},'trace')
            self.assertFalse((folder/'failure.json').exists())


if __name__=='__main__':unittest.main()
