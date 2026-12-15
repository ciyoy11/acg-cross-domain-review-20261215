import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from resume_public_suite import classify

class ClassificationTests(unittest.TestCase):
    def test_output_limit_is_retained_as_model_failure_without_changing_records(self):
        with TemporaryDirectory() as folder:
            output=Path(folder);(output/'audits').mkdir()
            rows=[dict(event='lambda_model_input')]+[dict(event='lambda_model_call',status='truncated',usage=dict(total_tokens=32000,_finish_reason='length')) for _ in range(4)]
            rows.append(dict(event='lambda_maintenance',result=dict(reason='model_call_failed',error_type='RuntimeError')))
            path=output/'audits/task.jsonl';path.write_text('\n'.join(json.dumps(r) for r in rows))
            before=path.read_bytes();result=classify(output)
            self.assertEqual(len(result['model_output_failures']),1)
            self.assertFalse(result['infrastructure_errors'])
            self.assertEqual(path.read_bytes(),before)

    def test_transport_and_program_errors_still_stop_the_batch(self):
        for request in [dict(status='transport_error',error_type='TimeoutError'),dict(status='parsed',usage=dict(total_tokens=15))]:
            with TemporaryDirectory() as folder:
                output=Path(folder);(output/'audits').mkdir()
                rows=[dict(event='lambda_model_input'),dict(event='lambda_model_call',**request),dict(event='lambda_maintenance_error',error_type='RuntimeError')]
                (output/'audits/task.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
                self.assertEqual(len(classify(output)['infrastructure_errors']),1)

if __name__=='__main__':unittest.main()
