import unittest
from watch_domain_pipeline import classify


class WatchTests(unittest.TestCase):
    def test_recovered_transport_error_does_not_stop_run(self):
        events=[{'event':'lambda_model_input'},
            {'event':'lambda_model_call','status':'transport_error','http_status':503},
            {'event':'lambda_model_call','status':'parsed','model':'expected'},
            {'event':'domain_lambda_construction','result':{'accepted':True}}]
        self.assertIsNone(classify(events,{'expected'}))

    def test_exhausted_provider_failure_is_not_semantic_repair_failure(self):
        events=[{'event':'lambda_model_input'},
            {'event':'lambda_model_call','status':'transport_error','http_status':402},
            {'event':'domain_lambda_construction','result':{'reason':'model_call_failed','error_type':'ProviderError'}}]
        self.assertEqual(classify(events,{'expected'})['kind'],'unrecovered_provider_error')

    def test_output_format_failure_and_turn_limit_remain_reportable_outcomes(self):
        events=[{'event':'lambda_model_call','status':'invalid_json'},
            {'event':'domain_lambda_construction','result':{'reason':'model_call_failed','error_type':'RuntimeError'}}]
        self.assertIsNone(classify(events,{'expected'}))
        events[-1]['result']={'reason':'turn_limit'}
        self.assertIsNone(classify(events,{'expected'}))

    def test_unexpected_callback_exception_and_model_drift_stop_run(self):
        events=[{'event':'domain_lambda_construction','result':{'reason':'model_call_failed','error_type':'AttributeError'}}]
        self.assertEqual(classify(events,{'expected'})['kind'],'unexpected_model_callback_exception')
        self.assertEqual(classify([{'event':'lambda_model_call','status':'parsed','model':'other'}],{'expected'})['kind'],'returned_model_mismatch')


if __name__=='__main__':unittest.main()
