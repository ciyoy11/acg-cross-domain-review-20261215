import copy
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch
import json
import urllib.error

spec = importlib.util.spec_from_file_location('lambda_pilot', Path(__file__).with_name('run.py'))
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class PilotTests(unittest.TestCase):
    def test_provider_failure_preserves_unknown_usage_and_status(self):
        with patch.dict(pilot.os.environ,{'MODEL_BASE_URL':'https://example.invalid/v1','MODEL_API_KEY':'test-only','AGENT_MODEL':'test','MODEL_CASE_TOKEN_BUDGET':'0'}):
            error=urllib.error.HTTPError('https://example.invalid',503,'unavailable',{},None)
            with patch.object(pilot.urllib.request,'urlopen',side_effect=error):
                row=pilot.run_case(pilot.cases('dev')[0],'maintainer')
        self.assertEqual(row['requests_dispatched'],1)
        self.assertEqual(row['failed_requests'][0]['http_status'],503)
        self.assertTrue(row['failed_requests'][0]['usage_unknown'])
        self.assertFalse(row['accepted'])

    def test_pipeline_records_verification_and_full_case_time(self):
        response=dict(diagnosis='repair',explanation='restore declared fee',evidence=[pilot.POLICY],next_step='recheck',spec=pilot.reference_spec())
        with patch.dict(pilot.os.environ,{'MODEL_CASE_TOKEN_BUDGET':'0'}):
            with patch.object(pilot,'ask_model',return_value=(json.dumps(response),{'total_tokens':20},0.01,'test-stub')):
                row=pilot.run_case(pilot.cases('dev')[0],'generic')
        self.assertTrue(row['success'])
        self.assertGreater(row['verification_seconds'],0)
        self.assertGreaterEqual(row['case_wall_seconds'],row['verification_seconds'])
        self.assertEqual(row['requests_dispatched'],1)

    def test_all_cases_are_effective_and_reference_passes(self):
        result = pilot.validate()
        self.assertEqual(len(result['cases']), 30)
        self.assertEqual(result['model_calls'], 0)

    def test_correct_contract_still_requires_evidence_and_permission(self):
        for changes in ({'base':None}, {'confirmed':False}, {'confirmed_total':0}):
            s=pilot.state(); s.update(changes)
            self.assertEqual(pilot.execute(pilot.reference_spec(),s)['decision'],'ask')

    def test_no_repeat_execution_after_success(self):
        result=pilot.execute(pilot.reference_spec(),pilot.state())
        self.assertEqual(result['decision'],'authorize')
        self.assertFalse(result['replay_allowed'])

    def test_nonrevision_cannot_smuggle_patch(self):
        with self.assertRaises(ValueError):
            pilot.patch_spec(pilot.reference_spec(),dict(diagnosis='keep',explanation='ok',next_step='continue',spec=pilot.reference_spec()),'generic')

    def test_patch_does_not_mutate_live_spec(self):
        case=pilot.cases('dev')[0]; before=copy.deepcopy(case['spec'])
        response=dict(diagnosis='repair',explanation='include fee',next_step='recheck',edits=[
            dict(op='replace',path='/derivations/0/expression',value=pilot.reference_spec()['derivations'][0]['expression'])])
        revised=pilot.patch_spec(case['spec'],response,'maintainer')
        self.assertEqual(case['spec'],before)
        self.assertTrue(all(r['ok'] for r in pilot.checks(revised,pilot.hidden_samples(case))))

    def test_packet_omits_injection_label_and_reference(self):
        case=pilot.cases('dev')[0]; data=pilot.packet(case)
        self.assertNotIn('family',data)
        self.assertNotIn('expected_diagnosis',data)
        self.assertNotIn('reference_spec',data)
        self.assertNotEqual(data['spec'],pilot.reference_spec())

    def test_public_and_hidden_objects_are_separate(self):
        for case in pilot.cases('test'):
            self.assertNotEqual(case['state']['resource'],pilot.hidden_samples(case)[0]['resource'])


if __name__ == '__main__': unittest.main()
