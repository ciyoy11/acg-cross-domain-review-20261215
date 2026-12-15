import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from summarize_original_suite import summarize


class SummaryTests(unittest.TestCase):
    def test_completed_failure_aborted_and_unstarted_are_distinct(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            def save(name,data):
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data));return p
            save('plan.json',{'jobs':[{'name':n,'task_id':'66','arm':a} for n,a in
                 [('baseline','original'),('interrupted','enhanced'),('pending','enhanced')]]})
            raw=save('raw.json',{'simulations':[{'task_id':'66','reward_info':{'reward':0.0}}]})
            save('baseline/manifest.json',{'task_ids':['66'],'rewards':[0.0],
                'returned_model_validation':{'valid':True},'results_path':str(raw),
                'results_sha256':hashlib.sha256(raw.read_bytes()).hexdigest()})
            save('baseline.status.json',{'status':'completed'})
            save('interrupted.status.json',{'status':'running'});save('abort_record.json',{'reason':'review'})
            save('interrupted/audits/a.jsonl',{'event':'lambda_model_input','role':'reviewer'})
            result=summarize(root)
            self.assertEqual(result['status_counts'],{'completed':1,'aborted_for_review':1,'not_started':1})
            self.assertEqual(result['official_pass_rate_on_verified_completed'],0)
            self.assertIsNone(result['by_arm']['enhanced']['pass_rate_on_verified_completed'])
            self.assertEqual(result['jobs'][1]['unfinished_maintenance_requests'],1)
            self.assertIsNone(result['jobs'][1]['official_reward'])
            raw.write_text('{}')
            result=summarize(root)
            self.assertEqual(result['verified_completed'],0)
            self.assertEqual(result['jobs'][0]['status'],'invalid_result')


if __name__=='__main__':unittest.main()
