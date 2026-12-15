import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.evaluation import run_full_attribution as full

def sim(i,reward,termination='user_stop'):
    return {'task_id':str(i),'reward_info':{'reward':reward},'termination_reason':termination}

class FullAttributionMergeTests(unittest.TestCase):
    def build(self,root):
        pilot={'tasks':[{'id':'0'}],'simulations':[sim(0,0)]}
        (root/'pilot.json').write_text(json.dumps(pilot))
        return {'pilot_source':'pilot.json','pilot_ids':['0'],'new_ids':['1','2'],'all_ids':['0','1','2']}

    def attempt(self,folder,index,rows,model_ok=True):
        target=folder/f'attempt{index}';target.mkdir(parents=True)
        data={'tasks':[{'id':str(s['task_id'])} for s in rows],'simulations':rows}
        path=target/'results.json';path.write_text(json.dumps(data))
        (target/'attempt_manifest.json').write_text(json.dumps({'attempt':index,'requested':[s['task_id'] for s in rows],
            'validated_provider_identity':model_ok,'results_sha256':full.sha(path)}))

    def test_pilot_zero_and_first_valid_zero_are_retained(self):
        with TemporaryDirectory() as td:
            root=Path(td);job=self.build(root);folder=root/'online'
            self.attempt(folder,0,[sim(1,0),sim(2,0,'timeout')])
            self.attempt(folder,1,[sim(1,1),sim(2,1)])
            with patch.object(full,'ROOT',root):selected,sources,_,_=full.collect(folder,job)
            self.assertEqual(selected['0']['reward_info']['reward'],0)
            self.assertEqual(selected['1']['reward_info']['reward'],0)
            self.assertEqual(sources['1']['attempt'],0)
            self.assertEqual(sources['2']['attempt'],1)

    def test_wrong_model_attempt_cannot_be_merged(self):
        with TemporaryDirectory() as td:
            root=Path(td);job=self.build(root);folder=root/'online'
            self.attempt(folder,0,[sim(1,1)],model_ok=False)
            with patch.object(full,'ROOT',root),self.assertRaises(AssertionError):full.collect(folder,job)

    def test_reused_pilot_cannot_be_replaced_by_a_new_attempt(self):
        with TemporaryDirectory() as td:
            root=Path(td);job=self.build(root);folder=root/'online'
            self.attempt(folder,0,[sim(0,1)])
            with patch.object(full,'ROOT',root),self.assertRaises(AssertionError):full.collect(folder,job)

    def test_normal_step_limit_is_a_valid_result(self):
        self.assertTrue(full.valid(sim(1,0,'max_steps')))
        self.assertFalse(full.valid(sim(1,0,'infrastructure_error')))

if __name__=='__main__':unittest.main()
