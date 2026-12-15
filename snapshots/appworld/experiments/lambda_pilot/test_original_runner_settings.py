"""Exercise CLI setup, stopping immediately before any batch/model execution."""
import importlib.util
import json
import os
import shutil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]


class RunnerSettingsTests(unittest.TestCase):
    def test_original_and_enhanced_share_transport_and_judge(self):
        spec=importlib.util.spec_from_file_location('original_runner_settings',ROOT/'scripts/run_tau_retail.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        import tau2.evaluator.evaluator_nl_assertions as nl_eval
        from tau2.user.user_simulator import UserSimulator
        class ReachedBatch(Exception):pass
        rows=[]
        def batch(config):
            rows.append({'transport':module.llm_utils.completion.__name__,
                'judge':nl_eval.DEFAULT_LLM_NL_ASSERTIONS,'judge_args':nl_eval.DEFAULT_LLM_NL_ASSERTIONS_ARGS,
                'factory':os.environ.get('ACG_RETAIL_MAINTENANCE_FACTORY')})
            raise ReachedBatch()
        models=ROOT/'results/principle_c_launch_20261201/complete_run/natural_suite/models.json'
        with TemporaryDirectory() as directory:
            tmp=Path(directory)
            domain=tmp/'data/tau2/domains/retail';domain.mkdir(parents=True)
            source=ROOT/'results/principle_c_launch_20261201/complete_run/data_input'
            for name in ('split_tasks.json','db.json'):
                shutil.copyfile(source/name,domain/name)
            config=tmp/'enhanced.json';config.write_text(json.dumps({'mode':'original_acg','arm':'full'}))
            for enhanced in (False,True):
                argv=['run_tau_retail.py','--condition','acg','--config',str(models),
                    '--output-dir',str(tmp/str(enhanced)),'--run-name','offline-settings','--task-ids','66']
                if enhanced:argv.extend(['--autonomous-lambda-config',str(config)])
                with patch.dict(os.environ,{'MODEL_API_KEY':'offline-unused',
                        'ACG_RETAIL_MAINTENANCE_FACTORY':'stale:must_be_cleared'}), \
                     patch.object(sys,'argv',argv), \
                     patch.object(module,'DATA_DIR',tmp/'data'), \
                     patch.object(module,'validate_official_data',return_value={'offline_test':True}), \
                     patch.object(module,'register_factory'),patch.object(module,'run_domain',side_effect=batch), \
                     patch.object(module.llm_utils,'completion'), \
                     patch.object(module.llm_utils,'get_response_cost'), \
                     patch.object(module.llm_utils,'to_litellm_messages'), \
                     patch.object(UserSimulator,'_generate_next_message'), \
                     patch.object(nl_eval,'DEFAULT_LLM_NL_ASSERTIONS'), \
                     patch.object(nl_eval,'DEFAULT_LLM_NL_ASSERTIONS_ARGS'):
                    with self.assertRaises(ReachedBatch):module.main()
        self.assertEqual(rows[0]['transport'],'tracked_completion')
        self.assertEqual(rows[0]['transport'],rows[1]['transport'])
        self.assertEqual(rows[0]['judge'],rows[1]['judge'])
        self.assertEqual(rows[0]['judge_args'],rows[1]['judge_args'])
        self.assertIsNone(rows[0]['factory'])
        self.assertEqual(rows[1]['factory'],'original_acg_maintenance:create_maintenance')


if __name__=='__main__':unittest.main()
