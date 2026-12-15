import os
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]

class AttributionBootstrapTests(unittest.TestCase):
    def test_guideline_is_exact_archived_text(self):
        from scripts.evaluation.restore_tau_aux_data import source_bytes
        from tau2.user.user_simulator import get_global_user_sim_guidelines
        self.assertEqual(get_global_user_sim_guidelines().encode('utf-8'),source_bytes())

    def test_real_runner_info_is_constructible_without_model_calls(self):
        import sys
        sys.path.insert(0,str(ROOT/'scripts'))
        import run_tau_airline,run_tau_retail
        from tau2.runner.helpers import get_info
        import json
        for domain,runner in [('airline',run_tau_airline),('retail',run_tau_retail)]:
            config=json.loads((ROOT/'results/mechanism/attribution_20260910/accepted_return_20260911/configs'/f'{domain}.json').read_text())
            value=get_info(runner.run_config('official_raw',['0'],'bootstrap_cpu',config))
            self.assertTrue(value.user_info.global_simulation_guidelines)
            self.assertEqual(value.user_info.llm,'openai/deepseek-v4-flash')

if __name__=='__main__':unittest.main()
