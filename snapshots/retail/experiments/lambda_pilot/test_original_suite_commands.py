from pathlib import Path
import unittest
from run_domain_suite import command_for_job


class SuiteCommandTests(unittest.TestCase):
    def test_baseline_has_no_maintenance_argument(self):
        suite=Path('results/test-suite').resolve()
        command=command_for_job(Path.cwd(),suite,{'name':'baseline','task_id':'66','maintenance_config':None})
        self.assertNotIn('--autonomous-lambda-config',command)
        self.assertNotIn('--maintenance-config',command)
        self.assertEqual(command[command.index('--condition')+1],'acg')
        self.assertEqual(command[command.index('--task-ids')+1],'66')

    def test_enhanced_and_historical_scenarios_are_explicit(self):
        suite=Path('results/test-suite').resolve()
        for job,expected in [({'name':'enhanced','task_id':'66','maintenance_config':'enhanced_config.json'},'enhanced_config.json'),
                             ({'name':'old','task':'38'},'old.json')]:
            command=command_for_job(Path.cwd(),suite,job)
            self.assertEqual(Path(command[command.index('--autonomous-lambda-config')+1]),suite/expected)


if __name__=='__main__':unittest.main()
