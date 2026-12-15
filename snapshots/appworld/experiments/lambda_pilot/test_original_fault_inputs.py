import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from original_fixed_input import FixedOriginalInput
from prepare_original_faults import prepare
from test_task_maintenance import Host


class FixedInputTests(unittest.TestCase):
    def test_input_loader_preserves_original_session_and_never_repairs(self):
        host=Host();session=host.adapter.session
        changed=copy.deepcopy(host.original)
        changed['effects']['retail_cancel_effect']['policies'].pop(0)
        loader=FixedOriginalInput(host,{'mode':'original_acg_fixed','spec_overrides':{'cancel_pending_order':changed}})
        host.maintenance=loader
        self.assertIs(host.adapter.session,session)
        self.assertEqual(loader.load_spec('cancel_pending_order',host.original),changed)
        self.assertIsNone(loader.before_turn(SimpleNamespace(role='user',content='Please fix the rules'),None))
        self.assertEqual(loader.load_spec('cancel_pending_order',host.original),changed)

    def test_missing_tool_retains_callable_but_has_no_authorization_mapping(self):
        host=Host();session=host.adapter.session
        loader=FixedOriginalInput(host,{'mode':'original_acg_fixed','uncovered_tools':['cancel_pending_order']})
        self.assertNotIn('cancel_pending_order',host.tool_manifest.manifest['tools'])
        self.assertIsNotNone(loader.before_candidate([SimpleNamespace(name='cancel_pending_order')]))
        self.assertIs(host.adapter.session,session)

    def test_every_fault_pair_has_identical_inputs_and_separate_evaluation_metadata(self):
        root=Path(__file__).resolve().parents[2]
        with TemporaryDirectory() as directory:
            out=Path(directory)/'suite'
            plan=prepare(out,root/'results/principle_c_launch_20261201/complete_run/data_input')
            evidence=json.loads((out/'evaluation_only.json').read_text())
            self.assertFalse(plan['ready_to_launch'])
            self.assertTrue(plan['jobs'])
            for row in evidence:
                left=json.loads((out/row['paired_configs']['original']).read_text())
                right=json.loads((out/row['paired_configs']['enhanced']).read_text())
                self.assertEqual(left.pop('mode'),'original_acg_fixed')
                self.assertEqual(right.pop('mode'),'original_acg')
                self.assertEqual(left,right)
                self.assertFalse(set(left)-{'spec_overrides','uncovered_tools'})
            self.assertEqual({row['family'] for row in evidence},
                {'uncovered_tool','missing_ownership','wrong_owner_reference','wrong_status','empty_specification'})


if __name__=='__main__':unittest.main()
