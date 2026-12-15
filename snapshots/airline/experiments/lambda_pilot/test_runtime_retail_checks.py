import copy
import unittest
import domain_cases as d
from export_tau_maintenance_config import export
from retail_revision_cases import cases
from runtime_retail_checks import checks

class RuntimeChecksTests(unittest.TestCase):
    def test_real_witness_format_and_authority(self):
        config=export(next(c for c in cases() if c['family']=='normal'))
        tool=config['tools']['cancel_pending_order']
        self.assertTrue(checks(tool['initial_spec'],tool['validation']['public_samples'])['accepted'])
        spec=copy.deepcopy(tool['initial_spec'])
        spec['effects']['retail_cancel_effect']['proof_atoms'].append('order_status')
        self.assertFalse(checks(spec,tool['validation']['public_samples'])['accepted'])

    def test_missing_observation_guards_and_budget_reuse_are_rejected(self):
        config=export(next(c for c in cases() if c['family']=='normal'))['tools']['cancel_pending_order']
        for removed in ['order_record_observed','refund_projection_observed']:
            spec=copy.deepcopy(config['initial_spec'])
            effect=spec['effects']['retail_cancel_effect']
            effect['policies']=[p for p in effect['policies'] if p['id']!=removed]
            self.assertFalse(checks(spec,config['validation']['public_samples'])['accepted'])
        spec=copy.deepcopy(config['initial_spec']);spec['effects']['retail_cancel_effect']['budget']=2
        self.assertFalse(checks(spec,config['validation']['public_samples'])['accepted'])

    def test_held_out_reference_passes_and_overfit_consequence_fails(self):
        from score_repaired_specs import held_out
        spec=d.reference('retail')[0]
        self.assertTrue(checks(spec,held_out())['accepted'])
        broken=copy.deepcopy(spec)
        broken['derivations'][0]['expression']={'op':'record','fields':{'allocation':{'const':[]},'total':{'op':'map_get','args':[{'atom':'cancel_refund_effect_witness'},{'const':'total'}]}}}
        self.assertFalse(checks(broken,held_out())['accepted'])

    def test_boolean_cannot_replace_exact_disclosed_consequence(self):
        config=export(next(c for c in cases() if c['family']=='normal'))['tools']['cancel_pending_order']
        spec=copy.deepcopy(config['initial_spec'])
        spec['derivations'][0]['expression']={'const':True}
        self.assertFalse(checks(spec,config['validation']['public_samples'])['accepted'])

if __name__=='__main__':unittest.main()
