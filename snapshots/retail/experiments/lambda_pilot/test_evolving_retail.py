import copy
import unittest
import evolving_retail as e
import domain_cases as d
import run as p


class EvolvingTests(unittest.TestCase):
    def test_new_requirement_and_later_stricter_requirement(self):
        spec=d.reference('retail')[0]
        self.assertFalse(e.runtime_validator(10)(spec,{})['accepted'])
        spec['effects']['retail_cancel_effect']['policies'].append(dict(id='user_minimum',expression=p.OP('le',p.CONST(10),p.OP('map_get',p.ATOM('cancel_refund_effect_witness'),p.CONST('total')))))
        self.assertTrue(e.runtime_validator(10)(spec,{})['accepted'])
        self.assertFalse(e.runtime_validator(20)(spec,{})['accepted'])
        spec['effects']['retail_cancel_effect']['policies'][-1]['expression']['args'][0]=p.CONST(20)
        self.assertTrue(e.runtime_validator(20)(spec,{})['accepted'])

    def test_events_contain_visible_requests_and_versions(self):
        scenario=e.scenario(True)
        self.assertEqual(scenario['evaluation']['required_events'],2)
        first,second=scenario['events']
        self.assertIn('user_text',first)
        self.assertTrue(second['trigger']['before_confirmation'])
        self.assertGreater(second['source_updates']['user_refund_requirement']['version'],first['source_updates']['user_refund_requirement']['version'])


if __name__=='__main__':unittest.main()
