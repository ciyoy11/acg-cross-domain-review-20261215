import copy
import unittest
import test_domain_tau_wiring as wiring
from test_tau_maintenance_wiring import User
from test_executable_spec import fixture
from acg.integrations.tool_catalog import ToolCatalog
from domain_lambda import fingerprint,bundle_entries
from frozen_generated_lambda import FrozenGeneratedLambda


class FrozenGeneratedTests(unittest.TestCase):
    def test_fixed_artifact_runs_without_rule_model_calls(self):
        host,state,db,proposals,*_=wiring.DomainWiringTests.host(self)
        bundle,_=fixture()
        artifact={'ready':True,'policy_fingerprint':fingerprint(host.domain_policy),
            'catalog_fingerprint':fingerprint(ToolCatalog(host.tools).snapshot()),
            'initial_bundles':{'change_address':bundle},
            'source_links':{'change_address':{r:['policy'] for r in bundle_entries(bundle)}}}
        host.maintenance=FrozenGeneratedLambda(host,artifact,lambda _:self.fail('No task slot extraction needed'))
        before=copy.deepcopy(host.maintenance.bundles)
        read,state=host.generate_next_message(User(role='user',content='Change my address.'),state)
        ask,state=wiring.DomainWiringTests.execute(self,host,read,state)
        self.assertIn('TRUSTED ACTION CONFIRMATION',ask.content)
        replay,state=host.generate_next_message(User(role='user',content='CONFIRM'),state)
        done,state=wiring.DomainWiringTests.execute(self,host,replay,state)
        self.assertEqual(done.content,'Address changed.')
        self.assertEqual(db['O1']['address'],'B')
        self.assertEqual(host.maintenance.bundles,before)
        self.assertEqual(proposals,[])

    def test_incomplete_or_different_source_artifact_rejected(self):
        host,*_=wiring.DomainWiringTests.host(self)
        for artifact in [{'ready':False},{'ready':True,'initial_bundles':{}}]:
            with self.assertRaises(ValueError):FrozenGeneratedLambda(host,artifact,lambda _:None)

    def execute(self,host,message,state):
        return wiring.DomainWiringTests.execute(self,host,message,state)


if __name__=='__main__':unittest.main()
