import copy
import json
import unittest
from construct_initial_lambda import construct
from domain_lambda import bundle_entries
from test_executable_spec import fixture


class InitialLambdaTests(unittest.TestCase):
    def test_generation_precedes_tasks_and_covers_whole_catalog(self):
        bundle,catalog=fixture();calls=[]
        def proposer(messages):
            calls.append(copy.deepcopy(messages))
            if len(calls)==1:return {'queries':[{'tool':t,'target':'*'} for t in ('sources','upstream','downstream')]}
            return {'proposal':{'diagnosis':'extend','explanation':'Compile the declared requirements.',
                'evidence':['policy'],'bundle':bundle,
                'source_links':{ref:['policy','tool:change_address'] for ref in bundle_entries(bundle)}}}
        def reviewer(messages):
            payload=json.loads(messages[-1]['content'])
            return {'accepted':True,'findings':[],'covered_sources':list(payload['sources'])}
        artifact=construct('Only owners may change pending orders after confirmation.',catalog,proposer,reviewer)
        self.assertTrue(artifact['ready'])
        self.assertEqual(artifact['required_tools'],['change_address'])
        self.assertEqual(artifact['initial_bundles']['change_address'],bundle)
        first=json.loads(calls[0][-1]['content'])
        self.assertEqual(first['rule_ids'],[])
        self.assertEqual(first['atom_ids'],[])
        self.assertEqual(first['runtime_metadata'],{})
        self.assertEqual(first['issue']['kind'],'initial_domain_construction')

    def test_incomplete_generation_is_not_published_as_complete(self):
        _,catalog=fixture()
        def unavailable(_):raise ConnectionError('offline failure')
        artifact=construct('Policy',catalog,unavailable,unavailable)
        self.assertFalse(artifact['ready'])
        self.assertEqual(artifact['initial_bundles'],{})
        self.assertFalse(artifact['attempts']['change_address']['accepted'])


if __name__=='__main__':unittest.main()
