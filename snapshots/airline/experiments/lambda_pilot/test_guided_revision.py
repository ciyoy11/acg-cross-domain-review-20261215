import copy
import unittest

import guided_revision as g


def fixture():
    spec = g.pilot.reference_spec()
    spec['derivations'][0]['expression'] = {'atom': 'base'}
    engine = g.AuthorizationClosureEngine(spec)
    for key, value in g.pilot.state().items():
        if key != 'confirmed': engine.commit_atom(key, value, kind='commitment', evidence_ids=('tool:'+key,), authorized=True)
    engine.derive_all()
    sources = {'cost': {'text':'Total is base plus fee.', 'version':1},
               'contract': {'text':g.pilot.POLICY,'version':1}}
    links = {r:['contract'] for r in g.entries(spec)}
    links['rule:compute_total']=['cost']
    return engine, sources, links


def proposal():
    return dict(diagnosis='repair', explanation='restore missing fee', next_step='validate', evidence=['cost'],
        edits=[dict(op='replace',path='/derivations/0/expression',value=g.pilot.reference_spec()['derivations'][0]['expression'])],
        source_links={'rule:compute_total':['cost']})


class Tests(unittest.TestCase):
    def session(self, reviewer=None, validator=None):
        return g.GuidedRevision(*fixture(), validator=validator or g.purchase_validator(g.pilot.probes(g.pilot.state())),
            review_sources=reviewer or (lambda *args:dict(accepted=True, scope='test fixture review only')))

    def test_missing_edge_source_and_runtime_evidence(self):
        s=self.session()
        trace=s.query('upstream','approval')
        self.assertNotIn('fee',trace['nodes'])
        self.assertIn('fee',s.query('sources','rule:compute_total')['sources']['cost']['text'])
        self.assertEqual(trace['nodes']['base']['evidence_ids'],('tool:base',))
        self.assertIn('purchase',s.query('downstream','total')['uses'])
        self.assertFalse(s.query('upstream','effect:new_tool')['found'])

    def test_uninstantiated_and_full_search(self):
        s=self.session()
        s.engine.bindings.clear()
        self.assertEqual(s.query('upstream','total')['nodes']['total'],{'instantiated':False})
        self.assertIn('rule:compute_total',s.query('sources','*')['rules'])
        self.assertTrue(s.query('downstream','*')['nodes'])

    def test_rejected_source_or_validation_does_not_publish(self):
        for s in [self.session(reviewer=lambda *a:dict(accepted=False,findings=['wrong citation'])),
                  self.session(validator=lambda *a:dict(accepted=False,findings=[dict(location='effect:purchase',expected='ask',actual='authorize')]))]:
            old=copy.deepcopy(s.engine.spec)
            self.assertFalse(s.submit(proposal(),0)['accepted'])
            self.assertEqual(s.engine.spec,old)
            self.assertEqual(s.revision,0)

    def test_revision_migrates_graph_and_preserves_separate_sources(self):
        s=self.session()
        result=s.submit(proposal(),0)
        self.assertTrue(result['applied'])
        self.assertIn('total',s.engine.reverse_dependencies['fee'])
        self.assertNotIn('cost',s.engine.bindings)
        self.assertEqual(s.links['rule:compute_total'],['cost'])
        with self.assertRaises(ValueError):s.submit(proposal(),0)

    def test_bad_citation_rejected(self):
        s=self.session();p=proposal();p['source_links']['rule:compute_total']=['invented']
        with self.assertRaises(ValueError):s.submit(p,0)

    def test_query_feedback_repair_loop(self):
        s=self.session()
        bad=proposal();bad['edits'][0]['value']={'atom':'fee'}
        script=[dict(queries=[dict(tool='sources',target='*'),dict(tool='upstream',target='approval'),dict(tool='downstream',target='total')]),
                dict(proposal=bad),dict(proposal=proposal())]
        received=[]
        def model(messages): received.append(messages);return script.pop(0)
        result=s.run({'failed_action':'purchase'},model)
        self.assertTrue(result['result']['applied'])
        self.assertIn('counterexample',received[-1][-1]['content'])
        self.assertIn('effect:purchase',received[-1][-1]['content'])

    def test_turn_limit_leaves_state(self):
        s=self.session();old=copy.deepcopy(s.engine.spec)
        result=s.run({},lambda _:dict(queries=[dict(tool='sources',target='*')]),max_turns=1)
        self.assertFalse(result['result']['accepted'])
        self.assertEqual(s.engine.spec,old)

    def test_source_backfill_and_source_revision(self):
        engine,sources,links=fixture()
        result=g.propose_source_links(engine.spec,sources,lambda _:dict(source_links=links,unresolved=[]),
                                      lambda *a:dict(accepted=True))
        self.assertTrue(result['accepted'])
        s=self.session();old=copy.deepcopy(s.engine.spec)
        changed=s.update_source('cost',dict(text='Total is base plus fee.',version=2),expected_revision=0)
        self.assertIn('rule:compute_total',changed['affected_rules'])
        self.assertEqual(s.engine.spec,old)
        with self.assertRaises(ValueError):s.submit(proposal(),0)
        self.assertEqual(s.submit(proposal(),1)['source_versions']['cost'],2)

    def test_new_effect_extension(self):
        engine,sources,links=fixture();spec=copy.deepcopy(engine.spec);spec['effects']={}
        links={r:ids for r,ids in links.items() if r.startswith('rule:')}
        s=g.GuidedRevision(g.AuthorizationClosureEngine(spec),sources,links,
            validator=lambda *a:dict(accepted=True),review_sources=lambda *a:dict(accepted=True))
        p=proposal();p['diagnosis']='extend'
        effect=g.pilot.reference_spec()['effects']['purchase']
        p['edits'].append(dict(op='add',path='/effects/purchase',value=effect))
        p['source_links'].update({r:['contract'] for r in g.entries(g.pilot.reference_spec()) if not r.startswith('rule:')})
        self.assertTrue(s.submit(p,0)['applied'])
        self.assertIn('purchase',s.query('downstream','total')['uses'])

    def test_model_failure_does_not_modify_state(self):
        s=self.session();old=copy.deepcopy(s.engine.spec)
        def fail(_):raise RuntimeError('provider failed')
        result=s.run({},fail)
        self.assertEqual(result['result']['reason'],'model_call_failed')
        self.assertEqual(s.engine.spec,old)


if __name__=='__main__':unittest.main()
