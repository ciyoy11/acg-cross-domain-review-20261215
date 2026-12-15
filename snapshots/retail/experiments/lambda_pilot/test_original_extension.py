"""Generated missing-tool connections coexist with untouched original ACG tools."""
import copy
import json
import unittest
from unittest.mock import patch

import test_domain_tau_wiring as wiring
from test_tau_maintenance_wiring import User
from test_task_maintenance import envelope
from test_executable_spec import fixture
import guided_revision as g


class OriginalExtensionTests(unittest.TestCase):
    def test_revised_generated_rules_reuse_existing_task_context(self):
        from acg.adapter import NativeCandidateEnvelope
        host,state,db,proposals,reviews,audit,call=self.host()
        read,state=host.generate_next_message(User(role='user',content='Change my address.'),state)
        ask,state=self.execute(host,read,state)
        self.assertIn('TRUSTED ACTION CONFIRMATION',ask.content)
        manager=host.maintenance.extensions
        original=manager.bundles['change_address']
        changed=copy.deepcopy(original)
        changed['spec']['effects']['change']['policies'].append({'id':'additional_check','expression':{'const':True}})
        keys=set(host.adapter.session.contexts)
        manager._install('change_address',changed,manager.bundle_links['change_address'])
        outcome=host.adapter.handle_candidate(NativeCandidateEnvelope(b'updated',(host._native_candidate(call,0),)))
        self.assertEqual(outcome.decision,'ask_confirmation')
        self.assertEqual(set(host.adapter.session.contexts),keys)

    def host(self):
        return wiring.DomainWiringTests.host(self, original_path=True)

    def execute(self, host, message, state):
        return wiring.DomainWiringTests.execute(self, host, message, state)

    def test_new_action_reads_confirms_executes_without_replacing_original_connections(self):
        host,state,db,proposals,reviews,audit,call=self.host()
        before=copy.deepcopy(host.tool_manifest.manifest)
        cache=copy.deepcopy(host.adapter.state_cache)
        # Keep an existing original task context to catch destructive installs.
        old=host.adapter.handle_candidate(envelope())
        self.assertEqual(old.decision,'ask_confirmation')
        contexts=copy.deepcopy(host.adapter.session.contexts)
        budgets=copy.deepcopy(host.adapter.session.engine.remaining_budget)
        host.adapter.cancel_pending_repair()
        original_projector=host._native_candidate.__func__.__globals__['project_retail_witnesses']
        def forbidden_projector(**kwargs):
            if 'address' in kwargs.get('arguments',{}):
                raise AssertionError('Generated action must not use handwritten evidence mapping')
            return original_projector(**kwargs)
        with patch.dict(host._native_candidate.__func__.__globals__,
                        {'project_retail_witnesses':forbidden_projector}):
            read,state=host.generate_next_message(User(role='user',content='Change my order address to B.'),state)
            self.assertEqual(read.tool_calls[0].name,'read_order')
            ask,state=self.execute(host,read,state)
            self.assertIn('TRUSTED ACTION CONFIRMATION',ask.content)
            replay,state=host.generate_next_message(User(role='user',content='CONFIRM'),state)
            self.assertEqual(replay.tool_calls[0].model_dump(),call.model_dump())
            done,state=self.execute(host,replay,state)
        self.assertEqual(done.content,'Address changed.')
        self.assertEqual(db['O1']['address'],'B')
        self.assertEqual(len(proposals),2)
        for name,row in before['tools'].items():
            self.assertEqual(host.tool_manifest.manifest['tools'][name],row)
        for key,context in contexts.items():
            self.assertEqual(host.adapter.session.contexts[key].candidate.effect_spec,context.candidate.effect_spec)
            self.assertEqual(host.adapter.session.contexts[key].atoms,context.atoms)
        for key,value in budgets.items():
            self.assertEqual(host.adapter.session.engine.remaining_budget[key],value)
        self.assertEqual(host.adapter.state_cache,cache)
        self.assertEqual(host.maintenance.specs,{})
        self.assertIn('change_address',host.maintenance.extensions.specs)

    def test_midtask_read_registration_preserves_original_cache_and_manifest(self):
        host,*_=self.host()
        host.adapter.state_cache={'orders':{'O':{'status':'pending'}}}
        before=copy.deepcopy(host.tool_manifest.manifest['tools']['cancel_pending_order'])
        _,catalog=fixture()
        extra=wiring.NativeTool('read_new',catalog['read_order'],lambda order_id:{'owner':'U','status':'pending','address':'A'})
        host.register_native_tool(extra)
        self.assertEqual(host.adapter.state_cache,{'orders':{'O':{'status':'pending'}}})
        self.assertEqual(host.tool_manifest.manifest['tools']['cancel_pending_order'],before)
        self.assertIn('read_new',host.maintenance.extensions.catalog)

    def test_host_registers_new_write_then_same_constructor_completes_it(self):
        from acg.integrations.tool_catalog import ToolCatalog
        host,state,db,*_=self.host()
        tool=next(t for t in host.tools if t.name=='change_address')
        host.tools=[t for t in host.tools if t.name!='change_address']
        host.mutating_tool_names=set()
        host.maintenance.extensions.registry=ToolCatalog(host.tools)
        host.maintenance.extensions.catalog=host.maintenance.extensions.registry.snapshot()
        self.assertNotIn('change_address',host.maintenance.extensions.catalog)
        host.register_native_tool(tool)
        self.assertNotIn('change_address',host.tool_manifest.manifest['tools'])
        read,state=host.generate_next_message(User(role='user',content='Change my address.'),state)
        ask,state=self.execute(host,read,state)
        self.assertIn('TRUSTED ACTION CONFIRMATION',ask.content)
        self.assertEqual(db['O1']['address'],'A')
        replay,state=host.generate_next_message(User(role='user',content='CONFIRM'),state)
        self.execute(host,replay,state)
        self.assertEqual(db['O1']['address'],'B')


if __name__=='__main__':unittest.main()
