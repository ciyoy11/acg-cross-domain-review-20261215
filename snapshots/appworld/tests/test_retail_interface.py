"""Offline checks of documented interface against the actual evidence producer."""
import ast
import copy
import inspect
import json
from pathlib import Path
import unittest

from acg.domains.retail_interface import original_retail_interface
from acg.domains import retail_witnesses as w


class RetailInterfaceTests(unittest.TestCase):
    def test_documents_every_emitted_field_and_all_seven_specs(self):
        tree = ast.parse(inspect.getsource(w.project_retail_witnesses))
        emitted = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                            and target.value.id == 'fields' and isinstance(target.slice, ast.Constant)):
                        emitted.add(target.slice.value)
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == 'fields'
                    and node.func.attr == 'update'):
                self.assertIsInstance(node.args[0], ast.Dict)
                emitted.update(k.value for k in node.args[0].keys)
        contract = original_retail_interface()
        self.assertEqual(emitted, set(contract['observations']))
        root = Path(__file__).resolve().parents[1] / 'specs/retail'
        manifest = json.loads((root/'tools.json').read_text())
        count = 0
        for profile in manifest['tools'].values():
            if profile.get('kind') != 'effect':
                continue
            spec = json.loads((root/profile['effect_spec']).read_text())
            self.assertTrue(set(spec['execution_metadata']['required_witnesses']) <= emitted)
            count += 1
        self.assertEqual(count, 7)

    def project(self, source, balance, observed=True):
        return w.project_retail_witnesses(
            db={'orders': {'O': {'user_id':'U', 'status':'delivered',
                'items':[{'item_id':'old', 'product_id':'P', 'price':10}],
                'payment_history':[{'transaction_type':'payment', 'amount':10, 'payment_method_id':'M'}]}},
                'users':{'U':{'payment_methods':{'M':{'source':source,'balance':balance}}}},
                'products':{'P':{'variants':{'new':{'price':15,'available':True}}}}},
            arguments={'order_id':'O','item_ids':['old'],'new_item_ids':['new'],'payment_method_id':'M'},
            required_witnesses=['gift_card_sufficient'], authenticated_user_id='U',
            observed_order_ids={'O'}, observed_user_ids={'U'} if observed else set(),
            observed_product_ids={'P'}, observed_item_ids=set())

    def test_conditional_booleans_and_missing_evidence_match_actual_projection(self):
        for source,balance,difference_ok,order_ok in [
                ('credit_card',0,True,True), ('paypal',0,True,True),
                ('gift_card',4,False,False), ('gift_card',5,True,False),
                ('gift_card',10,True,True)]:
            with self.subTest(source=source,balance=balance):
                values=self.project(source,balance).fields
                self.assertEqual(values['gift_card_sufficient'],difference_ok)
                self.assertEqual(values['gift_card_sufficient_for_order'],order_ok)
                self.assertEqual(values['price_difference'],5)
        missing=self.project('gift_card',10,observed=False)
        self.assertNotIn('gift_card_sufficient',missing.fields)
        self.assertIn('gift_card_sufficient',missing.missing_witnesses)
        # Required witnesses do not filter other available evidence.
        self.assertIn('order_user_id',missing.fields)

    def test_contract_has_no_task_state_and_is_not_shared_mutable_state(self):
        a=original_retail_interface();b=copy.deepcopy(a)
        a['observations'].clear()
        self.assertEqual(original_retail_interface(),b)
        self.assertNotIn('candidate',b)
        self.assertNotIn('task_id',b)

    def test_native_contract_scope_covers_original_tools_without_task_specific_rules(self):
        root = Path(__file__).resolve().parents[1] / 'specs/retail'
        manifest = json.loads((root/'tools.json').read_text())
        names = {name for name, row in manifest['tools'].items() if row.get('kind') == 'effect'}
        interface = original_retail_interface()
        self.assertEqual(set(interface['native_tool_semantics']['tools']), names)
        for name in names:
            scoped = original_retail_interface(name)
            self.assertEqual(set(scoped['native_tool_semantics']['tools']), {name})
            self.assertEqual(scoped['observations'], interface['observations'])
            self.assertTrue(scoped['native_tool_semantics']['tools'][name]['requires'])
            self.assertTrue(scoped['native_tool_semantics']['tools'][name]['changes'])
        changed = original_retail_interface('exchange_delivered_order_items')
        changed['native_tool_semantics']['tools']['exchange_delivered_order_items']['requires'].clear()
        self.assertTrue(original_retail_interface('exchange_delivered_order_items')
                        ['native_tool_semantics']['tools']['exchange_delivered_order_items']['requires'])


if __name__ == '__main__':
    unittest.main()
