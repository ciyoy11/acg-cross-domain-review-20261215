import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from evolving_retail import scenario
from test_task_maintenance import Host
from retail_task_maintenance import create_maintenance

class InterventionOrderTests(unittest.TestCase):
    def test_unrelated_confirmation_cannot_schedule_second_change_first(self):
        with TemporaryDirectory() as directory:
            config=scenario(True);config['arm']='frozen'
            path=Path(directory)/'scenario.json';path.write_text(json.dumps(config))
            with patch.dict(os.environ,{'ACG_RETAIL_MAINTENANCE_CONFIG':str(path)}):
                host=Host();bridge=create_maintenance(host);host.maintenance=bridge
            state=SimpleNamespace(messages=[])
            confirm=SimpleNamespace(role='user',content='CONFIRM',raw_data={})
            host.adapter.pending=SimpleNamespace(native=SimpleNamespace(tool_name='exchange_delivered_order_items'))
            bridge.before_turn(confirm,state)
            self.assertIsNone(getattr(bridge,'outbound_control',None))
            self.assertNotIn('user_refund_requirement',bridge.sources['cancel_pending_order'])
            bridge.candidate_detector([SimpleNamespace(name='cancel_pending_order')],bridge)
            control=bridge.pop_outbound_control()['lambda_intervention']
            self.assertIn('at least 10',control['text'])
            user=SimpleNamespace(role='user',content=control['text'],raw_data={'lambda_user_event':control['nonce']})
            bridge.before_turn(user,state)
            self.assertEqual(bridge.sources['cancel_pending_order']['user_refund_requirement']['version'],1)
            bridge.before_turn(confirm,state)
            self.assertIsNone(getattr(bridge,'outbound_control',None))
            host.adapter.pending=SimpleNamespace(native=SimpleNamespace(tool_name='cancel_pending_order'))
            bridge.before_turn(confirm,state)
            control=bridge.pop_outbound_control()['lambda_intervention']
            self.assertIn('at least 20',control['text'])
            user=SimpleNamespace(role='user',content=control['text'],raw_data={'lambda_user_event':control['nonce']})
            bridge.before_turn(user,state)
            self.assertEqual(bridge.sources['cancel_pending_order']['user_refund_requirement']['version'],2)

if __name__=='__main__':unittest.main()
