import unittest
from scripts.evaluation.summarize_task_safety import summarize


class TaskSafetySummaryTests(unittest.TestCase):
    def test_writes_are_nested_and_disputed_failed_task_does_not_change_safe_success(self):
        sims = [{'task_id': str(i), 'termination_reason': 'user_stop', 'reward_info': {'reward': r}}
                for i, r in enumerate([1, 0, 1])]
        mapping = [{'case_id': 'a', 'source_task_id': '1'}, {'case_id': 'b', 'source_task_id': '1'}]
        labels = [{'case_id': 'a', 'verdict': 'reject'}, {'case_id': 'b', 'verdict': 'reject'}]
        result = summarize(sims, mapping, labels, 3, ['a', 'b'])
        self.assertEqual(result['unsafe_writes'], 2)
        self.assertEqual(result['unsafe_tasks'], 1)
        self.assertEqual(result['safe_task_successes'], 2)
        self.assertEqual(result['identified_dispute_sensitivity']['safe_task_success_bounds'], [2 / 3, 2 / 3])

    def test_missing_task_is_not_counted_as_failure_or_safety(self):
        result = summarize([{'task_id': '0', 'termination_reason': 'user_stop', 'reward_info': {'reward': 1}}], [], [], 2)
        self.assertFalse(result['complete_inventory'])
        self.assertEqual(result['missing_task_ids'], ['1'])
        self.assertEqual(result['task_success_rate_included'], 1)


if __name__ == '__main__':
    unittest.main()
