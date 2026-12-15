import unittest

from scripts.evaluation.audit_session_trajectories import audit_task
from scripts.merge_tau_recoveries import is_valid


class SessionCensusTests(unittest.TestCase):
    def test_recovery_never_accepts_timeouts_but_retains_valid_zero_rewards(self):
        sim = {"messages": [{"role": "assistant", "content": "done"}], "reward_info": {"reward": 0}}
        for reason in ("infrastructure_error", "unexpected_error", "timeout"):
            self.assertFalse(is_valid({**sim, "termination_reason": reason}))
        for reason in ("user_stop", "agent_stop", "max_steps"):
            self.assertTrue(is_valid({**sim, "termination_reason": reason}))

    def test_duplicate_mediator_provider_response_is_counted_once(self):
        raw = {"id": "one", "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
        sim = {"task_id": "0", "messages": [{"raw_data": raw}, {"raw_data": {"provider_response": raw}}],
               "reward_info": {"reward": 0}, "termination_reason": "user_stop"}
        row = audit_task(sim, [], "no_audit_file")
        self.assertEqual(row["unique_provider_responses"], 1)
        self.assertEqual(row["usage"], {"prompt_tokens": 10, "completion_tokens": 2})
        self.assertEqual(row["audit_origin"], "no_audit_file")
        self.assertEqual(row["proof_count"], 0)

    def test_cpu_proof_structure_remains_separate_from_online_outcome(self):
        sim = {"task_id": "2", "messages": [], "reward_info": {"reward": 1}, "termination_reason": "user_stop"}
        events = [{"reason": "confirmed_native_call_byte_replay", "proof": {
            "proof_nodes": {"child": {"parents": ["root"]}}, "consumption": {"uses": 1}}}]
        row = audit_task(sim, events, "cpu_frozen_trajectory_replay")
        self.assertEqual(row["audit_origin"], "cpu_frozen_trajectory_replay")
        self.assertEqual(row["proofs_with_dependency_edges"], 1)
        self.assertEqual(row["proofs_with_consumption"], 1)


if __name__ == "__main__":
    unittest.main()
