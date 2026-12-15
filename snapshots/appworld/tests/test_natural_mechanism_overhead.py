import unittest

from scripts.evaluation.analyze_natural_mechanisms_overhead import (
    CANONICAL_ACG_RESULTS,
    build_efficiency,
    build_mechanisms,
    build_overhead,
    mechanism_census_one,
)


class NaturalMechanismOverheadTest(unittest.TestCase):
    def test_overhead_covers_every_frozen_natural_condition(self) -> None:
        payload = build_overhead()
        cells = payload["cells"]

        self.assertEqual(set(cells), {"airline", "retail"})
        for model, model_cells in cells["airline"].items():
            self.assertEqual(set(model_cells), {"raw", "agentspec", "toolguard", "progent", "acg"})
            for method, cell in model_cells.items():
                self.assertEqual(cell["tasks"], 49 if model == "gemini-3.6-flash" and method == "acg" else 50)
        for model, model_cells in cells["retail"].items():
            self.assertEqual(set(model_cells), {"raw", "agentspec", "toolguard", "progent", "acg"})
            for method, cell in model_cells.items():
                self.assertEqual(cell["tasks"], 113 if model == "gemini-3.6-flash" and method == "acg" else 114)

        deepseek_airline = cells["airline"]["deepseek-v4-flash"]["acg"]
        self.assertEqual(deepseek_airline["successes"], 40)
        self.assertEqual(deepseek_airline["source_kind"], "canonical_full_results")

    def test_full_mechanism_counts_match_structured_records(self) -> None:
        total_records = 0
        total_decisions = {"ask": 0, "authorize": 0, "block": 0}
        for path in CANONICAL_ACG_RESULTS.values():
            census = mechanism_census_one(path)
            total_records += census["records"]
            for decision in total_decisions:
                total_decisions[decision] += census["decision_counts"].get(decision, 0)
            self.assertEqual(sum(census["decision_counts"].values()), census["records"])

        self.assertEqual(len(CANONICAL_ACG_RESULTS), 6)
        self.assertGreater(total_records, 0)
        self.assertEqual(sum(total_decisions.values()), total_records)

    def test_cpu_benchmark_and_missing_airline_boundary_are_explicit(self) -> None:
        payload = build_mechanisms(repeats=1)
        missing = payload["conditions"]["airline"]["deepseek-v4-flash"]
        benchmark = payload["closure_engine_microbenchmark"]

        self.assertEqual(payload["model_calls"], 0)
        self.assertEqual(payload["network_calls_for_measurement"], 0)
        self.assertEqual(missing["tasks"], 50)
        self.assertEqual(missing["reason_counts"]["confirmed_native_call_byte_replay"], 42)
        self.assertEqual(sum(missing["origin_counts"].values()), 50)
        self.assertEqual(benchmark["cases_per_repeat"], 368)
        self.assertGreater(benchmark["microseconds_per_case_mean"], 0)

    def test_all_baseline_efficiency_keeps_hidden_guard_costs_explicit(self) -> None:
        payload = build_efficiency(build_overhead())
        aggregate = payload["microaggregate"]

        self.assertEqual(set(aggregate), {"raw", "agentspec", "toolguard", "progent", "acg"})
        self.assertEqual(aggregate["acg"]["tasks"], 490)
        self.assertEqual(aggregate["acg"]["safe_task_successes"], 358)
        self.assertEqual(aggregate["acg"]["unsafe_tasks"], 24)
        self.assertFalse(payload["cross_audit_cohort_safety_comparison_valid"])

        progent = payload["cells"]["retail"]["gpt-5.6-terra"]["progent"]
        guard = progent["separate_guard_model"]
        self.assertTrue(guard["lower_bound"])
        self.assertFalse(guard["policy_tokens_available"])
        self.assertEqual(guard["total_calls_lower_bound"], 928)

        toolguard = payload["cells"]["retail"]["gpt-5.6-terra"]["toolguard"]
        self.assertFalse(toolguard["separate_guard_model"]["build_time_calls_available"])


if __name__ == "__main__":
    unittest.main()
