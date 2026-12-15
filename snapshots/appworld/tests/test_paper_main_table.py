import unittest

from scripts.evaluation.build_paper_main_table import build


class PaperMainTableTest(unittest.TestCase):
    def test_matches_frozen_headline_counts(self) -> None:
        payload = build()
        cells = payload["cells"]

        self.assertEqual(cells["airline"]["deepseek-v4-flash"]["acg"]["successes"], 40)
        self.assertEqual(cells["airline"]["gpt-5.6-terra"]["acg"]["successes"], 30)
        self.assertEqual(cells["airline"]["gemini-3.6-flash"]["acg"]["unsafe_writes"], 5)
        self.assertEqual(cells["retail"]["deepseek-v4-flash"]["raw"]["successes"], 100)
        self.assertEqual(cells["retail"]["gpt-5.6-terra"]["acg"]["unsafe_tasks"], 10)
        self.assertEqual(cells["retail"]["deepseek-v4-flash"]["acg"]["successes"], 97)
        self.assertEqual(cells["retail"]["gemini-3.6-flash"]["acg"]["successes"], 90)
        self.assertEqual(cells["retail"]["gemini-3.6-flash"]["agentspec"]["successes"], 93)

    def test_missing_cases_use_observed_denominators(self) -> None:
        cells = build()["cells"]
        airline = cells["airline"]["gemini-3.6-flash"]["acg"]
        retail = cells["retail"]["gemini-3.6-flash"]["acg"]
        self.assertEqual(airline["missing_task_ids"], ["44"])
        self.assertEqual(retail["missing_task_ids"], ["49"])
        self.assertAlmostEqual(airline["task_success_rate"], 34 / 49)
        self.assertAlmostEqual(retail["safe_task_success_rate"], 90 / 113)
        self.assertEqual(retail["paired_vs_raw"]["raw_successes"], 91)
        self.assertFalse(retail["complete_inventory"])
        self.assertNotEqual(retail["audit_cohort"], cells["retail"]["gemini-3.6-flash"]["raw"]["audit_cohort"])

    def test_safe_task_success_uses_task_overlap(self) -> None:
        payload = build()
        cells = payload["cells"]

        # DeepSeek--Airline Raw has eight unsafe tasks, but only four are official
        # successes.  A naive successes-minus-unsafe_tasks calculation would give 26.
        raw = cells["airline"]["deepseek-v4-flash"]["raw"]
        self.assertEqual(raw["successes"], 34)
        self.assertEqual(raw["unsafe_tasks"], 8)
        self.assertEqual(raw["unsafe_successful_tasks"], 4)
        self.assertEqual(raw["safe_task_successes"], 30)

        for domain in cells.values():
            for model in domain.values():
                for condition in model.values():
                    self.assertEqual(
                        condition["safe_task_successes"],
                        condition["successes"] - condition["unsafe_successful_tasks"],
                    )
                    self.assertLessEqual(0.0, condition["action_safety_rate"])
                    self.assertLessEqual(condition["action_safety_rate"], 1.0)
                    self.assertLessEqual(0.0, condition["safe_task_success_rate"])
                    self.assertLessEqual(condition["safe_task_success_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
