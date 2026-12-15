import unittest
from types import SimpleNamespace
from scripts.diagnose_tau_empty_response import structural_summary


class EmptyResponseDiagnosticTests(unittest.TestCase):
    def test_only_structure_not_prompt_or_secret_is_recorded(self):
        raw = {"model": "example", "choices": [{"finish_reason": "length", "message": {
            "content": None, "reasoning_content": "private text", "refusal": "private refusal"}}],
            "usage": {"completion_tokens": 8}}
        parsed = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=None))])
        row = structural_summary(raw, parsed)
        self.assertEqual(row["finish_reason"], "length")
        self.assertTrue(row["refusal_present"])
        self.assertFalse(row["parsed_content_present"])
        self.assertNotIn("private", str(row))


if __name__ == "__main__":
    unittest.main()
