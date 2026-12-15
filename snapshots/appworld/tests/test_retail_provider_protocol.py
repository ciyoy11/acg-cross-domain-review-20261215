from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

from tau2.data_model.message import AssistantMessage, ToolCall


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_tau_retail_provider_protocol", ROOT / "scripts" / "run_tau_retail.py"
)
RUNNER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(RUNNER)


class RetailProviderProtocolTests(unittest.TestCase):
    def test_gemini_tool_thought_signature_is_replayed_unchanged(self):
        message = AssistantMessage(
            role="assistant",
            content=None,
            tool_calls=[ToolCall(id="call-1", name="lookup", arguments={"x": 1})],
            raw_data={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {"name": "lookup", "arguments": '{"x":1}'},
                                    "extra_content": {"google": {"thought_signature": "opaque"}},
                                }
                            ],
                        }
                    }
                ]
            },
        )
        converted = RUNNER.to_litellm_messages_preserving_provider_metadata([message])
        self.assertEqual(
            converted[0]["tool_calls"][0]["extra_content"],
            {"google": {"thought_signature": "opaque"}},
        )


if __name__ == "__main__":
    unittest.main()
