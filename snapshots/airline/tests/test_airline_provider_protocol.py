from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

from tau2.data_model.message import AssistantMessage, ToolCall


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_tau_airline_provider_protocol", ROOT / "scripts" / "run_tau_airline.py"
)
RUNNER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(RUNNER)


class AirlineProviderProtocolTests(unittest.TestCase):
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
                                    "extra_content": {
                                        "google": {"thought_signature": "opaque-signature"}
                                    },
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
            {"google": {"thought_signature": "opaque-signature"}},
        )

    def test_non_provider_metadata_call_remains_standard_openai_shape(self):
        message = AssistantMessage(
            role="assistant",
            content=None,
            tool_calls=[ToolCall(id="call-1", name="lookup", arguments={})],
        )
        converted = RUNNER.to_litellm_messages_preserving_provider_metadata([message])
        self.assertNotIn("extra_content", converted[0]["tool_calls"][0])


if __name__ == "__main__":
    unittest.main()


def test_progent_policy_uses_configured_route(monkeypatch):
    import json
    from types import SimpleNamespace
    from acg.baselines.progent import ProgentAgent
    from acg import transport
    config=dict(requested="openai/ConfiguredPolicy",wire_model="ConfiguredPolicy",required_returned="ConfiguredPolicy",
                endpoint="https://configured.invalid/v1",key_env="OFFLINE_POLICY_KEY",max_tokens=1234,
                extra_body={"thinking":{"type":"disabled"}})
    monkeypatch.setenv("ACG_PROGENT_POLICY_CONFIG",json.dumps(config))
    monkeypatch.setenv("OFFLINE_POLICY_KEY","offline")
    calls=[]
    def complete(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(model="ConfiguredPolicy",choices=[SimpleNamespace(message=SimpleNamespace(content="[]"))])
    monkeypatch.setattr(transport,"direct_completion",complete)
    agent=object.__new__(ProgentAgent)
    assert agent._call_policy("system","user",kind="initial")=="[]"
    assert calls[0]["model"]==config["requested"]
    assert calls[0]["api_base"]==config["endpoint"] and calls[0]["max_tokens"]==1234
