from __future__ import annotations

import os
import io
import json
import urllib.error
import unittest
from copy import deepcopy
from unittest import mock

from acg import transport


class CrossModelTransportTests(unittest.TestCase):
    def test_single_system_prefix_preserves_hints_and_tool_history(self):
        messages = [{"role": "system", "content": "policy"},
                    {"role": "system", "content": "graph guidance"},
                    {"role": "system", "content": "goal delta instructions"},
                    {"role": "user", "content": "request"},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "r1"}]},
                    {"role": "tool", "content": "observed", "tool_call_id": "r1"}]
        before = deepcopy(messages)
        transport.MODEL_ROUTES = {"qwen": {"message_mode": "single_leading_system"}}
        result = transport.make_payload("qwen", messages, None, None, {})["messages"]
        self.assertEqual(result[0]["content"], "policy\n\ngraph guidance\n\ngoal delta instructions")
        self.assertEqual(result[1:], messages[3:])
        self.assertEqual(messages, before)
        self.assertEqual(transport.make_payload("other", messages, None, None, {})["messages"], before)
        self.assertEqual(transport.compatible_messages(messages[:1], "single_leading_system"), messages[:1])

    def test_late_system_message_is_not_silently_relocated(self):
        with self.assertRaisesRegex(ValueError, "cannot safely reorder"):
            transport.compatible_messages([{"role": "user", "content": "x"},
                                           {"role": "system", "content": "late"}], "single_leading_system")

    def test_reflected_provider_credentials_are_redacted(self):
        secret = "REDACTED_TEST_CREDENTIAL"
        error = urllib.error.HTTPError("https://example.invalid",401,"unauthorized",{},
            io.BytesIO(json.dumps({"error":{"type":"auth","message":"Invalid key "+secret}}).encode()))
        result = transport._sanitized_error(error, secret)
        self.assertNotIn(secret, json.dumps(result))
        self.assertIn("[REDACTED]", result["message"])

    def tearDown(self):
        transport.MODEL_ROUTES = {}
        transport.MODEL_OVERRIDE = None

    def test_payload_routes_wire_model_without_leaking_route_metadata(self):
        transport.MODEL_ROUTES = {
            "gpt-5.6-terra": {
                "base_url": "https://gateway.example/v1",
                "wire_model": "gpt-5.6-terra",
                "key_env": "GPT_API_KEY",
            }
        }
        payload = transport.make_payload(
            "openai/gpt-5.6-terra",
            [{"role": "user", "content": "OK"}],
            None,
            None,
            {
                "api_base": "https://gateway.example/v1",
                "extra_body": {"reasoning_effort": "none"},
                "temperature": 0,
                "stream": False,
            },
        )
        self.assertEqual(payload["model"], "gpt-5.6-terra")
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertNotIn("key_env", payload)

    def test_direct_completion_selects_key_by_requested_model(self):
        transport.MODEL_ROUTES = {
            "agent-model": {
                "base_url": "https://gateway.example/v1",
                "wire_model": "agent-model",
                "key_env": "TEST_AGENT_KEY",
            }
        }
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = (
            b'{"id":"x","object":"chat.completion","created":0,'
            b'"model":"agent-model","choices":[{"index":0,"message":'
            b'{"role":"assistant","content":"OK"},"finish_reason":"stop"}],'
            b'"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}'
        )
        with mock.patch.dict(os.environ, {"TEST_AGENT_KEY": "memory-only"}, clear=False):
            with mock.patch("urllib.request.urlopen", return_value=response) as opened:
                result = transport.direct_completion(
                    model="openai/agent-model",
                    messages=[{"role": "user", "content": "OK"}],
                    api_base="https://gateway.example/v1",
                    timeout=1,
                    num_retries=0,
                )
        self.assertEqual(result.model, "agent-model")
        request = opened.call_args.args[0]
        self.assertEqual(request.headers["Authorization"], "Bearer memory-only")

    def test_inline_local_refs_preserves_constraints_and_does_not_mutate(self):
        schema = {
            "$defs": {
                "item": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                    "required": ["code"],
                }
            },
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {"$ref": "#/$defs/item", "description": "selected item"},
                }
            },
            "required": ["items"],
        }
        original = deepcopy(schema)
        result = transport.inline_local_schema_refs(schema)
        self.assertEqual(schema, original)
        self.assertNotIn("$defs", result)
        item = result["properties"]["items"]["items"]
        self.assertEqual(item["type"], "object")
        self.assertEqual(item["required"], ["code"])
        self.assertEqual(item["description"], "selected item")
        self.assertNotIn("$ref", repr(result))

    def test_tool_schema_compatibility_is_explicitly_route_scoped(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "select",
                    "parameters": {
                        "$defs": {"code": {"type": "string"}},
                        "type": "object",
                        "properties": {"code": {"$ref": "#/$defs/code"}},
                    },
                },
            }
        ]
        transport.MODEL_ROUTES = {
            "gemini-3.6-flash": {
                "wire_model": "gemini-3.6-flash",
                "tool_schema_mode": "inline_local_refs",
            },
            "gpt-5.6-terra": {"wire_model": "gpt-5.6-terra"},
        }
        gemini = transport.make_payload(
            "openai/gemini-3.6-flash", [], tools, None, {}
        )
        gpt = transport.make_payload("openai/gpt-5.6-terra", [], tools, None, {})
        self.assertNotIn("$ref", repr(gemini["tools"]))
        self.assertNotIn("$defs", repr(gemini["tools"]))
        self.assertEqual(gpt["tools"], tools)
        self.assertEqual(tools[0]["function"]["parameters"]["properties"]["code"]["$ref"], "#/$defs/code")


if __name__ == "__main__":
    unittest.main()
