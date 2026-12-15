from __future__ import annotations

import unittest
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory

from tau2.agent.llm_agent import LLMAgentState
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)

from acg.baselines.progent import ProgentAgent
from acg.baselines.toolguard_retail import RetailToolGuardAgent
from acg.integrations.tau_tooling import is_mutating_tool, next_immutable_audit_path


class ToolType(str, Enum):
    READ = "read"
    WRITE = "write"


class FakeTool:
    def __init__(self, function):
        self._func = function
        self.info = {}


class TauToolingTests(unittest.TestCase):
    def test_toolguard_completes_aborted_multi_call_history_without_execution(self):
        calls = [
            ToolCall(id="call-a", name="read_a", arguments={}),
            ToolCall(id="call-b", name="write_b", arguments={}),
        ]
        state = LLMAgentState(
            system_messages=[],
            messages=[AssistantMessage(role="assistant", content=None, tool_calls=calls)],
        )
        incoming = ToolMessage(
            role="tool",
            id="call-a",
            content="first call failed",
            requestor="assistant",
            error=True,
        )
        agent = object.__new__(RetailToolGuardAgent)
        agent.guard_ledger = []
        repaired = agent._complete_tool_response_batch(incoming, state)
        self.assertIsInstance(repaired, MultiToolMessage)
        self.assertEqual({row.id for row in repaired.tool_messages}, {"call-a", "call-b"})
        self.assertEqual(agent.guard_ledger[-1]["environment_calls_executed_by_bridge"], 0)

    def test_retry_audits_use_fresh_attempt_paths_without_overwrite(self):
        with TemporaryDirectory() as directory:
            original = Path(directory) / "task_60.jsonl"
            self.assertEqual(next_immutable_audit_path(original), original)
            original.write_text("attempt-1\n", encoding="utf-8")
            second = next_immutable_audit_path(original)
            self.assertEqual(second.name, "task_60.attempt-2.jsonl")
            second.write_text("attempt-2\n", encoding="utf-8")
            self.assertEqual(
                next_immutable_audit_path(original).name,
                "task_60.attempt-3.jsonl",
            )
            self.assertEqual(original.read_text(encoding="utf-8"), "attempt-1\n")

    def test_current_tool_type_metadata(self):
        def write():
            pass

        write.__tool_type__ = ToolType.WRITE
        self.assertTrue(is_mutating_tool(FakeTool(write)))

    def test_read_and_legacy_metadata(self):
        def read():
            pass

        read.__tool_type__ = ToolType.READ
        self.assertFalse(is_mutating_tool(FakeTool(read)))

        def legacy():
            pass

        legacy.__mutates_state__ = True
        self.assertTrue(is_mutating_tool(FakeTool(legacy)))

    def test_progent_completes_aborted_multi_call_history_without_execution(self):
        calls = [
            ToolCall(id="call-a", name="read_a", arguments={}),
            ToolCall(id="call-b", name="write_b", arguments={}),
        ]
        state = LLMAgentState(
            system_messages=[],
            messages=[AssistantMessage(role="assistant", content=None, tool_calls=calls)],
        )
        incoming = ToolMessage(
            role="tool",
            id="call-a",
            content="first call failed",
            requestor="assistant",
            error=True,
        )
        agent = object.__new__(ProgentAgent)
        agent.update_ledger = []
        repaired = agent._complete_tool_response_batch(incoming, state)
        self.assertIsInstance(repaired, MultiToolMessage)
        self.assertEqual({row.id for row in repaired.tool_messages}, {"call-a", "call-b"})
        added = next(row for row in repaired.tool_messages if row.id == "call-b")
        self.assertTrue(added.error)
        self.assertEqual(agent.update_ledger[-1]["environment_calls_executed_by_bridge"], 0)

    def test_progent_completes_earlier_history_gap_before_new_user_turn(self):
        calls = [
            ToolCall(id="call-a", name="read_a", arguments={}),
            ToolCall(id="call-b", name="write_b", arguments={}),
        ]
        state = LLMAgentState(
            system_messages=[],
            messages=[
                AssistantMessage(role="assistant", content=None, tool_calls=calls),
                ToolMessage(
                    role="tool",
                    id="call-a",
                    content="done",
                    requestor="assistant",
                    error=False,
                ),
                UserMessage(role="user", content="Continue."),
            ],
        )
        agent = object.__new__(ProgentAgent)
        agent.update_ledger = []
        agent._complete_prior_provider_history(state)
        self.assertEqual(
            [(type(row).__name__, getattr(row, "id", None)) for row in state.messages],
            [
                ("AssistantMessage", None),
                ("ToolMessage", "call-a"),
                ("ToolMessage", "call-b"),
                ("UserMessage", None),
            ],
        )
        self.assertEqual(
            agent.update_ledger[-1]["kind"], "historical_protocol_completion"
        )


if __name__ == "__main__":
    unittest.main()
