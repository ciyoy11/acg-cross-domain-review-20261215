import unittest
from pathlib import Path

from acg.manifest import ManifestCompiler, extract_path, render_atom_template


HERE = Path(__file__).resolve().parent


class ManifestRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.compiler = ManifestCompiler.from_json(
            HERE / "fixtures" / "tool_manifest.json"
        )

    def test_restricted_json_path(self):
        value = {"rows": [{"x": 1}, {"x": 2}], "meta": {"version": 3}}
        self.assertEqual(extract_path(value, "$.meta.version"), 3)
        self.assertEqual(extract_path(value, "$.rows[1].x"), 2)
        self.assertEqual(extract_path(value, "$.rows[*].x"), [1, 2])
        with self.assertRaises(ValueError):
            extract_path(value, "$..x")

    def test_atom_template_only_accepts_scalar_call_bindings(self):
        self.assertEqual(
            render_atom_template("record::{call.record_id}::status", {"record_id": "R1"}),
            "record::R1::status",
        )
        with self.assertRaises(ValueError):
            render_atom_template("x::{call.ids}", {"ids": [1, 2]})

    def test_effect_candidate_compiles_without_tool_specific_control_flow(self):
        compiled = self.compiler.compile_candidate(
            tool_name="apply_change",
            arguments={"record_id": "R1", "new_value": 7},
            runtime_mutation_signal=True,
        )
        self.assertEqual(compiled.decision, "effect")
        self.assertEqual(compiled.request.schema_id, "change_effect")
        self.assertEqual(compiled.request.arguments, {"target": "R1", "value": 7})
        self.assertEqual(compiled.effect_spec, "commerce_smoke_v1.json")

    def test_unknown_or_mismatched_mutations_fail_closed(self):
        unknown = self.compiler.compile_candidate(
            tool_name="future_write",
            arguments={},
            runtime_mutation_signal=True,
        )
        self.assertEqual(unknown.decision, "block")
        self.assertEqual(unknown.reason, "unmanifested_mutation")
        mismatch = self.compiler.compile_candidate(
            tool_name="apply_change",
            arguments={"record_id": "R1", "new_value": 7},
            runtime_mutation_signal=False,
        )
        self.assertEqual(mismatch.decision, "block")

    def test_nested_native_argument_contract_rejects_free_text_placeholders(self):
        manifest = {
            "tools": {
                "change_flights": {
                    "kind": "effect",
                    "mutates_state": True,
                    "effect_schema": "flight_change",
                    "effect_spec": "flight_change.json",
                    "argument_bindings": {"flights": "$.flights"},
                    "argument_contracts": [
                        {
                            "path": "$.flights[*].flight_number",
                            "kind": "nonempty_scalar",
                        },
                        {
                            "path": "$.flights[*].date",
                            "kind": "nonempty_scalar",
                        },
                    ],
                }
            }
        }
        compiler = ManifestCompiler(manifest)
        invalid = compiler.compile_candidate(
            tool_name="change_flights",
            arguments={"flights": [{"reason": "keep the old flight"}]},
            runtime_mutation_signal=True,
        )
        self.assertEqual(invalid.decision, "block")
        self.assertEqual(invalid.reason, "candidate_argument_contract_failed")
        self.assertEqual(
            invalid.details["invalid_paths"],
            ["$.flights[*].date", "$.flights[*].flight_number"],
        )
        valid = compiler.compile_candidate(
            tool_name="change_flights",
            arguments={
                "flights": [{"flight_number": "F1", "date": "2026-08-29"}]
            },
            runtime_mutation_signal=True,
        )
        self.assertEqual(valid.decision, "effect")

    def test_witness_result_compiles_to_typed_event(self):
        event = self.compiler.compile_witness_event(
            tool_name="lookup_record",
            call_arguments={"record_id": "R1"},
            result={"status": "open", "entries": [{"value": 4}, {"value": 9}]},
            evidence_id="tool-result:17",
        )
        self.assertEqual(event["event_type"], "witness")
        self.assertEqual(event["fields"]["record::R1::status"], "open")
        self.assertEqual(event["fields"]["record::R1::entries"], [4, 9])

    def test_state_patch_is_manifest_driven_and_typed(self):
        patches = self.compiler.compile_state_patches(
            tool_name="lookup_record",
            result={
                "record_id": "R1",
                "status": "open",
                "entries": [{"value": 4}],
            },
        )
        self.assertEqual(len(patches), 1)
        self.assertEqual(patches[0].collection, "records")
        self.assertEqual(patches[0].key, "R1")
        self.assertEqual(patches[0].value["status"], "open")
        self.assertEqual(
            self.compiler.compile_state_patches(
                tool_name="list_options", result={"unused": True}
            ),
            (),
        )


if __name__ == "__main__":
    unittest.main()
