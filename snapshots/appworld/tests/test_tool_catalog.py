import copy
import importlib.util
import unittest
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, create_model

from acg.integrations.tool_catalog import ToolCatalog, build_tool_catalog, describe_tool


class HostTool:
    def __init__(self, function, *, parameters=None, returns=None):
        self.name = function.__name__
        self._func = function
        self.returns = returns
        self.info = {}
        self.openai_schema = {"type": "function", "function": {
            "name": self.name, "description": "Host description, including limitations.",
            "parameters": parameters or {"type": "object", "properties": {}}}}

    def __call__(self, **kwargs):
        return self._func(**kwargs)


class CatalogTests(unittest.TestCase):
    def test_preserves_schema_and_does_not_call_tool(self):
        def operation(order_id: str) -> str:
            raise AssertionError("Catalog export must not execute a tool")
        operation.__tool_type__ = "write"
        parameters = {"type": "object", "properties": {
            "order_id": {"type": "string", "description": "Exact resource identifier."}},
            "required": ["order_id"], "additionalProperties": False}
        tool = HostTool(operation, parameters=parameters)
        result = build_tool_catalog([tool])["operation"]
        self.assertEqual(result["parameters"], parameters)
        self.assertEqual(result["description"], tool.openai_schema["function"]["description"])
        self.assertTrue(result["mutates_state"])
        self.assertEqual(result["returns"], {"type": "string"})

    def test_authentication_tool_remains_read_by_declared_metadata(self):
        def authenticate() -> str:
            return "user"
        authenticate.__tool_type__ = "read"
        self.assertFalse(describe_tool(HostTool(authenticate))["mutates_state"])

    def test_legacy_write_and_info_fallback(self):
        def operation():
            pass
        tool = HostTool(operation)
        tool.info["mutates_state"] = True
        self.assertTrue(describe_tool(tool)["mutates_state"])
        operation.__mutates_state__ = False
        self.assertFalse(describe_tool(tool)["mutates_state"])

    def test_tau_return_wrapper_is_unwrapped_with_references_preserved(self):
        class Receipt(BaseModel):
            identifier: str
        def operation():
            pass
        wrapped = create_model("returns", returns=(Receipt, Field(..., description="Native receipt.")))
        result = describe_tool(HostTool(operation, returns=wrapped))["returns"]
        self.assertEqual(result["$ref"], "#/$defs/Receipt")
        self.assertEqual(result["description"], "Native receipt.")
        self.assertIn("Receipt", result["$defs"])
        self.assertNotIn("properties", result)

    def test_unavailable_return_schema_is_omitted(self):
        def operation():
            pass
        self.assertNotIn("returns", describe_tool(HostTool(operation)))
        wrapped = create_model("returns", returns=(Any, ...))
        self.assertNotIn("returns", describe_tool(HostTool(operation, returns=wrapped)))

    def test_explicit_return_type_and_unresolved_annotation(self):
        def operation():
            pass
        tool = HostTool(operation)
        tool.return_type = list[int]
        self.assertEqual(describe_tool(tool)["returns"], {"type": "array", "items": {"type": "integer"}})
        del tool.return_type
        operation.__annotations__["return"] = "UnknownUnavailableType"
        self.assertNotIn("returns", describe_tool(tool))

    def test_model_data_cannot_register_tools(self):
        def operation():
            pass
        tool = HostTool(operation)
        catalog = ToolCatalog([tool])
        before = catalog.snapshot()
        with self.assertRaises(TypeError):
            catalog.register(copy.deepcopy(tool.openai_schema))
        with self.assertRaises(TypeError):
            catalog.register({"name": "invented", "description": "I exist"})
        self.assertEqual(catalog.snapshot(), before)
        self.assertIs(catalog.get_tool("operation"), tool)

    def test_host_update_is_atomic_and_export_is_detached(self):
        def operation():
            pass
        first, second = HostTool(operation), HostTool(operation)
        second.openai_schema["function"]["description"] = "Updated host description"
        catalog = ToolCatalog([first])
        exported = catalog.snapshot()
        exported["operation"]["parameters"]["injected"] = True
        self.assertNotIn("injected", catalog.snapshot()["operation"]["parameters"])
        catalog.register(second)
        self.assertIs(catalog.get_tool("operation"), second)
        self.assertEqual(catalog.snapshot()["operation"]["description"], "Updated host description")
        bad = HostTool(operation)
        bad.openai_schema["function"]["name"] = "different_name"
        with self.assertRaises(ValueError):
            catalog.register(bad)
        self.assertIs(catalog.get_tool("operation"), second)

    def test_actual_public_tau_tool_when_dependencies_available(self):
        source = Path(__file__).resolve().parents[1] / "repos/public-download/tau2-bench-main/src/tau2/environment/tool.py"
        if not source.is_file():
            self.skipTest("Public Tau Tool source is not available locally")
        spec = importlib.util.spec_from_file_location("catalog_public_tau_tool", source)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except ModuleNotFoundError as error:
            self.skipTest("Public Tau dependency unavailable: " + str(error))
        def operation(order_id: str) -> list[str]:
            """Return associated identifiers.

            Args:
                order_id: Native order identifier, without rewriting.

            Returns:
                Associated identifiers as returned by the native tool.
            """
            raise AssertionError("Catalog must not call the native tool")
        operation.__tool_type__ = "read"
        tool = module.Tool(operation)
        entry = describe_tool(tool)
        self.assertEqual(entry["parameters"], tool.openai_schema["function"]["parameters"])
        self.assertEqual(entry["parameters"]["properties"]["order_id"]["description"],
                         "Native order identifier, without rewriting.")
        self.assertEqual(entry["returns"]["type"], "array")
        self.assertEqual(entry["returns"]["items"], {"type": "string"})
        self.assertFalse(entry["mutates_state"])


if __name__ == "__main__":
    unittest.main()
