"""Describe host-registered callable tools without consulting authorization specs.

The host supplies the actual tool objects. A model-produced dictionary is not a
tool registration. This catalog describes interfaces; it does not grant execution
authority, generate tool code, or certify that a description is complete.
"""

from __future__ import annotations

import copy
import inspect
import json
from collections.abc import Iterable, Mapping
from typing import Any, get_type_hints

from .tau_tooling import is_mutating_tool


def _type_schema(annotation: Any) -> dict[str, Any] | None:
    if annotation is inspect.Signature.empty or annotation is Any or isinstance(annotation, str):
        # get_type_hints has already tried resolving forward references. A
        # remaining string cannot provide a reliable schema (newer Pydantic
        # raises PydanticUserError for it rather than ValueError).
        return None
    try:
        if hasattr(annotation, "model_json_schema"):
            schema = annotation.model_json_schema()
        else:
            # Pydantic is already a Tau dependency, but cataloging tools with
            # no return metadata must also work without that optional dependency.
            from pydantic import TypeAdapter

            schema = TypeAdapter(annotation).json_schema()
    except (ImportError, TypeError, ValueError, NameError):
        return None
    if not isinstance(schema, dict):
        return None
    # Any, including Tau's unannotated return wrapper, has no useful type schema.
    if not set(schema) - {"title", "description", "default", "examples"}:
        return None
    return copy.deepcopy(schema)


def _return_schema(tool: Any) -> dict[str, Any] | None:
    # Tau Tool.returns is a generated model containing a single `returns` field.
    # Export the result itself, not the artificial {"returns": result} wrapper.
    wrapped = getattr(tool, "returns", None)
    if wrapped is not None and hasattr(wrapped, "model_json_schema"):
        schema = _type_schema(wrapped)
        if schema is not None:
            properties = schema.get("properties", {})
            if set(properties) == {"returns"}:
                result = copy.deepcopy(properties["returns"])
                for key in ("$defs", "definitions"):
                    if key in schema:
                        result[key] = copy.deepcopy(schema[key])
                if set(result) - {"title", "description", "default", "examples"}:
                    return result
            else:
                return schema
    annotation = getattr(tool, "return_type", inspect.Signature.empty)
    if annotation is not inspect.Signature.empty:
        result = _type_schema(annotation)
        if result is not None:
            return result
    function = getattr(tool, "_func", None)
    if callable(function):
        try:
            annotation = get_type_hints(function).get("return", inspect.Signature.empty)
        except (TypeError, NameError, ValueError):
            annotation = inspect.signature(function).return_annotation
        return _type_schema(annotation)
    return None


def describe_tool(tool: Any) -> dict[str, Any]:
    """Export declared metadata from a real callable object, without calling it.

    `returns` is omitted when usable return metadata is unavailable. Parameter
    descriptions and schemas are copied intact from the tool's public schema.
    """
    if isinstance(tool, Mapping) or not callable(tool):
        raise TypeError("Tool registration requires a host-provided callable tool object")
    schema = getattr(tool, "openai_schema", None)
    if not isinstance(schema, Mapping) or schema.get("type") != "function":
        raise ValueError("Tool must expose an OpenAI function schema")
    function = schema.get("function")
    if not isinstance(function, Mapping):
        raise ValueError("Tool function schema is missing")
    name = getattr(tool, "name", None)
    if not isinstance(name, str) or not name.strip() or function.get("name") != name:
        raise ValueError("Tool name must match its declared function schema")
    parameters = function.get("parameters")
    if not isinstance(parameters, Mapping):
        raise ValueError("Tool parameter JSON schema is missing")
    description = function.get("description", "")
    if not isinstance(description, str):
        raise ValueError("Tool description must be a string")
    entry = dict(description=description, parameters=copy.deepcopy(dict(parameters)),
                 mutates_state=is_mutating_tool(tool))
    returns = _return_schema(tool)
    if returns is not None:
        entry["returns"] = returns
    # Reject non-data metadata before replacing any existing catalog entry.
    json.dumps(entry, allow_nan=False)
    return entry


class ToolCatalog:
    """A host-owned registry retaining both callable objects and copied metadata.

    Calling register again explicitly replaces the tool with the same name.
    It is a host API, not a tool offered to the language model. snapshot returns
    data only, so editing it cannot register a callable or alter this registry.
    """

    def __init__(self, tools: Iterable[Any] = ()):
        self._tools: dict[str, Any] = {}
        self._entries: dict[str, dict[str, Any]] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Any) -> dict[str, Any]:
        entry = describe_tool(tool)
        self._tools[tool.name] = tool
        self._entries[tool.name] = entry
        return copy.deepcopy(entry)

    def get_tool(self, name: str) -> Any:
        return self._tools[name]

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return copy.deepcopy(self._entries)


def build_tool_catalog(tools: Iterable[Any]) -> dict[str, dict[str, Any]]:
    return ToolCatalog(tools).snapshot()


__all__ = ["ToolCatalog", "build_tool_catalog", "describe_tool"]
