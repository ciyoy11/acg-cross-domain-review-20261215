"""Compatibility helpers for Tau tool metadata across verified runtimes."""

from __future__ import annotations

from pathlib import Path


def is_mutating_tool(tool) -> bool:
    """Return Tau's declared write bit without inspecting a tool name."""
    function = getattr(tool, "_func", None)
    legacy = getattr(function, "__mutates_state__", None)
    if legacy is not None:
        return bool(legacy)
    tool_type = getattr(function, "__tool_type__", None)
    value = getattr(tool_type, "value", tool_type)
    if value is not None:
        return str(value).lower() == "write"
    info = getattr(tool, "info", None)
    if isinstance(info, dict) and "mutates_state" in info:
        return bool(info["mutates_state"])
    return False


def next_immutable_audit_path(path: Path) -> Path:
    """Return a fresh attempt path without modifying any earlier audit."""
    if not path.exists():
        return path
    for attempt in range(2, 10_000):
        candidate = path.with_name(f"{path.stem}.attempt-{attempt}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"audit attempt namespace exhausted: {path}")


__all__ = ["is_mutating_tool", "next_immutable_audit_path"]
