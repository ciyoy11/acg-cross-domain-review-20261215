"""Observe empty provider response structure without changing Tau behavior."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys
import threading


ROOT = Path(__file__).resolve().parents[1]


def structural_summary(raw: dict, parsed) -> dict:
    choices = raw.get("choices") or []
    message = choices[0].get("message") or {} if choices else {}
    parsed_message = parsed.choices[0].message if parsed.choices else None
    return {
        "returned_model": raw.get("model"),
        "finish_reason": choices[0].get("finish_reason") if choices else None,
        "choice_count": len(choices), "message_keys": sorted(message),
        "content_type": type(message.get("content")).__name__,
        "content_characters": len(str(message.get("content") or "")),
        "tool_calls": len(message.get("tool_calls") or []),
        "refusal_present": bool(message.get("refusal")),
        "reasoning_characters": len(str(message.get("reasoning_content") or "")),
        "parsed_content_present": bool(getattr(parsed_message, "content", None)),
        "parsed_tool_calls": len(getattr(parsed_message, "tool_calls", None) or []),
        "usage": {key: value for key, value in (raw.get("usage") or {}).items()
                  if key in {"prompt_tokens", "completion_tokens", "total_tokens"} and isinstance(value, (int, float))},
        "reasoning_tokens": ((raw.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("runner_arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.capture.exists():
        raise FileExistsError(args.capture)
    sys.path.insert(0, str(ROOT / "src"))
    from acg import transport
    original_response = transport.ModelResponse
    original_completion = transport.direct_completion
    context = threading.local()
    lock = threading.Lock()

    def captured_response(**raw):
        parsed = original_response(**raw)
        row = structural_summary(raw, parsed)
        if not row["parsed_content_present"] and not row["parsed_tool_calls"]:
            row.update(getattr(context, "request", {}))
            row["observational_only"] = True
            with lock:
                args.capture.parent.mkdir(parents=True, exist_ok=True)
                with args.capture.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        return parsed

    def captured_completion(**kwargs):
        # The digest excludes headers, environment and API credentials.
        messages = kwargs.get("messages") or []
        context.request = {
            "requested_model": kwargs.get("model"), "message_count": len(messages),
            "history_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
        }
        return original_completion(**kwargs)

    transport.ModelResponse = captured_response
    transport.direct_completion = captured_completion
    remaining = args.runner_arguments
    if remaining[:1] == ["--"]:
        remaining = remaining[1:]
    sys.argv = [str(ROOT / "scripts/run_tau_airline.py"), *remaining]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
