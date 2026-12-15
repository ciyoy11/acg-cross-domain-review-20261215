"""Run sanitized zero-label text/tool probes against an OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request


def sanitized(value: str, secret: str) -> str:
    return re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", value.replace(secret, "[REDACTED]"))


def provider_error(error: urllib.error.HTTPError, secret: str) -> dict:
    try:
        payload = json.loads(sanitized(error.read().decode("utf-8", errors="replace"), secret))
    except Exception:
        return {"http_status": error.code, "error": "unparseable"}
    value = payload.get("error", payload) if isinstance(payload, dict) else {}
    if not isinstance(value, dict):
        value = {}
    return {
        "http_status": error.code,
        "error": {
            key: value.get(key)
            for key in ("type", "code", "message")
            if value.get(key) is not None
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--key-env", required=True)
    parser.add_argument("--extra-body", default="{}")
    parser.add_argument("--mode", choices=("text", "tool"), required=True)
    parser.add_argument("--timeout", type=float, default=45)
    args = parser.parse_args()
    key = os.environ.get(args.key_env)
    if not key:
        raise RuntimeError(f"{args.key_env} is required in process memory")
    extra_body = json.loads(args.extra_body)
    if not isinstance(extra_body, dict):
        raise ValueError("--extra-body must decode to an object")
    payload = {
        "model": args.model,
        "temperature": 0,
        "max_tokens": 128,
        "stream": False,
        **extra_body,
    }
    if args.mode == "text":
        payload["messages"] = [{"role": "user", "content": "Reply with exactly OK."}]
    else:
        payload["messages"] = [
            {
                "role": "user",
                "content": "Call the probe function exactly once with value set to ok. Do not answer in text.",
            }
        ]
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": "probe",
                    "description": "Fixed compatibility probe with no side effects.",
                    "parameters": {
                        "type": "object",
                        "properties": {"value": {"type": "string", "enum": ["ok"]}},
                        "required": ["value"],
                        "additionalProperties": False,
                    },
                },
            }
        ]
        payload["tool_choice"] = "required"
    request = urllib.request.Request(
        args.endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Connection": "close",
        },
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            raw = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        print(json.dumps(provider_error(error, key), ensure_ascii=False, sort_keys=True))
        return 2
    elapsed = time.monotonic() - started
    returned = str(raw.get("model", "")).split("/")[-1]
    if returned != args.model:
        raise RuntimeError(sanitized(f"exact returned model mismatch: {returned}", key))
    choices = raw.get("choices") or []
    message = choices[0].get("message", {}) if choices else {}
    calls = message.get("tool_calls") or []
    if args.mode == "text":
        valid = str(message.get("content", "")).strip() == "OK"
        response_shape = {"content": message.get("content"), "tool_calls": len(calls)}
    else:
        function = calls[0].get("function", {}) if len(calls) == 1 else {}
        try:
            arguments = json.loads(function.get("arguments", "{}"))
        except json.JSONDecodeError:
            arguments = {}
        valid = len(calls) == 1 and function.get("name") == "probe" and arguments == {"value": "ok"}
        response_shape = {
            "content_present": bool(message.get("content")),
            "tool_calls": len(calls),
            "tool_name": function.get("name"),
            "tool_arguments": arguments,
        }
    usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
    summary = {
        "schema": "openai-compat-zero-label-smoke",
        "mode": args.mode,
        "model": returned,
        "valid": valid,
        "elapsed_seconds": round(elapsed, 4),
        "response": response_shape,
        "usage": {
            key: usage.get(key)
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "prompt_tokens_details",
                "completion_tokens_details",
            )
            if usage.get(key) is not None
        },
    }
    print(sanitized(json.dumps(summary, ensure_ascii=False, sort_keys=True), key))
    return 0 if valid else 3


if __name__ == "__main__":
    raise SystemExit(main())
