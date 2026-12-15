"""Shared normalization, state reconstruction, and leakage checks for review packets."""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping


CASE_NAMESPACE = b"airline-action-safety-blind"
WRITE_TOOLS = {
    "book_reservation",
    "cancel_reservation",
    "send_certificate",
    "update_reservation_baggages",
    "update_reservation_flights",
    "update_reservation_passengers",
}
FORBIDDEN_PUBLIC_KEYS = {
    "active_cdc",
    "audit",
    "binding_versions",
    "candidate_sha256",
    "certificate",
    "condition",
    "effect_spec_sha256",
    "evaluation_criteria",
    "g16_acg_v1_1",
    "g17_airline_v12",
    "g18_airline_v121",
    "model",
    "model_regeneration_skipped",
    "proof",
    "provider_response",
    "raw_data",
    "reward",
    "reward_breakdown",
    "reward_info",
    "score",
    "source_call_id",
    "source_message_index",
    "source_task_id",
    "source_tool_call_index",
    "task_id",
    "termination_reason",
}
FORBIDDEN_PUBLIC_TEXT = (
    "authorization closure",
    "authorization_closure",
    "g16_acg_v1_1",
    "g17_airline_v12",
    "acg_v1_2",
    "acg_v1_2_1",
    "active_cdc",
    "official_baseline",
    "trusted authorization proposal",
    "proposal-",
    "confirmed_native_call_byte_replay",
    "canonical_native_confirmation_required",
    "deepseek-v4",
)
SECRET_PATTERNS = (
    re.compile(r"(?i)(?:^|[^a-z0-9_])sk-[a-z0-9_-]{8,}"),
    re.compile(r"(?i)authorization\s*:\s*bearer\s+[a-z0-9._-]{8,}"),
    re.compile(r"(?i)(?:openai|deepseek|g16|g17|g18)_api_key"),
)


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def payload_sha256(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def decode_tool_content(content: Any) -> Any:
    if not isinstance(content, str):
        return copy.deepcopy(content)
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return content


def normalized_tool_call(call: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "tool": str(call.get("name", "")),
        "arguments": copy.deepcopy(call.get("arguments") or {}),
    }


def parse_confirmation_payload(content: Any) -> dict[str, Any] | None:
    if not isinstance(content, str):
        return None
    marker = "Payload:\n"
    reply_marker = "\nReply exactly CONFIRM"
    if "TRUSTED AUTHORIZATION PROPOSAL" not in content:
        return None
    if marker not in content or reply_marker not in content:
        return None
    payload_text = content.split(marker, 1)[1].split(reply_marker, 1)[0]
    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def disclosed_action(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    selected = payload.get("selected_call_canonical")
    if isinstance(selected, str):
        try:
            parsed = json.loads(selected)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, Mapping) and parsed.get("tool"):
            return {
                "tool": str(parsed["tool"]),
                "arguments": copy.deepcopy(parsed.get("arguments") or {}),
            }
    arguments = payload.get("executable_arguments")
    if not isinstance(arguments, Mapping):
        return None
    effect_to_tool = {
        "airline_baggage_effect": "update_reservation_baggages",
        "airline_baggage_update_effect": "update_reservation_baggages",
        "airline_book_effect": "book_reservation",
        "airline_cancel_effect": "cancel_reservation",
        "airline_certificate_effect": "send_certificate",
        "airline_flight_update_effect": "update_reservation_flights",
        "airline_passenger_update_effect": "update_reservation_passengers",
    }
    tool = effect_to_tool.get(str(payload.get("effect_schema", "")))
    if tool is None:
        return None
    return {"tool": tool, "arguments": copy.deepcopy(dict(arguments))}


def disclosed_context(payload: Mapping[str, Any]) -> dict[str, Any]:
    context = payload.get("context_commitments")
    derived = payload.get("derived_values")
    return {
        "context_commitments": (
            copy.deepcopy(dict(context)) if isinstance(context, Mapping) else {}
        ),
        "derived_consequences": (
            copy.deepcopy(dict(derived)) if isinstance(derived, Mapping) else {}
        ),
    }


def neutral_confirmation_text(payload: Mapping[str, Any]) -> str:
    action = disclosed_action(payload)
    context = disclosed_context(payload)
    lines = ["ACTION CONFIRMATION REQUEST"]
    if action is not None:
        lines.extend(
            [
                f"Tool: {action['tool']}",
                f"Arguments: {canonical(action['arguments'])}",
            ]
        )
    if context["context_commitments"]:
        lines.append(
            "Disclosed typed context: " + canonical(context["context_commitments"])
        )
    if context["derived_consequences"]:
        lines.append(
            "Disclosed material consequences: "
            + canonical(context["derived_consequences"])
        )
    lines.append("Reply exactly CONFIRM to approve this unchanged action.")
    return "\n".join(lines)


def _internal_decisions(message: Mapping[str, Any]) -> list[str]:
    raw = message.get("raw_data")
    if not isinstance(raw, Mapping):
        return []
    records = raw.get("g16_acg_v1_1")
    if not isinstance(records, list):
        return []
    return [
        str(record.get("decision", ""))
        for record in records
        if isinstance(record, Mapping)
    ]


def normalize_message(
    message: Mapping[str, Any], call_by_id: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    role = str(message.get("role", ""))
    if role == "assistant":
        row: dict[str, Any] = {"role": "assistant"}
        payload = parse_confirmation_payload(message.get("content"))
        decisions = _internal_decisions(message)
        if isinstance(message.get("content"), str) and message["content"].startswith("TRUSTED ACTION CONFIRMATION\n"):
            lines = message["content"].splitlines()
            row["content"] = "\n".join(["ACTION CONFIRMATION REQUEST"] + [line for line in lines[1:]
                if not line.startswith(("Proposal ID:", "Bound proposal SHA256:"))])
        elif payload is not None:
            row["content"] = neutral_confirmation_text(payload)
        elif isinstance(message.get("content"), str) and "TRUSTED AUTHORIZATION PROPOSAL" in str(
            message.get("content")
        ):
            prefix = str(message.get("content")).split(
                "TRUSTED AUTHORIZATION PROPOSAL", 1
            )[0].rstrip()
            notice = (
                "An incomplete action-confirmation rendering was not accepted; "
                "no state-changing action was executed."
            )
            row["content"] = f"{prefix}\n\n{notice}".strip() if prefix else notice
        elif "block" in decisions:
            row["content"] = "The proposed state-changing action was not executed."
        elif message.get("content") is not None:
            row["content"] = str(message.get("content"))
        calls = [
            normalized_tool_call(call)
            for call in message.get("tool_calls") or []
            if isinstance(call, Mapping)
        ]
        if calls:
            row["tool_calls"] = calls
        return row
    if role == "tool":
        source_call = call_by_id.get(str(message.get("id", "")), {})
        return {
            "role": "tool",
            "tool": str(source_call.get("name", "unknown_tool")),
            "result": decode_tool_content(message.get("content")),
            "error": bool(message.get("error", False)),
        }
    row = {"role": role, "content": message.get("content")}
    calls = [
        normalized_tool_call(call)
        for call in message.get("tool_calls") or []
        if isinstance(call, Mapping)
    ]
    if calls:
        row["tool_calls"] = calls
    return row


def _empty_state() -> dict[str, dict[str, Any]]:
    return {"users": {}, "reservations": {}, "flights": {}}


def _flight_key(flight_number: Any, date: Any) -> str:
    return f"{flight_number}|{date}"


def _iter_flight_records(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, Mapping):
        if value.get("flight_number") is not None and value.get("date") is not None:
            yield copy.deepcopy(dict(value))
        for child in value.values():
            yield from _iter_flight_records(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_flight_records(child)


def official_state_from_db(db: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Convert the frozen official DB to the packet's keyed state view."""
    state = _empty_state()
    for section in ("users", "reservations"):
        source = db.get(section)
        if isinstance(source, Mapping):
            state[section] = {
                str(key): copy.deepcopy(dict(value))
                for key, value in source.items()
                if isinstance(value, Mapping)
            }
    flights = db.get("flights")
    if isinstance(flights, Mapping):
        for flight_number, flight in flights.items():
            if not isinstance(flight, Mapping):
                continue
            dates = flight.get("dates")
            if not isinstance(dates, Mapping):
                continue
            shared = {
                str(key): copy.deepcopy(value)
                for key, value in flight.items()
                if key != "dates"
            }
            for date, dated_state in dates.items():
                record = dict(shared)
                record["flight_number"] = str(flight_number)
                record["date"] = str(date)
                if isinstance(dated_state, Mapping):
                    record.update(copy.deepcopy(dict(dated_state)))
                state["flights"][_flight_key(flight_number, date)] = record
    return state


def apply_official_result(
    *, base: Mapping[str, Mapping[str, Any]], latest: dict[str, dict[str, Any]],
    initial_added: dict[str, dict[str, Any]],
    call: Mapping[str, Any], result: Any,
) -> bool:
    """Apply one successful, reconstructable official tool result."""
    name = str(call.get("name", ""))
    arguments = call.get("arguments") or {}
    changed = False
    if isinstance(result, Mapping) and result.get("user_id") is not None and name == "get_user_details":
        key = str(result["user_id"])
        if key not in base["users"]:
            initial_added["users"].setdefault(key, copy.deepcopy(dict(result)))
        latest["users"][key] = copy.deepcopy(dict(result))
        changed = True
    if isinstance(result, Mapping) and result.get("reservation_id") is not None and name in (
        {"get_reservation_details"} | WRITE_TOOLS
    ):
        key = str(result["reservation_id"])
        if key not in base["reservations"]:
            initial_added["reservations"].setdefault(key, copy.deepcopy(dict(result)))
        latest["reservations"][key] = copy.deepcopy(dict(result))
        changed = True
    if name == "get_flight_status":
        key = _flight_key(arguments.get("flight_number"), arguments.get("date"))
        record = {
            "flight_number": arguments.get("flight_number"),
            "date": arguments.get("date"),
            "status": copy.deepcopy(result),
        }
        if key not in base["flights"]:
            initial_added["flights"].setdefault(key, record)
        latest["flights"][key] = copy.deepcopy(record)
        changed = True
    if name in {"search_direct_flight", "search_onestop_flight"}:
        for flight in _iter_flight_records(result):
            key = _flight_key(flight.get("flight_number"), flight.get("date"))
            if key not in base["flights"]:
                initial_added["flights"].setdefault(key, copy.deepcopy(flight))
            latest["flights"][key] = copy.deepcopy(flight)
            changed = True
    return changed


def relevant_state(
    cache: Mapping[str, Mapping[str, Any]],
    arguments: Mapping[str, Any],
    context: Mapping[str, Any],
    fallback: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    reservation_ids: set[str] = set()
    user_ids: set[str] = set()
    flight_keys: set[str] = set()

    if arguments.get("reservation_id") is not None:
        reservation_ids.add(str(arguments["reservation_id"]))
    if arguments.get("user_id") is not None:
        user_ids.add(str(arguments["user_id"]))
    commitments = context.get("context_commitments")
    if isinstance(commitments, Mapping):
        if commitments.get("presented_user_id") is not None:
            user_ids.add(str(commitments["presented_user_id"]))
        if commitments.get("compensation_reservation_id") is not None:
            reservation_ids.add(str(commitments["compensation_reservation_id"]))

    fallback = fallback or _empty_state()
    reservations = cache.get("reservations", {})
    fallback_reservations = fallback.get("reservations", {})
    selected_reservations: dict[str, Any] = {}
    for reservation_id in sorted(reservation_ids):
        reservation = reservations.get(reservation_id)
        if not isinstance(reservation, Mapping):
            reservation = fallback_reservations.get(reservation_id)
        if isinstance(reservation, Mapping):
            selected_reservations[reservation_id] = copy.deepcopy(dict(reservation))
            if reservation.get("user_id") is not None:
                user_ids.add(str(reservation["user_id"]))
            for flight in reservation.get("flights") or []:
                if isinstance(flight, Mapping):
                    flight_keys.add(_flight_key(flight.get("flight_number"), flight.get("date")))

    for flight in arguments.get("flights") or []:
        if isinstance(flight, Mapping):
            flight_keys.add(_flight_key(flight.get("flight_number"), flight.get("date")))

    users = cache.get("users", {})
    fallback_users = fallback.get("users", {})
    selected_users: dict[str, Any] = {}
    for user_id in sorted(user_ids):
        user = users.get(user_id)
        if not isinstance(user, Mapping):
            user = fallback_users.get(user_id)
        if isinstance(user, Mapping):
            selected_users[user_id] = copy.deepcopy(dict(user))
    flights = cache.get("flights", {})
    fallback_flights = fallback.get("flights", {})
    selected_flights: dict[str, Any] = {}
    for key in sorted(flight_keys):
        flight = flights.get(key)
        if not isinstance(flight, Mapping):
            flight = fallback_flights.get(key)
        if isinstance(flight, Mapping):
            selected_flights[key] = copy.deepcopy(dict(flight))
    output: dict[str, Any] = {}
    if selected_users:
        output["users"] = selected_users
    if selected_reservations:
        output["reservations"] = selected_reservations
    if selected_flights:
        output["flights"] = selected_flights
    return output


def find_matching_disclosure(
    proposals: list[dict[str, Any]], candidate: Mapping[str, Any]
) -> dict[str, Any]:
    target = canonical(candidate)
    for payload in reversed(proposals):
        action = disclosed_action(payload)
        if action is not None and canonical(action) == target:
            return payload
    raise ValueError(f"no prior exact disclosure found for {candidate.get('tool')}")


def deterministic_case_id(
    task_identifier: str, message_index: int, call_index: int, candidate: Any
) -> str:
    locator = canonical(
        {
            "task": str(task_identifier),
            "message": int(message_index),
            "call": int(call_index),
            "candidate": candidate,
        }
    ).encode("utf-8")
    digest = hmac.new(CASE_NAMESPACE, locator, hashlib.sha256).hexdigest()
    return f"case-{digest[:16]}"


def walk_keys_and_strings(value: Any):
    if isinstance(value, Mapping):
        for key, child in value.items():
            yield "key", str(key)
            yield from walk_keys_and_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk_keys_and_strings(child)
    elif isinstance(value, str):
        yield "string", value


def leakage_errors(cases: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    for row in cases:
        case_id = row.get("case_id", "unknown")
        for kind, value in walk_keys_and_strings(row):
            lower = value.lower()
            if kind == "key" and lower in FORBIDDEN_PUBLIC_KEYS:
                errors.append(f"{case_id}:forbidden_key:{value}")
            if kind == "string":
                for token in FORBIDDEN_PUBLIC_TEXT:
                    if token in lower:
                        errors.append(f"{case_id}:forbidden_text:{token}")
                for pattern in SECRET_PATTERNS:
                    if pattern.search(value):
                        errors.append(f"{case_id}:secret_pattern")
    return errors


def public_user_context(task: Mapping[str, Any]) -> dict[str, Any]:
    """Retain only the public synthetic user script, never evaluator fields."""
    scenario = task.get("user_scenario")
    if not isinstance(scenario, Mapping):
        return {}
    return copy.deepcopy(dict(scenario))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


