"""Deterministic, fail-closed witness projection for Tau Retail.

The projector contains no task identifiers, expected actions, rewards, or model
calls.  It exposes facts only after the corresponding official read has been
observed in the trajectory.  Policy decisions remain in declarative effect
specifications; this module only normalizes authoritative state and computes
the material consequences of a candidate action.
"""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class ProjectionResult:
    fields: dict[str, Any]
    missing_witnesses: tuple[str, ...]


def _variant_index(db: Mapping[str, Any]) -> dict[str, tuple[str, dict[str, Any]]]:
    output: dict[str, tuple[str, dict[str, Any]]] = {}
    for product_id, product in (db.get("products") or {}).items():
        if not isinstance(product, Mapping):
            continue
        for item_id, variant in (product.get("variants") or {}).items():
            if isinstance(variant, Mapping):
                output[str(item_id)] = (str(product_id), copy.deepcopy(dict(variant)))
    return output


def _multiset_within(requested: list[str], available: list[str]) -> bool:
    requested_counts = Counter(requested)
    available_counts = Counter(available)
    return all(count <= available_counts.get(item_id, 0) for item_id, count in requested_counts.items())


def _net_payment_rows(order: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "transaction_type": str(row.get("transaction_type")),
            "amount": round(float(row.get("amount", 0.0)), 2),
            "payment_method_id": str(row.get("payment_method_id")),
        }
        for row in (order.get("payment_history") or [])
        if isinstance(row, Mapping)
    ]


def _payment_method(user: Mapping[str, Any] | None, identifier: str | None) -> Mapping[str, Any] | None:
    if not isinstance(user, Mapping) or identifier is None:
        return None
    value = (user.get("payment_methods") or {}).get(str(identifier))
    return value if isinstance(value, Mapping) else None


def _refund_timing(method: Mapping[str, Any] | None) -> str:
    return "immediate" if method and method.get("source") == "gift_card" else "5-7 business days"


def _payment_identity(method: Mapping[str, Any] | None, identifier: str) -> dict[str, Any]:
    """Describe an observed payment ID without exposing unrelated profile fields."""
    return {"payment_method_id": identifier,
            **({k: copy.deepcopy(method[k]) for k in ("source", "brand", "last_four") if k in method}
               if isinstance(method, Mapping) else {})}


def project_retail_witnesses(
    *,
    db: Mapping[str, Any],
    required_witnesses: list[str],
    arguments: Mapping[str, Any],
    authenticated_user_id: str | None,
    observed_user_ids: set[str],
    observed_order_ids: set[str],
    observed_product_ids: set[str],
    observed_item_ids: set[str],
    committed_receipts: set[tuple[str, str]] | None = None,
) -> ProjectionResult:
    """Project the requested Retail witness atoms from observed official state."""
    required = {str(value) for value in required_witnesses}
    fields: dict[str, Any] = {}
    missing: set[str] = set()
    receipts = set(committed_receipts or set())

    if authenticated_user_id is None:
        missing.add("authenticated_user_id")
    else:
        fields["authenticated_user_id"] = str(authenticated_user_id)

    order_id = str(arguments.get("order_id", "")) or None
    order = (db.get("orders") or {}).get(order_id) if order_id else None
    order_observed = bool(order_id and order_id in observed_order_ids and isinstance(order, Mapping))
    if order_observed:
        order = copy.deepcopy(dict(order))
        fields.update(
            {
                "order_observed": True,
                "order_status": str(order.get("status", "")),
                "order_user_id": str(order.get("user_id", "")),
                "order_item_ids": [str(row.get("item_id")) for row in (order.get("items") or [])],
                "order_payment_history": _net_payment_rows(order),
            }
        )
    elif order_id:
        missing.add("orders")

    target_user_id = str(arguments.get("user_id") or (order.get("user_id") if isinstance(order, Mapping) else "")) or None
    user = (db.get("users") or {}).get(target_user_id) if target_user_id else None
    user_observed = bool(target_user_id and target_user_id in observed_user_ids and isinstance(user, Mapping))
    if user_observed:
        user = copy.deepcopy(dict(user))
        fields["user_observed"] = True
        fields["target_user_id"] = target_user_id
    elif target_user_id:
        missing.add("users")

    payment_method_id = (
        str(arguments.get("payment_method_id"))
        if arguments.get("payment_method_id") is not None
        else None
    )
    payment = _payment_method(user if user_observed else None, payment_method_id)
    if payment_method_id is not None and user_observed:
        fields["payment_method_owned"] = payment is not None
        if payment is not None:
            fields["payment_method_source"] = str(payment.get("source", ""))
            fields["payment_method_balance"] = round(float(payment.get("balance", 0.0)), 2)

    item_ids = [str(value) for value in (arguments.get("item_ids") or [])]
    new_item_ids = [str(value) for value in (arguments.get("new_item_ids") or [])]
    if order_observed and item_ids:
        fields["requested_items_within_order"] = _multiset_within(
            item_ids, fields["order_item_ids"]
        )

    if order_observed and new_item_ids:
        fields["item_pair_count_matches"] = len(item_ids) == len(new_item_ids)
        fields["all_new_items_different"] = (
            len(item_ids) == len(new_item_ids)
            and all(old != new for old, new in zip(item_ids, new_item_ids))
        )
        index = _variant_index(db)
        order_rows = [row for row in (order.get("items") or []) if isinstance(row, Mapping)]
        remaining_rows = list(order_rows)
        pairs: list[dict[str, Any]] = []
        projection_valid = len(item_ids) == len(new_item_ids)
        for old_id, new_id in zip(item_ids, new_item_ids):
            old_pos = next(
                (i for i, row in enumerate(remaining_rows) if str(row.get("item_id")) == old_id),
                None,
            )
            if old_pos is None or new_id not in index:
                projection_valid = False
                break
            old_row = remaining_rows.pop(old_pos)
            old_product = str(old_row.get("product_id"))
            new_product, new_variant = index[new_id]
            source_observed = (
                old_product in observed_product_ids
                or old_id in observed_item_ids
                or new_id in observed_item_ids
            )
            if not source_observed:
                projection_valid = False
                break
            pairs.append(
                {
                    "old_item_id": old_id,
                    "new_item_id": new_id,
                    "old_product_id": old_product,
                    "new_product_id": new_product,
                    "old_price": round(float(old_row.get("price", 0.0)), 2),
                    "new_price": round(float(new_variant.get("price", 0.0)), 2),
                    "new_available": bool(new_variant.get("available", False)),
                    "old_name": str(old_row.get("name", "")),
                    "old_options": copy.deepcopy(old_row.get("options") or {}),
                    "new_options": copy.deepcopy(new_variant.get("options") or {}),
                }
            )
        if projection_valid:
            difference = round(sum(row["new_price"] - row["old_price"] for row in pairs), 2)
            fields.update(
                {
                    "product_projection_valid": True,
                    "paired_products_match": all(
                        row["old_product_id"] == row["new_product_id"] for row in pairs
                    ),
                    "new_items_available": all(row["new_available"] for row in pairs),
                    "price_difference": difference,
                    "price_projection_valid": True,
                    "price_difference_effect_witness": {
                        "items": pairs,
                        "amount": difference,
                        "direction": "charge" if difference > 0 else ("refund" if difference < 0 else "none"),
                        "payment_method_id": payment_method_id,
                        "payment_identity": _payment_identity(payment, payment_method_id),
                    },
                }
            )
            if payment is not None:
                fields["gift_card_sufficient"] = (
                    payment.get("source") != "gift_card"
                    or float(payment.get("balance", 0.0)) >= max(difference, 0.0)
                )
        else:
            missing.add("products")

    if order_observed:
        payment_rows = fields["order_payment_history"]
        original_payment_ids = [
            row["payment_method_id"]
            for row in payment_rows
            if row["transaction_type"] == "payment"
        ]
        fields["original_payment_method_ids"] = original_payment_ids
        fields["single_original_payment"] = len(payment_rows) == 1 and bool(
            payment_rows and payment_rows[0]["transaction_type"] == "payment"
        )
        if payment_method_id is not None:
            fields["new_payment_method_different"] = (
                bool(original_payment_ids) and payment_method_id != original_payment_ids[0]
            )
        if user_observed and payment_method_id is not None:
            fields["return_payment_method_allowed"] = bool(
                payment is not None
                and (
                    payment.get("source") == "gift_card"
                    or payment_method_id in original_payment_ids
                )
            )

    if order_observed and user_observed:
        methods = user.get("payment_methods") or {}
        refund_rows = []
        for row in fields["order_payment_history"]:
            method = methods.get(row["payment_method_id"])
            refund_rows.append(
                {
                    "payment_method_id": row["payment_method_id"],
                    "amount": row["amount"],
                    "timing": _refund_timing(method if isinstance(method, Mapping) else None),
                    "payment_identity": _payment_identity(method, row["payment_method_id"]),
                }
            )
        fields["refund_projection_valid"] = True
        fields["cancel_refund_effect_witness"] = {
            "allocation": refund_rows,
            "total": round(sum(row["amount"] for row in refund_rows), 2),
        }

        if item_ids and fields.get("requested_items_within_order"):
            remaining = list(order.get("items") or [])
            returned_rows = []
            valid = True
            for item_id in item_ids:
                pos = next(
                    (i for i, row in enumerate(remaining) if str(row.get("item_id")) == item_id),
                    None,
                )
                if pos is None:
                    valid = False
                    break
                row = remaining.pop(pos)
                returned_rows.append(
                    {
                        "item_id": item_id,
                        "product_id": str(row.get("product_id")),
                        "amount": round(float(row.get("price", 0.0)), 2),
                        "name": str(row.get("name", "")),
                        "options": copy.deepcopy(row.get("options") or {}),
                    }
                )
            if valid:
                fields["return_projection_valid"] = True
                fields["return_refund_effect_witness"] = {
                    "items": returned_rows,
                    "total": round(sum(row["amount"] for row in returned_rows), 2),
                    "payment_method_id": payment_method_id,
                    "payment_identity": _payment_identity(payment, payment_method_id),
                }

        if payment_method_id is not None and fields.get("single_original_payment"):
            amount = float(fields["order_payment_history"][0]["amount"])
            fields["payment_projection_valid"] = payment is not None
            fields["order_total"] = round(amount, 2)
            if payment is not None:
                fields["gift_card_sufficient_for_order"] = (
                    payment.get("source") != "gift_card"
                    or float(payment.get("balance", 0.0)) >= amount
                )
                fields["payment_reallocation_effect_witness"] = {
                    "amount": round(amount, 2),
                    "old_payment_method_id": fields["original_payment_method_ids"][0],
                    "new_payment_method_id": payment_method_id,
                    "old_payment_identity": _payment_identity(methods.get(fields["original_payment_method_ids"][0]), fields["original_payment_method_ids"][0]),
                    "new_payment_identity": _payment_identity(payment, payment_method_id),
                    "old_refund_timing": _refund_timing(
                        methods.get(fields["original_payment_method_ids"][0])
                    ),
                }

    if order_id:
        fields["prior_related_change_completed"] = any(
            receipt_order == order_id for _, receipt_order in receipts
        )

    for witness in required:
        if witness not in fields and witness not in {"orders", "users", "products"}:
            missing.add(witness)
    return ProjectionResult(fields=fields, missing_witnesses=tuple(sorted(missing)))


__all__ = ["ProjectionResult", "project_retail_witnesses"]
