"""Lightweight dialogue-to-obligation tracker and pre-confirmation graph hook for Tau Retail.

Flow:
  real dialogue -> record pending user requirements (missing params allowed) ->
  ground entities from observed tool results -> run dependency graph planner
  (full recompute or persistent incremental) -> block conflicting writes BEFORE
  native ACG confirmation -> native ACG owns confirmation & execution checks ->
  update obligation status (completed / not_needed / cancelled_by_user) and graph.

Strict invariants:
  - Never reads benchmark reference actions or unobserved DB rows.
  - Never asks the main agent to output a complex full plan JSON.
  - Never drops an obligation solely because its parameters are incomplete.
  - Only real successful tool execution marks an obligation ``completed``.
"""

from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from ..dependency_planner import (
    AnalysisReport,
    FullRecomputeDependencyPlanner,
    Obligation,
    ObligationOption,
    PersistentIncrementalDependencyPlanner,
    ReadCandidate,
)
from ..domains.retail_witnesses import project_retail_witnesses

STATUS_PENDING = "pending"
STATUS_COMPLETED = "completed"
STATUS_NOT_NEEDED = "not_needed"
STATUS_CANCELLED_BY_USER = "cancelled_by_user"
STATUS_SUPERSEDED = "superseded"

RETAIL_WRITE_TOOLS = (
    "cancel_pending_order",
    "exchange_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
)

SCOPE_EXPLICIT = "explicit"
SCOPE_ALL_PENDING_ORDERS = "all_pending_orders"
SCOPE_ALL_DELIVERED_ORDERS = "all_delivered_orders"
SCOPE_CURRENT_USER = "current_user"
SCOPE_UNSPECIFIED_ORDER = "unspecified_order"

VALID_SCOPE_MODES = frozenset(
    {
        SCOPE_EXPLICIT,
        SCOPE_ALL_PENDING_ORDERS,
        SCOPE_ALL_DELIVERED_ORDERS,
        SCOPE_CURRENT_USER,
        SCOPE_UNSPECIFIED_ORDER,
    }
)

def canonical_order_id(value: Any) -> str | None:
    """Normalize Retail's #W<digits> entity spelling without consulting a DB.

    This is for graph identity, never rewriting an authorized tool call.
    Preserve digits (including leading zeroes) and leave unrelated IDs alone.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if re.fullmatch(r"#?W[0-9]+", text):
        return "#" + text.removeprefix("#")
    return text


def graph_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(arguments))
    if "order_id" in result:
        result["order_id"] = canonical_order_id(result["order_id"])
    return result


EXTRACTOR_SYSTEM_PROMPT = """You maintain a compact ledger of the customer's requested state-changing retail actions from dialogue ONLY.
Available write tools:
- modify_pending_order_address (change shipping address of a pending order)
- modify_pending_order_items (change/swap items in a pending order; includes choosing a payment method for the price difference or refund)
- modify_pending_order_payment (ONLY when the user explicitly asks to change the order's own payment method, NOT for an item-swap price difference/refund)
- cancel_pending_order (cancel a pending order)
- modify_user_address (change the user's default profile address)
- exchange_delivered_order_items (exchange items in a delivered order)
- return_delivered_order_items (return items in a delivered order)

Rules:
1. Record EVERY state-changing request the user mentions, EVEN IF order IDs, addresses, item IDs, or reasons are not yet given.
2. Set "conditional": true when the user asks to CHECK/VERIFY whether a change is needed (e.g. "check if my orders have the right address and fix if needed").
3. Use "scope_mode":
   - "explicit" when a concrete order_id (like "#W1234567") is known from dialogue or observed_orders,
   - "all_pending_orders" when the user refers to all/every pending order,
   - "all_delivered_orders" when referring to all delivered orders,
   - "current_user" for modify_user_address,
   - "unspecified_order" ONLY when the order cannot be matched to any observed_orders yet.
4. NEVER mark anything completed (tool receipts handle completion).
5. Only mark an existing ID under "mark_not_needed" if the user says no change is actually needed; only mark under "mark_cancelled" if the user explicitly cancels/withdraws a request.
6. Output ONLY a single compact JSON object with keys:
   {"add": [{"tool": "...", "scope_mode": "...", "order_id": null, "conditional": false, "note": "..."}],
    "confirm_needed": ["id", ...],
    "mark_not_needed": ["id", ...],
    "mark_cancelled": ["id", ...]}
If there are no changes to the ledger, output {"add":[],"confirm_needed":[],"mark_not_needed":[],"mark_cancelled":[]}."""


@dataclass
class TrackedGoal:
    """One dialogue-derived user requirement with explicit terminal status separation."""

    goal_id: str
    tool_name: str
    scope_mode: str = SCOPE_UNSPECIFIED_ORDER
    order_id: str | None = None
    user_id: str | None = None
    conditional: bool = False
    status: str = STATUS_PENDING
    known_arguments: dict[str, Any] = field(default_factory=dict)
    note: str = ""
    source_turn: int = 0
    parent_template_id: str | None = None


@dataclass(frozen=True)
class PreConfirmDecision:
    """Action returned by the pre-confirmation graph gate."""

    action: str  # "allow" | "dispatch_read" | "redirect_agent"
    reason: str
    message: str | None = None
    read_call: dict[str, Any] | None = None
    blocking_goals: tuple[str, ...] = ()
    audit: dict[str, Any] = field(default_factory=dict)


ExtractorCallable = Callable[[str, str, list[dict[str, Any]]], tuple[dict[str, Any], dict[str, Any]]]


def _extract_json_object(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if not raw:
        return {}
    # Strip markdown fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    if fenced:
        raw = fenced.group(1).strip()
    else:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            raw = raw[start : end + 1]
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, dict) else {}


def make_litellm_extractor(llm: str, llm_args: Mapping[str, Any] | None) -> ExtractorCallable:
    """Create a lightweight JSON goal-delta extractor sharing the agent's model transport."""
    from tau2.utils import llm_utils

    base_args = copy.deepcopy(dict(llm_args or {}))
    # Cap extractor output tightly so it stays lightweight and fast.
    base_args["max_tokens"] = min(int(base_args.get("max_tokens", 1024)), 1024)
    base_args["temperature"] = 0

    def extract(
        user_text: str,
        last_assistant_text: str,
        current_ledger: list[dict[str, Any]],
        observed_orders: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        t0 = time.perf_counter()
        user_payload = {
            "last_assistant_message": (last_assistant_text or "")[:600],
            "new_user_messages_since_last_sync": user_text,
            "observed_orders": observed_orders or [],
            "current_tracked_goals": current_ledger,
        }
        messages = [
            {"role": "system", "content": EXTRACTOR_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        meta: dict[str, Any] = {"ok": False, "elapsed_ms": 0.0, "usage": {}}
        try:
            response = llm_utils.completion(model=llm, messages=messages, **base_args)
            content = ""
            if getattr(response, "choices", None):
                content = response.choices[0].message.content or ""
            usage_obj = getattr(response, "usage", None)
            if usage_obj is not None:
                meta["usage"] = {
                    "prompt_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0),
                    "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0),
                }
            parsed = _extract_json_object(content)
            meta["ok"] = True
            meta["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return parsed, meta
        except Exception as exc:
            meta["error"] = f"{type(exc).__name__}: {exc}"
            meta["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return {}, meta

    return extract


class RetailGraphController:
    """Connects dialogue goal tracking + dependency_planner to TauRetailACGAgent."""

    def __init__(
        self,
        agent,
        *,
        mode: str = "incremental",
        extractor: ExtractorCallable | None = None,
        max_redirects_per_turn: int = 2,
    ):
        if mode not in {"full", "incremental"}:
            raise ValueError(f"unsupported graph controller mode: {mode}")
        self.agent = agent
        self.mode = mode
        self.max_redirects_per_turn = max(1, int(max_redirects_per_turn))
        self.extractor = extractor or make_litellm_extractor(agent.llm, agent.llm_args)

        self.specs_by_tool: dict[str, dict[str, Any]] = {}
        for tool_name, entry in (agent.recovery_manifest.get("tools") or {}).items():
            if entry.get("effect_spec"):
                self.specs_by_tool[tool_name] = copy.deepcopy(dict(agent._load_spec(entry, None)))

        planner_cls = (
            FullRecomputeDependencyPlanner
            if mode == "full"
            else PersistentIncrementalDependencyPlanner
        )
        self.planner = planner_cls(
            agent.recovery_manifest,
            self._project_witnesses,
            effect_specs_by_tool=self.specs_by_tool,
        )
        self.goals: dict[str, TrackedGoal] = {}
        self._goal_seq = 0
        self._turn_seq = 0
        self._pending_user_turns: list[dict[str, Any]] = []
        self._known_user_order_ids: list[str] = []
        self._dispatched_read_keys: set[str] = set()
        self._planner_initialized = False
        self.last_report: AnalysisReport | None = None
        self.extractor_calls = 0
        self.extractor_total_tokens = 0
        self.extractor_elapsed_ms = 0.0
        self.conflict_redirects = 0
        self.shared_reads_dispatched = 0

    def _observed_snapshot(self) -> dict[str, Any]:
        """Strict observed-only view of state_cache; NEVER leaks unobserved DB rows."""
        a = self.agent
        snapshot: dict[str, Any] = {}
        for col, ids in (
            ("users", a.observed_user_ids),
            ("orders", a.observed_order_ids),
            ("products", a.observed_product_ids),
            ("items", a.observed_item_ids),
        ):
            src = a.state_cache.get(col) or {}
            snapshot[col] = {
                str(k): copy.deepcopy(v) for k, v in src.items() if str(k) in ids
            }
        return snapshot

    def _project_witnesses(
        self, option: ObligationOption, state_cache: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        a = self.agent
        if option.effect_spec.get('native_tool_binding'):
            # Hypothetical DB patches have no generated observation mapping contract.
            # Never substitute current facts for a changed hypothetical state.
            if state_cache == self._observed_snapshot():
                return a.maintenance.project(option.tool_name, option.known_arguments).fields
            # Counterfactual projection uses declared read-result/state mappings.
            # It never writes predictions into observations or issues real reads.
            from ..executable_spec import project_bundle
            from ..manifest import extract_path
            ext = getattr(a.maintenance, 'extensions', a.maintenance)
            bundle = ext.bundles[option.tool_name]
            observations = copy.deepcopy(ext.observations)
            for row in observations:
                patches = a.native_state_patch_contracts.get(row['tool'], [])
                if not patches:
                    row['valid'] = False  # No declared inverse mapping: do not reuse real facts as hypothetical ones.
                for patch in patches:
                    collection = patch['collection']
                    if state_cache.get(collection) == self._observed_snapshot().get(collection):
                        continue
                    try:
                        key = str(extract_path(row['result'], patch['key_path']))
                        # Only a whole-record mapping is invertible without guessing.
                        if patch['value_path'] != '$':
                            row['valid'] = False
                        elif key in state_cache.get(collection, {}):
                            row['result'] = copy.deepcopy(state_cache[collection][key])
                        else:
                            row['valid'] = False
                    except (KeyError, ValueError, TypeError):
                        row['valid'] = False
            return project_bundle(bundle, option.known_arguments, observations,
                context={'authenticated_user_id': a.presented_user_id},
                task_values=ext._values_for(option.tool_name, bundle, option.known_arguments)).fields
        required = list(
            option.effect_spec.get("execution_metadata", {}).get("required_witnesses", [])
        )
        return project_retail_witnesses(
            db=state_cache,
            required_witnesses=required,
            arguments=option.known_arguments,
            authenticated_user_id=a.presented_user_id,
            observed_user_ids=set(a.observed_user_ids),
            observed_order_ids=set(a.observed_order_ids),
            observed_product_ids=set(a.observed_product_ids),
            observed_item_ids=set(a.observed_item_ids),
            committed_receipts=set(a.committed_receipts),
        ).fields

    def _next_goal_id(self, prefix: str) -> str:
        self._goal_seq += 1
        return f"{prefix}_{self._goal_seq}"

    def _ledger_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "id": g.goal_id,
                "tool": g.tool_name,
                "scope_mode": g.scope_mode,
                "order_id": g.order_id,
                "user_id": g.user_id,
                "conditional": g.conditional,
                "status": g.status,
                "note": g.note,
            }
            for g in self.goals.values()
            if g.status == STATUS_PENDING
        ]

    def _find_duplicate_goal(
        self, tool_name: str, scope_mode: str, order_id: str | None
    ) -> TrackedGoal | None:
        for g in self.goals.values():
            if g.status != STATUS_PENDING or g.tool_name != tool_name:
                continue
            if scope_mode == SCOPE_EXPLICIT and order_id and g.order_id == order_id:
                return g
            if scope_mode == SCOPE_CURRENT_USER and g.scope_mode == SCOPE_CURRENT_USER:
                return g
            if (
                scope_mode in {SCOPE_ALL_PENDING_ORDERS, SCOPE_ALL_DELIVERED_ORDERS}
                and g.scope_mode == scope_mode
                and g.parent_template_id is None
            ):
                return g
            if (
                scope_mode == SCOPE_UNSPECIFIED_ORDER
                and g.scope_mode == SCOPE_UNSPECIFIED_ORDER
                and g.order_id is None
            ):
                return g
        return None

    def _absorb_unspecified_placeholder(
        self, tool_name: str, scope_mode: str, order_id: str | None, conditional: bool, note: str
    ) -> TrackedGoal | None:
        """Upgrade an existing unspecified_order placeholder when a concrete order_id arrives."""
        if scope_mode == SCOPE_EXPLICIT and order_id:
            for g in self.goals.values():
                if (
                    g.status == STATUS_PENDING
                    and g.tool_name == tool_name
                    and g.scope_mode == SCOPE_UNSPECIFIED_ORDER
                    and g.order_id is None
                ):
                    g.scope_mode = SCOPE_EXPLICIT
                    g.order_id = order_id
                    g.known_arguments["order_id"] = order_id
                    if g.conditional and not conditional:
                        g.conditional = False
                    if note:
                        g.note = note
                    return g
        elif scope_mode in {SCOPE_ALL_PENDING_ORDERS, SCOPE_ALL_DELIVERED_ORDERS}:
            # Replace an older unspecified_order placeholder for the same tool with the collection template
            for g in self.goals.values():
                if (
                    g.status == STATUS_PENDING
                    and g.tool_name == tool_name
                    and g.scope_mode == SCOPE_UNSPECIFIED_ORDER
                    and g.order_id is None
                ):
                    g.scope_mode = scope_mode
                    if g.conditional and not conditional:
                        g.conditional = False
                    if note:
                        g.note = note
                    return g
        return None

    def on_user_message(self, user_text: str, last_assistant_text: str) -> None:
        """Buffer non-CONFIRM user messages lazily; zero LLM latency on read/clarify/stop turns."""
        if not user_text or user_text.strip() == "CONFIRM":
            return
        self._turn_seq += 1
        self._pending_user_turns.append(
            {
                "turn": self._turn_seq,
                "last_assistant": (last_assistant_text or "")[:600],
                "user": user_text,
            }
        )

    def _call_extractor(
        self,
        combined_user_text: str,
        last_assistant_text: str,
        ledger: list[dict[str, Any]],
        observed_orders: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            return self.extractor(
                combined_user_text, last_assistant_text, ledger, observed_orders
            )
        except TypeError:
            # Backward-compatible with 3-argument custom/test extractors
            return self.extractor(combined_user_text, last_assistant_text, ledger)

    def flush_pending_user_messages(self) -> None:
        """Run one batched goal-delta extraction for all buffered user messages before a write check."""
        if not self._pending_user_turns:
            return
        batch = list(self._pending_user_turns)
        self._pending_user_turns.clear()

        if len(batch) == 1:
            combined_user_text = batch[0]["user"]
        else:
            combined_user_text = "\n\n".join(
                f"[User Turn {item['turn']}]: {item['user']}" for item in batch
            )
        last_assistant_text = batch[-1]["last_assistant"]
        snapshot = self._observed_snapshot()
        observed_orders = [
            {
                "order_id": oid,
                "status": rec.get("status"),
                "items": [str(it.get("name") or it.get("item_id")) for it in (rec.get("items") or [])],
            }
            for oid, rec in sorted((snapshot.get("orders") or {}).items())
            if isinstance(rec, Mapping)
        ]

        delta, meta = self._call_extractor(
            combined_user_text, last_assistant_text, self._ledger_summary(), observed_orders
        )
        self.extractor_calls += 1
        self.extractor_elapsed_ms += float(meta.get("elapsed_ms", 0.0) or 0.0)
        usage = meta.get("usage") or {}
        self.extractor_total_tokens += int(usage.get("total_tokens", 0) or 0)

        self._apply_goal_delta(delta, batch, meta)

    def _apply_goal_delta(self, delta, batch, meta):
        usage = meta.get("usage") or {}
        status_changes: list[dict[str, Any]] = []
        added_ids: list[str] = []

        for item in delta.get("add") or []:
            if not isinstance(item, Mapping):
                continue
            tool = str(item.get("tool") or "").strip()
            if tool not in RETAIL_WRITE_TOOLS:
                continue
            order_id = canonical_order_id(item.get("order_id"))
            scope_mode = str(item.get("scope_mode") or "").strip()
            if tool == "modify_user_address":
                scope_mode = SCOPE_CURRENT_USER
                order_id = None
            elif order_id:
                scope_mode = SCOPE_EXPLICIT
            elif scope_mode not in VALID_SCOPE_MODES:
                scope_mode = SCOPE_UNSPECIFIED_ORDER

            conditional = bool(item.get("conditional", False))
            note = str(item.get("note") or "")[:160]
            existing = self._find_duplicate_goal(tool, scope_mode, order_id)
            if existing is not None:
                if existing.conditional and not conditional:
                    existing.conditional = False
                continue
            absorbed = self._absorb_unspecified_placeholder(tool, scope_mode, order_id, conditional, note)
            if absorbed is not None:
                status_changes.append({"goal_id": absorbed.goal_id, "change": f"grounded_to_{scope_mode}:{order_id}"})
                continue
            gid = self._next_goal_id("g")
            known_args: dict[str, Any] = {}
            if order_id:
                known_args["order_id"] = order_id
            if tool == "modify_user_address" and self.agent.presented_user_id:
                known_args["user_id"] = self.agent.presented_user_id
            self.goals[gid] = TrackedGoal(
                goal_id=gid,
                tool_name=tool,
                scope_mode=scope_mode,
                order_id=order_id,
                user_id=self.agent.presented_user_id if tool == "modify_user_address" else None,
                conditional=conditional,
                status=STATUS_PENDING,
                known_arguments=known_args,
                note=note,
                source_turn=int(item.get("source_turn", batch[-1]["turn"])),
            )
            added_ids.append(gid)

        for gid in delta.get("confirm_needed") or []:
            g = self.goals.get(str(gid))
            if g is not None and g.status == STATUS_PENDING and g.conditional:
                g.conditional = False
                status_changes.append({"goal_id": g.goal_id, "change": "conditional_to_mandatory"})

        for gid in delta.get("mark_not_needed") or []:
            self._set_goal_status_cascade(str(gid), STATUS_NOT_NEEDED, status_changes)

        for gid in delta.get("mark_cancelled") or []:
            self._set_goal_status_cascade(str(gid), STATUS_CANCELLED_BY_USER, status_changes)

        self._ground_templates_from_observations()
        superseded = self._reconcile_spec_falsified_goals()
        status_changes.extend(superseded)
        report, _ = self._sync_planner()
        self.agent._append_audit(
            {
                "decision": "graph_goal_delta" if meta.get("inline") else "graph_goal_extraction",
                "mode": self.mode,
                "turn": batch[-1]["turn"],
                "buffered_turns": [item["turn"] for item in batch],
                "extractor_ok": bool(meta.get("ok")),
                "extractor_error": meta.get("error"),
                "extractor_elapsed_ms": meta.get("elapsed_ms", 0.0),
                "extractor_usage": usage,
                "added_goals": added_ids,
                "status_changes": status_changes,
                "active_goal_count": sum(1 for g in self.goals.values() if g.status == STATUS_PENDING),
                "hard_precedence_edges": list(report.hard_precedence_edges) if report else [],
                "uncertainty_holds": report.uncertainty_holds if report else {},
            }
        )

    def _set_goal_status_cascade(
        self,
        goal_id: str,
        new_status: str,
        status_changes: list[dict[str, Any]],
    ) -> None:
        g = self.goals.get(goal_id)
        if g is None or g.status != STATUS_PENDING:
            return
        g.status = new_status
        status_changes.append({"goal_id": g.goal_id, "status": new_status})
        # If a template goal is cancelled/not_needed, also update its still-pending grounded children
        for child in self.goals.values():
            if child.parent_template_id == goal_id and child.status == STATUS_PENDING:
                child.status = new_status
                status_changes.append({"goal_id": child.goal_id, "status": new_status})

    def _ground_templates_from_observations(self) -> list[str]:
        """Deterministically expand observed user/order IDs onto template obligations."""
        created_or_updated: list[str] = []
        a = self.agent
        snapshot = self._observed_snapshot()

        # Bind current_user goals once authenticated user is known
        if a.presented_user_id:
            for g in self.goals.values():
                if (
                    g.status == STATUS_PENDING
                    and g.scope_mode == SCOPE_CURRENT_USER
                    and not g.user_id
                ):
                    g.user_id = a.presented_user_id
                    g.known_arguments["user_id"] = a.presented_user_id
                    created_or_updated.append(g.goal_id)

        # Expand all_pending_orders / all_delivered_orders onto observed matching orders
        templates = [
            g
            for g in list(self.goals.values())
            if g.status == STATUS_PENDING
            and g.parent_template_id is None
            and g.scope_mode in {SCOPE_ALL_PENDING_ORDERS, SCOPE_ALL_DELIVERED_ORDERS}
        ]
        for tmpl in templates:
            want_status = "pending" if tmpl.scope_mode == SCOPE_ALL_PENDING_ORDERS else "delivered"
            for oid, order_rec in sorted((snapshot.get("orders") or {}).items()):
                if not isinstance(order_rec, Mapping):
                    continue
                if order_rec.get("status") != want_status:
                    continue
                already = any(
                    g.tool_name == tmpl.tool_name
                    and g.order_id == oid
                    and g.status in {STATUS_PENDING, STATUS_COMPLETED, STATUS_NOT_NEEDED, STATUS_CANCELLED_BY_USER}
                    for g in self.goals.values()
                )
                if already:
                    continue
                cid = self._next_goal_id("g")
                self.goals[cid] = TrackedGoal(
                    goal_id=cid,
                    tool_name=tmpl.tool_name,
                    scope_mode=SCOPE_EXPLICIT,
                    order_id=oid,
                    conditional=tmpl.conditional,
                    status=STATUS_PENDING,
                    known_arguments={"order_id": oid},
                    note=f"grounded from {tmpl.goal_id}: {tmpl.note}",
                    source_turn=tmpl.source_turn,
                    parent_template_id=tmpl.goal_id,
                )
                created_or_updated.append(cid)

        return created_or_updated

    def _required_order_statuses_from_spec(self, tool_name: str) -> set[str]:
        """Extract required order_status values directly from the fixed Lambda effect spec."""
        spec = self.specs_by_tool.get(tool_name)
        entry = (self.agent.recovery_manifest.get("tools") or {}).get(tool_name)
        if not spec or not entry:
            return set()
        schema_id = str(entry.get("effect_schema") or "")
        effect = (spec.get("effects") or {}).get(schema_id) or {}
        allowed: set[str] = set()
        for pol in effect.get("policies") or []:
            expr = pol.get("expression") if isinstance(pol, Mapping) else pol
            if not isinstance(expr, Mapping):
                continue
            op = expr.get("op")
            args = expr.get("args") or []
            if len(args) != 2:
                continue
            atoms = [a.get("atom") for a in args if isinstance(a, Mapping) and "atom" in a]
            consts = [a.get("const") for a in args if isinstance(a, Mapping) and "const" in a]
            if atoms == ["order_status"] and len(consts) == 1:
                val = consts[0]
                if op == "eq" and isinstance(val, str):
                    allowed.add(val)
                elif op == "in" and isinstance(val, list):
                    allowed.update(str(v) for v in val)
        return allowed

    def _tool_argument_signature(self, tool_name: str) -> frozenset[str]:
        """Return declared argument_bindings keys from the fixed Lambda spec."""
        spec = self.specs_by_tool.get(tool_name)
        entry = (self.agent.recovery_manifest.get("tools") or {}).get(tool_name)
        if not spec or not entry:
            return frozenset()
        schema_id = str(entry.get("effect_schema") or "")
        effect = (spec.get("effects") or {}).get(schema_id) or {}
        return frozenset((effect.get("argument_bindings") or {}).keys())

    def _reconcile_spec_falsified_goals(self) -> list[dict[str, Any]]:
        """Supersede pending goals whose fixed-Lambda order_status precondition is provably
        falsified by observed order records AND a compatible replacement goal is active/completed."""
        changes: list[dict[str, Any]] = []
        snapshot = self._observed_snapshot()
        observed_orders = {
            canonical_order_id(k): v
            for k, v in (snapshot.get("orders") or {}).items()
            if isinstance(v, Mapping) and canonical_order_id(k)
        }
        if not observed_orders:
            return changes

        all_known_observed = bool(self._known_user_order_ids) and all(
            oid in observed_orders for oid in self._known_user_order_ids
        )
        observed_statuses = {str(rec.get("status") or "") for rec in observed_orders.values()}

        for g in list(self.goals.values()):
            if g.status != STATUS_PENDING:
                continue
            req_statuses = self._required_order_statuses_from_spec(g.tool_name)
            if not req_statuses:
                continue
            g_sig = self._tool_argument_signature(g.tool_name)

            # Case A: Explicit order_id whose observed status directly refutes fixed-Lambda precondition,
            # and a same-order compatible tool (same argument signature, valid status) is active/completed.
            if g.order_id and g.order_id in observed_orders:
                actual_status = str(observed_orders[g.order_id].get("status") or "")
                if actual_status and actual_status not in req_statuses:
                    replacement = next(
                        (
                            other
                            for other in self.goals.values()
                            if other.goal_id != g.goal_id
                            and other.order_id == g.order_id
                            and other.status in {STATUS_PENDING, STATUS_COMPLETED}
                            and other.tool_name != g.tool_name
                            and self._tool_argument_signature(other.tool_name) == g_sig
                        ),
                        None,
                    )
                    if replacement is not None:
                        g.status = STATUS_SUPERSEDED
                        rec = {
                            "goal_id": g.goal_id,
                            "status": STATUS_SUPERSEDED,
                            "superseded_by": replacement.goal_id,
                            "reason": f"fixed_lambda_status_falsified:{actual_status}_not_in_{sorted(req_statuses)}",
                        }
                        changes.append(rec)
                        self.agent._append_audit({"decision": "graph_goal_superseded", **rec})
                        continue

            # Case B: Unspecified-order initial guess whose required order_status exists on ZERO
            # observed user orders (ONLY once ALL known user orders have been observed), AND a
            # compatible tool (same argument signature) is active/completed on an observed order.
            if (
                g.scope_mode == SCOPE_UNSPECIFIED_ORDER
                and g.order_id is None
                and all_known_observed
                and not (req_statuses & observed_statuses)
            ):
                replacement = next(
                    (
                        other
                        for other in self.goals.values()
                        if other.goal_id != g.goal_id
                        and other.order_id in observed_orders
                        and other.status in {STATUS_PENDING, STATUS_COMPLETED}
                        and other.tool_name != g.tool_name
                        and self._tool_argument_signature(other.tool_name) == g_sig
                    ),
                    None,
                )
                if replacement is not None:
                    g.status = STATUS_SUPERSEDED
                    rec = {
                        "goal_id": g.goal_id,
                        "status": STATUS_SUPERSEDED,
                        "superseded_by": replacement.goal_id,
                        "reason": f"fixed_lambda_no_matching_order_status:{sorted(req_statuses)}",
                    }
                    changes.append(rec)
                    self.agent._append_audit({"decision": "graph_goal_superseded", **rec})
        return changes

    def on_tool_observed(
        self, call_name: str, call_args: Mapping[str, Any], result: Any, *, error: bool
    ) -> None:
        """Update observed entity registry, mark completed writes, and sync graph."""
        if error:
            return
        updated_entities: dict[tuple[str, str], Mapping[str, Any]] = {}
        snapshot = self._observed_snapshot()

        if call_name == "get_user_details" and isinstance(result, Mapping):
            uid = result.get("user_id")
            if uid is not None and str(uid) in snapshot.get("users", {}):
                updated_entities[("users", str(uid))] = snapshot["users"][str(uid)]
            orders_list = result.get("orders")
            if isinstance(orders_list, list):
                for oid in orders_list:
                    s_oid = canonical_order_id(oid)
                    if not s_oid:
                        continue
                    if s_oid not in self._known_user_order_ids:
                        self._known_user_order_ids.append(s_oid)

        if call_name == "get_order_details" and isinstance(result, Mapping):
            oid = result.get("order_id")
            if oid is not None and str(oid) in snapshot.get("orders", {}):
                updated_entities[("orders", str(oid))] = snapshot["orders"][str(oid)]

        completed_ids: list[str] = []
        if call_name in RETAIL_WRITE_TOOLS:
            target_order = canonical_order_id(call_args.get("order_id")) or ""
            target_user = str(call_args.get("user_id") or "")
            if target_order and target_order in snapshot.get("orders", {}):
                updated_entities[("orders", target_order)] = snapshot["orders"][target_order]
            if target_user and target_user in snapshot.get("users", {}):
                updated_entities[("users", target_user)] = snapshot["users"][target_user]

            for g in self.goals.values():
                if g.status != STATUS_PENDING or g.tool_name != call_name:
                    continue
                if target_order and (g.order_id == target_order or (g.scope_mode == SCOPE_UNSPECIFIED_ORDER and g.order_id is None)):
                    g.order_id = target_order
                    g.known_arguments.update(graph_arguments(call_args))
                    g.status = STATUS_COMPLETED
                    completed_ids.append(g.goal_id)
                elif call_name == "modify_user_address" and (not target_user or g.user_id in {None, target_user}):
                    g.user_id = target_user or g.user_id
                    g.known_arguments.update(copy.deepcopy(dict(call_args)))
                    g.status = STATUS_COMPLETED
                    completed_ids.append(g.goal_id)

        self._ground_templates_from_observations()
        self._reconcile_spec_falsified_goals()
        self._sync_planner(state_patches=updated_entities or None)
        if completed_ids:
            self.agent._append_audit(
                {
                    "decision": "graph_obligation_completed",
                    "mode": self.mode,
                    "tool": call_name,
                    "completed_goals": completed_ids,
                }
            )

    def _build_planner_obligations(
        self,
        extra_calls: list[tuple[str, Mapping[str, Any]]] | None = None,
        *, include_completed: bool = False,
    ) -> tuple[list[Obligation], dict[int, str]]:
        """Convert active grounded TrackedGoals (+ proposed write calls) into planner Obligations."""
        obligations: list[Obligation] = []
        call_to_oid: dict[int, str] = {}
        recovery_tools = self.agent.recovery_manifest.get("tools") or {}

        # Active concrete/grounded tracked goals (skip unexpanded collection templates once children exist,
        # or keep unexpanded template only when it has no grounded children yet).
        template_has_children = {
            g.parent_template_id
            for g in self.goals.values()
            if g.parent_template_id is not None
        }
        active_tracked: list[TrackedGoal] = []
        for g in self.goals.values():
            if g.status != STATUS_PENDING and not (include_completed and g.status == 'completed'):
                continue
            if g.scope_mode in {SCOPE_ALL_PENDING_ORDERS, SCOPE_ALL_DELIVERED_ORDERS} and g.goal_id in template_has_children:
                continue
            if g.tool_name not in recovery_tools or g.tool_name not in self.specs_by_tool:
                continue
            active_tracked.append(g)

        # Match proposed mutating calls to existing tracked goals (grounding known args) or create temp obligations
        temp_goals: list[TrackedGoal] = []
        for idx, (tool_name, args) in enumerate(extra_calls or []):
            if tool_name not in recovery_tools or tool_name not in self.specs_by_tool:
                continue
            args = graph_arguments(args)
            target_order = str(args.get("order_id") or "")
            target_user = str(args.get("user_id") or "")
            matched: TrackedGoal | None = None
            for g in active_tracked:
                if g.tool_name != tool_name:
                    continue
                if target_order and g.order_id == target_order:
                    matched = g
                    break
                if tool_name == "modify_user_address" and g.scope_mode == SCOPE_CURRENT_USER:
                    matched = g
                    break
            if matched is None and target_order:
                for g in active_tracked:
                    if g.tool_name == tool_name and g.scope_mode == SCOPE_UNSPECIFIED_ORDER and g.order_id is None:
                        g.order_id = target_order
                        g.scope_mode = SCOPE_EXPLICIT
                        g.known_arguments["order_id"] = target_order
                        matched = g
                        break
            if matched is not None:
                matched.known_arguments = {**matched.known_arguments, **copy.deepcopy(dict(args))}
                call_to_oid[idx] = matched.goal_id
            else:
                temp_id = f"proposed_{idx}_{tool_name}"
                tg = TrackedGoal(
                    goal_id=temp_id,
                    tool_name=tool_name,
                    scope_mode=SCOPE_EXPLICIT if target_order else SCOPE_CURRENT_USER,
                    order_id=target_order or None,
                    user_id=target_user or None,
                    conditional=False,
                    status=STATUS_PENDING,
                    known_arguments=copy.deepcopy(dict(args)),
                )
                temp_goals.append(tg)
                call_to_oid[idx] = temp_id

        for g in [*active_tracked, *temp_goals]:
            entry = recovery_tools[g.tool_name]
            spec = self.specs_by_tool[g.tool_name]
            schema_id = str(entry["effect_schema"])
            expected_args = set(
                (spec.get("effects") or {}).get(schema_id, {}).get("argument_bindings", {}).keys()
            )
            missing = tuple(sorted(expected_args - set(g.known_arguments.keys())))
            opt = ObligationOption(
                option_id=f"opt_{g.goal_id}",
                tool_name=g.tool_name,
                schema_id=schema_id,
                effect_spec=spec,
                known_arguments=copy.deepcopy(g.known_arguments),
                missing_arguments=missing,
                predicted_transition=entry.get("predicted_transition"),
                fulfills_goal_kind=g.tool_name,
                evidence_revision=(json.dumps(self.agent.maintenance.project(g.tool_name, g.known_arguments).fields,
                    sort_keys=True, default=str) if spec.get('native_tool_binding') else None),
            )
            obligations.append(
                Obligation(
                    obligation_id=g.goal_id,
                    options=(opt,),
                    goal_kind=g.tool_name,
                    conditional=g.conditional,
                    status=STATUS_PENDING,
                )
            )
        return obligations, call_to_oid

    def _build_read_candidates(self) -> list[ReadCandidate]:
        """Build entity-scoped non-mutating read candidates strictly from observed IDs."""
        a = self.agent
        reads: list[ReadCandidate] = []
        if a.presented_user_id and a.presented_user_id not in a.observed_user_ids:
            uid = a.presented_user_id
            reads.append(
                ReadCandidate(
                    read_id=f"read_user:{uid}",
                    tool_name="get_user_details",
                    arguments={"user_id": uid},
                    provides_atoms=(
                        f"users:{uid}:user_observed",
                        f"users:{uid}:payment_method_owned",
                        f"users:{uid}:gift_card_sufficient",
                    ),
                    cost=1.0,
                )
            )
        candidate_orders: set[str] = set(self._known_user_order_ids)
        for g in self.goals.values():
            if g.status == STATUS_PENDING and g.order_id:
                candidate_orders.add(g.order_id)
        for oid in sorted(candidate_orders):
            if oid not in a.observed_order_ids:
                reads.append(
                    ReadCandidate(
                        read_id=f"read_order:{oid}",
                        tool_name="get_order_details",
                        arguments={"order_id": oid},
                        provides_atoms=(
                            f"orders:{oid}:order_observed",
                            f"orders:{oid}:order_status",
                            f"orders:{oid}:order_user_id",
                        ),
                        cost=1.0,
                    )
                )
        # Strictly from already-observed orders, collect missing product details needed
        # by pending item-modification / exchange goals (never reads hidden DB).
        product_ids_needed: set[str] = set()
        orders_cache = a.state_cache.get("orders", {}) if isinstance(a.state_cache, Mapping) else {}
        for g in self.goals.values():
            if g.status != STATUS_PENDING or g.tool_name not in {
                "modify_pending_order_items",
                "exchange_delivered_order_items",
            }:
                continue
            oid = g.order_id or g.known_arguments.get("order_id")
            if not oid or oid not in a.observed_order_ids:
                continue
            order_rec = orders_cache.get(oid)
            if not isinstance(order_rec, Mapping):
                continue
            order_items = order_rec.get("items") or []
            requested_ids = set(g.known_arguments.get("item_ids") or [])
            if requested_ids:
                for it in order_items:
                    if isinstance(it, Mapping) and str(it.get("item_id")) in requested_ids and it.get("product_id"):
                        product_ids_needed.add(str(it["product_id"]))
            else:
                distinct_pids = {
                    str(it["product_id"])
                    for it in order_items
                    if isinstance(it, Mapping) and it.get("product_id")
                }
                if len(distinct_pids) == 1:
                    product_ids_needed.update(distinct_pids)
        for pid in sorted(product_ids_needed):
            if pid not in a.observed_product_ids:
                reads.append(
                    ReadCandidate(
                        read_id=f"read_product:{pid}",
                        tool_name="get_product_details",
                        arguments={"product_id": pid},
                        provides_atoms=(
                            f"products:{pid}:product_observed",
                            "product_observed",
                            "variant_availability",
                        ),
                        cost=1.0,
                    )
                )
        return reads

    def _sync_planner(
        self,
        *,
        state_patches: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
        extra_calls: list[tuple[str, Mapping[str, Any]]] | None = None,
    ) -> tuple[AnalysisReport, dict[int, str]]:
        snapshot = self._observed_snapshot()
        obligations, call_to_oid = self._build_planner_obligations(extra_calls=extra_calls)
        reads = self._build_read_candidates()

        if not self._planner_initialized or self.mode == "full":
            report = self.planner.set_state(snapshot, obligations, reads)
            self._planner_initialized = True
        else:
            existing_ids = set(self.planner.obligations.keys())
            new_by_id = {ob.obligation_id: ob for ob in obligations}
            removed = sorted(existing_ids - set(new_by_id.keys()))
            upserted = [
                ob
                for oid, ob in sorted(new_by_id.items())
                if oid not in self.planner.obligations or self.planner.obligations[oid] != ob
            ]
            report = self.planner.apply_update(
                state_patches=state_patches,
                upsert_obligations=upserted or None,
                remove_obligation_ids=removed or None,
                read_candidates=reads,
            )
        self.last_report = report
        return report, call_to_oid

    def _has_unobserved_orders_for_templates(self) -> ReadCandidate | None:
        """If an all_pending_orders template exists and some user orders aren't observed yet, read one."""
        has_all_template = any(
            g.status == STATUS_PENDING
            and g.scope_mode in {SCOPE_ALL_PENDING_ORDERS, SCOPE_ALL_DELIVERED_ORDERS}
            for g in self.goals.values()
        )
        if not has_all_template:
            return None
        for oid in self._known_user_order_ids:
            if oid not in self.agent.observed_order_ids:
                rkey = f"get_order_details:{oid}"
                if rkey not in self._dispatched_read_keys:
                    return ReadCandidate(
                        read_id=f"read_order:{oid}",
                        tool_name="get_order_details",
                        arguments={"order_id": oid},
                        provides_atoms=(
                            f"orders:{oid}:order_observed",
                            f"orders:{oid}:order_status",
                            f"orders:{oid}:order_user_id",
                        ),
                        cost=1.0,
                    )
        return None

    def check_before_confirmation(
        self,
        mutating_calls: list[Any],
    ) -> PreConfirmDecision:
        """Flush buffered user dialogue lazily, then run graph check BEFORE native confirmation."""
        self.flush_pending_user_messages()
        extra_calls = [(call.name, copy.deepcopy(call.arguments)) for call in mutating_calls]
        report, call_to_oid = self._sync_planner(extra_calls=extra_calls)

        # Check if any proposed write call is blocked by hard precedence, uncertainty hold, or cycle
        for idx, call in enumerate(mutating_calls):
            oid = call_to_oid.get(idx)
            if oid is None:
                continue

            hard_blockers = report.deferred_by_hard_order.get(oid, ())
            uncertain_blockers = report.deferred_by_uncertainty.get(oid, ())
            in_cycle = oid in report.blocked_by_cycle

            if not (hard_blockers or uncertain_blockers or in_cycle):
                continue

            blockers = tuple(hard_blockers or uncertain_blockers or report.blocked_by_cycle)

            # First check if a shared witness read can immediately gather missing evidence
            rec_read = report.recommended_read or self._has_unobserved_orders_for_templates()
            if rec_read is not None:
                rkey = f"{rec_read.tool_name}:{json.dumps(rec_read.arguments, sort_keys=True)}"
                if rkey not in self._dispatched_read_keys:
                    self._dispatched_read_keys.add(rkey)
                    self.shared_reads_dispatched += 1
                    audit = {
                        "decision": "graph_pre_confirm_dispatch_read",
                        "mode": self.mode,
                        "proposed_tool": call.name,
                        "proposed_args": copy.deepcopy(call.arguments),
                        "blocking_goals": list(blockers),
                        "read_tool": rec_read.tool_name,
                        "read_args": copy.deepcopy(rec_read.arguments),
                        "planner_counters": self.planner.counters.as_dict(),
                    }
                    self.agent._append_audit(audit)
                    return PreConfirmDecision(
                        action="dispatch_read",
                        reason="shared_read_before_conflicting_write",
                        read_call={"tool": rec_read.tool_name, "arguments": copy.deepcopy(rec_read.arguments)},
                        blocking_goals=blockers,
                        audit=audit,
                    )

            # Otherwise redirect the main agent internally BEFORE asking the user for confirmation
            blocker_descs = []
            for bid in blockers:
                bg = self.goals.get(bid)
                if bg is not None:
                    scope_str = bg.order_id or bg.user_id or bg.scope_mode
                    cond_str = " (conditional - verify first whether needed)" if bg.conditional else ""
                    blocker_descs.append(f"{bg.goal_id}: {bg.tool_name} on {scope_str}{cond_str}")
                else:
                    blocker_descs.append(bid)

            if hard_blockers:
                kind = "hard_order_conflict"
                guidance = (
                    f"[ACG_DEPENDENCY_ORDER] Do NOT execute {call.name}({json.dumps(call.arguments, sort_keys=True)}) yet. "
                    f"Executing it would permanently close the following pending user requirement(s): "
                    f"{'; '.join(blocker_descs)}. "
                    f"Resolve or complete those requirement(s) first (or ask the user for any missing details needed for them) "
                    f"before proposing {call.name}."
                )
            elif uncertain_blockers:
                kind = "uncertainty_hold_conflict"
                guidance = (
                    f"[ACG_DEPENDENCY_CHECK] Hold {call.name}({json.dumps(call.arguments, sort_keys=True)}) until "
                    f"pending/conditional requirement(s) are verified: {'; '.join(blocker_descs)}. "
                    f"If those requirement(s) turn out to need modification, complete them first; "
                    f"if the user confirms they are not needed, then proceed with {call.name}."
                )
            else:
                kind = "hard_cycle_conflict"
                guidance = (
                    f"[ACG_DEPENDENCY_CONFLICT] The pending requirements {'; '.join(blocker_descs)} have mutually "
                    f"conflicting hard constraints. Ask the user to clarify which requirement should take priority."
                )

            self.conflict_redirects += 1
            audit = {
                "decision": "graph_pre_confirm_redirect",
                "mode": self.mode,
                "conflict_kind": kind,
                "proposed_tool": call.name,
                "proposed_args": copy.deepcopy(call.arguments),
                "blocking_goals": list(blockers),
                "planner_counters": self.planner.counters.as_dict(),
            }
            self.agent._append_audit(audit)
            return PreConfirmDecision(
                action="redirect_agent",
                reason=kind,
                message=guidance,
                blocking_goals=blockers,
                audit=audit,
            )

        audit = {
            "decision": "graph_pre_confirm_allow",
            "mode": self.mode,
            "proposed_tools": [c.name for c in mutating_calls],
            "unblocked_frontier": list(report.ordering_unblocked_frontier),
            "planner_counters": self.planner.counters.as_dict(),
        }
        self.agent._append_audit(audit)
        return PreConfirmDecision(action="allow", reason="no_cross_goal_blocker", audit=audit)

    def summary_stats(self) -> dict[str, Any]:
        status_counts = {
            STATUS_PENDING: 0,
            STATUS_COMPLETED: 0,
            STATUS_NOT_NEEDED: 0,
            STATUS_CANCELLED_BY_USER: 0,
            STATUS_SUPERSEDED: 0,
        }
        for g in self.goals.values():
            if g.status in status_counts:
                status_counts[g.status] += 1
        return {
            "mode": self.mode,
            "extractor_calls": self.extractor_calls,
            "extractor_total_tokens": self.extractor_total_tokens,
            "extractor_elapsed_ms": round(self.extractor_elapsed_ms, 2),
            "conflict_redirects": self.conflict_redirects,
            "shared_reads_dispatched": self.shared_reads_dispatched,
            "goal_status_counts": status_counts,
            "planner_counters": self.planner.counters.as_dict(),
        }
