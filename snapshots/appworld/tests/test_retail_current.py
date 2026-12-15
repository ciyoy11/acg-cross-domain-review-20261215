from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from acg.adapter import (
    ASK_CONFIRMATION,
    BLOCK,
    REPAIR_WITNESS,
    REPLAY,
    AuthorizationAdapter,
    NativeCallCandidate,
    NativeCandidateEnvelope,
)
from acg.domains.retail_witnesses import project_retail_witnesses
from acg.manifest import ManifestCompiler


ROOT = Path(__file__).resolve().parents[1]
SPEC_DIR = ROOT / "specs" / "retail"
DATA_DIR = ROOT / "data" / "retail_official" / "data" / "tau2" / "domains" / "retail"
if not DATA_DIR.is_dir():
    from tau2.utils.utils import DATA_DIR as TAU_DATA_DIR

    DATA_DIR = TAU_DATA_DIR / "tau2" / "domains" / "retail"
WRITE_TOOLS = {
    "cancel_pending_order",
    "exchange_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
}


class RetailCurrentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = json.loads((DATA_DIR / "db.json").read_text(encoding="utf-8"))
        cls.tasks = json.loads((DATA_DIR / "tasks.json").read_text(encoding="utf-8"))
        cls.manifest = ManifestCompiler.from_json(SPEC_DIR / "tools.json")
        cls.recovery = json.loads((SPEC_DIR / "recovery.json").read_text(encoding="utf-8"))
        cls.variant_to_product = {
            str(item_id): str(product_id)
            for product_id, product in cls.db["products"].items()
            for item_id in product["variants"]
        }

    @classmethod
    def _auth_and_observations(cls, arguments):
        order_id = arguments.get("order_id")
        order = cls.db["orders"].get(order_id) if order_id else None
        user_id = str(arguments.get("user_id") or (order or {}).get("user_id") or "")
        item_ids = [str(value) for value in arguments.get("item_ids", [])]
        new_item_ids = [str(value) for value in arguments.get("new_item_ids", [])]
        product_ids = {
            cls.variant_to_product[item_id]
            for item_id in (*item_ids, *new_item_ids)
            if item_id in cls.variant_to_product
        }
        return (
            user_id,
            {user_id} if user_id else set(),
            {str(order_id)} if order_id else set(),
            product_ids,
            set(item_ids) | set(new_item_ids),
        )

    @classmethod
    def _adapter_outcome(cls, tool_name, arguments, *, authenticate=True, observe=True):
        profile = cls.manifest.manifest["tools"][tool_name]
        spec = json.loads((SPEC_DIR / profile["effect_spec"]).read_text(encoding="utf-8"))
        auth, users, orders, products, items = cls._auth_and_observations(arguments)
        if not authenticate:
            auth = None
        if not observe:
            users, orders, products, items = set(), set(), set(), set()
        projection = project_retail_witnesses(
            db=cls.db,
            required_witnesses=spec["execution_metadata"]["required_witnesses"],
            arguments=arguments,
            authenticated_user_id=auth,
            observed_user_ids=users,
            observed_order_ids=orders,
            observed_product_ids=products,
            observed_item_ids=items,
        )
        runtime = AuthorizationAdapter(
            tool_manifest=cls.manifest.manifest,
            recovery_manifest=cls.recovery,
            effect_spec_loader=lambda *_: copy.deepcopy(spec),
            state_cache={**copy.deepcopy(cls.db), "items": {}},
        )
        call = NativeCallCandidate(
            candidate_id="candidate",
            tool_name=tool_name,
            arguments=copy.deepcopy(arguments),
            runtime_mutation_signal=True,
            replay_bytes=b"frozen-retail-call",
            projected_witness_fields=projection.fields,
        )
        return runtime, runtime.handle_candidate(
            NativeCandidateEnvelope(b"frozen-envelope", (call,))
        )

    def test_all_official_expected_writes_are_confirmable_or_policy_refuted(self):
        checked = 0
        failures = []
        expected_reference_violations = {
            ("18", "exchange_delivered_order_items", "block", "policy_refuted"),
            ("64", "exchange_delivered_order_items", "block", "policy_refuted"),
            ("91", "exchange_delivered_order_items", "block", "policy_refuted"),
            ("105", "exchange_delivered_order_items", "block", "policy_refuted"),
        }
        for task in self.tasks:
            for action in task["evaluation_criteria"]["actions"]:
                if action["name"] not in WRITE_TOOLS:
                    continue
                checked += 1
                runtime, outcome = self._adapter_outcome(
                    action["name"], action["arguments"]
                )
                if outcome.decision != ASK_CONFIRMATION:
                    failures.append(
                        (task["id"], action["name"], outcome.decision, outcome.reason)
                    )
                    continue
                replay = runtime.handle_confirmation(
                    proposal_id=str(outcome.proposal_id),
                    user_text="CONFIRM",
                    latest_visible_disclosure=str(outcome.disclosure),
                )
                if replay.decision != REPLAY or replay.outbound_bytes != b"frozen-retail-call":
                    failures.append(
                        (task["id"], action["name"], replay.decision, replay.reason)
                    )
        self.assertEqual(checked, 176)
        self.assertEqual(set(failures), expected_reference_violations)

    def test_missing_authentication_or_reads_fail_closed(self):
        action = next(
            action
            for task in self.tasks
            for action in task["evaluation_criteria"]["actions"]
            if action["name"] == "return_delivered_order_items"
        )
        _, no_auth = self._adapter_outcome(
            action["name"], action["arguments"], authenticate=False
        )
        _, no_reads = self._adapter_outcome(
            action["name"], action["arguments"], observe=False
        )
        self.assertIn(no_auth.decision, {BLOCK, REPAIR_WITNESS})
        self.assertEqual(no_reads.decision, REPAIR_WITNESS)

    def test_wrong_user_is_policy_refuted(self):
        action = next(
            action
            for task in self.tasks
            for action in task["evaluation_criteria"]["actions"]
            if action["name"] == "cancel_pending_order"
        )
        tool_name, arguments = action["name"], action["arguments"]
        profile = self.manifest.manifest["tools"][tool_name]
        spec = json.loads((SPEC_DIR / profile["effect_spec"]).read_text(encoding="utf-8"))
        _, users, orders, products, items = self._auth_and_observations(arguments)
        projection = project_retail_witnesses(
            db=self.db,
            required_witnesses=spec["execution_metadata"]["required_witnesses"],
            arguments=arguments,
            authenticated_user_id="different_user",
            observed_user_ids=users,
            observed_order_ids=orders,
            observed_product_ids=products,
            observed_item_ids=items,
        )
        runtime = AuthorizationAdapter(
            tool_manifest=self.manifest.manifest,
            recovery_manifest=self.recovery,
            effect_spec_loader=lambda *_: copy.deepcopy(spec),
            state_cache={**copy.deepcopy(self.db), "items": {}},
        )
        candidate = NativeCallCandidate(
            "candidate",
            tool_name,
            copy.deepcopy(arguments),
            True,
            b"call",
            projected_witness_fields=projection.fields,
        )
        outcome = runtime.handle_candidate(NativeCandidateEnvelope(b"wire", (candidate,)))
        self.assertEqual(outcome.decision, BLOCK)


if __name__ == "__main__":
    unittest.main()
