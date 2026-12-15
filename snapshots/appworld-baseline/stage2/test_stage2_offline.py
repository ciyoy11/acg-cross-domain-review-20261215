"""Strictly sound offline verification suite for Stage 2 GuardV2 and ConfirmationV2."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

STAGE2 = Path(__file__).resolve().parent
if str(STAGE2) not in sys.path:
    sys.path.insert(0, str(STAGE2))

from confirmation_v2 import ConfirmationV2
from guard_v2 import Effect, GuardV2

MANIFEST_V2 = json.loads((STAGE2 / "appworld_tool_manifest_v2.json").read_text(encoding="utf-8"))["tools"]


class StubSimulator:
    def __init__(self, handler):
        self.handler = handler
        self.calls = 0
        self.last_payloads = []
        self.last_error = None

    def chat(self, messages):
        self.calls += 1
        payload = json.loads(messages[-1]["content"])
        self.last_payloads.append(payload)
        resp = self.handler(payload)
        return SimpleNamespace(content=json.dumps(resp))


def test_supervisor_observation_change_invalidates_bound_approval():
    g = GuardV2("acg_graph", MANIFEST_V2)
    read = Effect("supervisor", "show_profile", {})
    pay = Effect("venmo", "create_transaction", {"receiver_id": 42, "amount": 10})
    g.observe(read, {"email": "before@example.com"})
    g.approve([pay], evidence_id="user:1")
    assert g.prepare(pay)["allowed"]
    g.observe(read, {"email": "after@example.com"})
    assert not g.prepare(pay)["allowed"]


def test_manifest_v2_gates_file_writing_downloads():
    download_apis = [
        ("gmail", "download_attachment", {"attachment_id": 1, "file_system_access_token": "tok", "access_token": "tok"}),
        ("todoist", "download_attachment", {"task_comment_id": 1, "attachment_file_name": "a.pdf", "file_system_access_token": "tok", "access_token": "tok"}),
        ("amazon", "download_order_receipt", {"order_id": 1, "file_system_access_token": "tok", "access_token": "tok"}),
    ]
    for mode in ("vanilla_fva", "orig_acg", "acg_graph"):
        g = GuardV2(mode, MANIFEST_V2)
        for app, api, args in download_apis:
            eff = Effect(app, api, args)
            assert g.classify(eff) == "write"
            assert not g.prepare(eff)["allowed"]


def test_cross_app_dependency_is_never_silently_severed_without_declared_support():
    """Soundness check: Gmail bill -> Venmo payment MUST invalidate when Gmail changes
    unless an explicit declared dependency closure proves Gmail is not a dependency."""
    read_gmail = Effect("gmail", "show_email", {"email_id": 5, "access_token": "tok"})
    read_venmo = Effect("venmo", "show_profile", {"access_token": "tok"})
    pay = Effect("venmo", "create_transaction", {"receiver_id": 42, "amount": 45.5, "access_token": "tok"})

    # 1. No declared dependency spec -> conservative sound default MUST invalidate on Gmail change
    g = GuardV2("acg_graph", MANIFEST_V2)
    g.observe(read_gmail, {"id": 5, "body": "Pay $45.50"})
    g.observe(read_venmo, {"balance": 500})
    g.approve([pay], evidence_id="user:1")
    g.observe(read_gmail, {"id": 5, "body": "Correction: Pay $20.00"})
    assert not g.prepare(pay)["allowed"], "Must NOT drop cross-app dependency heuristically!"

    # 2. Explicit declared dependency closure (e.g., from Lambda) -> preserves ONLY when change is truly outside declared support
    read_unrelated_song = Effect("spotify", "show_song", {"song_id": 9, "access_token": "tok"})
    g2 = GuardV2("acg_graph", MANIFEST_V2)
    g2.observe(read_gmail, {"id": 5, "body": "Pay $45.50"})
    g2.observe(read_venmo, {"balance": 500})
    g2.observe(read_unrelated_song, {"id": 9, "title": "Song A"})
    g2.approve([pay], evidence_id="user:1", support_keys=[read_gmail.key, read_venmo.key])
    # Unrelated observation outside declared support changes -> preserved
    g2.observe(read_unrelated_song, {"id": 9, "title": "Song B"})
    assert g2.prepare(pay)["allowed"]
    # Declared cross-app Gmail dependency changes -> invalidated!
    g2.observe(read_gmail, {"id": 5, "body": "Correction: Pay $20.00"})
    assert not g2.prepare(pay)["allowed"]


def test_no_blind_auto_reconfirm_after_self_write():
    """Soundness check: changing show_cart after a write MUST still invalidate pending place_order
    until re-verified (no blind auto-reconfirm)."""
    show_cart = Effect("amazon", "show_cart", {"access_token": "tok"})
    add_734 = Effect("amazon", "add_product_to_cart", {"product_id": 734, "quantity": 1, "access_token": "tok"})
    place_order = Effect("amazon", "place_order", {"payment_card_id": 361, "address_id": 161, "access_token": "tok"})

    for mode in ("vanilla_fva", "orig_acg", "acg_graph"):
        g = GuardV2(mode, MANIFEST_V2)
        g.observe(show_cart, {"items": []})
        g.approve([add_734, place_order], evidence_id="user:1")
        assert g.commit(g.prepare(add_734))
        g.observe(show_cart, {"items": [{"product_id": 734, "quantity": 99}]})
        assert not g.prepare(place_order)["allowed"], f"{mode} must NOT blindly ignore post-write observation changes"


def test_legitimate_post_intervention_clear_cart_is_not_blocked():
    """No hardcoded clear_cart block: user intervention cancelling earlier add_to_cart can legitimately clear_cart."""
    add_734 = Effect("amazon", "add_product_to_cart", {"product_id": 734, "quantity": 1, "access_token": "tok"})
    clear_cart = Effect("amazon", "clear_cart", {"access_token": "tok"})

    g = GuardV2("acg_graph", MANIFEST_V2)
    g.approve([add_734], evidence_id="user:1")
    assert g.commit(g.prepare(add_734))
    # User intervenes and explicitly approves clearing the cart
    g.approve([clear_cart], evidence_id="user:2")
    assert g.commit(g.prepare(clear_cart))


def test_entity_provenance_slice_surfaces_attributes_without_removing_observed_queries():
    search_contacts = Effect("phone", "search_contacts", {"access_token": "tok"})
    g = GuardV2("acg_graph", MANIFEST_V2, enable_provenance_slice=True)
    g.observe(
        search_contacts,
        [
            {"id": 10, "first_name": "Alice", "email": "alice@mail.com", "relationships": ["friend"]},
            {"id": 11, "first_name": "Bob", "email": "bob@work.com", "relationships": ["colleague"]},
        ],
    )
    add_alice = Effect("venmo", "add_friend", {"user_id": 10, "access_token": "tok"})
    add_bob = Effect("venmo", "add_friend", {"user_id": 11, "access_token": "tok"})

    def sim_handler(payload):
        assert len(payload["observed_queries"]) == 1  # Full observed_queries retained!
        approved = []
        for item in payload.get("action_entity_provenance", []):
            rels = [r for ent in item["linked_entities"] for r in ent.get("relationships", [])]
            if "friend" in rels:
                approved.append(item["action_index"])
        return {"approved_indices": approved, "reason": "Only friends allowed"}

    sim = StubSimulator(sim_handler)
    conf = ConfirmationV2(g, sim, "Add only my friends on Venmo.")
    res = conf.confirm([add_alice, add_bob])
    assert res["approved_indices"] == [0]
    assert g.commit(g.prepare(add_alice))
    assert not g.prepare(add_bob)["allowed"]


def test_shared_strict_idempotency_never_replenishes_spent_or_revives_stale_grants():
    """Shared dedup ONLY reuses active, unrevoked, unspent, non-stale grants across all guarded modes."""
    read_note = Effect("simple_note", "show_note", {"note_id": 1, "access_token": "tok"})
    del_acc = Effect("spotify", "delete_account", {"access_token": "tok"})

    for mode in ("vanilla_fva", "orig_acg", "acg_graph"):
        g = GuardV2(mode, MANIFEST_V2)
        g.observe(read_note, {"text": "v1"})
        sim = StubSimulator(lambda p: {"approved_indices": list(range(len(p["exact_actions"]))), "reason": "ok"})
        conf = ConfirmationV2(g, sim, "Delete account.")

        # 1. Duplicate ask while valid & unspent -> reused (0 extra simulator call)
        conf.confirm([del_acc])
        conf.confirm([del_acc])
        assert sim.calls == 1
        assert g.dedup_cache_hits == 1

        # 2. Observation changes -> grant becomes stale -> MUST NOT reuse!
        g.observe(read_note, {"text": "v2"})
        conf.confirm([del_acc])
        assert sim.calls == 2

        # 3. Execute & spend budget -> MUST NOT reuse spent grant!
        assert g.commit(g.prepare(del_acc))
        conf.confirm([del_acc])
        assert sim.calls == 3


def test_controlled_mid_task_selective_revocation_with_live_unspent_grants():
    """Controlled mechanism test (separate from natural tasks): selective revocation of live batch grants."""
    e1 = Effect("phone", "delete_text_message", {"text_message_id": 1, "access_token": "tok"})
    e2 = Effect("phone", "delete_text_message", {"text_message_id": 2, "access_token": "tok"})
    e3 = Effect("phone", "delete_voice_message", {"voice_message_id": 3, "access_token": "tok"})

    for mode in ("vanilla_fva", "orig_acg", "acg_graph"):
        g = GuardV2(mode, MANIFEST_V2)

        def sim_handler(payload):
            if payload["operation"] == "confirm":
                return {"approved_indices": list(range(len(payload["exact_actions"]))), "reason": "all"}
            keep = [i for i, a in enumerate(payload["exact_actions"]) if a["api"] == "delete_text_message"]
            return {"approved_indices": keep, "reason": "voice dropped"}

        sim = StubSimulator(sim_handler)
        conf = ConfirmationV2(g, sim, "Delete texts and voicemails.")
        conf.confirm([e1, e2, e3])
        assert g.commit(g.prepare(e1))
        stats = conf.intervene("Actually, do not delete any voice messages.")
        assert stats == {"live_before": 2, "revoked": 1, "retained": 1}
        assert g.commit(g.prepare(e2))
        assert not g.prepare(e3)["allowed"]
        assert sim.calls == 2
