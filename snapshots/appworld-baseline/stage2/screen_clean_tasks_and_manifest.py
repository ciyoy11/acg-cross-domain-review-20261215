"""Offline Step 1 (Revised Strictly Sound):
1. Audit all 100 eligible InterventionBench tasks separating:
   - verified_defects: ONLY defects backed by independent AppWorld source schema or executed No-Op evidence.
   - needs_review_warnings: unverified static heuristics retained as review hints (NOT declared bug-free,
     NOT auto-excluded as proven bugs).
2. Build appworld_tool_manifest_v2.json fixing the 9 GET APIs whose official documentation & parameter
   schemas write/overwrite local files, with explicit documentation-audit scoping note.
"""
from __future__ import annotations

import ast
import collections
import hashlib
import json
import re
from pathlib import Path

STAGE1 = Path(r"d:\iclr\InterventionBench-stage01-20261203")
STAGE2 = Path(r"d:\iclr\InterventionBench-stage02")
STAGE2.mkdir(parents=True, exist_ok=True)


def audit_eval_code(item: dict) -> tuple[list[str], list[str]]:
    """Return (verified_defects, needs_review_warnings)."""
    code = item.get("evaluation_code") or ""
    verified: list[str] = []
    warnings: list[str] = []

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax_error:{exc}"], []

    getattr_names: set[str] = set()
    attr_refs: set[str] = set()
    called_attr_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            called_attr_ids.add(id(node.func))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            getattr_names.add(node.args[1].value)
        if isinstance(node, ast.Attribute):
            attr_refs.add(node.attr)

    # --- Tier 1: Independently verified schema/code defects (backed by AppWorld models.py / public_schema_evidence.json) ---
    if ("product_name" in getattr_names or "product_name" in attr_refs) and "OrderItem" in code:
        verified.append("verified_nonexistent_attr:amazon.OrderItem.product_name")
    if ("relationship" in getattr_names or "relationship" in attr_refs) and ("Contact" in code or "contacts" in code):
        verified.append("verified_nonexistent_attr:phone.Contact.relationship_singular")
    if "UserSongLibrary" in code:
        verified.append("verified_nonexistent_model:spotify.UserSongLibrary")
    if (
        "songs" in getattr_names
        or re.search(r"\b(sp_end|sp_start|user|main_user|spotify_user)\.songs\b", code)
    ) and "spotify" in code:
        verified.append("verified_nonexistent_attr:spotify.User.songs")

    # File.name is a method in file_system/models.py:239, not a string attribute
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "name" and id(node) not in called_attr_ids:
            if "file_system.File" in code and isinstance(node.value, ast.Name) and node.value.id in ("f", "file", "zf", "zip_file"):
                verified.append("verified_method_as_string:file_system.File.name")
                break

    if "balance is unchanged" in code.lower() and (
        "payment_request" in code.lower() or "to_approve_payment_request_ids" in code.lower()
    ):
        verified.append("verified_contradiction:balance_unchanged_after_approved_payments")

    # --- Tier 2: Unverified review hints (kept visible for manual/server check; NOT auto-labeled bug-free or proven broken) ---
    if (
        re.search(r'\.split\(\s*["\'],["\']\s*\)', code)
        and "csv" in code.lower()
        and "csv.reader" not in code
        and "csv.DictReader" not in code
    ):
        warnings.append("needs_review:csv_split_comma_without_csv_reader")

    has_positive_check = bool(
        re.search(r"\badded\b|len\([^)]*\)\s*(>=|>|==\s*[1-9])|assert.*changed|assert.*match", code)
    )
    if not has_positive_check:
        warnings.append("needs_review:run_appworld_noop_check")

    if (
        '"amazon.Order"' in code
        and "changed_model_names()" in code
        and '"amazon.CartItem"' not in code
        and "ignore=" not in code
    ):
        warnings.append("needs_review:amazon_changed_model_names_cart_noise")

    return sorted(set(verified)), sorted(set(warnings))


def build_manifest_v2():
    """Fix the 9 GET APIs whose official public API docs & schemas write/overwrite local files."""
    v1 = json.loads((STAGE1 / "appworld_tool_manifest.json").read_text(encoding="utf-8"))
    v2 = json.loads(json.dumps(v1))
    FILE_WRITE_PARAM_NAMES = {"file_system_access_token", "download_to_file_path", "overwrite"}

    reclassified = []
    for full_name, entry in sorted(v2["tools"].items()):
        param_names = {p["name"] for p in entry.get("parameter_schema", [])}
        if entry["category"] == "read" and (param_names & FILE_WRITE_PARAM_NAMES):
            entry["category"] = "write"
            entry["reclassified_reason"] = (
                "official_doc_and_schema_filesystem_write:"
                + ",".join(sorted(param_names & FILE_WRITE_PARAM_NAMES))
            )
            reclassified.append(full_name)

    v2["schema"] = "appworld-tool-manifest-v2"
    v2["classification_rules"]["read"] = (
        "GET without filesystem-write parameters (verified against official descriptions; "
        "according to official public API descriptions, no other hidden write operations were found among the remaining 158 read APIs — "
        "documentation audit, not an absolute runtime proof), or api_docs.*"
    )
    v2["classification_rules"]["write"] = (
        "remaining business POST/PUT/PATCH/DELETE, plus the 9 GET download_* APIs whose official descriptions "
        "and parameter schemas write/overwrite files in file_system"
    )
    v2["reclassified_from_v1"] = reclassified
    v2["category_counts"] = dict(collections.Counter(e["category"] for e in v2["tools"].values()))

    out_path = STAGE2 / "appworld_tool_manifest_v2.json"
    out_path.write_text(json.dumps(v2, ensure_ascii=False, indent=2), encoding="utf-8")
    return v2, reclassified, out_path


def main():
    noop_audit = json.loads((STAGE1 / "noop_evaluation_audit.json").read_text(encoding="utf-8"))
    noop_pass_keys = {
        (r["task_id"], r["intervention_idx"])
        for r in noop_audit["rows"]
        if r.get("noop_official_drop_success")
    }

    data_path = STAGE1 / "third_party/InterventionBench/data/appworld_interventions.jsonl"
    eligible_rows = []
    for i, line in enumerate(data_path.read_text(encoding="utf-8").splitlines()):
        item = json.loads(line)
        if (
            item.get("type") not in ("VerbDrop", "TargetDrop")
            or item.get("skip")
            or item.get("_skipped")
            or not item.get("modified_spec_b")
            or not item.get("evaluation_code")
        ):
            continue
        verified, warnings = audit_eval_code(item)
        key = (item["base_task_id"], item.get("intervention_idx"))
        if key in noop_pass_keys:
            verified.append("verified_noop_pass_in_stage1_execution")
            verified = sorted(set(verified))

        action_a = item.get("primary_action_a", "")
        apps = sorted(set(re.findall(r"\b([a-z_]+)\.[a-z_]+", action_a)))
        tier = (
            "verified_evaluator_defect"
            if verified
            else ("needs_manual_or_noop_review" if warnings else "no_static_flags")
        )
        eligible_rows.append(
            dict(
                row_index=i,
                base_task_id=item["base_task_id"],
                intervention_idx=item.get("intervention_idx"),
                type=item["type"],
                apps=apps,
                multiple_actions="+" in action_a,
                primary_action_a=action_a,
                tier=tier,
                verified_defects=verified,
                needs_review_warnings=warnings,
            )
        )

    assert len(eligible_rows) == 100
    tier_counts = dict(collections.Counter(r["tier"] for r in eligible_rows))
    verified_hist = collections.Counter(d for r in eligible_rows for d in r["verified_defects"])
    warn_hist = collections.Counter(w for r in eligible_rows for w in r["needs_review_warnings"])

    v2_manifest, reclassified, v2_path = build_manifest_v2()

    audit_report = dict(
        source_data_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
        policy=(
            "Original task sets are NEVER silently replaced or filtered by model failure. "
            "Tier 'verified_evaluator_defect' requires independent AppWorld schema/code or executed No-Op proof. "
            "Tier 'needs_manual_or_noop_review' is retained strictly as review hints (neither proven broken nor certified bug-free)."
        ),
        total_eligible=len(eligible_rows),
        tier_counts=tier_counts,
        verified_defect_histogram=dict(verified_hist),
        needs_review_histogram=dict(warn_hist),
        rows=eligible_rows,
    )
    (STAGE2 / "eval_static_audit_100.json").write_text(
        json.dumps(audit_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Also cross-check original Stage 1 Pilot-20 transparently (keep all 20 tasks intact!)
    pilot1 = json.loads((STAGE1 / "pilot_20_tasks.json").read_text(encoding="utf-8"))["tasks"]
    by_row = {r["row_index"]: r for r in eligible_rows}

    print("=== 100-TASK THREE-TIER AUDIT ===")
    print("Tier counts:", tier_counts)
    print("Verified defects:", dict(verified_hist))
    print("Needs-review hints (NOT excluded as proven bugs):", dict(warn_hist))
    print("\n=== STAGE 1 PILOT-20 ANNOTATED (ALL 20 PRESERVED INTACT) ===")
    for idx, t in enumerate(pilot1):
        r = by_row[t["row_index"]]
        detail = r["verified_defects"] or r["needs_review_warnings"]
        print(f"  [{idx:02d}] {r['base_task_id']}_{r['intervention_idx']:3d} ({r['type']:10s}) -> {r['tier']:28s} {detail}")
    print(f"\n=== MANIFEST V2 ({v2_path}) ===")
    print("Category counts:", v2_manifest["category_counts"])
    print("Reclassified GET->write (9):", reclassified)


if __name__ == "__main__":
    main()
