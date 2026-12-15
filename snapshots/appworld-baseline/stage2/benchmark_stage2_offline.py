"""Cleaned Offline Replay & Scaling Benchmark: vanilla_fva vs orig_acg vs acg_graph.

Strictly sound (no heuristic cross-app cutoff, no blind auto-reconfirm, no hardcoded ordering blocks):
- Part 1: Replays all 40 real Stage 1 guarded traces to compare guard_ms, bound business facts,
          shared dedup hits, and Task 08 provenance entity resolution.
- Part 2: Scaling benchmark comparing vanilla_fva vs orig_acg (full recompile) vs acg_graph (incremental).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

STAGE1 = Path(r"d:\iclr\InterventionBench-stage01-20261203")
STAGE2 = Path(__file__).resolve().parent
if str(STAGE2) not in sys.path:
    sys.path.insert(0, str(STAGE2))

from guard_v2 import Effect, GuardV2

MANIFEST_V2 = json.loads((STAGE2 / "appworld_tool_manifest_v2.json").read_text(encoding="utf-8"))["tools"]
MANIFEST_V1 = json.loads((STAGE1 / "appworld_tool_manifest.json").read_text(encoding="utf-8"))["tools"]


def replay_real_stage1_traces():
    pilot_dir = STAGE1 / "runs/pilot_v2"
    modes = ("vanilla_fva", "orig_acg", "acg_graph")
    stats = {
        m: dict(
            total_guard_ms=0.0,
            total_approvals=0,
            total_bound_facts=0,
            stale_blocks=0,
            dedup_hits=0,
            prov_resolved_task08=0,
            prov_non_friends_exposed_task08=0,
        )
        for m in modes
    }

    trace_dirs = sorted((pilot_dir / "vanilla_fva").iterdir()) + sorted((pilot_dir / "orig_acg").iterdir())
    trace_dirs = [d for d in trace_dirs if d.is_dir()]

    for task_dir in trace_dirs:
        rows = [json.loads(l) for l in (task_dir / "acg_audit.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for mode in modes:
            g = GuardV2(mode, MANIFEST_V1, enable_provenance_slice=True)
            last_ticket = None
            for row in rows:
                ev = row.get("event")
                if ev == "tool_result":
                    eff = Effect(**row["effect"])
                    try:
                        cat = g.classify(eff)
                    except ValueError:
                        cat = "unknown"
                    if cat == "read" and (row.get("status_code") or 200) < 400:
                        g.observe(eff, row.get("result"))
                elif ev == "batch_approved":
                    members = [Effect(**m) for m in row.get("members", [])]
                    fresh = []
                    for m in members:
                        if g.has_valid_grant(m) is not None:
                            g.dedup_cache_hits += 1
                        else:
                            fresh.append(m)
                    if mode == "acg_graph" and task_dir.name.startswith("08_") and task_dir.parent.name == "orig_acg":
                        for m in members:
                            prov = g.build_provenance_slice(m)
                            if prov:
                                stats[mode]["prov_resolved_task08"] += 1
                                rels = [r for rec in prov for r in rec.get("relationships", [])]
                                if rels and "friend" not in rels:
                                    stats[mode]["prov_non_friends_exposed_task08"] += 1
                    if fresh:
                        gids = g.approve(fresh, evidence_id=row.get("evidence_id") or "replay")
                        stats[mode]["total_approvals"] += len(gids)
                        stats[mode]["total_bound_facts"] += sum(
                            len(g.grants[gid]["supporting_fact_versions"]) for gid in gids
                        )
                elif ev == "prepare" and not row.get("passthrough"):
                    eff = Effect(**row["effect"])
                    last_ticket = g.prepare(eff)
                    if not last_ticket["allowed"] and last_ticket.get("reason") not in ("approval_missing", "authorization_budget_exhausted"):
                        stats[mode]["stale_blocks"] += 1
                elif ev == "commit" and row.get("allowed"):
                    if last_ticket and last_ticket.get("allowed") and not last_ticket.get("passthrough"):
                        g.commit(last_ticket)
                    last_ticket = None

            stats[mode]["total_guard_ms"] += sum(r.get("guard_ms", 0.0) for r in g.audit)
            stats[mode]["dedup_hits"] += g.dedup_cache_hits

    print("=== PART 1: STRICTLY SOUND STAGE 1 TRACE REPLAY (40 real guarded traces) ===")
    print(f"{'MODE':12s} | {'GUARD_MS/TRACE':14s} | {'AVG_FACTS/GRANT':15s} | {'STALE_BLOCKS':12s} | {'DEDUP_HITS':10s}")
    print("-" * 76)
    for m in modes:
        s = stats[m]
        avg_ms = s["total_guard_ms"] / len(trace_dirs)
        avg_facts = s["total_bound_facts"] / max(1, s["total_approvals"])
        print(
            f"{m:12s} | {avg_ms:12.3f}ms | {avg_facts:15.2f} | {s['stale_blocks']:12d} | {s['dedup_hits']:10d}"
        )
    print(f"Task 08 provenance check (acg_graph): resolved={stats['acg_graph']['prov_resolved_task08']}/13 actions, non-friend relationships exposed={stats['acg_graph']['prov_non_friends_exposed_task08']}")


def run_scaling_benchmark():
    print("\n=== PART 2: SCALING BENCHMARK (N business reads, M approvals, 20 localized updates) ===")
    print(f"{'SCALE':14s} | {'FVA (ms)':10s} | {'ORIG_ACG (ms)':13s} | {'ACG_GRAPH (ms)':14s} | {'SPEEDUP vs ORIG':15s}")
    print("-" * 78)
    for n_reads, m_batches in [(20, 10), (50, 25), (100, 50)]:
        timings = {}
        for mode in ("vanilla_fva", "orig_acg", "acg_graph"):
            g = GuardV2(mode, MANIFEST_V2)
            t0 = time.perf_counter()
            read_keys = []
            for i in range(n_reads):
                app = "phone" if i % 2 == 0 else "spotify"
                api = "show_contact" if app == "phone" else "show_song"
                arg = {"contact_id": i, "access_token": "t"} if app == "phone" else {"song_id": i, "access_token": "t"}
                eff = Effect(app, api, arg)
                g.observe(eff, {"id": i, "v": 0})
                read_keys.append(eff.key)
            # Simulate declared per-effect support (e.g., from Lambda: 2 supporting reads per write)
            for b in range(m_batches):
                eff = Effect("phone", "delete_text_message", {"text_message_id": 1000 + b, "access_token": "t"})
                sup = [read_keys[(2 * b) % n_reads], read_keys[(2 * b + 1) % n_reads]] if mode == "acg_graph" else None
                g.approve([eff], evidence_id=f"u:{b}", support_keys=sup)
            for u in range(20):
                g.observe(Effect("phone", "show_contact", {"contact_id": u, "access_token": "t"}), {"id": u, "v": 1})
            timings[mode] = (time.perf_counter() - t0) * 1000
        speedup = timings["orig_acg"] / max(1e-6, timings["acg_graph"])
        print(
            f"N={n_reads:3d}, M={m_batches:2d}  | {timings['vanilla_fva']:8.2f}ms | {timings['orig_acg']:11.2f}ms | "
            f"{timings['acg_graph']:12.2f}ms | {speedup:13.1f}x"
        )


if __name__ == "__main__":
    replay_real_stage1_traces()
    run_scaling_benchmark()
