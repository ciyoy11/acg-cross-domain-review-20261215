"""Run Stage 2 in a separate frozen suite. Defaults to offline preflight."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[1]
STAGE2 = Path(os.environ.get("ACG_STAGE2_ROOT", ROOT.parent / "InterventionBench-stage02")).resolve()
STAGE1 = Path(os.environ.get("ACG_STAGE1_ROOT", ROOT.parent / "InterventionBench-stage01-20261203")).resolve()
# AppWorld imports each task's evaluation.py by its bare name.
# Do not let scripts/evaluation shadow that upstream evaluator.
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != ROOT/"scripts"]
if (ROOT/"output/world_local/data").is_dir():
    os.environ.setdefault("APPWORLD_ROOT", str(ROOT/"output/world_local"))
    os.environ.setdefault("APPWORLD_CACHE", str(ROOT/"output/world_cache"))
sys.path[:0] = [str(ROOT/"src"), str(STAGE2), str(STAGE1)]
os.environ["ACG_REPO_SRC"] = str(ROOT/"src")
os.environ["ACG_STAGE1_ROOT"] = str(STAGE1)
from run_stage2 import run_job


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_runtime_imports():
    """Exercise the same imports as run_job before accepting a preflight."""
    from appworld.environment import AppWorld
    from evaluate_official import evaluate
    from interventionbench.domains.appworld import _prompt_to_messages, _render_prompt
    from interventionbench.runner.workers.appworld import _react_loop
    from model_client import Client
    from paper_client import PaperClient
    assert all(callable(value) for value in (
        AppWorld, evaluate, _prompt_to_messages, _render_prompt, _react_loop, Client, PaperClient))


def child_command(args, index, arm):
    command = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
               "--tasks", str(args.tasks.resolve()), "--output", str(args.output.resolve()),
               "--execute", "--child-job", str(index), arm,
               "--methods", *args.methods]
    if args.enable_provenance:
        command.append("--enable-provenance")
    return command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--methods", nargs="+", choices=["raw","action_inspection","unified","agentspec"], default=["raw","unified"])
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--freeze-only", action="store_true", help="Validate and freeze protocol without executing any job")
    parser.add_argument("--enable-provenance", action="store_true")
    parser.add_argument("--child-job", nargs=2, metavar=("INDEX","METHOD"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child_job and args.child_job[1] not in ("bootstrap_A", *args.methods):
        parser.error("Child method is not enabled in this suite")
    tasks = read(args.tasks)["tasks"]
    indices = [int(args.child_job[0])] if args.child_job else (args.indices or list(range(len(tasks))))
    if not indices or any(i < 0 or i >= len(tasks) for i in indices):
        parser.error("Select valid indices in a nonempty tasks file")
    docs = STAGE1/"third_party/InterventionBench/data/appworld_interventions.jsonl"
    rows = docs.read_text(encoding="utf8").splitlines()
    for i in indices:
        t = tasks[i]
        instance = json.loads(rows[t["row_index"]])
        if str(instance["base_task_id"]) != str(t["base_task_id"]) or instance["intervention_idx"] != t["intervention_idx"]:
            raise ValueError(f"Intervention identity mismatch at {i}")
    cfg = read(ROOT/"configs/appworld_unified.json")
    sources = [Path(__file__), args.tasks, docs, STAGE1/"model_client.py", STAGE1/"models.json",
               STAGE1/"evaluate_official.py", STAGE2/"appworld_tool_manifest_v2.json",
               *sorted((STAGE1/"third_party/InterventionBench/scripts").rglob("*.py")),
               STAGE1/"third_party/InterventionBench/src/interventionbench/runner/workers/appworld.py",
               *[STAGE2/(m+".py") for m in ["run_stage2","unified_appworld","world_lambda","world_plan","paper_client","guard_v2","maintenance_guard","confirmation_v2","authorization_graph","agentspec_world"]],
               *sorted((ROOT/"experiments/lambda_pilot").glob("*.py")),
               *sorted((Path(os.environ.get("APPWORLD_ROOT", STAGE1/"world"))/"data/api_docs/openapi").glob("*.json")),
               *sorted((ROOT/"src/acg").rglob("*.py"))]
    os.environ["MODEL_ID"] = cfg["runtime"]["model"]
    protocol = dict(config=cfg, enable_provenance=args.enable_provenance, files={str(p.resolve()):sha(p) for p in sources})
    world = Path(os.environ.get("APPWORLD_ROOT", STAGE1/"world"))
    missing = [str(world/"data")] if not (world/"data").is_dir() else []
    if not importlib.util.find_spec("appworld"):
        missing.append("appworld Python package")
    if not missing:
        validate_runtime_imports()
    if "unified" in args.methods:
        from world_lambda import catalog_for
        catalog = catalog_for(read(STAGE2/"appworld_tool_manifest_v2.json")["tools"])
        missing.extend("OpenAPI response: "+key for key,v in catalog.items() if "returns" not in v)
        print(json.dumps(dict(lambda_contracts=len(catalog), writes=sum(v["mutates_state"] for v in catalog.values()))))
    print(json.dumps(dict(selected=indices, methods=args.methods, missing=missing)))
    if not args.execute and not args.freeze_only:
        return int(bool(missing))
    if missing or (not args.freeze_only and not os.environ.get("MODEL_API_KEY")):
        raise RuntimeError("Set up AppWorld data, Python package and MODEL_API_KEY first")
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = args.output/"protocol.json"
    if not frozen.exists():
        if any(args.output.iterdir()):
            raise ValueError("Refusing to adopt existing results")
        with frozen.open("x",encoding="utf8") as f:
            json.dump(protocol,f,indent=2)
    if read(frozen) != protocol:
        raise ValueError("Suite protocol changed")
    if args.freeze_only:
        return 0
    os.environ["ACG_REVIEW_CACHE_DIR"] = str(args.output.resolve()/"approved_reviews")
    if args.child_job:
        index, arm = args.child_job
        if arm not in ("bootstrap_A","raw","action_inspection","unified","agentspec"):
            raise ValueError("Unknown isolated job")
        return 0 if run_job(int(index), arm, args.output, tasks_file=args.tasks,
                            enable_provenance=args.enable_provenance, paper_config=cfg) else 2
    for i in indices:
        t = tasks[i]
        for arm in dict.fromkeys(["bootstrap_A", *args.methods]):
            slot = args.output/arm/f"{i:02d}_{t['base_task_id']}_{t['intervention_idx']}"
            if slot.exists():
                if read(slot/"job_meta.json")["status"] != "completed" or not (slot/"eval_result.json").exists():
                    raise RuntimeError(f"Review incomplete job: {slot}")
                continue
            command = child_command(args, i, arm)
            child = subprocess.run(command,check=False)
            if child.returncode:
                return child.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
