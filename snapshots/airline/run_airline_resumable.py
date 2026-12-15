"""Run one official Airline trajectory per checkpoint on Windows. No alternate scorer."""
import argparse
import contextlib
import ctypes
from ctypes import wintypes
from datetime import datetime
import getpass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs" / "paper_airline_v5"
CONFIG = ROOT / "configs" / "airline/unified-deepseek41.json"
DATA = Path(os.environ.get("ACG_AIRLINE_DATA_ROOT", Path(importlib.util.find_spec("tau2").origin).resolve().parents[2] / "data")).resolve()
PIN = ROOT / "configs" / "airline/official_v2_hashes.json"
METHODS = ("acg", "official_raw", "agentspec", "toolguard", "progent")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@contextlib.contextmanager
def run_lock(path, *, shared=False, wait_seconds=0):
    # Inherit the suite and method handles into the runner so an orphaned task
    # still holds its method. The shared suite handle also excludes old launchers.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    deadline = time.monotonic() + wait_seconds
    while True:
        handle = create(str(path), 0x80000000 if shared else 0x40000000,
                        1 if shared else 0, None, 4, 0x80, None)
        if handle != ctypes.c_void_p(-1).value:
            break
        error = ctypes.get_last_error()
        if error != 32:
            raise ctypes.WinError(error)
        if time.monotonic() >= deadline:
            raise SystemExit(f"Another launcher or its task already owns {path.name}.")
        time.sleep(0.1)
    try:
        os.set_handle_inheritable(handle, True)
        yield
    finally:
        kernel.CloseHandle(wintypes.HANDLE(handle))


def protocol():
    data = DATA
    tau_package = Path(importlib.util.find_spec("tau2").origin).resolve().parent
    for name, expected in read(PIN).items():
        path = (data / name.removeprefix("data/") if name.startswith("data/")
                else tau_package / name.removeprefix("src/tau2/"))
        if digest(path) != expected:
            raise ValueError(f"Official v2.0.0 file mismatch: {path}")
    airline = data / "tau2/domains/airline"
    ids = [str(i) for i in read(airline / "split_tasks.json")["base"]]
    tasks = {str(t["id"]): t for t in read(airline / "tasks.json")}
    if len(set(ids)) != 50 or len(ids) != 50:
        raise ValueError("Expected the official 50-task base split")
    bases = {i: tasks[i]["evaluation_criteria"]["reward_basis"] for i in ids}
    cfg = read(CONFIG)
    cfg["task_ids"] = ids
    source = [ROOT / "scripts/run_tau_airline.py"]
    for directory in ("src/acg", "experiments/lambda_pilot", "specs/airline"):
        source.extend(p for p in (ROOT / directory).rglob("*") if p.suffix in {".py", ".json"})
    record = dict(official_tag="v2.0.0", hashes=read(PIN), config=cfg, data=str(DATA),
                  code={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(source)})
    return record, bases


def completed(slot, method, task, basis, config_sha):
    for manifest in sorted(slot.glob("*/output/manifest.json")):
        m = read(manifest)
        results = Path(m["results_path"])
        if (m["condition"] != method or m["task_ids"] != [task] or m["config_sha256"] != config_sha
                or not m["returned_model_validation"]["valid"] or digest(results) != m["results_sha256"]):
            raise ValueError(f"Checkpoint mismatch: {manifest}")
        sims = read(results)["simulations"]
        if len(sims) != 1:
            raise ValueError(f"Unexpected trajectory count: {results}")
        sim = sims[0]
        if (str(sim["task_id"]) != task or not sim["messages"] or sim["reward_info"]["reward_basis"] != basis
                or sim["reward_info"]["reward"] not in (0, 1) or m["rewards"] != [sim["reward_info"]["reward"]]
                or sim["termination_reason"] in {"infrastructure_error", "unexpected_error", "timeout"}):
            raise ValueError(f"Incomplete trajectory or scoring mismatch: {results}")
        return manifest
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", help="Only run these base IDs in this invocation")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS[:3]))
    parser.add_argument("--defer", action="append", default=[], metavar="METHOD/TASK",
                        help="Leave a method/task pending for this invocation only. Repeat to defer another.")
    parser.add_argument("--check", action="store_true", help="Validate inputs and list progress without API use.")
    args = parser.parse_args()
    os.chdir(ROOT)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as locks:
        locks.enter_context(run_lock(output / "run.lock", shared=True))
        for method in sorted(set(args.methods)):
            locks.enter_context(run_lock(output / f"{method}.lock"))
        record, bases = protocol()
        frozen = output / "protocol.json"
        model_file = output / "models_used.json"
        with run_lock(output / "protocol.lock", wait_seconds=10):
            if frozen.exists() and read(frozen) != record:
                raise ValueError("Frozen experiment differs; this directory cannot mix configurations.")
            if not frozen.exists():
                atomic_json(frozen, record)
            if model_file.exists() and read(model_file) != record["config"]:
                raise ValueError("Stored model config differs from the frozen protocol")
            if not model_file.exists():
                atomic_json(model_file, record["config"])
        sha = digest(model_file)
        if args.tasks:
            if set(args.tasks) - bases.keys():
                parser.error("Unknown task")
            bases = {k:bases[k] for k in dict.fromkeys(args.tasks)}
        deferred = set(args.defer)
        for entry in deferred:
            method, sep, task = entry.partition("/")
            if not sep or method not in args.methods or task not in bases:
                parser.error(f"--defer expects a selected method and official task ID, got {entry!r}")
        todo = []
        postponed = []
        for method in dict.fromkeys(args.methods):
            missing = [t for t,b in bases.items() if not completed(output / method / t, method,t,b,sha)]
            print(f"{method}: {len(bases)-len(missing)}/{len(bases)} completed, {len(missing)} remaining.", flush=True)
            for t in missing:
                if f"{method}/{t}" in deferred:
                    postponed.append(f"{method}/{t}")
                else:
                    todo.append((method,t))
        if postponed:
            print(f"Deferred (still pending): {', '.join(postponed)}. Queued: {len(todo)}. Next: {todo[0] if todo else 'none'}.", flush=True)
        required = {"progent":["third_party/progent/secagent/tool.py"],
                    "toolguard":["third_party/toolguard/src/toolguard","third_party/toolguard_bundle"]}
        for method in {m for m,_ in todo}:
            for path in required.get(method, []):
                if not (ROOT / path).exists():
                    raise FileNotFoundError(f"{method} requires {ROOT / path}")
        if args.check or not todo:
            return
        key = os.environ.get("MODEL_API_KEY") or getpass.getpass("Tongji API Key (hidden input): ").strip()
        if not key:
            raise ValueError("API key is empty")
        env = {k:v for k,v in os.environ.items() if not k.startswith("ACG_")}
        env.update(MODEL_API_KEY=key, PYTHONUTF8="1", LITELLM_LOCAL_MODEL_COST_MAP="True",
                   PYTHONPATH=os.pathsep.join(map(str, [ROOT / "src", ROOT / "experiments/lambda_pilot"])),
                   ACG_AIRLINE_DATA_ROOT=str(DATA), ACG_AIRLINE_PROTOCOL="official_v2", ACG_REVIEW_CACHE_DIR=str(output / "approved_reviews"))
        for method,task in todo:
            tag = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:12]
            slot = output / method / task
            attempt = slot / tag
            attempt.mkdir(parents=True)
            log = attempt / "run.log"
            print(f"Starting {method} / {task}; log: {log}",flush=True)
            cmd = [sys.executable,"-X","utf8",str(ROOT / "scripts/run_tau_airline.py"),
                   "--condition",method,"--config",str(model_file),"--output-dir",str(attempt / "output"),
                   "--run-name",f"{output.name}_{method}_{task}_{tag}","--task-ids",task]
            if method == "acg":
                cmd.append("--unified")
            with log.open("wb") as stream:
                result = subprocess.run(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT,close_fds=False)
            if result.returncode or not completed(slot,method,task,bases[task],sha):
                raise SystemExit(f"Task interrupted or failed to save: {method}/{task}. Inspect {log} and resume with the same command.")
            print(f"Completed {method}/{task}, reward={read(attempt/'output/manifest.json')['rewards'][0]}",flush=True)
        print(f"Finished this queue. Deferred and still pending: {postponed}. Results: {output}")


if __name__ == "__main__":
    main()
