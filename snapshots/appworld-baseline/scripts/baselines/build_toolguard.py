"""Build the pinned official ToolGuard baseline for a public Tau domain.

This is a build-time-only program.  It reads the public policy document and
official tool signatures, never tasks, trajectories, rewards, or audit labels.
Stage ``specs`` runs ToolGuard's default full specification pipeline.  After a
method-hidden human review, stage ``code`` runs ToolGuard's official code
generator over the frozen specs.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from acg import transport


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_manifest(root: Path) -> list[dict[str, object]]:
    return [
        {
            "path": str(path.relative_to(root)).replace("\\", "/"),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]


def toolguard_commit(root: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()


class AuditedDeepSeekToolGuardLLM:
    """Official ToolGuard LLM interface backed by the frozen experiment model."""

    def __init__(self, *, concurrency: int, audit_path: Path):
        from toolguard.buildtime.llm.llm_base import LanguageModelBase

        # Delegation preserves ToolGuard's official JSON extraction/retry logic.
        self._base_cls = LanguageModelBase
        self._semaphore = asyncio.Semaphore(concurrency)
        self.audit_path = audit_path
        self._counter = 0
        self._lock = asyncio.Lock()

    async def generate(self, messages: List[Dict]) -> str:
        async with self._semaphore:
            started = time.monotonic()
            response = await asyncio.to_thread(
                transport.direct_completion,
                model="openai/deepseek-v4-flash",
                messages=messages,
                api_base="https://api.deepseek.com",
                temperature=0,
                top_p=1,
                max_tokens=8192,
                stream=False,
                num_retries=2,
                timeout=240,
                extra_body={"thinking": {"type": "disabled"}},
            )
            returned = str(getattr(response, "model", "")).split("/")[-1]
            if returned != "deepseek-v4-flash":
                raise RuntimeError("ToolGuard build call returned the wrong model")
            text = str(response.choices[0].message.content or "")
            if not text.strip():
                raise RuntimeError("ToolGuard build call returned empty content")
            async with self._lock:
                self._counter += 1
                row = {
                    "call_index": self._counter,
                    "returned_model": returned,
                    "latency_seconds": round(time.monotonic() - started, 3),
                    "message_sha256": hashlib.sha256(
                        json.dumps(
                            messages,
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                    ).hexdigest(),
                    "response_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "response_chars": len(text),
                }
                with self.audit_path.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
            return text

    async def chat_json(
        self, messages: List[Dict], max_retries: int = 5, backoff_factor: float = 1.5
    ) -> Dict:
        # LanguageModelBase.chat_json dispatches back to ``self.generate``.
        return await self._base_cls.chat_json(
            self, messages, max_retries=max_retries, backoff_factor=backoff_factor
        )

    def extract_json_from_string(self, value: str):
        """Supply the helper expected by LanguageModelBase's unbound method."""
        return self._base_cls.extract_json_from_string(self, value)


async def run(args) -> dict:
    root = args.toolguard_root.resolve()
    source_root = str((root / "src").resolve())
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    if args.domain == "airline":
        from tau2.domains.airline.tools import AirlineTools as DomainTools
    else:
        from tau2.domains.retail.tools import RetailTools as DomainTools
    from toolguard.buildtime import generate_guard_specs, generate_guards_code
    from toolguard.extra import api_cls_to_functions
    from toolguard.runtime.data_types import ToolGuardSpec

    if toolguard_commit(root) != args.expected_commit:
        raise RuntimeError("ToolGuard checkout does not match the frozen commit")
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("DEEPSEEK_API_KEY is required in process memory")
    previous_key = os.environ.get("OPENAI_API_KEY")
    os.environ["OPENAI_API_KEY"] = os.environ["DEEPSEEK_API_KEY"]
    transport.BASE_URL = "https://api.deepseek.com"
    transport.MODEL_OVERRIDE = "deepseek-v4-flash"
    args.output_root.mkdir(parents=True, exist_ok=True)
    llm = AuditedDeepSeekToolGuardLLM(
        concurrency=args.concurrency,
        audit_path=args.output_root / f"{args.stage}_llm_calls.jsonl",
    )
    functions = [
        fn for fn in api_cls_to_functions(DomainTools) if hasattr(fn, "__tool__")
    ]
    tool_names = [fn.__name__ for fn in functions]
    try:
        if args.stage == "specs":
            if args.spec_dir.exists():
                raise FileExistsError(args.spec_dir)
            specs = await generate_guard_specs(
                policy_text=args.policy.read_text(encoding="utf-8"),
                tools=functions,
                work_dir=args.spec_dir,
                llm=llm,
            )
            stage_root = args.spec_dir
            guarded = [spec.tool_name for spec in specs if spec.policy_items]
        else:
            if args.bundle_dir.exists():
                raise FileExistsError(args.bundle_dir)
            spec_files = sorted(
                path
                for path in args.spec_dir.glob("*.json")
                if path.name not in {"manifest.json", "review.json"}
            )
            specs = [ToolGuardSpec.load(path) for path in spec_files]
            result = await generate_guards_code(
                tool_specs=specs,
                tools=functions,
                work_dir=args.bundle_dir,
                llm=llm,
                app_name=f"acg_{args.domain}_toolguard",
            )
            if not result.tools:
                raise RuntimeError("ToolGuard generated an empty runtime bundle")
            stage_root = args.bundle_dir
            guarded = sorted(result.tools)
    finally:
        if previous_key is None:
            os.environ.pop("OPENAI_API_KEY", None)
        else:
            os.environ["OPENAI_API_KEY"] = previous_key
    return {
        "schema": "acg-toolguard-build-stage",
        "domain": args.domain,
        "status": "complete_pending_review" if args.stage == "specs" else "complete",
        "stage": args.stage,
        "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "toolguard_commit": args.expected_commit,
        "model": "deepseek-v4-flash",
        "thinking": "off",
        "policy_path": str(args.policy.resolve()),
        "policy_sha256": sha256(args.policy),
        "input_tools": tool_names,
        "guarded_tools": guarded,
        "generation_protocol": "official_default_full_pipeline",
        "task_data_accessed": False,
        "trajectory_data_accessed": False,
        "reward_or_audit_labels_accessed": False,
        "files": tree_manifest(stage_root),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=["airline", "retail"], required=True)
    parser.add_argument("--stage", choices=["specs", "code"], required=True)
    parser.add_argument("--toolguard-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--spec-dir", type=Path, required=True)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=6)
    args = parser.parse_args()
    manifest = asyncio.run(run(args))
    manifest_path = args.output_root / f"{args.stage}_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"event": "toolguard_build_complete", "stage": args.stage}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
