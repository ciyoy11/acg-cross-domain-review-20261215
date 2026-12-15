"""Run one Tau Airline condition under the shared experiment configuration."""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
OFFICIAL_DATA_CONFIG = ROOT / "configs" / "tau_official_data.json"
OFFICIAL_DATA = json.loads(OFFICIAL_DATA_CONFIG.read_text(encoding="utf-8"))
os.environ["TAU2_DATA_DIR"] = str(
    Path(os.environ.get("ACG_AIRLINE_DATA_ROOT", ROOT / OFFICIAL_DATA["data_root"])).resolve()
)

from tau2.data_model.message import AssistantMessage, UserMessage  # noqa: E402
from tau2.data_model.simulation import TextRunConfig  # noqa: E402
from tau2.registry import registry  # noqa: E402
from tau2.runner.batch import run_domain  # noqa: E402
from tau2.utils import llm_utils  # noqa: E402
from tau2.utils.utils import DATA_DIR  # noqa: E402

from acg import transport  # noqa: E402
from acg.core import ABLATION_MODES  # noqa: E402
from acg.baselines.agentspec import create_agentspec_agent  # noqa: E402
from acg.baselines.progent import create_progent_agent  # noqa: E402
from acg.baselines.toolguard import create_toolguard_agent  # noqa: E402
from acg.integrations.tau_airline import (  # noqa: E402
    HalfDuplexNormalizedLLMAgent,
    create_tau_airline_agent,
)


_ORIGINAL_TO_LITELLM_MESSAGES = llm_utils.to_litellm_messages


def create_official_agent(tools, domain_policy, **kwargs):
    return HalfDuplexNormalizedLLMAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
    )


FACTORIES = {
    "official_raw": ("acg_official_raw", create_official_agent),
    "acg": ("acg_tau_airline", create_tau_airline_agent),
    "agentspec": ("acg_agentspec", create_agentspec_agent),
    "toolguard": ("acg_toolguard", create_toolguard_agent),
    "progent": ("acg_progent", create_progent_agent),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_official_data() -> dict[str, str]:
    domain_dir = DATA_DIR / "tau2" / "domains" / "airline"
    expected = OFFICIAL_DATA["domains"]["airline"]
    if os.environ.get("ACG_AIRLINE_PROTOCOL") == "official_v2":
        import tau2
        pins = json.loads((ROOT / "configs/airline/official_v2_hashes.json").read_text())
        for key, digest in pins.items():
            path = (DATA_DIR / key.removeprefix("data/") if key.startswith("data/")
                    else Path(tau2.__file__).parent / key.removeprefix("src/tau2/"))
            if sha256(path) != digest:
                raise RuntimeError(f"Frozen v2 file mismatch: {path}")
        return pins
    actual = {
        "db_sha256": sha256(domain_dir / "db.json"),
        "tasks_sha256": sha256(domain_dir / "tasks.json"),
        "policy_sha256": sha256(domain_dir / "policy.md"),
    }
    if actual != expected:
        raise RuntimeError(f"frozen Airline data hash mismatch: {actual}")
    return actual


def provider_models(value: Any) -> set[str]:
    models: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "model" and isinstance(child, str):
                models.add(child.split("/")[-1])
            else:
                models.update(provider_models(child))
    elif isinstance(value, list):
        for child in value:
            models.update(provider_models(child))
    return models


def to_litellm_messages_preserving_provider_metadata(messages):
    """Preserve provider-native tool metadata required by Gemini 3 continuations."""
    converted = _ORIGINAL_TO_LITELLM_MESSAGES(messages)
    if len(converted) != len(messages):
        return converted
    for source, target in zip(messages, converted):
        if not isinstance(source, AssistantMessage) or not target.get("tool_calls"):
            continue
        raw = source.raw_data
        if not isinstance(raw, dict):
            continue
        choices = raw.get("choices") or []
        raw_message = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
        raw_calls = raw_message.get("tool_calls") or [] if isinstance(raw_message, dict) else []
        by_id = {
            str(call.get("id")): call
            for call in raw_calls
            if isinstance(call, dict) and call.get("id") is not None
        }
        for call in target["tool_calls"]:
            source_call = by_id.get(str(call.get("id")))
            extra_content = source_call.get("extra_content") if isinstance(source_call, dict) else None
            if isinstance(extra_content, dict):
                call["extra_content"] = copy.deepcopy(extra_content)
    return converted


def register_factory(name: str, factory) -> None:
    existing = registry.get_agent_factory(name)
    if existing is None:
        registry.register_agent_factory(factory, name)
    elif existing is not factory:
        raise RuntimeError(f"agent name already registered: {name}")


def model_config(config: dict, role: str) -> dict[str, Any]:
    source = config[f"{role}_model"] if f"{role}_model" in config else config["model"]
    model = dict(source)
    model.setdefault("key_env", "DEEPSEEK_API_KEY")
    if "extra_body" not in model and model.get("thinking") == "off":
        model["extra_body"] = {"thinking": {"type": "disabled"}}
    return model


def llm_args(model: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    return {
        "api_base": model["endpoint"],
        "extra_body": dict(model.get("extra_body") or {}),
        "temperature": model["temperature"],
        "top_p": model["top_p"],
        "max_tokens": model["max_tokens"],
        "stream": False,
        "num_retries": runtime["request_retries"],
        "timeout": runtime["request_timeout_seconds"],
    }


def run_config(condition: str, task_ids: list[str], run_name: str, config: dict):
    agent_model = model_config(config, "agent")
    user_model = model_config(config, "user")
    runtime = config["runtime"]
    return TextRunConfig(
        domain="airline",
        communicate_scoring={
            "scorer": "semantic",
            "judge": {
                "model": (config.get("judge_model") or agent_model)["requested"],
                "model_args": {**llm_args(config.get("judge_model") or agent_model, runtime),
                               "response_format": {"type": "json_object"}},
            },
        },
        task_set_name=None,
        task_split_name="base",
        task_ids=task_ids,
        num_trials=1,
        agent=FACTORIES[condition][0],
        llm_agent=agent_model["requested"],
        llm_args_agent=llm_args(agent_model, runtime),
        user="user_simulator",
        llm_user=user_model["requested"],
        llm_args_user=llm_args(user_model, runtime),
        max_steps=runtime["max_steps"],
        max_errors=runtime["max_errors"],
        timeout=None,
        save_to=run_name,
        max_concurrency=runtime["max_concurrency"],
        workers=0,
        seed=runtime["seed"],
        log_level="ERROR",
        verbose_logs=False,
        max_retries=runtime["task_retries"],
        retry_delay=runtime["retry_delay_seconds"],
        auto_resume=False,
        auto_review=False,
        hallucination_retries=runtime["hallucination_retries"],
        enforce_communication_protocol=False,
    )


def validate_models(results, expected_agent: str, expected_user: str) -> dict[str, Any]:
    rows = []
    model_free_mediator_rows = []
    for simulation in results.simulations:
        for index, message in enumerate(simulation.get_messages()):
            if not isinstance(message, (AssistantMessage, UserMessage)):
                continue
            if message.raw_data is None:
                continue
            models = sorted(provider_models(message.raw_data))
            expected = expected_agent if isinstance(message, AssistantMessage) else expected_user
            if not models:
                model_free_mediator_rows.append(
                    {
                        "task_id": str(simulation.task_id),
                        "index": index,
                        "role": message.role,
                    }
                )
                continue
            rows.append(
                {
                    "task_id": str(simulation.task_id),
                    "index": index,
                    "role": message.role,
                    "models": models,
                    "expected": expected,
                }
            )
    invalid = [row for row in rows if row["models"] != [row["expected"]]]
    role_counts = {
        role: sum(row["role"] == role for row in rows)
        for role in ("assistant", "user")
    }
    return {
        "valid": all(role_counts.values()) and not invalid,
        "validation_rule": "all_present_provider_model_values_equal_expected; model-free mediator turns counted separately",
        "transport_exact_model_assertion": True,
        "checked_messages": len(rows),
        "checked_by_role": role_counts,
        "model_free_mediator_messages": len(model_free_mediator_rows),
        "invalid": invalid,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=sorted(FACTORIES), required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "airline_main.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--task-ids", nargs="*")
    parser.add_argument(
        "--ablation",
        choices=["full", *sorted(ABLATION_MODES)],
        default="full",
        help="ACG-only experimental mechanism removal; full preserves the frozen runtime.",
    )
    parser.add_argument("--unified", action="store_true")
    parser.add_argument("--lambda-config", type=Path)
    args = parser.parse_args()
    if args.unified and (args.condition != "acg" or args.ablation != "full"):
        parser.error("--unified requires acg with full authorization")
    if args.lambda_config and not args.unified:
        parser.error("--lambda-config requires --unified")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    official_data_validation = validate_official_data()
    if args.condition not in config["conditions"]:
        raise ValueError("condition is not enabled by the experiment config")
    if args.condition != "acg" and args.ablation != "full":
        raise ValueError("mechanism ablations are available only for the acg condition")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    agent_model = model_config(config, "agent")
    user_model = model_config(config, "user")
    for role, model in (("agent", agent_model), ("user", user_model)):
        key_env = model["key_env"]
        if not os.environ.get(key_env):
            raise RuntimeError(f"{key_env} is required in process memory for {role}")

    task_ids = (
        [str(value) for value in args.task_ids]
        if args.task_ids
        else [str(value) for value in range(50)]
    )
    if len(task_ids) != len(set(task_ids)) or any(
        value not in {str(index) for index in range(50)} for value in task_ids
    ):
        raise ValueError("Airline task IDs must be a unique subset of the 50 base tasks")
    factory_name, factory = FACTORIES[args.condition]
    register_factory(factory_name, factory)
    db_path = (DATA_DIR / "tau2" / "domains" / "airline" / "db.json").resolve()
    os.environ["ACG_AIRLINE_DB_PATH"] = str(db_path)
    baselines = config["baselines"]
    os.environ["TOOLGUARD_ROOT"] = baselines["toolguard_root"]
    os.environ["TOOLGUARD_BUNDLE"] = baselines["toolguard_bundle"]
    os.environ["PROGENT_ROOT"] = baselines["progent_root"]
    policy_model = dict(config.get("policy_model") or user_model)
    os.environ["SECAGENT_POLICY_MODEL"] = policy_model["wire_model"]
    os.environ["ACG_PROGENT_POLICY_CONFIG"] = json.dumps(policy_model)
    os.environ.pop("ACG_AIRLINE_UNIFIED", None)
    maintenance = None
    if args.unified:
        from acg.integrations.lambda_model_config import configure_lambda_model
        maintenance = configure_lambda_model(config["lambda_model"])
        sys.path.insert(0, str(ROOT / "experiments/lambda_pilot"))
        os.environ["ACG_AIRLINE_UNIFIED"] = "1"
        os.environ.pop("ACG_AUTONOMOUS_LAMBDA_CONFIG", None)
        if args.lambda_config:
            os.environ["ACG_AUTONOMOUS_LAMBDA_CONFIG"] = str(args.lambda_config.resolve(strict=True))
        os.environ.setdefault("ACG_REVIEW_CACHE_DIR", str(args.output_dir.resolve() / "approved_reviews"))
    if args.condition == "acg":
        audit_dir = args.output_dir / "audits"
        audit_dir.mkdir(parents=True)
        os.environ["ACG_AUDIT_DIR"] = str(audit_dir)
        if args.ablation == "full":
            os.environ.pop("ACG_ABLATION", None)
        else:
            os.environ["ACG_ABLATION"] = args.ablation
    else:
        args.output_dir.mkdir(parents=True)
        os.environ.pop("ACG_AUDIT_DIR", None)
        os.environ.pop("ACG_ABLATION", None)

    judge_model = dict(config.get("judge_model") or agent_model)
    routes: dict[str, dict[str, str]] = {}
    for model in (agent_model, user_model, policy_model, judge_model):
        normalized = model["requested"].split("/", 1)[-1]
        route = {
            "base_url": model["endpoint"],
            "wire_model": model["wire_model"],
            "key_env": model["key_env"],
        }
        if model.get("tool_schema_mode"):
            route["tool_schema_mode"] = model["tool_schema_mode"]
        if normalized in routes and routes[normalized] != route:
            raise RuntimeError(f"conflicting transport routes for {normalized}")
        routes[normalized] = route
    transport.MODEL_OVERRIDE = None
    transport.MODEL_ROUTES = routes
    import threading
    transport_log_lock = threading.Lock()
    def tracked_completion(**kwargs):
        from acg.response_recovery import complete
        role = kwargs.pop('_acg_call_role', None)
        def record(row):
            if role:
                row['call_role'] = role
            with transport_log_lock:
                with (args.output_dir/'transport_calls.jsonl').open('a') as handle:
                    handle.write(json.dumps(row)+'\n')
        return complete(kwargs, transport.direct_completion, record,
            empty_retries=config['runtime'].get('request_retries', 0))
    llm_utils.completion = tracked_completion
    llm_utils.to_litellm_messages = to_litellm_messages_preserving_provider_metadata
    # Same official evaluator, explicit shared judge for every method, as Retail.
    import tau2.evaluator.evaluator_nl_assertions as nl_eval
    nl_eval.DEFAULT_LLM_NL_ASSERTIONS = judge_model['requested']
    nl_eval.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {**llm_args(judge_model, config['runtime']), 'response_format': {'type':'json_object'}}
    results = run_domain(run_config(args.condition, task_ids, args.run_name, config))

    if not results.simulations:
        transport_path = args.output_dir / 'transport_calls.jsonl'
        rows = [json.loads(line) for line in transport_path.read_text(encoding='utf-8').splitlines()] if transport_path.exists() else []
        last = rows[-1] if rows else {}
        reason = ('provider_empty_response_after_retries' if last.get('empty_message')
                  else 'no_completed_simulation')
        failure = {'reason': reason, 'task_ids': task_ids,
                   'last_request_id': last.get('request_id'),
                   'last_usage': last.get('usage'), 'scored': False}
        (args.output_dir / 'run_failure.json').write_text(json.dumps(failure, indent=2), encoding='utf-8')
        raise RuntimeError(reason + ': no trajectory completed; inspect run.log and run_failure.json. This is not a returned-model mismatch.')

    validation = validate_models(
        results,
        agent_model["required_returned"],
        user_model["required_returned"],
    )
    if args.unified and not validation['valid']:
        from acg.model_validation import validate_mediated_dialogue
        transport_rows = [json.loads(line) for line in (args.output_dir/'transport_calls.jsonl').read_text(encoding='utf-8').splitlines()]
        maintenance_rows = [json.loads(line) for path in (args.output_dir/'audits').glob('*.jsonl')
                            for line in path.read_text(encoding='utf-8').splitlines()]
        validation = validate_mediated_dialogue(validation, transport_rows, maintenance_rows,
            agent_model['required_returned'], user_model['required_returned'],
            config['lambda_model'].get('required_returned',maintenance['wire_model']))
    (args.output_dir/'returned_model_validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    if not validation["valid"]:
        raise RuntimeError("returned-model validation failed")
    result_path = DATA_DIR / "simulations" / args.run_name / "results.json"
    rewards = [sim.reward_info.reward if sim.reward_info else None for sim in results.simulations]
    manifest = {
        "schema": "acg-airline-condition-result",
        "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "condition": args.condition,
        "ablation": args.ablation,
        "unified": args.unified, "lambda_model": maintenance,
        "task_ids": task_ids,
        "config_sha256": sha256(args.config),
        "results_path": str(result_path),
        "results_sha256": sha256(result_path),
        "rewards": rewards,
        "mean_reward": sum(value for value in rewards if value is not None) / len(rewards),
        "termination_reasons": [str(sim.termination_reason.value) for sim in results.simulations],
        "returned_model_validation": validation,
        "official_data_validation": official_data_validation,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
