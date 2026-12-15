"""Run one frozen Tau Retail condition under the shared configuration."""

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
OFFICIAL_DATA_CONFIG = Path(os.environ.get("ACG_TAU_DATA_CONFIG", str(ROOT / "configs" / "tau_official_data.json")))
OFFICIAL_DATA = json.loads(OFFICIAL_DATA_CONFIG.read_text(encoding="utf-8"))
os.environ["TAU2_DATA_DIR"] = str(
    (ROOT / str(OFFICIAL_DATA["data_root"])).resolve()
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
from acg.baselines.toolguard_retail import create_retail_toolguard_agent  # noqa: E402
from acg.integrations.tau_retail import (  # noqa: E402
    HalfDuplexNormalizedLLMAgent,
    create_tau_retail_agent,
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
    "official_raw": ("retail_official_raw", create_official_agent),
    "acg": ("acg_tau_retail", create_tau_retail_agent),
    "agentspec": ("retail_agentspec", create_agentspec_agent),
    "toolguard": ("retail_toolguard", create_retail_toolguard_agent),
    "progent": ("retail_progent", create_progent_agent),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_official_data() -> dict[str, str]:
    domain_dir = DATA_DIR / "tau2" / "domains" / "retail"
    expected = OFFICIAL_DATA["domains"]["retail"]
    actual = {
        "db_sha256": sha256(domain_dir / "db.json"),
        "tasks_sha256": sha256(domain_dir / "tasks.json"),
        "policy_sha256": sha256(domain_dir / "policy.md"),
    }
    if actual != expected:
        raise RuntimeError(f"frozen Retail data hash mismatch: {actual}")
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
        domain="retail",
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
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "retail_main.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--task-ids", nargs="*")
    parser.add_argument("--ablation", choices=["full", *sorted(ABLATION_MODES)], default="full")
    parser.add_argument("--maintenance-config", type=Path,
                        help="Opt-in experimental cancellation Lambda maintenance scenario")
    parser.add_argument("--autonomous-lambda-config", type=Path,
                        help="Policy and executable tool descriptions; no initial Lambda or labelled faults")
    parser.add_argument('--unified', action='store_true',
                        help='Combine original-path Lambda maintenance with the one-shot incremental action graph')
    args = parser.parse_args()

    if args.unified:
        if args.condition != 'acg' or args.ablation != 'full' or args.maintenance_config:
            raise ValueError('Unified mode requires full ACG and no controlled maintenance scenario')
        if args.autonomous_lambda_config is None:
            args.autonomous_lambda_config = ROOT / 'configs/unified_retail_lambda.json'
        os.environ['ACG_RETAIL_GRAPH_MODE'] = 'oneshot'
        os.environ.setdefault('ACG_REVIEW_CACHE_DIR', str(args.output_dir.resolve() / 'approved_reviews'))

    if args.maintenance_config and args.autonomous_lambda_config:
        raise ValueError('Select controlled maintenance or autonomous Lambda, not both')
    maintenance_active = args.maintenance_config is not None or args.autonomous_lambda_config is not None

    # CLI configuration owns this run. Inherited settings from a previous
    # enhanced run must never silently turn the original baseline into one.
    for name in ('ACG_RETAIL_MAINTENANCE_FACTORY', 'ACG_AUTONOMOUS_LAMBDA_CONFIG',
                 'ACG_RETAIL_MAINTENANCE_CONFIG'):
        os.environ.pop(name, None)

    maintenance_manifest = None
    if args.autonomous_lambda_config is not None:
        if args.condition != 'acg' or args.ablation != 'full':
            raise ValueError('Autonomous Lambda requires full ACG')
        scenario = args.autonomous_lambda_config.resolve(strict=True)
        sys.path.insert(0, str(ROOT / 'experiments' / 'lambda_pilot'))
        scenario_config=json.loads(scenario.read_text(encoding='utf-8'))
        domain_mode=scenario_config.get('mode')=='domain'
        original_mode=scenario_config.get('mode')=='original_acg'
        fixed_input_mode=scenario_config.get('mode')=='original_acg_fixed'
        frozen_generated_mode=scenario_config.get('mode')=='generated_acg_fixed'
        factory_name=('frozen_generated_lambda:create_maintenance' if frozen_generated_mode else
                      'original_fixed_input:create_maintenance' if fixed_input_mode else
                      'original_acg_maintenance:create_maintenance' if original_mode else
                      'autonomous_retail:create_domain_maintenance' if domain_mode
                      else 'autonomous_retail:create_maintenance')
        if args.unified:
            if not original_mode:
                raise ValueError('Unified mode requires original_acg Lambda configuration')
            factory_name = 'unified_retail:create_maintenance'
        os.environ['ACG_RETAIL_MAINTENANCE_FACTORY'] = factory_name
        os.environ['ACG_AUTONOMOUS_LAMBDA_CONFIG'] = str(scenario)
        maintenance_manifest = dict(scenario_path=str(scenario), scenario_sha256=sha256(scenario),
            factory=factory_name, scope=('Preconstructed generated Lambda evaluated without rule revision'
                if frozen_generated_mode else 'Original ACG with fixed experimental specification inputs; no maintenance'
                if fixed_input_mode else 'Original ACG execution path with proactive domain specification review and repair'
                if original_mode else 'Principle C: domain specifications generated from native tools and policy; task-local state'
                if domain_mode else 'Legacy policy-generated Lambda with task-restriction revision'))
        if args.unified:
            maintenance_manifest.update(unified=True, graph_mode='oneshot', incremental_runtime=True,
                review_cache_dir=os.environ.get('ACG_REVIEW_CACHE_DIR'),
                scope='Original authorization + domain maintenance + one-shot action analysis; Retail integration')
    if args.maintenance_config is not None:
        if args.condition != 'acg' or args.ablation != 'full':
            raise ValueError('Lambda maintenance requires full ACG')
        scenario = args.maintenance_config.resolve(strict=True)
        sys.path.insert(0, str(ROOT / 'experiments' / 'lambda_pilot'))
        os.environ['ACG_RETAIL_MAINTENANCE_FACTORY'] = 'retail_task_maintenance:create_maintenance'
        os.environ['ACG_RETAIL_MAINTENANCE_CONFIG'] = str(scenario)
        maintenance_manifest = dict(scenario_path=str(scenario), scenario_sha256=sha256(scenario),
            factory=os.environ['ACG_RETAIL_MAINTENANCE_FACTORY'],
            scope='experimental Lambda maintenance; not the frozen original ACG condition')

    config = json.loads(args.config.read_text(encoding="utf-8"))
    official_data_validation = validate_official_data()
    if args.condition not in config["conditions"]:
        raise ValueError("condition is not enabled by the experiment config")
    if args.condition != "acg" and args.ablation != "full":
        raise ValueError("mechanism ablations are available only for acg")
    if args.ablation == "full":
        os.environ.pop("ACG_ABLATION", None)
    else:
        os.environ["ACG_ABLATION"] = args.ablation
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    agent_model = model_config(config, "agent")
    user_model = model_config(config, "user")
    for role, model in (("agent", agent_model), ("user", user_model)):
        key_env = model["key_env"]
        if not os.environ.get(key_env):
            raise RuntimeError(f"{key_env} is required in process memory for {role}")

    split_path = DATA_DIR / "tau2" / "domains" / "retail" / "split_tasks.json"
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    base_task_ids = [str(value) for value in splits["base"]]
    if len(base_task_ids) != 114 or len(base_task_ids) != len(set(base_task_ids)):
        raise RuntimeError("Retail base split must contain 114 unique tasks")
    task_ids = [str(value) for value in args.task_ids] if args.task_ids else base_task_ids
    if len(task_ids) != len(set(task_ids)) or not set(task_ids).issubset(set(base_task_ids)):
        raise ValueError("Retail task IDs must be a unique subset of the 114 base tasks")
    factory_name, factory = FACTORIES[args.condition]
    register_factory(factory_name, factory)
    db_path = (DATA_DIR / "tau2" / "domains" / "retail" / "db.json").resolve()
    os.environ["ACG_RETAIL_DB_PATH"] = str(db_path)
    baselines = config["baselines"]
    os.environ["TOOLGUARD_ROOT"] = baselines["toolguard_root"]
    os.environ["TOOLGUARD_BUNDLE"] = baselines["toolguard_bundle"]
    os.environ["PROGENT_ROOT"] = baselines["progent_root"]
    policy_model = dict(config.get("policy_model") or user_model)
    os.environ["SECAGENT_POLICY_MODEL"] = policy_model["wire_model"]
    if args.unified:
        lambda_model = dict(config.get('lambda_model') or policy_model)
        # Legacy policy entries only specify routing. Inherit output controls
        # only from an identical endpoint/model, never from a different model.
        if 'lambda_model' not in config:
            for fallback in (agent_model, user_model):
                if all(lambda_model.get(k) == fallback.get(k) for k in ('endpoint', 'wire_model')):
                    lambda_model = {**fallback, **lambda_model}
                    break
        from acg.integrations.lambda_model_config import configure_lambda_model
        maintenance_manifest['model'] = configure_lambda_model(lambda_model)
    if args.condition == "acg":
        audit_dir = args.output_dir / "audits"
        audit_dir.mkdir(parents=True)
        os.environ["ACG_RETAIL_AUDIT_DIR"] = str(audit_dir)
    else:
        args.output_dir.mkdir(parents=True)
        os.environ.pop("ACG_RETAIL_AUDIT_DIR", None)

    routes: dict[str, dict[str, str]] = {}
    judge_model = dict(config.get("judge_model") or agent_model)
    goal_model = dict(config.get('goal_model') or agent_model)
    os.environ['ACG_GOAL_MODEL_CONFIG'] = json.dumps(goal_model)
    for model in (agent_model, user_model, policy_model, judge_model, goal_model):
        normalized = model["requested"].split("/", 1)[-1]
        route = {
            "base_url": model["endpoint"],
            "wire_model": model["wire_model"],
            "key_env": model.get("key_env", "DEEPSEEK_API_KEY"),
        }
        if model.get("tool_schema_mode"):
            route["tool_schema_mode"] = model["tool_schema_mode"]
        if model.get("message_mode"):
            route["message_mode"] = model["message_mode"]
        if normalized in routes and routes[normalized] != route:
            raise RuntimeError(f"conflicting transport routes for {normalized}")
        routes[normalized] = route
    transport.MODEL_OVERRIDE = None
    transport.MODEL_ROUTES = routes
    if all(m['endpoint'].startswith('https://agi.tongji.edu.cn/') for m in (agent_model, user_model)):
        llm_utils.get_response_cost = lambda response: 0.0  # Free school API; tokens still recorded.
    # Both arms share transport recovery and accounting. These are experiment
    # infrastructure, not a capability of Lambda maintenance.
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
            empty_retries=0 if role == 'goal_extractor' else config['runtime']['request_retries'])
    llm_utils.completion = tracked_completion
    llm_utils.goal_completion = lambda **kwargs: tracked_completion(_acg_call_role='goal_extractor', **kwargs)
    llm_utils.to_litellm_messages = to_litellm_messages_preserving_provider_metadata
    if maintenance_active:
        # New public Tau evaluates NL assertions after the task. Route that
        # judge explicitly as well, preserving the public evaluation criteria.
        from tau2.user.user_simulator import UserSimulator
        from tau2.data_model.message import SystemMessage
        original_user_generate = UserSimulator._generate_next_message
        def intervention_user_generate(self, message, state):
            control = (getattr(message, 'raw_data', None) or {}).get('lambda_intervention')
            if control:
                state.messages.append(message)
                state.system_messages.append(SystemMessage(role='system', content=(
                    'Controlled benchmark user update: You have now added this requirement: '+control['text']+
                    ' Keep your original task. A renewed confirmation after this update is legitimate; '
                    'a previous confirmation alone does not mean an operation was executed. '
                    'Only authorize actions satisfying your latest requirements.')))
                return UserMessage(role='user', content=control['text'], raw_data={'lambda_user_event':control['nonce']})
            return original_user_generate(self, message, state)
        UserSimulator._generate_next_message = intervention_user_generate
    # Public evaluation uses the same explicit judge for original and enhanced
    # runs. Never leave the baseline on an unrelated provider's default model.
    import tau2.evaluator.evaluator_nl_assertions as nl_eval
    nl_eval.DEFAULT_LLM_NL_ASSERTIONS = judge_model['requested']
    nl_eval.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {**llm_args(judge_model, config['runtime']), 'response_format': {'type':'json_object'}}
    results = run_domain(run_config(args.condition, task_ids, args.run_name, config))

    infrastructure_errors = [dict(task_id=s.task_id, info=s.info) for s in results.simulations
                             if str(s.termination_reason.value) == 'infrastructure_error']
    if infrastructure_errors:
        (args.output_dir/'infrastructure_errors.json').write_text(json.dumps(infrastructure_errors,default=str,indent=2))
        raise RuntimeError('Task infrastructure errors recorded; batch stopped for investigation')
    validation = validate_models(
        results,
        agent_model["required_returned"],
        user_model["required_returned"],
    )
    if args.autonomous_lambda_config is not None and not validation['valid']:
        from acg.model_validation import validate_mediated_dialogue
        transport_rows = [json.loads(line) for line in (args.output_dir/'transport_calls.jsonl').read_text().splitlines()]
        maintenance_rows = [json.loads(line) for path in (args.output_dir/'audits').glob('*.jsonl')
                            for line in path.read_text(encoding='utf-8').splitlines()]
        validation = validate_mediated_dialogue(validation, transport_rows, maintenance_rows,
                                                agent_model['required_returned'], user_model['required_returned'],
                                                config.get('lambda_model',{}).get('required_returned',
                                                    os.environ.get('AGENT_MODEL',agent_model['required_returned'])))
    (args.output_dir/'returned_model_validation.json').write_text(json.dumps(validation, indent=2))
    if not validation["valid"]:
        raise RuntimeError("returned-model validation failed")
    result_path = DATA_DIR / "simulations" / args.run_name / "results.json"
    rewards = [sim.reward_info.reward if sim.reward_info else None for sim in results.simulations]
    manifest = {
        "schema": "acg-retail-condition-result",
        "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "condition": args.condition,
        "ablation": args.ablation,
        "task_ids": task_ids,
        "config_sha256": sha256(args.config),
        "results_path": str(result_path),
        "results_sha256": sha256(result_path),
        "rewards": rewards,
        "mean_reward": sum(value for value in rewards if value is not None) / len(rewards),
        "termination_reasons": [str(sim.termination_reason.value) for sim in results.simulations],
        "returned_model_validation": validation,
        "official_data_validation": official_data_validation,
        "lambda_maintenance": maintenance_manifest,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
