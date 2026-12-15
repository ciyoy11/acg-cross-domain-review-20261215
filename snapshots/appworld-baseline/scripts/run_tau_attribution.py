"""Run one frozen attribution arm through the normal Tau runner."""
import argparse
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--domain', choices=['airline', 'retail'], required=True)
    parser.add_argument('--arm', choices=['raw', 'single_step', 'single_step_repair', 'full'], required=True)
    parser.add_argument('--return-contract', type=Path)
    parser.add_argument('rest', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
    from acg.attribution import agent_factory
    runner = importlib.import_module('run_tau_' + args.domain)
    # Shared wire compatibility for all four arms; valid replies are unchanged.
    from acg import transport
    from run_tau_protocol_recovery import normalize_wire
    original_response = transport.ModelResponse
    def checked_response(**raw):
        normalized, _event = normalize_wire(raw)
        return original_response(**normalized)
    transport.ModelResponse = checked_response
    rest = args.rest[1:] if args.rest[:1] == ['--'] else args.rest
    if any(x in rest for x in ['--condition', '--ablation']):
        raise ValueError('condition and ablation are fixed by attribution arm')
    acceptance = None
    if args.return_contract:
        acceptance = json.loads(args.return_contract.read_text(encoding='utf-8'))
        if (acceptance['requested_wire_model'], acceptance['accepted_response_model'], acceptance['endpoint']) != (
                'deepseek-v4-flash', 'deepseek-flash', 'https://api.deepseek.com'):
            raise ValueError('return-model acceptance does not match the approved scope')
        study_config = json.loads(Path(rest[rest.index('--config') + 1]).read_text(encoding='utf-8'))
        for role in ['agent_model', 'user_model']:
            model = study_config[role]
            if (model['wire_model'], model['required_returned'], model['endpoint']) != (
                    acceptance['requested_wire_model'], acceptance['accepted_response_model'], acceptance['endpoint']):
                raise ValueError('model configuration differs from acceptance contract')
        original_run = runner.run_domain
        def run_with_declared_return(config):
            for route in transport.MODEL_ROUTES.values():
                if route['wire_model'] != acceptance['requested_wire_model'] or route['base_url'] != acceptance['endpoint']:
                    raise ValueError('unexpected route in attribution cohort')
                route['expected_response_model'] = acceptance['accepted_response_model']
            return original_run(config)
        runner.run_domain = run_with_declared_return
    if args.arm in {'single_step', 'single_step_repair'}:
        runner.FACTORIES['acg'] = ('acg_attribution_' + args.domain + '_' + args.arm,
                                   agent_factory(args.domain, args.arm))
    condition = 'official_raw' if args.arm == 'raw' else 'acg'
    sys.argv = [str(ROOT / 'scripts' / ('run_tau_' + args.domain + '.py')),
                '--condition', condition, '--ablation', 'full', *rest]
    result = runner.main()
    output = Path(rest[rest.index('--output-dir') + 1])
    (output / 'attribution_arm.json').write_text(json.dumps({
        'schema': 'acg-attribution-arm-v1', 'domain': args.domain, 'arm': args.arm,
        'factory': runner.FACTORIES[condition][0], 'exit_code': result,
        'return_model_acceptance': acceptance,
        'official_reward_unchanged': True, 'paper_modified': False}, indent=2) + '\n')
    return result


if __name__ == '__main__':
    raise SystemExit(main())
