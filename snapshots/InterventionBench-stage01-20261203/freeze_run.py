from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET
import argparse
import tarfile

ROOT = Path(__file__).parent.resolve()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/pilot_v1')
    args = parser.parse_args()
    names = ['vendor/acg/core.py', 'guard.py', 'test_guard.py', 'run_stage1.py',
             'model_client.py', 'confirmation.py', 'evaluate_official.py', 'models.json',
             'pilot_20_tasks.json', 'task_splits.json', 'appworld_tool_manifest.json',
             'requirements.freeze.txt', 'PROTOCOL_STATUS.md']
    manifest = json.loads((ROOT / 'manifest_env.json').read_text())
    manifest['file_sha256'].update({n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in names})
    manifest['online_runner_complete'] = True
    manifest['models'] = json.loads((ROOT / 'models.json').read_text())
    checks = {}
    for name in ['appworld_apps_tests', 'appworld_common_tests', 'appworld_misc_tests', 'guard_tests']:
        tree = ET.parse(ROOT / (name + '.xml')).getroot()
        cases = list(tree.iter('testcase'))
        failed = sum(c.find('failure') is not None or c.find('error') is not None for c in cases)
        skipped = sum(c.find('skipped') is not None for c in cases)
        assert not failed, name
        checks[name] = dict(passed=len(cases)-skipped, skipped=skipped, failed=failed)
    for name in ['offline_smoke', 'offline_runner_check', 'manifest_spotcheck_20', 'offline_logging_check']:
        checks[name] = json.loads((ROOT / (name + '.json')).read_text())
        assert checks[name]['passed'], name
    report = dict(passed=True, model_calls=0, checks=checks)
    (ROOT / 'stage0_report.json').write_text(json.dumps(report, indent=2))
    (ROOT / 'manifest_env.json').write_text(json.dumps(manifest, indent=2))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    target = output / 'frozen_manifest.json'
    if target.exists():
        raise RuntimeError('Experiment already frozen; do not overwrite')
    target.write_text(json.dumps(manifest, indent=2))
    with tarfile.open(output / 'frozen_source.tar.gz', 'w:gz') as archive:
        for name in names:
            archive.add(ROOT / name, arcname=name)
    print('Stage 0 gates passed and pilot source/config frozen')

if __name__ == '__main__':
    main()
