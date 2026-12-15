"""Reconstruct the exact cases from a run's saved runner; not preregistration."""
import argparse
import hashlib
import importlib.util
import json

import run  # initialize this checkout's core import path


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=run.Path)
    args=parser.parse_args()
    snapshot=args.directory/'runner_snapshot.py'
    manifest=json.loads((args.directory/'manifest.json').read_text(encoding='utf-8'))
    digest=hashlib.sha256(snapshot.read_bytes()).hexdigest()
    if digest!=manifest['runner_sha256']: parser.error('runner snapshot checksum mismatch')
    spec=importlib.util.spec_from_file_location('frozen_lambda_runner',snapshot)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cases=module.cases(manifest['split'])
    if [case['id'] for case in cases]!=manifest['case_ids']: parser.error('case IDs mismatch')
    output=args.directory/'case_archive.json'
    if output.exists(): parser.error('case archive exists; refusing overwrite')
    output.write_text(json.dumps(dict(scope='reconstructed from saved runner, not new preregistration; private evaluator data, do not feed whole file to proposer',
                                      runner_sha256=digest,cases=cases),indent=2),encoding='utf-8')
    print(output.resolve())
