"""Prepare paired natural Tau runs. No model calls during preparation."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from domain_experiment import scenario


def prepare(output,models,data):
    output.mkdir(parents=True,exist_ok=False)
    families=['empty','uncovered_tool','too_strict','too_permissive','bad_mapping','normal']
    jobs=[]
    for family in families:
        tasks=['17','34'] if family=='uncovered_tool' else ['38','66']
        for task in tasks:
            for arm in ['frozen','full']:
                name=f'{family}_{task}_{arm}'
                (output/(name+'.json')).write_text(json.dumps(scenario(family,arm),indent=2),encoding='utf-8')
                jobs.append(dict(name=name,family=family,task=task,arm=arm))
    # Run a real end-to-end generated case first, then its fixed paired control.
    jobs.sort(key=lambda j:(j['family']!='empty',j['task'],j['arm']!='full'))
    (output/'models.json').write_text(json.dumps(models,indent=2))
    (output/'data.json').write_text(json.dumps(data,indent=2))
    root=Path(__file__).resolve().parents[2]
    paths=list((root/'src/acg').rglob('*.py'))+list(Path(__file__).parent.glob('*.py'))+[root/'scripts/run_tau_retail.py']
    manifest=dict(schema='principle-c-domain-suite-v1',jobs=jobs,
        code_sha256={str(p.relative_to(root)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if not p.name.startswith('test_')},
        scenario_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob('*.json')},
        stage='natural_tasks',trials=1,scope='Functional pilot; no significance or graph-vs-FVA claim.',
        baseline='fixed_acg: existing ACG authorization/runtime with supplied generated-format domain bindings, maintenance disabled. Not exact frozen-paper adapter reproduction.',
        remaining_control_scenarios=['changed_parameters','missing_evidence','missing_confirmation','forbidden_request','unavailable_capability','late_registered_tool','continuous_changes'],
        scoring='Official unchanged task reward plus separate Lambda mutation and independent policy probes. Rejected illegal actions are not task successes. Unreached interventions are not passes.')
    (output/'plan.json').write_text(json.dumps(manifest,indent=2))
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--models',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
    a=p.parse_args();plan=prepare(a.output,json.loads(a.models.read_text()),json.loads(a.data.read_text()))
    print(json.dumps({'jobs':len(plan['jobs']),'output':str(a.output)}))
