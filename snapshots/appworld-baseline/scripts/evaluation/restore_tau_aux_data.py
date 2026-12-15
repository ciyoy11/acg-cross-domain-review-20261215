"""Restore missing runtime data by exact extraction from two archived runs."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
COHORT=ROOT/'results/mechanism/attribution_20260910/accepted_return_20260911'
EXPECTED='05f4f48e5beefcb527d81fdee6271ce0e997fa4721e8d3ae4db0e820fb0a9013'
SOURCES=['results/validation/interaction_repair_20260909/online/retail/deepseek-v4-flash/results.json',
         'results/validation/repair_alignment/deepseek_airline_full/results.json']

def source_bytes():
    values=[json.loads((ROOT/p).read_text(encoding='utf-8'))['info']['user_info']['global_simulation_guidelines'].encode('utf-8') for p in SOURCES]
    assert values[0]==values[1]
    assert hashlib.sha256(values[0]).hexdigest()==EXPECTED
    return values[0]

def main():
    data=source_bytes()
    target=ROOT/'repos/tau2-bench-verified/data/tau2/user_simulator/simulation_guidelines.md'
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        assert target.read_bytes()==data, 'existing guideline differs; do not overwrite'
    else:
        with target.open('xb') as f: f.write(data)
    receipt=COHORT/'bootstrap_failure/restoration.json'
    with receipt.open('x',encoding='utf-8') as f:
        f.write(json.dumps({'target':target.relative_to(ROOT).as_posix(),'sha256':EXPECTED,'bytes':len(data),
            'source_paths':SOURCES,'identical_archived_guidelines':True,'content_modified':False},indent=2)+'\n')
    print(json.dumps({'restored':True,'sha256':EXPECTED,'bytes':len(data)}))

if __name__=='__main__':main()
