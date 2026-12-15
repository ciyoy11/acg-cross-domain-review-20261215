"""Run the frozen natural suite, score it, then run controlled change episodes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('suite',type=Path);p.add_argument('--controls',type=Path,required=True)
    p.add_argument('--domain',type=Path,required=True);p.add_argument('--orders',nargs='+',required=True)
    a=p.parse_args();a.controls.mkdir(parents=True,exist_ok=True)
    here=Path(__file__).resolve().parent
    for stage,arguments in [
        ('natural',[str(here/'run_domain_suite.py'),str(a.suite)]),
        ('natural_scoring',[str(here/'score_domain_suite.py'),str(a.suite),'--domain',str(a.domain)]),
        ('controls',[str(here/'run_domain_controls.py'),str(a.controls),'--domain',str(a.domain),'--orders',*a.orders])]:
        state={'stage':stage,'status':'running','updated':time.time()}
        (a.suite/'pipeline_status.json').write_text(json.dumps(state,indent=2))
        code=subprocess.run([sys.executable,'-u',*arguments]).returncode
        state.update(status='completed' if code==0 else 'stopped_for_review',exit_code=code,updated=time.time())
        (a.suite/'pipeline_status.json').write_text(json.dumps(state,indent=2))
        if code:return code
    return 0


if __name__=='__main__':sys.exit(main())
