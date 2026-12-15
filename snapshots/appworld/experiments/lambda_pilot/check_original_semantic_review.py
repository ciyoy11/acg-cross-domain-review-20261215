"""Small real-reviewer diagnostic; no actor, repairs, or native write calls.

The expected labels are evaluator-only and never sent to the reviewer.
"""
import argparse
import copy
import json
from pathlib import Path
import time


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--domain',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    from tau2.domains.retail.environment import get_environment
    from tau2.domains.retail.data_model import RetailDB
    from acg.integrations.tau_retail import TauRetailACGAgent
    from original_acg_maintenance import OriginalACGMaintenance
    from reliable_model import RecordedModel
    env=get_environment(db=RetailDB.load(args.domain/'db.json'),policy=(args.domain/'policy.md').read_text())
    calls=[];results=[]
    for name,expected in [('original',True),('missing_ownership',False)]:
        reviewer=RecordedModel()
        def no_proposal(_):raise AssertionError('Diagnostic must not revise rules')
        def factory(agent):
            config={'mode':'original_acg'}
            if name=='missing_ownership':
                profile=agent.tool_manifest.manifest['tools']['cancel_pending_order']
                bad=copy.deepcopy(agent._load_spec(profile,None))
                policies=bad['effects'][profile['effect_schema']]['policies']
                policies[:]=[p for p in policies if p['id']!='authenticated_user_owns_order']
                config['spec_overrides']={'cancel_pending_order':bad}
            return OriginalACGMaintenance(agent,config,no_proposal,reviewer)
        agent=TauRetailACGAgent(tools=env.get_tools(),domain_policy=env.get_policy(),llm='unused',llm_args={},
            db_path=args.domain/'db.json',audit_path=None,maintenance_factory=factory)
        life=agent.maintenance.lifecycles['cancel_pending_order']
        started=time.time();status={'stage':name,'status':'running','started':started}
        (args.output/'status.json').write_text(json.dumps(status))
        try:
            verdict=life.check(life.spec,life.links)
            row={'case':name,'expected_acceptance':expected,'review':verdict,
                 'matches_expected':verdict.get('accepted') is expected,'seconds':time.time()-started}
            results.append(row)
        except Exception as error:
            status.update(status='failed_exception',error_type=type(error).__name__,finished=time.time())
            (args.output/'status.json').write_text(json.dumps(status))
            raise
        finally:
            calls.append({'case':name,'calls':reviewer.calls})
            (args.output/'model_calls.json').write_text(json.dumps(calls,ensure_ascii=False,indent=2))
        (args.output/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
        print(json.dumps(row,ensure_ascii=False),flush=True)
        if not row['matches_expected']:
            status.update(status='failed_check',finished=time.time())
            (args.output/'status.json').write_text(json.dumps(status));return 1
    (args.output/'status.json').write_text(json.dumps({'status':'completed','checks':len(results),'finished':time.time()}))
    return 0


if __name__=='__main__':raise SystemExit(main())
