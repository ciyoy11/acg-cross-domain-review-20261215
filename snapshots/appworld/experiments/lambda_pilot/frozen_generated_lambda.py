"""Evaluate a preconstructed artifact without rule generation or revision."""
import json
import os
from pathlib import Path
from acg.integrations.tool_catalog import ToolCatalog
from autonomous_retail import _recorded_clients
from domain_lambda import DomainLambdaMaintenance, fingerprint


class FrozenGeneratedLambda(DomainLambdaMaintenance):
    def __init__(self,agent,artifact,task_reader):
        catalog=ToolCatalog(agent.tools).snapshot()
        required={n for n,t in catalog.items() if t['mutates_state']}
        if (artifact.get('ready') is not True or set(artifact.get('initial_bundles',{}))!=required
                or artifact.get('policy_fingerprint')!=fingerprint(agent.domain_policy)
                or artifact.get('catalog_fingerprint')!=fingerprint(catalog)):
            raise ValueError('Complete artifact must match the current policy and real tool interfaces')
        def no_generation(_):raise RuntimeError('Frozen artifact cannot generate or revise rules')
        super().__init__(agent,{'arm':'frozen','initial_bundles':artifact['initial_bundles'],
            'source_links':artifact['source_links']},no_generation,task_reader)
        for name,bundle in list(self.bundles.items()):
            self._install(name,bundle,self.bundle_links[name])

    def before_candidate(self,calls,state=None):
        for call in calls:
            if call.name not in self.specs:
                return 'This tool has no specification in the fixed domain artifact.'
            self._runtime_arguments[call.name]=call.arguments
            text=self._extract_task_values(call.name)
            if text:return text
        return None

    def after_outcome(self,outcome):pass

    def register_tool(self,tool):
        raise ValueError('Fixed-artifact evaluation cannot change tool interfaces')


def create_maintenance(agent):
    path=Path(os.environ['ACG_AUTONOMOUS_LAMBDA_CONFIG'])
    config=json.loads(path.read_text(encoding='utf-8'))
    if config.get('mode')!='generated_acg_fixed':raise ValueError('generated_acg_fixed mode required')
    artifact_path=(path.parent/config['artifact']).resolve()
    artifact=json.loads(artifact_path.read_text(encoding='utf-8'))
    _,task_reader=_recorded_clients(agent)
    return FrozenGeneratedLambda(agent,artifact,task_reader)


create_maintenance.generated_only=True
