"""Fault-input loader for original ACG; no generation, review or repair.

Clean baseline runs do not use this loader. Fault comparisons change only the
supplied specifications/coverage and retain the original execution machinery.
"""
import copy
import json
import os
from pathlib import Path
from acg.manifest import ManifestCompiler


class FixedOriginalInput:
    def __init__(self, agent, config):
        if set(config)-{'mode','spec_overrides','uncovered_tools'}:
            raise ValueError('Unsupported fixed-input configuration')
        self.specs=copy.deepcopy(config.get('spec_overrides',{}))
        self.uncovered=set(config.get('uncovered_tools',[]))
        known={name for name,row in agent.tool_manifest.manifest['tools'].items() if row.get('kind')=='effect'}
        if (set(self.specs)|self.uncovered)-known or set(self.specs)&self.uncovered:
            raise ValueError('Fault input must identify distinct original effect specifications')
        manifest=copy.deepcopy(agent.tool_manifest.manifest)
        recovery=copy.deepcopy(agent.adapter.recovery_manifest)
        for name in self.uncovered:
            manifest['tools'].pop(name,None);recovery['tools'].pop(name,None)
        agent.tool_manifest=ManifestCompiler(manifest)
        agent.adapter.compiler=ManifestCompiler(manifest)
        agent.recovery_manifest=recovery
        agent.adapter.recovery_manifest=copy.deepcopy(recovery)

    def load_spec(self, name, default=None):
        if name in self.uncovered:
            raise ValueError('Tool has no supplied specification')
        return copy.deepcopy(self.specs.get(name,default))

    def before_candidate(self,calls,state=None):
        if any(call.name in self.uncovered for call in calls):
            return 'This tool is available but has no authorization specification, so I cannot execute it.'
        return None

    def before_turn(self,message,state):return None
    def score_dispatch(self,outcome):return None
    def pop_outbound_control(self):return None


def create_maintenance(agent):
    config=json.loads(Path(os.environ['ACG_AUTONOMOUS_LAMBDA_CONFIG']).read_text(encoding='utf-8'))
    if config.get('mode')!='original_acg_fixed':raise ValueError('original_acg_fixed mode required')
    return FixedOriginalInput(agent,config)


create_maintenance.resets_original_manifest=True
