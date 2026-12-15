"""Unified Retail wiring: original authorization + Lambda maintenance + one-shot graph.

This module configures existing mechanisms; it does not extract user goals or
grant approval. No model call occurs at import or factory construction.
"""
import json
import os
from pathlib import Path

from autonomous_retail import _recorded_clients
from original_acg_maintenance import OriginalACGMaintenance


def create_maintenance(agent):
    if agent.graph_mode not in {'oneshot', 'oneshot_reads', 'oneshot_ordering'}:
        raise ValueError('Unified Retail requires graph_mode in {oneshot, oneshot_reads, oneshot_ordering}')
    path = os.environ.get('ACG_AUTONOMOUS_LAMBDA_CONFIG')
    config = json.loads(Path(path).read_text(encoding='utf-8')) if path else {'mode': 'original_acg'}
    if config.get('mode') != 'original_acg':
        raise ValueError('Unified Retail preserves original contracts: use original_acg maintenance mode')
    proposer, reviewer = _recorded_clients(agent)
    return OriginalACGMaintenance(agent, config, proposer, reviewer)


create_maintenance.resets_original_manifest = True
create_maintenance.incremental_runtime = True
