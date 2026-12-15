"""Keep completed scores; archive failed executions before an explicit resume."""
from datetime import datetime
import json
from pathlib import Path
import uuid


def archive_failed(output, arm, slot):
    output=Path(output).resolve()
    folder=(output/arm/slot).resolve()
    if not folder.is_relative_to(output) or folder==output:
        raise ValueError('Job path escapes output')
    if not folder.exists(): return None
    meta=folder/'job_meta.json'
    if meta.exists():
        info=json.loads(meta.read_text(encoding='utf8'))
        if info.get('status')=='completed' and (folder/'eval_result.json').exists():
            return None
    target=(output/'failed_attempts'/arm/(slot+'_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])).resolve()
    if not target.is_relative_to(output): raise ValueError('Archive path escapes output')
    target.parent.mkdir(parents=True,exist_ok=True)
    folder.rename(target)
    print('Archived failed attempt: '+str(target),flush=True)
    return target


def account_blocked(output, arms, slot):
    for arm in arms:
        usage=Path(output)/arm/slot/'api_usage.jsonl'
        if not usage.exists(): continue
        for line in usage.read_text(encoding='utf8').splitlines():
            row=json.loads(line)
            if row.get('completed') or row.get('recovery_succeeded'): continue
            if row.get('http_status') in (401,403,429): return True
    return False
