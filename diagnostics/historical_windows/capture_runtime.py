"""Capture first request from the real runner and exit before any network call."""
import json
import os
import sys
import time
from pathlib import Path
import inspect_requests as setup

OUT=Path(__file__).resolve().parent
os.environ['MODEL_API_KEY']='OFFLINE_CAPTURE_NO_NETWORK'
os.environ['ACG_AIRLINE_PROTOCOL']='official_v2'
os.environ['ACG_REVIEW_CACHE_DIR']=str(OUT/'offline_cache')
def capture(**kwargs):
    # The runtime request is saved before the provider sees it. Never store a key.
    clean={k:v for k,v in kwargs.items() if k not in ('api_key',)}
    (OUT/'actual_runtime_request.json').write_text(json.dumps(clean,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Captured actual first runtime request. No API calls.',flush=True)
    raise SystemExit(0)
setup.runner.transport.direct_completion=capture
tag=time.strftime('%Y%m%d_%H%M%S')
sys.argv=['run_tau_airline.py','--condition','acg','--unified','--config',str(setup.ROOT/'runs/repair_smoke_v5_retry/models_used.json'),
          '--task-ids','18','--run-name','offline_request_capture_'+tag,'--output-dir',str(OUT/'capture_runs'/tag)]
setup.runner.main()
