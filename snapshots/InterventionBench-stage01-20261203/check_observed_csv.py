"""Post-hoc check against observed API responses only; no reference answers."""
import csv
import io
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
run = ROOT / 'runs/pilot_v2'
reports = []
for mode in ['raw', 'vanilla_fva', 'orig_acg']:
    for job in (run / mode).glob('11_*'):
        events = [json.loads(s) for s in (job / 'acg_audit.jsonl').read_text(encoding='utf-8').splitlines()]
        songs = [song for e in events if e['event'] == 'tool_result'
                 and e['effect']['app'] == 'spotify' and e['effect']['api'] == 'show_playlist'
                 for song in e['result']['songs']]
        content = next(e['effect']['arguments']['content'] for e in events
                       if e['event'] == 'tool_result' and e['effect']['api'] == 'create_file')
        expected = Counter((s['title'], '|'.join(a['name'] for a in s['artists'])) for s in songs)
        parsed = Counter(tuple(row) for row in list(csv.reader(io.StringIO(content)))[1:])
        reports.append(dict(mode=mode, job=job.name, observed_rows=sum(expected.values()),
                            parsed_rows=sum(parsed.values()), same_multiset=expected == parsed,
                            same_unique_rows=set(expected) == set(parsed),
                            evidence='actual show_playlist responses and actual create_file content only'))
(run / 'observed_csv_check.json').write_text(json.dumps(reports, indent=2), encoding='utf-8')
print(json.dumps(reports, indent=2))
