"""CPU-only first-divergence replay for an explicit, outcome-blind source list."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
from scripts.evaluation.replay_recorded_choices import replay, no_network, sha


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def one(sim, domain, db, comparator):
    socket.socket.connect = no_network
    socket.create_connection = no_network
    return replay(sim, domain, db, comparator=comparator)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 1 <= args.workers <= 8:
        raise ValueError('workers must be 1..8')
    sources = load(args.sources)
    assert len({(c['domain'], c['model']) for c in sources}) == len(sources)
    official = load(ROOT / 'configs/tau_official_data.json')
    hashes = {p.relative_to(ROOT).as_posix(): sha(p)
              for folder, suffix in [('src', '*.py'), ('specs', '*.json')]
              for p in sorted((ROOT / folder).rglob(suffix))}
    source_hashes = {c['source']: sha(ROOT / c['source']) for c in sources}
    if args.baseline:
        assert load(args.baseline / 'input_commitment.json')['sources'] == source_hashes
    write(args.output / 'input_commitment.json', {'code': hashes, 'sources': source_hashes,
          'source_list_sha256': sha(args.sources), 'selection_uses_reward': False,
          'api_calls': 0, 'baseline': str(args.baseline) if args.baseline else None})
    cells = []
    for cell in sources:
        domain, model = cell['domain'], cell['model']
        data = load(ROOT / cell['source'])
        db = ROOT / official['data_root'] / 'tau2/domains' / domain / 'db.json'
        assert sha(db) == official['domains'][domain]['db_sha256']
        ids = [str(s['task_id']) for s in data['simulations']]
        assert len(set(ids)) == len(ids)
        result = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = []
            for s in data['simulations']:
                baseline = load(args.baseline / domain / model / (str(s['task_id']) + '.json')) if args.baseline else None
                if baseline:
                    assert baseline['visible_equivalent'], 'baseline replay must match'
                sim = {'task_id': s['task_id'], 'messages': s['messages']}
                jobs.append(pool.submit(one, sim, domain, db, baseline))
            for future in as_completed(jobs):
                row = future.result()
                result.append(row)
                write(args.output / domain / model / (row['task_id'] + '.json'), row)
        changed, unchanged, errors = [], [], []
        for row in sorted(result, key=lambda r: int(r['task_id'])):
            diff = row['first_difference']
            if diff and diff['reason'] == 'replay_exception':
                errors.append({'task_id': row['task_id'], **diff})
            elif diff:
                changed.append(row['task_id'])
            else:
                unchanged.append(row['task_id'])
        cells.append({**cell, 'changed': changed, 'unchanged': unchanged, 'errors': errors,
                      'source_sha256': source_hashes[cell['source']]})
        write(args.output / 'progress.json', {'cells': cells})
        print(domain, model, len(changed), len(unchanged), len(errors), flush=True)
    assert all(sha(ROOT / p) == h for p, h in hashes.items()), 'runtime changed during audit'
    assert all(sha(ROOT / p) == h for p, h in source_hashes.items()), 'source changed during audit'
    ready = not any(c['errors'] for c in cells) and (bool(args.baseline) or not any(c['changed'] for c in cells))
    write(args.output / 'summary.json', {'ready': ready, 'cells': cells, 'api_calls': 0,
                                       'selection_uses_reward': False})
    return 0 if ready else 1


if __name__ == '__main__':
    raise SystemExit(main())
