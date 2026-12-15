"""Remove regenerable artifacts only; preserve raw research and freeze evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def contained(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT) or resolved == ROOT:
        raise ValueError(f"Not a contained leaf target: {path}")
    if path.is_symlink():
        raise ValueError(f"Refuse symlink: {path}")
    return resolved


def inventory():
    targets, retained = [], []
    deployment = ROOT / 'results/validation/interaction_repair_20260909/deployment'
    for archive in sorted(deployment.glob('*_complete.zip')):
        members, metadata = [], []
        with zipfile.ZipFile(archive) as z:
            for entry in z.infolist():
                if entry.is_dir():
                    continue
                if entry.filename == '_sync_manifest.json':
                    raw = z.read(entry)
                    metadata.append({'path': entry.filename, 'sha256': sha(raw),
                                     'text': raw.decode('utf-8')})
                    continue
                target = contained(ROOT / entry.filename)
                digest = sha(z.read(entry))
                if not target.is_file() or sha(target.read_bytes()) != digest:
                    retained.append({'path': str(archive.relative_to(ROOT)),
                                     'reason': 'member not identical', 'member': entry.filename})
                    break
                members.append({'path': entry.filename, 'sha256': digest})
            else:
                if members:
                    targets.append({'path': str(archive.relative_to(ROOT)), 'kind': 'archive',
                                    'sha256': sha(archive.read_bytes()), 'members': members,
                                    'embedded_metadata_preserved_in_receipt': metadata,
                                    'bytes': archive.stat().st_size})
    bases = [ROOT / p for p in ('src', 'scripts', 'tests')]
    caches = [p for base in bases for p in base.rglob('__pycache__')]
    if (ROOT / '__pycache__').exists():
        caches.append(ROOT / '__pycache__')
    for cache in caches:
        contained(cache)
        files = sorted(cache.rglob('*'))
        if any(p.is_symlink() for p in files):
            raise ValueError('Symlink inside cache')
        leaves = [p for p in files if p.is_file()]
        if any(p.suffix != '.pyc' for p in leaves):
            retained.append({'path': str(cache.relative_to(ROOT)), 'reason': 'non-pyc cache content'})
            continue
        targets.append({'path': str(cache.relative_to(ROOT)), 'kind': 'cache',
                        'bytes': sum(p.stat().st_size for p in leaves),
                        'members': [{'path': str(p.relative_to(ROOT)), 'sha256': sha(p.read_bytes())}
                                    for p in leaves]})
    return {'schema': 'acg-verified-cleanup-v1', 'targets': targets, 'retained': retained,
            'raw_trajectories_removed': 0, 'frozen_source_bundles_removed': 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    receipt = contained(args.receipt)
    if receipt.exists():
        raise FileExistsError(receipt)
    record = inventory()
    receipt.parent.mkdir(parents=True, exist_ok=True)
    record['applied'] = False
    receipt.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    if args.apply:
        for entry in record['targets']:
            target = contained(ROOT / entry['path'])
            if entry['kind'] == 'archive':
                assert sha(target.read_bytes()) == entry['sha256']
                assert all(sha(contained(ROOT / m['path']).read_bytes()) == m['sha256']
                           for m in entry['members'])
                target.unlink()
            else:
                assert all(sha(contained(ROOT / m['path']).read_bytes()) == m['sha256']
                           for m in entry['members'])
                shutil.rmtree(target)
        record['applied'] = True
        receipt.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'applied': record['applied'], 'targets': len(record['targets']),
                      'bytes': sum(e['bytes'] for e in record['targets']),
                      'retained': record['retained']}))


if __name__ == '__main__':
    main()
