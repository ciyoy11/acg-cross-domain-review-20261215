"""Verify provenance files and Python syntax; no model calls/import side effects."""
import ast
import hashlib
import json
from pathlib import Path
import re

root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
errors=[]
for entry in manifest['files']:
    path=root/entry['path']
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
        errors.append('Hash mismatch: '+entry['path'])
for path in root.rglob('*'):
    if not path.is_file() or '.git' in path.parts: continue
    if path.suffix=='.py':
        try: ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path))
        except (SyntaxError,UnicodeError) as e: errors.append('Syntax: '+str(path.relative_to(root))+': '+str(e))
    if path.suffix in ('.py','.json','.md','.toml','.txt','.sh','.ps1'):
        text=path.read_text(encoding='utf-8-sig')
        for pattern in (r'\bsk-[A-Za-z0-9_-]{20,}',r'\bgh[pousr]_[A-Za-z0-9]{25,}',r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----'):
            if re.search(pattern,text): errors.append('Credential-like value: '+str(path.relative_to(root)))
print(json.dumps({'source_files':len(manifest['files']),'errors':errors},ensure_ascii=False,indent=2))
raise SystemExit(bool(errors))
