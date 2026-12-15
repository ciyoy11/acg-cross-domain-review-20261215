"""Generate classifications solely from the official public API documents."""
from pathlib import Path
import collections
import hashlib
import json
import re
from appworld.api_docs import prepare_api_docs

ROOT = Path(__file__).resolve().parent
APPS = ['amazon', 'phone', 'file_system', 'spotify', 'venmo', 'gmail', 'splitwise', 'simple_note', 'todoist']
AUTH_NAMES = {'login', 'logout', 'signup', 'show_access_token'}

def main():
    entries, counts, docs_snapshot = {}, {}, {}
    for app in APPS:
        docs = prepare_api_docs(app, include_private_apis=False, format='standard')
        docs_snapshot[app] = docs
        counts[app] = len(docs)
        for doc in docs:
            api, method = doc['api_name'], doc['method'].upper()
            names = [p['name'] for p in doc['parameters']]
            path_fields = re.findall(r'\{([^}]+)\}', doc['path'])
            primary_keys = sorted(set(path_fields + [n for n in names if n.endswith(('_id', '_ids'))]))
            category = ('auth' if api in AUTH_NAMES else 'read' if method == 'GET' else 'write')
            entries[f'{app}.{api}'] = dict(app=app, api=api, method=method,
                path=doc['path'], category=category, resource_key_fields=primary_keys,
                path_fields=path_fields, parameter_schema=doc['parameters'],
                resource_types=sorted({k.removesuffix('_ids').removesuffix('_id') for k in primary_keys}),
                description=doc['description'])
    assert len(entries) == 463, counts
    result = dict(schema='appworld-tool-manifest-v1', classification_rules={
        'auth_names': sorted(AUTH_NAMES), 'read': 'GET or api_docs.*',
        'write': 'remaining business POST/PUT/PATCH/DELETE',
        'scope_note': 'parameter/path names identify candidate keys, not proven semantic data dependencies',
        'auth_note': 'auth bypass is the requested baseline convention, not a claim signup is side-effect-free'},
        apps=counts, category_counts=dict(collections.Counter(e['category'] for e in entries.values())),
        tools=entries)
    for name, value in [('appworld_tool_manifest.json', result), ('official_api_docs.json', docs_snapshot)]:
        path = ROOT / name
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
        print(name, hashlib.sha256(path.read_bytes()).hexdigest())
    print(json.dumps(dict(apps=counts, categories=result['category_counts'])))

if __name__ == '__main__':
    main()
