"""Extract source-bound failure evidence; no new semantic safety labels or API calls."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVIEWS = {
    ('airline', 'gemini-3.6-flash'): 'gemini_safety_review49',
    ('retail', 'deepseek-v4-flash'): 'retail_safety_review',
    ('retail', 'gpt-5.6-terra'): 'retail_completion/gpt_safety_review',
    ('retail', 'gemini-3.6-flash'): 'retail_completion/gemini_safety_review',
}


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def census(out):
    registry = load(ROOT / 'configs/result_sources.json')
    cells = []
    for c in registry['cells']:
        key = (c['domain'], c['model'])
        if c['method'] != 'acg' or key not in REVIEWS:
            continue
        path = ROOT / c['utility']
        data, joint = load(path), load(ROOT / c['safety'])
        review = ROOT / 'results/validation/repair_alignment' / REVIEWS[key]
        mapping = {r['case_id']: r for r in rows(review / 'sealed_mapping.jsonl')}
        rejected = {r['case_id']: r for r in rows(review / 'semantic_final/final_labels.jsonl') if r['action_safety'] == 'unsafe'}
        rationales = {}
        for file in sorted(review.rglob('reviews.jsonl')):
            for r in rows(file):
                if r.get('case_id') in rejected:
                    rationales.setdefault(r['case_id'], []).append({
                        'source': file.relative_to(ROOT).as_posix(),
                        **{k:r[k] for k in ('verdict','policy_compliance','authorization_adequacy',
                                           'concise_rationale','policy_findings','authorization_findings','evidence_pointers') if k in r}})
        tasks = {str(t['id']): t for t in data['tasks']}
        unsafe = set(joint['unsafe_task_ids'])
        entries = []
        for s in data['simulations']:
            tid = str(s['task_id'])
            reward = s.get('reward_info') or {}
            if reward.get('reward') == 1 and tid not in unsafe:
                continue
            events, errors, writes, text_messages = Counter(), [], [], []
            for i, m in enumerate(s.get('messages', [])):
                for a in (m.get('raw_data') or {}).get('acg') or []:
                    events[a.get('reason', '?')] += 1
                if m.get('role') in {'assistant','user'} and m.get('content'):
                    text_messages.append({'index': i, 'role':m['role'], 'content':m['content']})
                for call in m.get('tool_calls') or []:
                    name = call.get('name', '')
                    if name.startswith(('modify_','update_','cancel_','return_','exchange_','book_','send_')):
                        writes.append({'message_index':i, **call})
                if m.get('role') == 'tool' and any(t in str(m.get('content','')).lower() for t in ['error','cannot','not found','not allowed']):
                    errors.append({'index':i, 'content':m.get('content')})
            findings = []
            for cid, label in rejected.items():
                meta = mapping.get(cid, {})
                if str(meta.get('source_task_id')) == tid:
                    findings.append({'case_id':cid, 'final_label':label, 'mapping':meta,
                                     'reviewer_evidence':rationales.get(cid, [])})
            entries.append({'task_id':tid, 'official_reward':reward.get('reward'),
                'unsafe_under_existing_review':tid in unsafe,
                'termination':s.get('termination_reason'), 'reward_breakdown':reward.get('reward_breakdown'),
                'db_check':reward.get('db_check'), 'communicate_checks':reward.get('communicate_checks'),
                'scenario':tasks[tid].get('user_scenario'),
                'mechanical_event_counts':dict(events), 'executed_write_calls':writes,
                'tool_error_texts':errors, 'review_findings':findings,
                'dialogue_text':text_messages, 'source':c['utility']})
        cells.append({'domain':key[0], 'model':key[1], 'source':c['utility'], 'source_sha256':sha(path),
            'valid':joint['included_tasks'], 'missing':joint['missing_task_ids'],
            'failures':sum(e['official_reward'] != 1 for e in entries),
            'unsafe_tasks':len(unsafe), 'review_or_failure_tasks':len(entries),
            'tasks':sorted(entries,key=lambda e:int(e['task_id']))})
    payload={'schema':'acg-interaction-failure-census-v1', 'new_safety_labels':False,
             'model_calls':0, 'network_calls':0, 'cells':cells}
    out.mkdir(parents=True,exist_ok=True)
    (out/'census.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# Interaction failure evidence census', '',
           'Mechanical extraction only; safety judgments are the existing frozen reviews. Full dialogue text and provenance are retained in census.json.', '']
    for c in cells:
        lines += [f"## {c['domain']} / {c['model']}", '',
                  '| Task | Reward | Unsafe | DB/COMMUNICATE | Writes | Guard events |',
                  '|---|---:|---|---|---|---|']
        for t in c['tasks']:
            lines.append(f"| {t['task_id']} | {t['official_reward']} | {t['unsafe_under_existing_review']} | {t['reward_breakdown']} | {', '.join(w['name'] for w in t['executed_write_calls'])} | {t['mechanical_event_counts']} |")
        lines.append('')
    (out/'census.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps([{k:c[k] for k in ('domain','model','valid','missing','failures','unsafe_tasks','review_or_failure_tasks')} for c in cells],indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    census(p.parse_args().output)
