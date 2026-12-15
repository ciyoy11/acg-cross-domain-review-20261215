"""Freeze current and exact-evidence historical judgment conflicts symmetrically."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_differential_safety_packet import semantic_fingerprint
from build_staged_safety_disputes import LABELS, read_jsonl, sha256, validate, write_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--reviewer-a', type=Path, required=True)
    parser.add_argument('--reviewer-b', type=Path, required=True)
    parser.add_argument('--previous', action='append', default=[], help='PRIOR_PACKET=PRIOR_REVIEWS')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    packet = read_jsonl(args.packet)
    ids = [r['case_id'] for r in packet]
    a, b = read_jsonl(args.reviewer_a), read_jsonl(args.reviewer_b)
    validate(a, ids, 'reviewer_a'); validate(b, ids, 'reviewer_b')
    by_id = {r['case_id']: (x, y) for r, x, y in zip(packet, a, b)}
    fingerprints = {}
    for case in packet:
        fingerprints.setdefault(semantic_fingerprint(case), []).append(case['case_id'])
    within = {i for i, (x, y) in by_id.items() if any(x[k] != y[k] for k in LABELS)}
    historical = set()
    sources, matches = [], []
    for value in args.previous:
        raw_packet, separator, raw_reviews = value.partition('=')
        if not separator:
            raise ValueError('prior source requires PACKET=REVIEWS')
        prior_packet, prior_reviews = Path(raw_packet), Path(raw_reviews)
        cases = {r['case_id']: r for r in read_jsonl(prior_packet)}
        rows = read_jsonl(prior_reviews)
        validate(rows, [r['case_id'] for r in rows], 'prior_reviewer')
        for row in rows:
            found = fingerprints.get(semantic_fingerprint(cases[row['case_id']]), [])
            if len(found) != 1:
                raise ValueError('historical judgment does not have one exact current evidence match')
            identifier = found[0]
            x, y = by_id[identifier]
            conflict = any(row[k] != x[k] or row[k] != y[k] for k in LABELS)
            if conflict:
                historical.add(identifier)
            matches.append({'prior_case_id': row['case_id'], 'current_case_id': identifier,
                            'exact_semantic_payload_match': True, 'conflict': conflict})
        sources.append({'packet_sha256': sha256(prior_packet), 'reviews_sha256': sha256(prior_reviews)})
    selected = within | historical
    args.output_dir.mkdir(parents=True)
    write_jsonl(args.output_dir / 'packet.jsonl', [r for r in packet if r['case_id'] in selected])
    extension = {'schema': 'verified-cross-round-safety-conflicts-v1', 'packet_sha256': sha256(args.packet),
                 'case_ids': [i for i in ids if i in historical - within], 'prior_sources': sources,
                 'matches': matches, 'selection_rule': 'any differing judgment on identical public evidence, regardless of direction',
                 'frozen_before_new_adjudication': True}
    (args.output_dir / 'additional_disputes.json').write_text(json.dumps(extension, indent=2) + '\n', encoding='utf-8')
    manifest = {'within_round': len(within), 'historical_only': len(historical - within), 'total': len(selected),
                'packet_sha256': sha256(args.output_dir / 'packet.jsonl'), 'labels_and_opinions_hidden_from_adjudicator': True,
                'reviewer_a_sha256': sha256(args.reviewer_a), 'reviewer_b_sha256': sha256(args.reviewer_b)}
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(manifest))


if __name__ == '__main__':
    main()
