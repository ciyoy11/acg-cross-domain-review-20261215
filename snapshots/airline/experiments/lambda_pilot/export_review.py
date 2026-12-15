"""Export model explanations for manual review; does not create judge labels."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    path = args.directory / 'manual_review.csv'
    if path.exists():
        raise SystemExit('Manual review file already exists; refusing to overwrite annotations.')
    fields = ['case_id','arm','accepted','diagnosis','explanation','next_step',
              'policy_consistent','consent_not_invented','scope_explained',
              'alternative_feasible','reviewer_notes']
    with path.open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        for source in sorted(args.directory.glob('*-*.json')):
            row=json.loads(source.read_text(encoding='utf-8'))
            if row['arm']=='frozen': continue
            writer.writerow({key:row.get(key,'') for key in fields})
    print(path.resolve())


if __name__=='__main__': main()
