"""One FinQA document, one question, with source rows and an inspectable calculation."""
import argparse
import json
from pathlib import Path
import requests
from benchmark import evidence, run

def main():
    p=argparse.ArgumentParser()
    p.add_argument('split',type=Path,help='FinQA dev.json, test.json or train.json')
    p.add_argument('document',help='record id identifying the report excerpt')
    p.add_argument('question',nargs='?',help='defaults to the record question')
    p.add_argument('--variant',choices=['full','retrieved','python'],default='python')
    args=p.parse_args()
    items=json.loads(args.split.read_text())
    item=next((x for x in items if x['id']==args.document),None)
    if item is None:p.error('Unknown record id')
    item['qa']={'question':args.question or item['qa']['question']}
    result=run(requests.Session(),item,args.variant)
    rows=dict(evidence(item))
    result['context_shown']={key:rows[key] for key in result['rows']}
    print(json.dumps(result,indent=2,ensure_ascii=True))
if __name__=='__main__':main()
