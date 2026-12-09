"""Recover stop reasons from older llama.cpp JSONL traces with legacy stop flags."""
import json
from pathlib import Path
import sys
import requests
from benchmark import generate, retrieve, evidence, classify

def main():
    folder,trace=map(Path,sys.argv[1:])
    samples={x['id']:x for x in json.loads((folder/'test.json').read_text())}
    rows=[json.loads(l) for l in trace.read_text().splitlines()]
    sess=requests.Session()
    corrections=0
    for r in rows:
        # ASCII grammar. Each emitted non-special token adds at least one character.
        # Stripping leading/trailing space and removing the stop delimiter cannot
        # hide 8 characters under this grammar. Longer outputs are replayed.
        if r['answer'] is None or len(r['raw'])<88:continue
        item=samples[r['id']]
        ctx=evidence(item)
        if r['variant']!='full':ctx=retrieve(ctx,r['question'])
        text,limited=generate(sess,ctx,r['question'],r['variant']=='python')
        if r['raw']!=text:raise RuntimeError(f"Replay differs: {r['id']} {r['variant']}")
        if limited:
            corrections+=1
            r['limited']=True
            r['answer']=None
            r['diagnosis']=classify(r,item['qa'])
    verified=trace.with_name('verified.jsonl')
    with verified.open('w') as out:
        for r in rows:out.write(json.dumps(r)+'\n')
    print('Additional truncated expressions excluded',corrections)
if __name__=='__main__':main()
