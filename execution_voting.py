"""Experiment inspired by Shi et al. (2022). Vote by executed value on one report."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import random
import statistics
import time
from operand_grpo_experiment import (OUT, SRC, CKPT, Bert_model, L, P, ops, const, feature,
                                     greedy, decode, same, torch)
from operand_grpo_policy import rollout

SAMPLES=16
TEMPERATURE=1.15
def vote(programs):
    valid=[(tokens,answer) for tokens,answer in programs if answer is not None and math.isfinite(answer)]
    if not valid:
        return programs[0]
    counts=Counter(round(answer,5) for _,answer in valid)
    # Greedy appears first and therefore wins ties if it is a tied candidate.
    return max(valid,key=lambda pair:counts[round(pair[1],5)])

def request(model,item,voting):
    row=feature(item)
    greedy_program=greedy(model,[row],None)[0]
    if not voting:
        return greedy_program,[greedy_program]
    seed=int(hashlib.sha256(item["id"].encode()).hexdigest()[:8],16)
    torch.cuda.manual_seed(seed)
    ids,trace=rollout(model,[row],group_size=SAMPLES,sample=True,
                      temperature=TEMPERATURE,return_scores=True)
    candidates=[greedy_program]+[decode(t,row,s) for t,s in zip(ids,trace.initial_scores)]
    return vote(candidates),candidates

def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model=Bert_model(1,768,0.1,L,P,ops,const).cuda()
    model.load_state_dict(torch.load(CKPT,weights_only=True))
    model.eval().requires_grad_(False)
    split=json.loads((OUT/"split.json").read_text())
    extra=json.loads((OUT/"confirmation-ids.json").read_text())
    pool={x["id"]:x for part in ("train","dev","test") for x in json.loads((SRC/"dataset"/f"{part}.json").read_text())}
    from operand_grpo_experiment import tok
    tok.tokenize=tok.tokenize.__wrapped__
    for key in split["validation"][:5]: request(model,pool[key],True)
    rng=random.Random(938172)
    results=[]
    for label,ids in [('original',split["test"]),('confirmation',extra)]:
        for key in ids:
            item=pool[key]
            order=[False,True];rng.shuffle(order)
            for voting in order:
                torch.cuda.synchronize()
                start=time.perf_counter()
                (program,answer),candidates=request(model,item,voting)
                torch.cuda.synchronize()
                ms=(time.perf_counter()-start)*1000
                gold=item["qa"]["exe_ans"]
                results.append(dict(id=key,set=label,variant='vote' if voting else 'base',
                                    answer=answer,gold=gold,program=program,ms=ms,correct=same(answer,gold),
                                    any_correct=any(same(a,gold) for _,a in candidates)))
        print(label,[(v,sum(r["correct"] for r in results if r["set"]==label and r["variant"]==v)) for v in ('base','vote')],flush=True)
    (OUT/"execution-voting.jsonl").write_text(''.join(json.dumps(r)+'\n' for r in results))
if __name__=='__main__':main()
