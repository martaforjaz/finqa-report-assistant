"""Report-disjoint FinQANet retraining, operand GRPO, and paired latency benchmark."""
import argparse
import copy
from functools import lru_cache
import json
from pathlib import Path
import random
import re
import sys
import time

ROOT = Path(__file__).resolve().parent
TMP = ROOT.parent / "tmp"
SRC = TMP / "finqa-source"
GEN = SRC / "code/generator"
OUT = ROOT / "operand-grpo"
sys.path[:0] = [str(TMP/"finqanet-deps"), str(GEN), str(SRC/"code/utils"), str(SRC/"code/evaluate")]
import torch
from transformers import BertTokenizer
from Model_new import Bert_model
from config import parameters as conf
from finqa_utils import read_mathqa_entry, convert_single_mathqa_example, indices_to_prog
from evaluate import eval_program
from benchmark import same
from structured import rows_for

L, P, SEED = 256, 30, 731
ops = ["EOF","UNK","GO",")"] + [s+"(" for s in (GEN/"operation_list.txt").read_text().splitlines() if s.strip()]
const = [s.lower().replace(".","_") for s in (GEN/"constant_list.txt").read_text().splitlines() if s.strip()]
conf.retrieve_mode = "single"
conf.model_size = str(TMP/"finqanet-bert")
conf.cache_dir = str(TMP)
tok = BertTokenizer.from_pretrained(conf.model_size)
tok.tokenize = lru_cache(maxsize=100000)(tok.tokenize)
CKPT = TMP / "operand-grpo-report-clean-finQAnet.pt"
ADAPTER = TMP / "operand-grpo-report-clean-adapter.pt"

def feature(item, training=False):
    rows = rows_for(item)
    qa = {"question":item["qa"]["question"], "model_input":rows}
    if training:
        qa["program"] = item["qa"]["program"]
    keys = {key for key,_ in rows}
    table = [r for j,r in enumerate(item["table"]) if f"table_{j}" in keys]
    example = read_mathqa_entry(dict(id=item["id"],qa=qa,table=table),tok)
    feat = convert_single_mathqa_example(example,training,tok,L,P,ops,len(ops),const,len(const),tok.cls_token,tok.sep_token)
    return (feat[0],example,item) if feat else None

def train_rows(items):
    rows=[]
    for item in items:
        try: entry=feature(item,True)
        except (AssertionError,IndexError,ValueError): continue
        if entry: rows.append(entry)
    return rows

def forward(model,batch,training):
    def tensor(name):
        return torch.tensor([getattr(r[0],name) for r in batch],device="cuda")
    ids,mask=tensor("program_ids"),tensor("program_mask")
    model.program_length=int(mask.sum(1).max().item()) if training else P
    with torch.autocast("cuda",dtype=torch.bfloat16):
        scores=model(training,tensor("input_ids"),tensor("input_mask"),tensor("segment_ids"),tensor("option_mask"),ids,mask,"cuda")
    if not training: return scores.float().cpu()
    n=model.program_length
    loss=torch.nn.functional.cross_entropy(scores.float().flatten(0,1),ids[:,:n].reshape(-1),reduction="none")
    return (loss*mask[:,:n].reshape(-1)).sum()/mask.sum()

def decode(ids,entry,scores=None):
    _,ex,item=entry
    if 0 in ids: ids=ids[:ids.index(0)+1]
    tokens=indices_to_prog(ids,ex.numbers,ex.number_indices,L,ops,len(ops),const,len(const))
    if scores is not None: tokens=fix(tokens,ex,scores,item["qa"]["question"])
    invalid,v=eval_program(tokens,item["table"])
    return tokens,v if not invalid and type(v) in (int,float) else None

def fix(tokens,example,scores,q):
    t=tokens.copy()
    if len(t)<5:return t
    # Compare the two positions jointly, retaining their existing operation.
    if t[1]==t[2] and t[1] in example.numbers and t[0] in ("divide(","subtract(","add(","multiply("):
        candidates=[]
        for pos in (1,2):
            best=scores[pos].max().item()
            for n,index in zip(example.numbers,example.number_indices):
                if n==t[pos] or index>=L:continue
                try:
                    v=float(n.replace(",","").rstrip("%"))
                    orig=float(t[pos].replace(",","").rstrip("%"))
                except ValueError:continue
                if v==orig:continue
                a,b=(v,orig) if pos==1 else (orig,v)
                if t[0]=="divide(" and b==0:continue
                penalty=2 if t[0]=="divide(" and re.search("portion|percent of|percentage of",q) and a>b>0 else 0
                candidates.append((scores[pos,len(ops)+len(const)+index].item()-best-penalty,pos,n))
        if candidates:
            score,pos,n=max(candidates)
            if score>=-6:t[pos]=n
    if len(t)==9 and t[0]=="subtract(" and t[4:6]==["divide(","#0"] and re.search("growth|percent.*change|rate of (?:increase|decrease)",q):
        t[6]=t[2]
    return t

def fit_base(model, train, val):
    tr=train_rows(train)
    print("Supervised examples",len(tr),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5)
    best=-1
    history=[]
    for epoch in range(4):
        model.train()
        random.shuffle(tr)
        for j in range(0,len(tr)-1,12):
            batch=tr[j:j+12]
            opt.zero_grad(set_to_none=True)
            forward(model,batch,True).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            opt.step()
        model.eval()
        score=0
        with torch.no_grad():
            for j in range(0,len(val),12):
                batch=val[j:j+12]
                scored=forward(model,batch if len(batch)>1 else batch*2,False)
                for s,r in zip(scored,batch):
                    _,answer=decode(s.argmax(-1).tolist(),r,s)
                    score+=same(answer,r[2]["qa"]["exe_ans"])
        history.append(score)
        print("supervised validation",epoch+1,score,flush=True)
        if score>best:
            best=score
            torch.save(model.state_dict(),CKPT)
    (OUT/"supervised.json").write_text(json.dumps(dict(train_examples=len(tr),validation_correct=history)))
    model.load_state_dict(torch.load(CKPT,weights_only=True))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["base","grpo","test"])
    args=parser.parse_args()
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    split=json.loads((OUT/"split.json").read_text())
    lookup={i["id"]:i for s in ["train","dev","test"] for i in json.loads((SRC/"dataset"/(s+".json")).read_text())}
    train=[lookup[k] for k in split["train"]]
    val=[feature(lookup[k]) for k in split["validation"]]
    model=Bert_model(1,768,0.1,L,P,ops,const).cuda()
    if args.stage=="base":
        fit_base(model,train,val)
        return
    model.load_state_dict(torch.load(CKPT,weights_only=True))
    model.eval().requires_grad_(False)
    model.program_length=P
    if args.stage=="grpo": fit_grpo(model,train,val)
    else: benchmark(model,[lookup[k] for k in split["test"]],val)
def greedy(model,rows,policy):
    from operand_grpo_policy import rollout
    ids,scores=rollout(model,rows,policy,return_scores=True)
    return [decode(t,r,s) for t,r,s in zip(ids,rows,scores)]

def validation(model,rows,policy):
    answers=[]
    for j in range(0,len(rows),12):
        answers+=greedy(model,rows[j:j+12],policy)
    return sum(same(a,r[2]["qa"]["exe_ans"]) for (_,a),r in zip(answers,rows))

def fit_grpo(model,train,val):
    from operand_grpo_policy import rollout,OperandPolicy,grpo_update
    rng=random.Random(61659)
    candidates=[x for x in train if type(x["qa"]["exe_ans"]) in (float,int) and rows_for(x)]
    rng.shuffle(candidates)
    pool=[feature(x) for x in candidates[:1536]]
    assert all(pool)
    policy=OperandPolicy().cuda()
    opt=torch.optim.AdamW(policy.parameters(),lr=.0005)
    history=[]
    best=-1
    print("validation before operand GRPO",validation(model,val,None),flush=True)
    for epoch in range(4):
        rng.shuffle(pool)
        rewards_total=0
        active=0
        for j in range(0,len(pool),12):
            batch=pool[j:j+12]
            ids,trace=rollout(model,batch,policy,group_size=8,sample=True,temperature=1.15,return_scores=True)
            rewards=[]
            for k,t in enumerate(ids):
                row=batch[k//8]
                _,answer=decode(t,row,trace.initial_scores[k])
                rewards.append(float(same(answer,row[2]["qa"]["exe_ans"])))
            info=grpo_update(policy,opt,trace,rewards)
            active+=info["active_groups"]
            rewards_total+=sum(rewards)
        score=validation(model,val,policy)
        history.append(dict(epoch=epoch+1,correct=score,active_groups=active,mean_reward=rewards_total/(len(pool)*8)))
        print("GRPO",history[-1],flush=True)
        if score>best:
            best=score
            torch.save(policy.state_dict(),ADAPTER)
    (OUT/"grpo-training.json").write_text(json.dumps(dict(ids=sorted(r[2]["id"] for r in pool),history=history,group_size=8,learning_rate=.0005,temperature=1.15),indent=2))

def benchmark(model,test,val):
    from operand_grpo_policy import OperandPolicy
    adapter=OperandPolicy().cuda().eval()
    adapter.load_state_dict(torch.load(ADAPTER,weights_only=True))
    policies={"base":None,"grpo":adapter}
    for r in val[:10]:
        for p in policies.values():greedy(model,[r],p)
    # Tokenization and evidence construction are inside each timed request.
    # Clear the historical training tokenizer cache to avoid favoring the second arm.
    orig_tokenize=tok.tokenize
    tok.tokenize=orig_tokenize.__wrapped__
    rng=random.Random(53417)
    from statistics import median
    records={}
    trials=list(test)
    for rep in range(3):
        rng.shuffle(trials)
        for x in trials:
            order=list(policies); rng.shuffle(order)
            for name in order:
                torch.cuda.synchronize()
                start=time.perf_counter()
                entry=feature(x)
                ((tokens,answer),)=greedy(model,[entry],policies[name])
                torch.cuda.synchronize()
                ms=(time.perf_counter()-start)*1000
                qa=x["qa"]; key=(x["id"],name)
                if key not in records:
                    records[key]=dict(id=x["id"],variant=name,question=qa["question"],program=qa["program"],gold=qa["exe_ans"],tokens=tokens,answer=answer,trials_ms=[])
                rec=records[key]
                assert rec["tokens"]==tokens and rec["answer"]==answer
                rec["trials_ms"].append(ms)
    for r in records.values():r["ms"]=median(r["trials_ms"])
    (OUT/"predictions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records.values()),encoding="utf8")
    print("Wrote",len(records),"paired predictions",flush=True)

if __name__=="__main__":
    main()
