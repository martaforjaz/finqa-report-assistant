"""Train the official BERT-base FinQANet on annotated evidence and evaluate a locked lot."""
import json, random, sys
from pathlib import Path
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
TMP=ROOT.parent/"tmp"
SRC=TMP/"finqa-source"
GEN=SRC/"code/generator"
sys.path[:0]=[str(TMP/"finqanet-deps"),str(GEN),str(SRC/"code/utils"),str(SRC/"code/evaluate")]
import torch
from transformers import BertTokenizer
from Model_new import Bert_model
from config import parameters as conf
from finqa_utils import read_mathqa_entry,convert_single_mathqa_example,indices_to_prog
from evaluate import eval_program
from benchmark import evidence,same
from structured import rows_for
seed=731
random.seed(seed)
torch.manual_seed(seed)
torch.set_float32_matmul_precision("high")
conf.retrieve_mode="single"
conf.model_size=str(TMP/"finqanet-bert")
conf.cache_dir=str(TMP)
tok=BertTokenizer.from_pretrained(conf.model_size)
tok.tokenize=lru_cache(maxsize=100000)(tok.tokenize)
ops=["EOF","UNK","GO",")"]+[s+"(" for s in (GEN/"operation_list.txt").read_text().splitlines() if s.strip()]
const=[s.lower().replace(".","_") for s in (GEN/"constant_list.txt").read_text().splitlines() if s.strip()]
def load(name):
    return json.loads((SRC/"dataset"/(name+".json")).read_text())
def page(i):
    return i["id"].rsplit("-",1)[0]
def question(i):
    return " ".join(i["qa"]["question"].lower().split())

import re
from collections import defaultdict,Counter
from finqa_utils import program_tokenization
from audit_official import category,to_expr
def report(i):
    return i["id"].rsplit("/",1)[0]
items=load("train")+load("dev")+load("test")
old_ids=set()
for path in ROOT.glob("*results.jsonl"):
    if path.name.startswith("argument-set"):continue
    for line in path.read_text().splitlines():
        old_ids.add(json.loads(line).get("id"))
old_ids.update(json.loads((ROOT/"finqanet-training-summary.json").read_text())["validation"])
old_reports={report(i) for i in items if i["id"] in old_ids}
groups=defaultdict(list)
for i in items:
    if report(i) not in old_reports and type(i["qa"]["exe_ans"]) in (int,float) and rows_for(i) and {k for k,_ in rows_for(i)}==set(i["qa"]["gold_inds"]):
        groups[report(i)].append(i)
rng=random.Random(20261221)
keys=sorted(groups)
rng.shuffle(keys)
reserved=set()
seen=set()
def select():
    result=[]
    while keys and len(result)<120:
        key=keys.pop()
        reserved.add(key)
        candidates=groups[key].copy()
        rng.shuffle(candidates)
        for i in candidates:
            if question(i) not in seen:
                result.append(i)
                seen.add(question(i))
                break
    assert len(result)==120
    return result
test=select()
val=select()
train=[i for i in load("train") if report(i) not in reserved and question(i) not in seen]
assert len(reserved)==240 and not reserved.intersection(map(report,train))
(ROOT/"argument-set-split.json").write_text(json.dumps(dict(seed=20261221,test=[i["id"] for i in test],validation=[i["id"] for i in val],training=[i["id"] for i in train]),indent=2))
L=256
P=30
def features(items,training):
    data=[]
    for i in items:
        qa={"question":i["qa"]["question"],"model_input":rows_for(i)}
        if training:
            qa["program"]=i["qa"]["program"]
        # Supply only table labels from the annotated evidence to the generator.
        relevant={k for k,_ in qa["model_input"]}
        table=[r for idx,r in enumerate(i["table"]) if f"table_{idx}" in relevant]
        e=read_mathqa_entry(dict(id=i["id"],qa=qa,table=table),tok)
        try:
            f=convert_single_mathqa_example(e,training,tok,L,P,ops,len(ops),const,len(const),tok.cls_token,tok.sep_token)
        except (AssertionError,IndexError,ValueError):
            if not training:raise
            continue
        if f:
            data.append((f[0],e,i))
    return data
tr=features(train,True)
va=features(val,False)
print("train/valid",len(tr),len(va),flush=True)
def forward(batch,training):
    def tensor(k):
        return torch.tensor([getattr(r[0],k) for r in batch],device="cuda")
    ids=tensor("program_ids")
    mask=tensor("program_mask")
    model.program_length=int(mask.sum(1).max().item()) if training else P
    with torch.autocast("cuda",dtype=torch.bfloat16):
        logits=model(training,tensor("input_ids"),tensor("input_mask"),tensor("segment_ids"),tensor("option_mask"),ids,mask,"cuda")
    if training:
        n=model.program_length
        loss=torch.nn.functional.cross_entropy(logits.float().flatten(0,1),ids[:,:n].reshape(-1),reduction="none")
        token_loss=(loss*mask[:,:n].reshape(-1)).sum()/mask.sum()
        if not aux:
            return token_loss
        offset=len(ops)+len(const)
        pos=torch.arange(n,device="cuda")
        active=mask[:,:n].bool() & ((pos%4==1)|(pos%4==2))
        probs=logits.float().softmax(-1)[:,:,offset:].clamp(max=1-1e-6)
        # Probability that a source pointer is used at least once.
        membership=-torch.expm1((torch.log1p(-probs)*active.unsqueeze(-1)).sum(1))
        target=torch.zeros_like(membership)
        target.scatter_add_(1,(ids[:,:n]-offset).clamp_min(0),(active & (ids[:,:n]>=offset)).float())
        target=target.clamp_max(1)
        valid=tensor("option_mask")[:,offset:].bool()
        positive=target.bool() & valid
        negative=(~target.bool()) & valid
        penalties=-(membership.clamp_min(1e-6).log()*positive).sum()/positive.sum().clamp_min(1)
        penalties-=((1-membership).clamp_min(1e-6).log()*negative).sum()/negative.sum().clamp_min(1)
        return token_loss+0.15*penalties
    return logits.float().cpu()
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

def decode(data,corrected=False):
    model.eval()
    out=[]
    with torch.no_grad():
        for j in range(0,len(data),12):
            batch=data[j:j+12]
            scores=forward(batch,False)
            for (_,e,i),score in zip(batch,scores):
                ids=score.argmax(-1).tolist()
                if 0 in ids:ids=ids[:ids.index(0)+1]
                tokens=indices_to_prog(ids,e.numbers,e.number_indices,L,ops,len(ops),const,len(const))
                if corrected:tokens=fix(tokens,e,score,i["qa"]["question"])
                invalid,v=eval_program(tokens,i["table"])
                answer=v if not invalid and type(v) in (int,float) else None
                r=dict(id=i["id"],program=i["qa"]["program"],gold=i["qa"]["exe_ans"],raw=to_expr(tokens),answer=answer,tokens=tokens)
                label=category(r,r)
                # Same operations in the same steps; swapping arguments in
                # one or more noncommutative steps reproduces the reference.
                gold=program_tokenization(r["program"])
                if label!="correct" and tokens[-1:]==gold[-1:]==["EOF"] and len(tokens)==len(gold):
                    def atom(t):
                        if t.startswith(("#","const_")):return t
                        try:return float(t.replace(",","").rstrip("%"))/(100 if t.endswith("%") else 1)
                        except ValueError:return t
                    ordered=True
                    swapped=False
                    for k in range(0,len(tokens)-1,4):
                        a,b=map(atom,tokens[k+1:k+3])
                        c,d=map(atom,gold[k+1:k+3])
                        if tokens[k]!=gold[k] or not ((a,b)==(c,d) or (a,b)==(d,c)):
                            ordered=False
                            break
                        if (a,b)!=(c,d) and tokens[k] in ("divide(","subtract(","exp(","greater("):swapped=True
                    if ordered and swapped:label="order"
                r["category"]=label
                out.append(r)
    return out

te=features(test,False)
assert len(te)==len(va)==120
base_order=tr.copy()
history={}
for aux in (False,True):
    torch.manual_seed(seed)
    tr=base_order.copy()
    random.seed(seed)
    model=Bert_model(1,768,0.1,L,P,ops,const).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5)
    best=-1
    ckpt=TMP/("argument-set-"+str(aux)+".pt")
    history[str(aux)]=[]
    for epoch in range(1,5):
        model.train()
        random.shuffle(tr)
        for j in range(0,len(tr)-1,12):
            opt.zero_grad(set_to_none=True)
            loss=forward(tr[j:j+12],True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            opt.step()
        score=sum(r["category"]=="correct" for r in decode(va))
        history[str(aux)].append(score)
        print("validation",aux,epoch,score,flush=True)
        if score>best:
            best=score
            torch.save(model.state_dict(),ckpt)
    del opt,model
for aux in (False,True):
    model=Bert_model(1,768,0.1,L,P,ops,const).cuda()
    model.load_state_dict(torch.load(TMP/("argument-set-"+str(aux)+".pt"),weights_only=True))
    for corrected in (False,True):
        out=decode(te,corrected)
        (ROOT/f"argument-set-{int(aux)}-{int(corrected)}-results.jsonl").write_text("".join(json.dumps(r)+"\n" for r in out))
        print(aux,corrected,Counter(r["category"] for r in out),flush=True)
    del model
(ROOT/"argument-set-training.json").write_text(json.dumps(dict(history=history,training_count=len(tr))))
