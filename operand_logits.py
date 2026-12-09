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

from audit_official import category,to_expr
from collections import Counter
import re
pool=load("dev")+load("test")
lookup={i["id"]:i for i in pool}
train=load("train")
used=set(json.loads((ROOT/"finqanet-training-summary.json").read_text())["validation"])
for f in ROOT.glob("*manifest.json"):
    if f.name!="operand-logits-manifest.json":
        used.update(json.loads(f.read_text()).get("ids",[]))
used.update(r["id"] for r in map(json.loads,(ROOT/"multistep-results.jsonl").read_text().splitlines()))
used.add(load("dev")[0]["id"])
seen={question(lookup[k]) for k in used if k in lookup}|set(map(question,train))
trainpages=set(map(page,train))
validation_pages={page(lookup[k]) for k in json.loads((ROOT/"finqanet-training-summary.json").read_text())["validation"]}
random.Random(20261219).shuffle(pool)
sample=[]
for i in pool:
    if page(i) in trainpages or question(i) in seen or type(i["qa"]["exe_ans"]) not in (float,int):
        continue
    if not rows_for(i) or set(i["qa"]["gold_inds"])!={k for k,_ in rows_for(i)}:
        continue
    sample.append(i)
    seen.add(question(i))
    if len(sample)==120:break
print("eligible",len(sample))
assert len(sample)==120
(ROOT/"operand-logits-manifest.json").write_text(json.dumps(dict(ids=[i["id"] for i in sample],seed=20261219),indent=2))
model=Bert_model(1,768,0.1,L,P,ops,const).cuda()
model.load_state_dict(torch.load(TMP/"finqanet-best.pt",weights_only=True))
model.eval()
data=features(sample,False)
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
out=[]
with torch.no_grad():
    for j in range(0,len(data),12):
        batch=data[j:j+12]
        def tensor(k):return torch.tensor([getattr(r[0],k) for r in batch],device="cuda")
        with torch.autocast("cuda",dtype=torch.bfloat16):
            scores=model(False,tensor("input_ids"),tensor("input_mask"),tensor("segment_ids"),tensor("option_mask"),tensor("program_ids"),tensor("program_mask"),"cuda").float().cpu()
        for (_,e,i),score in zip(batch,scores):
            ids=score.argmax(-1).tolist()
            if 0 in ids:ids=ids[:ids.index(0)+1]
            original=indices_to_prog(ids,e.numbers,e.number_indices,L,ops,len(ops),const,len(const))
            for variant,tokens in zip(("original","revised"),(original,fix(original,e,score,i["qa"]["question"]))):
                invalid,value=eval_program(tokens,i["table"])
                answer=value if not invalid and type(value) in (int,float) else None
                ref=dict(id=i["id"],gold=i["qa"]["exe_ans"],program=i["qa"]["program"],question=i["qa"]["question"])
                row=dict(ref,variant=variant,tokens=tokens,answer=answer,raw=to_expr(tokens),rows=[k for k,_ in rows_for(i)])
                row["category"]=category(row,ref)
                out.append(row)
(ROOT/"operand-logits-results.jsonl").write_text("".join(json.dumps(r)+"\n" for r in out))
for part in (out[::2],out[1::2]):print(Counter(r["category"] for r in part))
print(Counter((a["category"]=="correct",b["category"]=="correct") for a,b in zip(out[::2],out[1::2])))
print("validation page overlap",sum(page(i) in validation_pages for i in sample))
