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
baseline=[json.loads(l) for l in (ROOT/"finqanet-comparison-baseline.jsonl").read_text().splitlines()]
pool={i["id"]:i for i in load("dev")+load("test")}
test=[pool[r["id"]] for r in baseline]
testpages=set(map(page,test))
testq=set(map(question,test))
train=load("train")
training_pages=set(map(page,train))
training_q=set(map(question,train))
assert not(testpages & training_pages or testq & training_q)
valpool=[i for i in load("dev") if page(i) not in testpages|training_pages and question(i) not in testq|training_q and type(i["qa"]["exe_ans"]) in (float,int)]
val=random.Random(seed).sample(valpool,120)
assert all([k for k,_ in rows_for(i)]==r["rows"] for i,r in zip(test,baseline))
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
model=Bert_model(1,768,0.1,L,P,ops,const).cuda()
opt=torch.optim.AdamW(model.parameters(),lr=2e-5)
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
        return (loss*mask[:,:n].reshape(-1)).sum()/mask.sum()
    return logits.argmax(-1).tolist()
def evaluate(data):
    model.eval()
    predictions=[]
    with torch.no_grad():
        for j in range(0,len(data),12):
            batch=data[j:j+12]
            preds=forward(batch,False)
            for (_,e,i),ids in zip(batch,preds):
                ids=ids[:ids.index(0)+1] if 0 in ids else ids
                tokens=indices_to_prog(ids,e.numbers,e.number_indices,L,ops,len(ops),const,len(const))
                invalid,value=eval_program(tokens,i["table"])
                ans=value if not invalid and type(value) in (int,float) else None
                predictions.append(dict(id=i["id"],tokens=tokens,answer=ans,gold=i["qa"]["exe_ans"],correct=same(ans,i["qa"]["exe_ans"])))
    return predictions
best=-1
history=[]
ckpt=TMP/"finqanet-best.pt"
for epoch in range(1,5):
    model.train()
    random.shuffle(tr)
    for j in range(0,len(tr)-1,12):
        opt.zero_grad(set_to_none=True)
        loss=forward(tr[j:j+12],True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1)
        opt.step()
        if j%1200==0:print(epoch,j,round(loss.item(),4),flush=True)
    score=sum(r["correct"] for r in evaluate(va))
    history.append(score)
    print("validation",epoch,score,flush=True)
    if score>best:
        best=score
        torch.save(model.state_dict(),ckpt)
model.load_state_dict(torch.load(ckpt,weights_only=True))
pred=evaluate(features(test,False))
(ROOT/"finqanet-trained-results.jsonl").write_text("".join(json.dumps(r)+"\n" for r in pred))
(ROOT/"finqanet-training-summary.json").write_text(json.dumps(dict(seed=seed,validation=[r["id"] for r in val],training_count=len(tr),history=history,best_epoch=history.index(best)+1,test_correct=sum(r["correct"] for r in pred)),indent=2))
print("test",sum(r["correct"] for r in pred),flush=True)
