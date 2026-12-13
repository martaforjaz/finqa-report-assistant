"""Evaluate the published FinQA LoRA on oracle rows, with untouched contexts for confirmation."""
from collections import Counter
import json
from pathlib import Path
import random
import sys
from time import perf_counter
from diverse_sample import family
from grounded_tatqa_split import eval_program, program_tokenization, text_key
from benchmark import same

CACHE = Path("../tmp").resolve()
OUT = Path("lora-transfer")
OUT.mkdir(exist_ok=True)
old = json.loads((CACHE/"diverse-frozen-eval.json").read_bytes())
pool = json.loads((CACHE/"diverse-tatqa-pool.json").read_bytes())
used = {x["source_context_id"] for x in old}
questions = {text_key(x["qa"]["question"]) for x in old}
random.Random(6218).shuffle(pool)
fresh, counts = [], Counter()
for x in pool:
    group = family(x["qa"]["program"], x["qa"]["question"])
    wording = text_key(x["qa"]["question"])
    if group and counts[group] < 24 and x["source_context_id"] not in used and wording not in questions:
        counts[group] += 1
        used.add(x["source_context_id"])
        questions.add(wording)
        fresh.append(x)
manifest = {"test":[x["id"] for x in fresh], "strata":{x["id"]:{"family":family(x["qa"]["program"],x["qa"]["question"]), "source":"TAT-QA","cluster":x["source_context_id"]} for x in fresh}}
(OUT/"fresh.json").write_text(json.dumps(manifest,indent=2))
(CACHE/"lora-fresh.json").write_text(json.dumps(fresh))
print("Fresh sample",counts,flush=True)
if "--split-only" in sys.argv:
    sys.exit()
sys.path[:0] = [str(CACHE/"finqa-qwen-deps"),str(CACHE/"finqa-lora-public/src")]
from finqa_ft.prompts import messages, render, extract_program
from finqa_ft.data import Example
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
base = CACHE/"finqa-qwen4b"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16).to("cuda")
model = PeftModel.from_pretrained(model,CACHE/"finqa-qwen-adapter").merge_and_unload().eval()

@torch.inference_mode()
def predict(x):
    qa = x["qa"]
    inds = qa["gold_inds"]
    rows = [row for i,row in enumerate(x["table"]) if i==0 or f"table_{i}" in inds]
    lines = [line for i,line in enumerate(x["pre_text"]+x["post_text"]) if f"text_{i}" in inds]
    ex = Example("", "", qa["question"], lines, [], rows, "", "", {})
    inputs = tok(render(tok,messages(ex)),return_tensors="pt").to("cuda")
    out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    return extract_program(tok.decode(out[0,inputs.input_ids.shape[1]:],skip_special_tokens=True))

predict(old[0])
with (OUT/"predictions.jsonl").open("w") as out:
    for name, dataset in [("fresh",fresh),("previous",old)]:
        for x in dataset:
            started = perf_counter()
            p = predict(x)
            elapsed = 1000*(perf_counter()-started)
            bad, v = eval_program(program_tokenization(p or ""),x["table"])
            row = dict(id=x["id"], split=name, program=p, correct=bool(not bad and same(v,x["qa"]["exe_ans"])),ms=elapsed)
            out.write(json.dumps(row)+"\n")
            out.flush()
