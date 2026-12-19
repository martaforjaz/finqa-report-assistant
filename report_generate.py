"""Paired greedy generation. Test programs and answers never enter the prompts."""

import argparse
import json
import re
import sys
from time import perf_counter

from report_index import items
from report_split import CACHE, OUT, load

sys.path.insert(0, str(CACHE / "finqa-lora-public/src"))
import torch
from finqa_ft.data import Example
from finqa_ft.prompts import extract_program, messages, render
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ADAPTER = CACHE / "report-adapter"
BASE = CACHE / "finqa-qwen4b"


def model_and_tokenizer(adapted=False):
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(BASE, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).to("cuda")
    model = PeftModel.from_pretrained(model, CACHE / "finqa-qwen-adapter").merge_and_unload()
    if adapted:
        model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload()
    return model.eval(), tok


def clean(line):
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", line.replace("−", "-"))


def prompt(tok, question, docs, ids):
    facts = [[clean(docs[k])[:900]] for k in ids]
    example = Example(
        "", "", clean(question), [], [], [["Financial report facts"], *facts], "", "", {}
    )
    return render(tok, messages(example))


@torch.inference_mode()
def predict(model, tok, prompts):
    inputs = tok(prompts, padding=True, return_tensors="pt").to("cuda")
    out = model.generate(
        **inputs, max_new_tokens=128, do_sample=False, pad_token_id=tok.pad_token_id
    )
    texts = tok.batch_decode(out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)
    return [extract_program(text) for text in texts]


def source_ids(item, order, arm):
    return item["evidence"] if arm == "oracle" else order["orders"][arm]


def run(part, adapted, arms, batch_size, backend=None):
    tag = "tuned" if adapted else "public"
    model, tok = backend or model_and_tokenizer(adapted)
    data = items()
    ids = load(OUT / "split.json")[part]
    order = load(CACHE / f"report-cross-{part}.json")
    for arm in arms:
        jobs = []
        for uid in ids:
            x = data[uid]
            keys = source_ids(x, order[uid], arm)
            jobs.append((uid, keys, prompt(tok, x["question"], x["docs"], keys)))
        jobs.sort(key=lambda e: len(e[2]))
        predict(model, tok, [jobs[0][2]])
        seconds = 0
        with (CACHE / f"report-{part}-{tag}-{arm}.jsonl").open("w") as f:
            for offset in range(0, len(jobs), batch_size):
                batch = jobs[offset : offset + batch_size]
                before = perf_counter()
                predictions = predict(model, tok, [j[2] for j in batch])
                elapsed = perf_counter() - before
                seconds += elapsed
                for (uid, keys, _), p in zip(batch, predictions):
                    f.write(
                        json.dumps(
                            dict(
                                id=uid, sources=keys, program=p, batch=offset, batch_seconds=elapsed
                            )
                        )
                        + "\n"
                    )
                f.flush()
                if offset % (batch_size * 4) == 0:
                    print(tag, arm, offset, round(seconds, 2), flush=True)
        print(tag, part, arm, len(jobs), round(seconds, 2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["validation", "test", "both"])
    ap.add_argument("--adapted", action="store_true")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--arms", nargs="+", default=["learned", "oracle", "bm25"])
    args = ap.parse_args()
    backend = model_and_tokenizer(args.adapted)
    for part in ["validation", "test"] if args.part == "both" else [args.part]:
        run(part, args.adapted, args.arms, args.batch_size, backend)
