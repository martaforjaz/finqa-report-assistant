"""Supervised cross-encoder on hard negatives and annotated MultiHiertt training cells."""

import random
from time import perf_counter

import numpy as np

from report_index import items
from report_split import CACHE, OUT, dump, load

# isort: split
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

CROSS = CACHE / "report-cross"
SEED = 9182


def training_pairs(data, split, rankings):
    rng = random.Random(SEED)
    pairs = []
    for uid in split["train"]:
        item = data[uid]
        docs = item["docs"]
        positive = set(item["evidence"])
        ranking = rankings[uid]
        high = list(
            dict.fromkeys(k for ids in ranking["orders"].values() for k in ids if k not in positive)
        )
        rest = sorted(set(docs) - positive - set(high))
        negatives = rng.sample(high, min(len(high), 10)) + rng.sample(rest, min(len(rest), 3))
        pairs.extend(
            (item["question"], docs[k], int(k in positive)) for k in sorted(positive) + negatives
        )
    return pairs


def train(data, split):
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(CACHE / "finqa-bge")
    model = AutoModelForSequenceClassification.from_pretrained(
        CACHE / "finqa-bge", num_labels=2
    ).cuda()
    examples = training_pairs(data, split, load(CACHE / "report-ranking-train.json"))
    rng.shuffle(examples)
    examples.sort(key=lambda p: len(p[0]) + len(p[1]))
    batches = []
    for start in range(0, len(examples), 128):
        q, doc, targets = zip(*examples[start : start + 128])
        tokens = tok(
            list(q),
            list(doc),
            padding=True,
            truncation=True,
            max_length=192,
            pad_to_multiple_of=8,
            return_tensors="pt",
        )
        tokens["labels"] = torch.tensor(targets)
        batches.append(tokens)
    optim = torch.optim.AdamW(model.parameters(), lr=4e-5, fused=True)
    scheduler = get_cosine_schedule_with_warmup(optim, len(batches) // 8, 2 * len(batches))
    model.train()
    started = perf_counter()
    for epoch in range(2):
        rng.shuffle(batches)
        for i, batch in enumerate(batches):
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**{k: v.cuda() for k, v in batch.items()}).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            scheduler.step()
            if i % 150 == 0:
                print(
                    epoch,
                    i,
                    len(batches),
                    loss.item(),
                    round(perf_counter() - started, 1),
                    flush=True,
                )
    model.save_pretrained(CROSS)
    tok.save_pretrained(CROSS)
    return model.eval(), tok


def shortlist(scores):
    return sorted(scores, key=lambda k: (-scores[k], k))[:40]


@torch.inference_mode()
def score_pairs(model, tok, questions, docs):
    inputs = tok(
        questions,
        docs,
        padding=True,
        truncation=True,
        max_length=192,
        pad_to_multiple_of=8,
        return_tensors="pt",
    ).to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(**inputs).logits.float().softmax(1)[:, 1].tolist()


def combine(scores, cross, weight=0.75):
    # Combine on a log-odds scale. No label or answer enters ranking.
    def logit(p):
        return np.log((p + 1e-6) / (1 - p + 1e-6))

    return sorted(
        cross, key=lambda k: (-weight * logit(cross[k]) - (1 - weight) * logit(scores[k]), k)
    )


def rerank(model, tok, data, split, part):
    rows = load(CACHE / f"report-ranking-{part}.json")
    jobs = [(uid, k) for uid in split[part] for k in shortlist(rows[uid]["scores"])]
    jobs.sort(key=lambda pair: len(data[pair[0]]["docs"][pair[1]]) + len(data[pair[0]]["question"]))
    for i in range(0, len(jobs), 256):
        batch = jobs[i : i + 256]
        values = score_pairs(
            model,
            tok,
            [data[uid]["question"] for uid, k in batch],
            [data[uid]["docs"][k] for uid, k in batch],
        )
        for (uid, k), p in zip(batch, values):
            rows[uid].setdefault("cross_scores", {})[k] = p
    for uid, row in rows.items():
        for key, weight in [("cross", 1.0), ("combined", 0.75)]:
            row["orders"][key] = combine(row["scores"], row["cross_scores"], weight)[:8]
    dump(CACHE / f"report-cross-{part}.json", rows)
    if part == "validation":
        for key in rows[uid]["orders"]:
            cover = [
                len(set(r["orders"][key]) & set(data[u]["evidence"])) / len(data[u]["evidence"])
                for u, r in rows.items()
            ]
            print(key, np.mean(cover), cover.count(1))


if __name__ == "__main__":
    torch.set_num_threads(2)
    data = items()
    split = load(OUT / "split.json")
    model, tok = train(data, split)
    for part in ("validation", "test", "train"):
        rerank(model, tok, data, split, part)
        print("Reranked", part, flush=True)
