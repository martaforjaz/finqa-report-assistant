"""Train a second LoRA on report computations with irrelevant facts mixed in."""

import math
import random
import time
from collections import Counter

from report_generate import ADAPTER, model_and_tokenizer, prompt
from report_index import items
from report_split import CACHE, OUT, dump, load

# isort: split
import torch
from peft import LoraConfig, get_peft_model
from transformers import get_cosine_schedule_with_warmup

SEED = 7071
MICRO = 2
ACCUM = 8


def examples(tok, rng):
    data = items()
    train = load(OUT / "split.json")["train"]
    rankings = load(CACHE / "report-cross-train.json")
    assert set(train) == set(rankings)
    counts = Counter()
    result = []
    rng.shuffle(train)
    for uid in train:
        x = data[uid]
        family = x["family"]
        if not family or counts[family] >= 400:
            continue
        # Use annotated positives for training only, with hard distractors.
        # Vary fact order so rank one cannot act as a target label.
        keys = list(x["evidence"])
        order = rankings[uid]["orders"]["combined"]
        if rng.random() < 0.77:
            keys.extend(k for k in order if k not in keys)
            keys = keys[: max(8, len(x["evidence"]))]
        if rng.random() < 0.55:
            rng.shuffle(keys)
        else:
            keys.sort(key=lambda k: order.index(k) if k in order else len(order))
        source = tok.encode(prompt(tok, x["question"], x["docs"], keys), add_special_tokens=False)
        target = tok.encode("Program: " + x["program"], add_special_tokens=False) + [
            tok.eos_token_id
        ]
        if len(target) > 128 or len(source) > 800:
            continue
        result.append((uid, source, target))
        counts[family] += 1
    print("Supervised examples", len(result), counts, flush=True)
    result.sort(key=lambda ex: len(ex[1]))
    return result


def batch_tensors(rows, pad):
    # Left-pad prompts, right-pad completions and score completion tokens only.
    context = math.ceil(max(len(q) for _, q, _ in rows) / 32) * 32
    width = math.ceil(max(len(a) for _, _, a in rows) / 16) * 16
    tokens, masks, labels = [], [], []
    for _, q, a in rows:
        before, after = context - len(q), width - len(a)
        tokens.append(([pad] * before + q + a + [pad] * after)[:-1])
        masks.append(([0] * before + [1] * (len(q) + len(a)) + [0] * after)[:-1])
        labels.append(a + [-100] * after)
    inputs, mask, labels = [torch.tensor(t, device="cuda") for t in (tokens, masks, labels)]
    return dict(
        input_ids=inputs,
        attention_mask=mask,
        position_ids=(mask.cumsum(-1) - 1).clamp_min(0),
        logits_to_keep=width,
        use_cache=False,
    ), labels


def train():
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    model, tok = model_and_tokenizer()
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.0,
            task_type="CAUSAL_LM",
            bias="none",
        ),
    )
    model.train()
    torch.cuda.empty_cache()
    model.print_trainable_parameters()
    data = examples(tok, rng)
    batches = [data[i : i + MICRO] for i in range(0, len(data), MICRO)]
    rng.shuffle(batches)
    total = math.ceil(len(batches) / ACCUM)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1.5e-4, weight_decay=0.01, fused=True)
    scheduler = get_cosine_schedule_with_warmup(opt, 5, total)
    start = time.perf_counter()
    losses = []
    for i in range(total):
        group = batches[i * ACCUM : (i + 1) * ACCUM]
        opt.zero_grad(set_to_none=True)
        current = 0.0
        for batch in group:
            if torch.cuda.memory_reserved() > 24e9:
                torch.cuda.empty_cache()
            inputs, labels = batch_tensors(batch, tok.pad_token_id)
            logits = model(**inputs).logits
            loss = torch.nn.functional.cross_entropy(
                logits.float().flatten(0, 1), labels.flatten()
            ) / len(group)
            loss.backward()
            current += float(loss.detach())
            del logits, loss
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        losses.append(current)
        if i % 2 == 0:
            dump(
                CACHE / "report-progress.json",
                dict(step=i, elapsed=time.perf_counter() - start, loss=current),
            )
            print(
                i,
                total,
                round(current, 4),
                round(time.perf_counter() - start, 2),
                round(torch.cuda.max_memory_allocated() / 1e9, 2),
                flush=True,
            )
    model.save_pretrained(ADAPTER)
    dump(
        OUT / "training.json",
        dict(
            training_ids=[uid for uid, q, a in data],
            seed=SEED,
            loss=losses,
            steps=total,
            seconds=time.perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    train()
