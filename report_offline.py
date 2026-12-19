"""Compare warmed, pre-retrieved generation on identical report questions."""

import argparse
import gc
from hashlib import sha256
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from report_audit import equivalent
from report_batch import BatchGraphDecoder
from report_cross import combine
from report_generate import model_and_tokenizer, predict, prompt, torch
from report_gpu import GPU
from report_index import items
from report_precision import convert
from report_split import CACHE, OUT, dump, load
from report_structure import anchored
from report_verify import verify


def jobs(tokenizer, data, part):
    chosen = load(GPU / "selection.json")["chosen"]
    options = (chosen["minimum"], chosen["radius"])
    split = load(OUT / "split.json")[part]
    rankings = load(CACHE / f"report-cross-{part}.json")
    result = []
    for uid in split:
        x, row = data[uid], rankings[uid]
        order = combine(row["scores"], row["cross_scores"])
        assert order[:8] == row["orders"]["combined"]
        alternative = anchored(x["docs"], order, *options)
        entry = dict(id=uid)
        for name, keys in (("hybrid", order[:8]), ("anchored", alternative)):
            entry[name] = dict(keys=keys, text=prompt(tokenizer, x["question"], x["docs"], keys))
        result.append(entry)
    return sorted(result, key=lambda e: len(e["hybrid"]["text"]))


def timed(fn, texts):
    torch.cuda.synchronize()
    start = perf_counter()
    guesses = fn(texts)
    torch.cuda.synchronize()
    return 1000 * (perf_counter() - start), guesses


def evaluate(data, batches, outputs, names, bf16=None):
    result = {}
    for name in names:
        mode = "anchored" if name == "anchored" else "hybrid"
        scores = []
        for job in batches:
            uid = job["id"]
            item = data[uid]
            sources = job[mode]["keys"]
            program = outputs[name][uid]
            trace = verify(program, {k: item["docs"][k] for k in sources})
            digest = sha256((program or "").encode()).hexdigest()
            correct = trace["value"] == item["answer"]
            scores.append(
                dict(
                    id=uid,
                    correct=correct,
                    invalid=trace["value"] is None,
                    equivalent=correct and equivalent(item["program"], program),
                    full=set(item["evidence"]).issubset(sources),
                    program_sha256=digest,
                    same_program=(
                        digest == bf16[uid]["program_sha256"]
                        if bf16 is not None
                        else program == outputs[names[0]][uid]
                    ),
                )
            )
        result[name] = scores
    return result


def summary(rows, times, reference):
    return dict(
        n=len(rows),
        correct=sum(row["correct"] for row in rows),
        equivalent=sum(row["equivalent"] for row in rows),
        invalid=sum(row["invalid"] for row in rows),
        full=sum(row["full"] for row in rows),
        same_program=sum(row["same_program"] for row in rows),
        gained=sum(r["correct"] and not ref["correct"] for r, ref in zip(rows, reference)),
        lost=sum(not r["correct"] and ref["correct"] for r, ref in zip(rows, reference)),
        batch_p50_ms=round(float(np.median(times)), 3),
        batch_p95_ms=round(float(np.percentile(times, 95)), 3),
        questions_per_second=round(len(rows) * 1000 / sum(times), 3),
    )


@torch.inference_mode()
def run(part, size, precision, graph_only=False):
    if precision != "bf16" and (not graph_only or size % 16):
        raise ValueError("8-bit layers require --graph-only and a multiple of 16")
    model, tok = model_and_tokenizer(True)
    data = items()
    workload = jobs(tok, data, part)
    warm = jobs(tok, data, "validation")[:size]
    quantized = convert(model, precision) if precision != "bf16" else 0
    gc.collect()
    torch.cuda.empty_cache()
    fixed = torch.cuda.memory_allocated()
    graph = BatchGraphDecoder(model, tok, batch=size, capacity=1280, project=True)
    names = ["graph"] if graph_only else ["eager", "graph", "anchored"]
    decoders = dict(eager=lambda x: predict(model, tok, x), graph=graph, anchored=graph)
    times, outputs = {k: [] for k in names}, {k: {} for k in names}
    fallbacks = {k: 0 for k in names}
    memory = {k: [] for k in names}
    prompts = [job["hybrid"]["text"] for job in warm]
    for name in names:
        timed(decoders[name], prompts)
    print("warm", precision, "parameters converted", quantized, flush=True)
    for offset in range(0, len(workload), size):
        batch = workload[offset : offset + size]
        # Rotate the first measured implementation, retaining identical batch membership.
        rotation = (offset // size) % len(names)
        for name in names[rotation:] + names[:rotation]:
            key = "anchored" if name == "anchored" else "hybrid"
            prompts = [job[key]["text"] for job in batch]
            if len(prompts) < size:
                prompts += [prompts[-1]] * (size - len(prompts))
            torch.cuda.reset_peak_memory_stats()
            ms, guesses = timed(decoders[name], prompts)
            memory[name].append(torch.cuda.max_memory_allocated())
            if name != "eager" and graph.fallback:
                fallbacks[name] += 1
            times[name].append(round(ms, 3))
            for job, hypothesis in zip(batch, guesses):
                outputs[name][job["id"]] = hypothesis
        if offset % (4 * size) == 0:
            print("batch", offset, {name: round(times[name][-1]) for name in names}, flush=True)
    bf16 = None
    if precision != "bf16":
        base = load(GPU / f"precision-bf16-{part}.json")
        assert base["batch"] == size
        bf16 = {row["id"]: row for row in base["records"]["graph"]}
        assert list(bf16) == [job["id"] for job in workload]
    scores = evaluate(data, workload, outputs, names, bf16)
    reference = scores[names[0]] if bf16 is None else list(bf16.values())
    results = {
        "part": part,
        "precision": precision,
        "batch": size,
        "capacity": graph.capacity,
        "chunk": graph.chunk,
        "max_new_tokens": 128,
        "vocab": model.config.vocab_size,
        "projected_vocab": len(graph.allowed),
        "reference": "bf16_graph" if graph_only else "bf16_eager",
        "quantized_mlp_weights": quantized,
        "model_allocated_mib": round(fixed / 2**20, 1),
        "peak_allocated_mib": {k: round(max(v) / 2**20, 1) for k, v in memory.items()},
        "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": str(torch.__version__),
        "fallback_batches": fallbacks,
        "batch_ms": times,
        "records": scores,
        "summary": {k: summary(scores[k], times[k], reference) for k in names},
    }
    stem = "precision" if graph_only else "batch"
    GPU.mkdir(exist_ok=True)
    print("summary", results["summary"], "peak", results["peak_allocated_mib"], flush=True)
    dump(GPU / f"{stem}-{precision}-{part}.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--precision", choices=("bf16", "fp8", "int8"), default="bf16")
    cli.add_argument("--size", type=int, default=32)
    cli.add_argument("--part", choices=("test", "validation"), default="validation")
    cli.add_argument("--graph-only", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=2):
        run(args.part, args.size, args.precision, args.graph_only)
