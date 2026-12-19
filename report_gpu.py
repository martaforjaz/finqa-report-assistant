"""Pre-indexed report QA benchmark on the frozen MultiHiertt split."""

import argparse
import platform
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from report_ask import Assistant
from report_decode import BufferedGraphDecoder, GraphDecoder
from report_generate import torch
from report_index import items
from report_split import CACHE, OUT, dump, load

GPU = OUT / "gpu"


def stats(rows, names):
    summary = {}
    for name in names:
        times = [row[name]["ms"] for row in rows]
        summary[name] = {
            "p50_ms": round(float(np.median(times)), 3),
            "p95_ms": round(float(np.percentile(times, 95)), 3),
            "correct": sum(row[name]["correct"] for row in rows),
            "invalid": sum(row[name]["invalid"] for row in rows),
            "same_program_as_graph": sum(row[name]["same_program"] for row in rows),
            "gained": sum(row[name]["correct"] and not row["graph"]["correct"] for row in rows),
            "lost": sum(not row[name]["correct"] and row["graph"]["correct"] for row in rows),
        }
    return summary


def measure(assistant, data, ids, decoders, progress=None, prior=None):
    rows = list(prior or [])
    if [r["id"] for r in rows] != ids[: len(rows)] or any(
        set(row) != {"id", *decoders} for row in rows
    ):
        raise ValueError("Checkpoint does not match the requested IDs and decoder choice")
    for i, uid in enumerate(ids[len(rows) :], len(rows)):
        item = data[uid]
        index = assistant.index(item["docs"])
        names = list(decoders)
        if i % 2:
            names.reverse()
        row, answers = dict(id=uid), {}
        for name in names:
            assistant.fast = decoder = decoders[name]
            torch.cuda.synchronize()
            start = perf_counter()
            answer = assistant.ask(item["question"], item["docs"], index, fast=True)
            torch.cuda.synchronize()
            elapsed = 1000 * (perf_counter() - start)
            answers[name] = answer
            row[name] = dict(
                ms=round(elapsed, 3),
                correct=answer["value"] == item["answer"],
                invalid=answer["value"] is None,
                review=bool(answer["review"]),
                readbacks=getattr(decoder, "readbacks", None),
                fallback=getattr(decoder, "fallback", None),
            )
        for name, answer in answers.items():
            if list(answer["sources"]) != list(answers["graph"]["sources"]):
                raise RuntimeError("Evidence differs between trials")
            row[name]["same_program"] = answer["program"] == answers["graph"]["program"]
        rows.append(row)
        if (i + 1) % 25 == 0:
            if progress:
                dump(progress, rows)
            print("paired", i + 1, stats(rows, names), flush=True)
    return rows


def run(n, resume=False):
    split = load(OUT / "split.json")
    if not 1 <= n <= len(split["test"]):
        raise ValueError("Choose a positive count within the held-out split")
    data = items()
    worker = Assistant()
    print("Models loaded", flush=True)
    decoders = {
        "graph": GraphDecoder(worker.llm, worker.tok),
        "buffered": BufferedGraphDecoder(worker.llm, worker.tok),
        "projected": BufferedGraphDecoder(worker.llm, worker.tok, project=True),
    }
    metadata = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "chunk": 2,
        "capacity": 1536,
        "vocab": worker.llm.config.vocab_size,
        "projected_vocab": len(decoders["projected"].allowed),
    }
    print(metadata, flush=True)
    measure(worker, data, split["validation"][:1], decoders)
    checkpoint = CACHE / "finqa-gpu-progress.json"
    prior = load(checkpoint) if resume else []
    if prior:
        # Resume without selecting a different decoder based on timing jitter.
        initial = load(GPU / "online-initial-selection.json")
        validation = initial.get("validation", [])
        scores = initial["validation_summary"]
        winner = initial["candidate"]
        if not validation and initial.get("validation_ids") != split["validation"][1:13]:
            raise ValueError("Expected the original validation split")
    else:
        validation = measure(worker, data, split["validation"][1:13], decoders)
        scores = stats(validation, decoders)
        candidates = [
            name
            for name in ("buffered", "projected")
            if scores[name]["correct"] >= scores["graph"]["correct"]
        ]
        if not candidates:
            raise RuntimeError("Neither buffered decoder retained validation accuracy")
        winner = min(candidates, key=lambda name: scores[name]["p50_ms"])
        if n == len(split["test"]):
            GPU.mkdir(exist_ok=True)
            dump(
                GPU / "online-initial-selection.json",
                {
                    "validation_summary": scores,
                    "candidate": winner,
                    "validation": validation,
                    "validation_ids": split["validation"][1:13],
                },
            )
    print("validation", scores, "candidate", winner, flush=True)
    paired = {name: decoders[name] for name in ("graph", winner)}
    torch.cuda.reset_peak_memory_stats()
    print("previously measured", len(prior), flush=True)
    rows = measure(worker, data, split["test"][:n], paired, checkpoint, prior)
    result = {
        "metadata": metadata,
        "validation": validation,
        "validation_ids": split["validation"][1:13],
        "validation_summary": scores,
        "candidate": winner,
        "resumed_after": len(prior),
        "requests": rows,
        "summary": stats(rows, paired),
        "peak_allocated_mib_all_decoders": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_reserved_mib_all_decoders": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }
    print(result["summary"], flush=True)
    if n == len(split["test"]):
        GPU.mkdir(exist_ok=True)
        dump(GPU / "online.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--n", type=int, default=500)
    cli.add_argument("--resume", action="store_true", help="Resume a matching interrupted run")
    args = cli.parse_args()
    with threadpool_limits(limits=3):
        run(args.n, args.resume)
