"""Answer a question about a MultiHiertt-style report. One GPU worker, one caller."""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from report_cross import CROSS, combine, score_pairs, shortlist
from report_decode import GraphDecoder
from report_generate import model_and_tokenizer, predict, prompt, torch
from report_index import PROMPT, items
from report_rank import MODEL, retrieve
from report_split import CACHE, OUT, documents, dump, load
from report_verify import review, verify

# isort: split
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


class Assistant:
    def __init__(self):
        self.llm, self.tok = model_and_tokenizer(True)
        self.doc_tokenizer = AutoTokenizer.from_pretrained(CACHE / "finqa-bge")
        self.encoder = (
            AutoModel.from_pretrained(CACHE / "finqa-bge", dtype=torch.float16).cuda().eval()
        )
        self.cross = AutoModelForSequenceClassification.from_pretrained(CROSS).cuda().eval()
        self.cross_tok = AutoTokenizer.from_pretrained(CROSS)
        self.ranker = joblib.load(MODEL)
        self.min_score = load(OUT / "threshold.json")["threshold"]
        self.fast = None

    @torch.inference_mode()
    def encode(self, strings):
        chunks = []
        for offset in range(0, len(strings), 256):
            batch = self.doc_tokenizer(
                strings[offset : offset + 256],
                padding=True,
                truncation=True,
                max_length=192,
                return_tensors="pt",
            ).to("cuda")
            cls = self.encoder(**batch).last_hidden_state[:, 0].float()
            chunks.append(torch.nn.functional.normalize(cls).half().float().cpu().numpy())
        return np.vstack(chunks)

    def index(self, docs):
        if not docs:
            raise ValueError("A report must include at least one source.")
        return self.encode(list(docs.values()))

    def ask(self, question, docs, index, fast=False):
        sims = index @ self.encode([PROMPT + question])[0]
        _, scores = retrieve(question, docs, sims, self.ranker)
        candidates = shortlist(scores)
        probs = score_pairs(
            self.cross, self.cross_tok, [question] * len(candidates), [docs[k] for k in candidates]
        )
        cross = dict(zip(candidates, probs))
        selected = combine(scores, cross)[:8]
        text = prompt(self.tok, question, docs, selected)
        if fast and self.fast is None:
            self.fast = GraphDecoder(self.llm, self.tok)
        program = self.fast(text) if fast else predict(self.llm, self.tok, [text])[0]
        evidence = {key: docs[key] for key in selected}
        trace = verify(program, evidence)
        return dict(
            program=program, **trace, review=review(trace, cross, self.min_score), sources=evidence
        )


def benchmark(assistant, n=50):
    data = items()
    ids = load(OUT / "split.json")["test"][:n]
    timings = []
    warm = data[load(OUT / "split.json")["validation"][0]]
    vectors = assistant.index(warm["docs"])
    for fast in [False, True]:
        assistant.ask(warm["question"], warm["docs"], vectors, fast)
    for j, uid in enumerate(ids):
        item = data[uid]
        before = time.perf_counter()
        index = assistant.index(item["docs"])
        result = dict(id=uid, index_ms=1000 * (time.perf_counter() - before))
        for fast in [bool(j % 2), not bool(j % 2)]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            answer = assistant.ask(item["question"], item["docs"], index, fast)
            torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - start)
            result["graph" if fast else "eager"] = dict(
                ms=elapsed,
                program=answer["program"],
                correct=answer["value"] == item["answer"],
                review=answer["review"],
            )
        timings.append(result)
        if j % 5 == 0:
            print(j, round(result["eager"]["ms"]), round(result["graph"]["ms"]), flush=True)
    report = {
        "n": len(ids),
        "same_program": sum(t["eager"]["program"] == t["graph"]["program"] for t in timings),
    }
    for key in ["eager", "graph"]:
        ms = [row[key]["ms"] for row in timings]
        report[key] = dict(
            p50_ms=float(np.median(ms)),
            p95_ms=float(np.percentile(ms, 95)),
            answers=sum(row[key]["correct"] for row in timings),
        )
    print(report, flush=True)
    dump(OUT / "latency.json", dict(summary=report, requests=timings))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("--report", type=Path, help="JSON with table_description and paragraphs")
    choice.add_argument("--benchmark", action="store_true")
    cli.add_argument("--question")
    cli.add_argument("--fast", action="store_true")
    args = cli.parse_args()
    if args.report and not args.question:
        cli.error("--question is required with --report")
    with threadpool_limits(limits=3):
        system = Assistant()
        if args.benchmark:
            benchmark(system)
        else:
            report = documents(load(args.report))
            print(
                json.dumps(
                    system.ask(args.question, report, system.index(report), args.fast), indent=2
                )
            )
