"""Answer a question about a MultiHiertt-style report. One GPU worker, one caller."""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from evidence_router import choose, expand, parse, route
from report_cross import CROSS, combine, score_pairs, shortlist
from report_decode import BufferedGraphDecoder, GraphDecoder
from report_generate import model_and_tokenizer, predict, prompt, torch
from report_index import PROMPT, items
from report_rank import MODEL, retrieve
from report_split import CACHE, OUT, documents, dump, load
from report_structure import anchored
from report_verify import review, verify

# isort: split
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


class Assistant:
    def __init__(self, projected=False, table_context=False):
        self.projected = projected
        self.table_context = table_context
        self.llm, self.tok = model_and_tokenizer(True)
        self.doc_tokenizer = AutoTokenizer.from_pretrained(CACHE / "finqa-bge")
        self.encoder = (
            AutoModel.from_pretrained(CACHE / "finqa-bge", dtype=torch.float16)
            .cuda()
            .eval()
        )
        self.cross = (
            AutoModelForSequenceClassification.from_pretrained(CROSS).cuda().eval()
        )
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
            chunks.append(
                torch.nn.functional.normalize(cls).half().float().cpu().numpy()
            )
        return np.vstack(chunks)

    def index(self, docs):
        if not docs:
            raise ValueError("A report must include at least one source.")
        return self.encode(list(docs.values()))

    def ask(self, question, docs, index, fast=False, *, bundles=False):
        sims = index @ self.encode([PROMPT + question])[0]
        _, scores = retrieve(question, docs, sims, self.ranker)
        candidates = shortlist(scores)
        probs = score_pairs(
            self.cross,
            self.cross_tok,
            [question] * len(candidates),
            [docs[k] for k in candidates],
        )
        cross = dict(zip(candidates, probs))
        ranked = combine(scores, cross)
        selected = anchored(docs, ranked, 2, 1) if self.table_context else ranked[:8]
        extra = {}
        if bundles:
            cells = parse(docs)
            expanded = expand(question, docs, ranked, cells)
            new = [k for k in expanded if k not in cross]
            if new:
                fresh = score_pairs(
                    self.cross,
                    self.cross_tok,
                    [question] * len(new),
                    [docs[k] for k in new],
                )
                cross.update(zip(new, fresh))
                ranked = combine(scores, cross)
            selected, priority, kind = route(question, docs, ranked, cells)
        for key in selected:
            # New anchors beyond the cross-encoder shortlist have no calibrated score.
            cross.setdefault(key, 0.0)
        text = prompt(self.tok, question, docs, selected)
        if fast and self.fast is None:
            self.fast = (
                BufferedGraphDecoder(self.llm, self.tok, project=True)
                if self.projected
                else GraphDecoder(self.llm, self.tok)
            )
        program = self.fast(text) if fast else predict(self.llm, self.tok, [text])[0]
        evidence = {key: docs[key] for key in selected}
        if bundles:
            proposed = program
            program, trace, changed = choose(program, evidence, priority, cells, kind)
            extra = dict(
                expanded=expanded,
                new=new,
                priority=priority,
                kind=kind,
                changed=changed,
                proposed=proposed,
            )
        else:
            trace = verify(program, evidence)
        return dict(
            program=program,
            **trace,
            review=review(trace, cross, self.min_score),
            sources=evidence,
            **extra,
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
            print(
                j,
                round(result["eager"]["ms"]),
                round(result["graph"]["ms"]),
                flush=True,
            )
    report = {
        "n": len(ids),
        "same_program": sum(
            t["eager"]["program"] == t["graph"]["program"] for t in timings
        ),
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
    choice.add_argument(
        "--report", type=Path, help="JSON with table_description and paragraphs"
    )
    choice.add_argument("--benchmark", action="store_true")
    cli.add_argument("--question")
    cli.add_argument("--fast", action="store_true")
    cli.add_argument(
        "--bundles",
        action="store_true",
        help="Retrieve missing operands and check source groups",
    )
    cli.add_argument(
        "--projected",
        action="store_true",
        help="Use the experimental arithmetic-vocabulary CUDA Graph",
    )
    cli.add_argument(
        "--table-context",
        action="store_true",
        help="Reserve slots for contextual paragraphs next to highly ranked tables",
    )
    args = cli.parse_args()
    if args.report and not args.question:
        cli.error("--question is required with --report")
    if args.benchmark and (args.projected or args.table_context or args.bundles):
        cli.error("Run report_gpu.py or report_offline.py for the new experiments")
    with threadpool_limits(limits=3):
        system = Assistant(projected=args.projected, table_context=args.table_context)
        if args.benchmark:
            benchmark(system)
        else:
            report = documents(load(args.report))
            print(
                json.dumps(
                    system.ask(
                        args.question,
                        report,
                        system.index(report),
                        args.fast or args.projected,
                        bundles=args.bundles,
                    ),
                    indent=2,
                )
            )
