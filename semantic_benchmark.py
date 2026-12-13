"""Time frozen policies on the locked test questions, then audit both execution and formula."""
from collections import Counter
from itertools import combinations
import hashlib
import json
import random
from pathlib import Path
from statistics import median
import time

from benchmark import same
from operand_grpo_audit import classify, percentile95

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "semantic-verifier"
ARMS = ("base", "numeric", "semantic")
REPEATS = 3
SEED = 118751
METRICS = ("execution_correct", "execution_and_formula_correct")


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")


def blind(item):
    """Expose the question and annotated row IDs. Withhold programs, answers and explanations."""
    return dict(
        id=item["id"], table=item["table"], pre_text=item["pre_text"], post_text=item["post_text"],
        qa=dict(question=item["qa"]["question"], gold_inds=dict.fromkeys(item["qa"]["gold_inds"])),
    )


def report(key):
    return key.rsplit("/", 1)[0]


def check_split(split):
    groups = [{report(key) for key in split[part]} for part in ("train", "validation", "test")]
    assert all(groups) and not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert len(set(split["test"])) == len(split["test"])


def time_predictions(source, split, predict, synchronize, arms=ARMS):
    blinded = {key: blind(source[key]) for key in split["test"]}
    for key in split["validation"][:8]:
        for arm in arms:
            predict(blind(source[key]), arm)
    synchronize()
    records = {}
    rng = random.Random(SEED)
    for repetition in range(REPEATS):
        ids = list(split["test"])
        rng.shuffle(ids)
        for key in ids:
            order = list(arms)
            rng.shuffle(order)
            for arm in order:
                synchronize()
                start = time.perf_counter()
                tokens, answer, candidates = predict(blinded[key], arm)
                synchronize()
                duration = (time.perf_counter() - start) * 1000
                entry = records.setdefault((key, arm), dict(id=key, report=report(key), variant=arm,
                                           tokens=list(tokens), answer=answer, candidate_count=int(candidates), trials_ms=[]))
                assert entry["tokens"] == list(tokens) and entry["answer"] == answer
                entry["trials_ms"].append(duration)
        print(f"Completed latency measurement {repetition + 1}/{REPEATS}", flush=True)
    return records


def audit_runs(records, source):
    from evaluate import equal_program, eval_program, program_tokenization
    for row in records.values():
        item = source[row["id"]]
        qa = item["qa"]
        ref = program_tokenization(qa["program"])
        invalid, value = eval_program(row["tokens"], item["table"])
        result = value if not invalid and type(value) in (int, float) else None
        assert result == row["answer"], (row["id"], row["variant"], result, row["answer"])
        invalid, value = eval_program(ref, item["table"])
        ref_result = value if not invalid and type(value) in (int, float) else None
        correct = same(result, qa["exe_ans"])
        equivalent = bool(correct and row["tokens"][-1:] == ["EOF"] and equal_program(ref, row["tokens"]))
        row.update(question=qa["question"], gold=qa["exe_ans"], reference_program=qa["program"],
                   reference_execution=ref_result, execution_correct=correct,
                   execution_and_formula_correct=equivalent, error=classify(qa["exe_ans"], row["tokens"], result, ref, ref_result))


def paired(records, ids, before, after):
    both = {}
    for metric in METRICS:
        gained, lost = [], []
        for key in ids:
            orig, new = records[key, before][metric], records[key, after][metric]
            if orig != new:
                (gained if new else lost).append(key)
        both[metric] = dict(gained=len(gained), lost=len(lost), gained_ids=gained, lost_ids=lost)
    return both


def summarize(records, ids, selected_arm, arms=ARMS):
    stats = {}
    for name in arms:
        rows = [records[key, name] for key in ids]
        stats[name] = dict(
            questions=len(rows), reports=len({report(r["id"]) for r in rows}),
            execution_correct=sum(r["execution_correct"] for r in rows),
            execution_and_formula_correct=sum(r["execution_and_formula_correct"] for r in rows),
            correct_value_only=sum(r["execution_correct"] and not r["execution_and_formula_correct"] for r in rows),
            p95_ms=percentile95([median(r["trials_ms"]) for r in rows]),
            errors=dict(Counter(r["error"] for r in rows)),
        )
    comparisons = {f"{a}_to_{b}": paired(records, ids, a, b) for a,b in combinations(arms, 2)}
    return dict(variants=stats, paired=comparisons, validation_selected_arm=selected_arm,
                repetitions_per_question=REPEATS, timing_seed=SEED,
                split_sha256=hashlib.sha256((OUT/"split.json").read_bytes()).hexdigest())


def main():
    from threadpoolctl import threadpool_limits
    import semantic_runtime
    directory = semantic_runtime.configure()
    manifest_hash = hashlib.sha256((directory/"split.json").read_bytes()).hexdigest()
    if json.loads((directory/"generator.json").read_text())["split_sha256"] != manifest_hash:
        raise RuntimeError("Supervised checkpoint belongs to a different evaluation split")
    import candidate_reranker as cr
    import semantic_verifier as sv
    with threadpool_limits(limits=2):
        source = cr.sources()
        split = json.loads((OUT/"split.json").read_text())
        check_split(split)
        generator, bundles = sv.load_predictor()
        selected = bundles["selected_arm"]
        assert selected in ARMS
        if hasattr(cr.net.tok.tokenize, "__wrapped__"):
            cr.net.tok.tokenize = cr.net.tok.tokenize.__wrapped__
        records = time_predictions(source, split, lambda x, arm: sv.predict(x, generator, bundles, arm), cr.net.torch.cuda.synchronize)
        audit_runs(records, source)
        result = summarize(records, split["test"], selected)
        order = [(key, name) for key in split["test"] for name in ARMS]
        (OUT/"predictions.jsonl").write_text("".join(json.dumps(records[k],allow_nan=False)+"\n" for k in order),encoding="utf8")
        dump(OUT/"summary.json", result)
        print(json.dumps(result["variants"]), flush=True)
        print("Validation-selected policy:", selected, flush=True)


if __name__ == "__main__":
    main()
