"""Compare FinQANet generators with identical candidate search and a frozen verifier."""
import argparse
from collections import Counter
from decimal import Decimal
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from threadpoolctl import threadpool_limits

import candidate_reranker as cr
from evaluate import eval_program, program_tokenization
from grounded_rank_benchmark import evaluation_inputs, load_json, sha256
from semantic_benchmark import audit_runs, blind, dump, time_predictions
from operand_grpo_audit import percentile95
from semantic_report_intervals import cluster_intervals
import semantic_verifier as sv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "apollo-augmentation"
TOP_K = 10
METRICS = (
    "any_equivalent_candidate", "top_k_equivalent_candidate",
    "execution_correct", "execution_and_formula_correct",
    "greedy_execution_correct", "greedy_execution_and_formula_correct",
)


def propose(item, generator, bundle):
    base = cr.infer_batch(generator, [item])[0]
    features, answers, programs = cr.candidate_set(item, base, bundle["index"])
    scores = bundle["models"]["numeric"].decision_function(features)
    scores[0] += bundle["numeric_margin"]
    return programs, answers, scores


def predict(item, generator, bundle):
    programs, answers, scores = propose(item, generator, bundle)
    best = int(np.argmax(scores))
    return list(programs[best]), answers[best], len(programs)


def audit_candidates(source, ids, records, models, bundle):
    for key in ids:
        x = source[key]
        masked = blind(x)
        ref = program_tokenization(x["qa"]["program"])
        gold = x["qa"]["exe_ans"]
        valid_flag, gold_result = eval_program(ref, x["table"])
        assert not valid_flag and cr.net.same(gold_result, gold)
        steps = len(ref) // 4
        assert steps >= 2
        common_k = min(TOP_K, *(records[key, arm]["candidate_count"] for arm in models))
        for arm, generator in models.items():
            row = records[key, arm]
            programs, answers, scores = propose(masked, generator, bundle)
            assert len(programs) == row["candidate_count"]
            ordered = np.argsort(-scores, kind="stable")
            best = int(ordered[0])
            assert row["tokens"] == list(programs[best]) and row["answer"] == answers[best]
            correct = [bool(cr.net.same(ans, gold)) for ans in answers]
            equivalent = [sv.program_ok(ref, program, passed) for program, passed in zip(programs, correct)]
            assert row["execution_correct"] == correct[best]
            assert row["execution_and_formula_correct"] == equivalent[best]
            row.update(reference_steps=steps, eligible_top_k=common_k,
                       any_equivalent_candidate=any(equivalent),
                       top_k_equivalent_candidate=any(equivalent[i] for i in ordered[:common_k]),
                       any_numeric_candidate=any(correct), equivalent_candidates=sum(equivalent),
                       selected_rank_in_generation_order=best+1,
                       greedy_execution_correct=correct[0],
                       greedy_execution_and_formula_correct=equivalent[0])
            if "tatqa_display_percent" in x:
                decimals = x.get("tatqa_display_decimals", 2)
                displayed = Decimal(str(x["tatqa_display_percent"]))
                assert round(Decimal(str(gold_result)) * 100, decimals) == displayed
                row["displayed_percent_correct"] = (
                    row["answer"] is not None and round(Decimal(str(row["answer"])) * 100, decimals) == displayed
                )


def aggregate(rows):
    totals = {metric: sum(r[metric] for r in rows) for metric in METRICS}
    totals.update(questions=len(rows), numeric_candidate_available=sum(r["any_numeric_candidate"] for r in rows),
                  equivalent_proposed_but_missed=totals["any_equivalent_candidate"] - totals["execution_and_formula_correct"],
                  no_equivalent_proposal=len(rows) - totals["any_equivalent_candidate"],
                  errors=dict(Counter(r["error"] for r in rows)),
                  mean_candidate_count=round(mean(r["candidate_count"] for r in rows), 2),
                  median_candidate_count=median(r["candidate_count"] for r in rows),
                  p95_ms=percentile95([median(r["trials_ms"]) for r in rows]))
    if "displayed_percent_correct" in rows[0]:
        totals["displayed_percent_correct"] = sum(r["displayed_percent_correct"] for r in rows)
    return totals


def save_results(output, ids, records, arms, metadata):
    rows = [records[k, arm] for k in ids for arm in arms]
    metrics = METRICS
    if "displayed_percent_correct" in rows[0]:
        metrics = (*metrics, "displayed_percent_correct")
    intervals = cluster_intervals(rows, arms=arms, metrics=metrics)
    intervals["unit"] = "table"
    intervals["tables"] = intervals.pop("reports")
    paired = {}
    for before, after in combinations(arms, 2):
        paired[f"{before}_to_{after}"] = {}
        for metric in metrics:
            old = {k for k in ids if records[k, before][metric]}
            new = {k for k in ids if records[k, after][metric]}
            paired[f"{before}_to_{after}"][metric] = dict(gained=len(new-old), lost=len(old-new),
                                                        gained_ids=sorted(new-old), lost_ids=sorted(old-new))
    stats = {}
    by_steps = {}
    for arm in arms:
        arm_rows = [records[k, arm] for k in ids]
        stats[arm] = aggregate(arm_rows)
        by_steps[arm] = {steps: aggregate([r for r in arm_rows if r["reference_steps"] == steps])
                         for steps in sorted({r["reference_steps"] for r in arm_rows})}
    summary = dict(variants=stats, paired=paired, by_reference_steps=by_steps,
                   question_count=len(ids), table_count=intervals["tables"], max_matched_top_k=TOP_K,
                   questions_with_less_than_k=sum(records[k, arms[0]]["eligible_top_k"] < TOP_K for k in ids),
                   **metadata)
    output.mkdir(parents=True, exist_ok=True)
    dump(output/"paired-intervals.json", intervals)
    dump(output/"summary.json", summary)
    # Publish outcomes, anonymized dataset identifiers and timings. Source
    # text, operand values and programs stay with the upstream release.
    omit = {"report", "question", "answer", "tokens", "gold", "reference_program", "reference_execution"}
    with (output/"predictions.jsonl").open("w", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps({k:v for k,v in row.items() if k not in omit}, allow_nan=False)+"\n")
    print(json.dumps(stats, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", type=Path, default=OUT/"new-multistep.json")
    parser.add_argument("--external", type=Path, default=cr.TMP/"apollo-multistep-finqa.json")
    parser.add_argument("--output", type=Path, default=OUT/"external-multistep")
    parser.add_argument("--include-control", action="store_true",
                        help="Also evaluate a freshly trained checkpoint with the original targets.")
    args = parser.parse_args()
    from apollo_generator import CHECKPOINTS, checksum, load_generator

    with threadpool_limits(limits=2):
        original, bundle = sv.load_predictor()
        split_path = sv.OUT/"split.json"
        assert sha256(split_path) == load_json(sv.OUT/"generator.json")["split_sha256"]
        source = cr.sources()
        split = evaluation_inputs(args.ids, args.external, source, load_json(split_path))
        ids = split["test"]
        assert len({k.rsplit("/",1)[0] for k in ids}) == len(ids), "Expected one question per external table"
        arms = ("current", "control", "augmented") if args.include_control else ("current", "augmented")
        hashes = {arm:checksum(CHECKPOINTS[arm]) for arm in arms}
        hashes.update(ids=sha256(args.ids), external=sha256(args.external),
                      training_split=sha256(split_path), verifier=sha256(sv.MODEL))
        trained = load_json(OUT/"training-augmented.json")
        reproduced = load_json(OUT/"training-control.json")
        assert trained["sha256"] == hashes["augmented"] and reproduced["sha256"]["current"] == hashes["current"]
        assert trained["split_sha256"] == reproduced["split_sha256"] == hashes["training_split"]
        if args.include_control:
            assert reproduced["sha256"]["control"] == hashes["control"]
        models = {arm:original if arm == "current" else load_generator(arm) for arm in arms}
        tokenize = cr.net.tok.tokenize
        if hasattr(tokenize, "__wrapped__"):
            cr.net.tok.tokenize = tokenize.__wrapped__
        records = time_predictions(source, split, lambda item,arm: predict(item, models[arm], bundle),
                                   cr.net.torch.cuda.synchronize, arms=tuple(models))
        audit_runs(records, source)
        audit_candidates(source, ids, records, models, bundle)
        metadata = dict(verifier_margin=bundle["numeric_margin"],
                        gpu=cr.net.torch.cuda.get_device_name(), repetitions=3, file_sha256=hashes,
                        selection="Frozen numeric verifier; stable generation order for score ties")
        save_results(args.output, ids, records, arms, metadata)


if __name__ == "__main__":
    main()
