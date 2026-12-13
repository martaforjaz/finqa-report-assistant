"""Benchmark a frozen candidate selector against FinQANet and its numeric verifier."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from semantic_benchmark import audit_runs, blind, check_split, dump, summarize, time_predictions
from semantic_report_intervals import cluster_intervals


ROOT = Path(__file__).resolve().parent
DEFAULT_IDS = ROOT / "semantic-verifier" / "split.json"
DEFAULT_OUTPUT = ROOT / "grounded-ranking" / "previous-holdout"


def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluation_inputs(ids_path, external_path, source, split):
    manifest = load_json(ids_path)
    ids = manifest["test"] if isinstance(manifest, dict) else manifest
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Evaluation requires nonempty, unique question IDs")
    if external_path:
        external = load_json(external_path)
        external_ids = {x["id"] for x in external}
        if len(external_ids) != len(external) or external_ids.intersection(source):
            raise ValueError("External records must have unique IDs distinct from FinQA")
        if not set(ids).issubset(external_ids):
            raise ValueError("An ID in the evaluation manifest is missing from the external data")
        source.update({x["id"]: x for x in external})
    if not set(ids).issubset(source):
        raise ValueError("Cannot resolve all IDs to source records")
    effective = {**split, "test": ids}
    check_split(effective)
    return effective


def candidate_diagnostics(source, ids, records, method, score_candidates):
    """Inspect coverage and score ties with gold references only after timing ends."""
    import candidate_reranker as cr
    from evaluate import program_tokenization
    from semantic_verifier import program_ok

    result = []
    for key in ids:
        item = blind(source[key])
        answers, programs, scores = score_candidates(item)
        scores = np.asarray(scores)
        assert scores.shape == (len(programs),) and np.isfinite(scores.max())
        top = int(np.argmax(scores))
        predicted = records[key, method]
        assert list(programs[top]) == predicted["tokens"]
        assert predicted["candidate_count"] == len(programs)
        assert records[key, "numeric"]["candidate_count"] == len(programs)
        assert records[key, "base"]["tokens"] == list(programs[0])
        reference = source[key]["qa"]
        ref_program = program_tokenization(reference["program"])
        correct = [cr.net.same(ans, reference["exe_ans"]) for ans in answers]
        equivalent = [program_ok(ref_program, program, ok) for program, ok in zip(programs, correct)]
        top_ties = np.flatnonzero(scores == scores[top]).tolist()
        assert equivalent[top] == predicted["execution_and_formula_correct"]
        result.append(dict(
            id=key, reference_steps=len(ref_program) // 4, candidates=len(programs),
            valid_numeric_values=sum(a is not None for a in answers),
            with_eof=sum(p[-1:] == ("EOF",) for p in programs),
            correct_values=sum(correct), equivalent_programs=sum(equivalent),
            selected_index=top, tied_best_count=len(top_ties),
            equivalent_among_ties=any(equivalent[i] for i in top_ties),
            equivalent_selected=equivalent[top],
        ))
    return result


def compare(source, split, generator, bundles, arms, selectors):
    import candidate_reranker as cr
    import semantic_verifier as sv

    def predict(item, arm):
        if arm in ("base", "numeric"):
            return sv.predict(item, generator, bundles, arm)
        answers, programs, scores = selectors[arm](item)
        best = int(np.argmax(scores))
        return list(programs[best]), answers[best], len(programs)

    # Disable the inherited tokenizer memoization so repeated timing passes
    # include query tokenization, just as in the previous comparison.
    if hasattr(cr.net.tok.tokenize, "__wrapped__"):
        cr.net.tok.tokenize = cr.net.tok.tokenize.__wrapped__
    records = time_predictions(source, split, predict, cr.net.torch.cuda.synchronize, arms=arms)
    audit_runs(records, source)
    return records


def load_selector(method, generator, bundles):
    if method == "decoder":
        import whole_program_scoring as ranking
        ranker = ranking.load_ranker()
        return lambda item: ranking.candidates(item, generator, bundles, ranker)

    import candidate_reranker as cr
    import grounded_program_ranker as ranking
    ranker = ranking.load_ranker()

    def score(item):
        base = cr.infer_batch(generator, [item])[0]
        features, answers, programs = cr.candidate_set(item, base, bundles["index"])
        scores = ranking.scores(item, base, features, answers, programs, bundles, ranker)
        return answers, programs, scores

    return score


def write_results(output, records, ids, diagnostics, ids_path, external_path, cluster_unit, arms):
    # The grounded configurations are chosen by validation within the model.
    # Reporting all three arms here involves no test-based model selection.
    summary = summarize(records, ids, None, arms=arms)
    del summary["validation_selected_arm"]
    ordered = [records[key, name] for key in ids for name in arms]
    summary.update(
        evaluation_ids_sha256=sha256(ids_path),
        external_data_sha256=sha256(external_path) if external_path else None,
        coverage=dict(
            with_numeric_candidate=sum(r["correct_values"] > 0 for r in diagnostics),
            with_equivalent_candidate=sum(r["equivalent_programs"] > 0 for r in diagnostics),
            missed_despite_equivalent_candidate=sum(
                r["equivalent_programs"] > 0 and not r["equivalent_selected"] for r in diagnostics
            ),
            no_equivalent_candidate=sum(r["equivalent_programs"] == 0 for r in diagnostics),
            tied_highest_score=sum(r["tied_best_count"] > 1 for r in diagnostics),
            equivalent_available_in_tie_but_missed=sum(
                r["equivalent_among_ties"] and not r["equivalent_selected"] for r in diagnostics
            ),
        ),
    )
    if "decoder" in arms:
        summary["coverage_arm"] = "decoder"
    for name in arms:
        metrics = summary["variants"][name]
        metrics["clusters"] = metrics.pop("reports")
        metrics["cluster_unit"] = cluster_unit
        metrics["missing_eof"] = sum(records[key, name]["tokens"][-1:] != ["EOF"] for key in ids)
        if all("correct_at_two_decimals" in records[key, name] for key in ids):
            metrics["correct_at_two_decimals"] = sum(records[key, name]["correct_at_two_decimals"] for key in ids)
    if ids_path.resolve() == DEFAULT_IDS.resolve() and not external_path:
        previous = ROOT / "semantic-verifier" / "predictions.jsonl"
        for line in previous.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if row["variant"] not in ("base", "numeric"):
                continue
            new = records[row["id"], row["variant"]]
            assert new["tokens"] == row["tokens"] and new["answer"] == row["answer"]
    intervals = cluster_intervals(ordered, arms=arms)
    intervals["unit"] = cluster_unit
    intervals["clusters"] = intervals.pop("reports")
    if external_path:
        # Save per-ID metrics and times. Source questions, extracted values and
        # annotated or generated programs can be reconstructed from the release.
        fields = ("id", "variant", "candidate_count", "trials_ms", "execution_correct",
                  "execution_and_formula_correct", "error", "correct_at_two_decimals")
        ordered = [{field: row[field] for field in fields if field in row} for row in ordered]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "predictions.jsonl").open("w", encoding="utf8") as out:
        for row in ordered:
            out.write(json.dumps(row, allow_nan=False) + "\n")
    dump(output / "candidate-diagnostics.json", diagnostics)
    dump(output / "paired-intervals.json", intervals)
    dump(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", type=Path, default=DEFAULT_IDS)
    parser.add_argument("--external", type=Path, help="JSON array of FinQA-compatible records")
    parser.add_argument("--method", choices=("grounded", "decoder"), default="grounded",
                        help="The decoder arm times the active whole-program scoring configuration, including when validation retains the numeric verifier.")
    parser.add_argument("--include-grounded", action="store_true",
                        help="Also evaluate the frozen evidence-aware ranker during a decoder benchmark.")
    parser.add_argument("--cluster-unit", help="Grouping used for uncertainty intervals", default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.include_grounded and args.method != "decoder":
        parser.error("--include-grounded requires --method decoder")
    if (args.ids.resolve() != DEFAULT_IDS.resolve() or args.external or args.method != "grounded") and args.output.resolve() == DEFAULT_OUTPUT:
        parser.error("Use --output to keep a separate record of the additional evaluation")

    from threadpoolctl import threadpool_limits
    import candidate_reranker as cr
    import semantic_verifier as sv

    with threadpool_limits(limits=2):
        if sha256(DEFAULT_IDS) != load_json(sv.OUT / "generator.json")["split_sha256"]:
            raise ValueError("Generator provenance differs from the split")
        source = cr.sources()
        split = evaluation_inputs(args.ids, args.external, source, load_json(DEFAULT_IDS))
        generator, bundles = sv.load_predictor()
        methods = ("grounded", "decoder") if args.include_grounded else (args.method,)
        selectors = {method: load_selector(method, generator, bundles) for method in methods}
        arms = ("base", "numeric", *methods)
        records = compare(source, split, generator, bundles, arms, selectors)
        for row in records.values():
            if "tatqa_scale" in source[row["id"]]:
                # Adapter and annotation express results in the table's displayed
                # units. This diagnostic allows rounding to two decimals.
                row["correct_at_two_decimals"] = row["answer"] is not None and round(row["answer"], 2) == round(row["gold"], 2)
        diagnostics = candidate_diagnostics(source, split["test"], records, args.method, selectors[args.method])
        unit = args.cluster_unit or ("table" if args.external else "issuer/year")
        write_results(args.output, records, split["test"], diagnostics, args.ids, args.external, unit, arms)


if __name__ == "__main__":
    main()
