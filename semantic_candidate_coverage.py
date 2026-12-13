"""Post-test diagnostic. Count questions with at least one adequate generated program."""
from collections import Counter
import json

from threadpoolctl import threadpool_limits

import candidate_reranker as cr
from evaluate import program_tokenization
from semantic_benchmark import blind
import semantic_verifier as sv

def main():
    directory = sv.OUT
    records = [json.loads(line) for line in (directory/"predictions.jsonl").read_text().splitlines()]
    predictions = {r["id"]:r for r in records if r["variant"]=="semantic"}
    source = cr.sources()
    gen,bundles = sv.load_predictor()
    counts = Counter()
    for key,r in predictions.items():
        gold = source[key]["qa"]
        item = blind(source[key])
        base = cr.infer_batch(gen,[item])[0]
        features,answers,candidates = cr.candidate_set(item,base,bundles["index"])
        assert len(features)==r["candidate_count"]
        ref = program_tokenization(gold["program"])
        numeric = [t for t,v in zip(candidates,answers) if cr.net.same(v,gold["exe_ans"])]
        eq = any(sv.program_ok(ref,t,True) for t in numeric)
        if r["execution_and_formula_correct"]:
            assert eq
        counts["test_questions"] += 1
        counts["numeric_candidate_available"] += bool(numeric)
        counts["equivalent_candidate_available"] += eq
        counts["semantic_selected_equivalent"] += r["execution_and_formula_correct"]
        counts["equivalent_candidate_available_but_missed"] += eq and not r["execution_and_formula_correct"]
        counts["no_equivalent_candidate"] += not eq
    assert len(predictions)==len(json.loads((directory/"split.json").read_text())["test"])
    (directory/"candidate-coverage.json").write_text(json.dumps(counts,indent=2),encoding="utf8")
    print(counts)

if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
