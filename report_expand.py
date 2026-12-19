"""Exploratory wider-context evaluation on validation data only."""

import json
from time import perf_counter

from report_audit import coverage, equivalent, paired, totals
from report_cross import combine
from report_generate import model_and_tokenizer, predict, prompt
from report_index import items
from report_split import CACHE, OUT, dump, load
from report_verify import verify


def compare(model, tok, data, part):
    rows = load(CACHE / f"report-cross-{part}.json")
    previous = [
        json.loads(line) for line in (OUT / f"{part}-predictions.jsonl").read_text().splitlines()
    ]
    base = {r["id"]: r["arms"]["tuned-combined"] for r in previous}
    jobs = []
    for uid, r in rows.items():
        keys = combine(r["scores"], r["cross_scores"])[:16]
        assert keys[:8] == base[uid]["sources"]
        x = data[uid]
        jobs.append((uid, keys, prompt(tok, x["question"], x["docs"], keys)))
    jobs.sort(key=lambda t: len(t[2]))
    started = perf_counter()
    outputs = {}
    while jobs:
        batch = jobs[: min(32, max(1, 58000 // max(len(t[2]) for t in jobs[:32])))]
        del jobs[: len(batch)]
        guesses = predict(model, tok, [t[2] for t in batch])
        for (uid, keys, _), prog in zip(batch, guesses):
            x = data[uid]
            trace = verify(prog, {k: x["docs"][k] for k in keys})
            value = trace["value"]
            ok = value == x["answer"]
            eq = ok and equivalent(x["program"], prog)
            cited = {k for ids in trace["citations"].values() for k in ids}
            grounded = eq and bool(cited) and not trace["flags"] and cited.issubset(x["evidence"])
            full = coverage(x, keys) == 1
            outcome = (
                "correct"
                if ok
                else ("invalid" if value is None else "generation" if full else "missing_evidence")
            )
            outputs[uid] = dict(
                program=prog,
                sources=keys,
                correct=ok,
                formula=eq,
                citations=trace["citations"],
                grounded=grounded,
                all_sources=full,
                outcome=outcome,
            )
        print(part, len(outputs), round(perf_counter() - started, 2), flush=True)
    result = dict(top8=totals(base), top16=totals(outputs), paired=paired(base, outputs))
    print(result, flush=True)
    dump(OUT / f"{part}-wide.json", dict(summary=result, outputs=outputs))
    return result


if __name__ == "__main__":
    model, tok = model_and_tokenizer(True)
    data = items()
    compare(model, tok, data, "validation")
