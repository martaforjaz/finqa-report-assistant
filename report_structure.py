"""Fit a small table-context policy on validation, then freeze it before test scoring."""

import re
from collections import Counter


def anchored(docs, ranked, minimum, radius, budget=8):
    """Reserve slots for paragraphs adjoining highly ranked tables, preserving original order."""
    baseline = ranked[:budget]
    if not minimum:
        return baseline
    support = Counter(k.split("-")[0] for k in baseline if not k.startswith("p"))
    markers = {}
    for key, text in docs.items():
        match = re.fullmatch(r"## Table (\d+) ##", text.strip()) if key.startswith("p") else None
        if match:
            markers[match[1]] = int(key[1:])
    anchors = []
    for delta in [-1] if radius == 1 else [-1, 1]:
        for table, count in support.most_common():
            if table in markers and count >= minimum:
                key = f"p{markers[table] + delta}"
                if key in docs and not docs[key].strip().startswith("## Table "):
                    anchors.append(key)
    reserved = list(dict.fromkeys(anchors))[: budget // 2]
    keep = set((reserved + [key for key in ranked if key not in reserved])[:budget])
    return [key for key in dict.fromkeys([*ranked, *reserved]) if key in keep]


def coverage(records, ids, orders):
    truth = [set(records[uid]["evidence"]) for uid in ids]
    found = [len(set(orders[uid]) & gold) / len(gold) for uid, gold in zip(ids, truth)]
    return dict(complete=found.count(1), mean_recall=round(sum(found) / len(found), 6))


def evaluate(part, settings=None):
    from report_cross import combine
    from report_index import items
    from report_split import CACHE, OUT, load

    data = items()
    rankings = load(CACHE / f"report-cross-{part}.json")
    ids = load(OUT / "split.json")[part]
    all_ranked = {
        uid: combine(row["scores"], row["cross_scores"]) for uid, row in rankings.items()
    }
    assert set(ids) == set(all_ranked)
    assert all(all_ranked[uid][:8] == rankings[uid]["orders"]["combined"] for uid in ids)
    if part == "validation":
        settings = [(0, 1)] + [(k, r) for r in (1, 2) for k in (1, 2, 3, 4)]
    elif not settings:
        raise ValueError("Pass the validation setting before scoring test")
    results = []
    for minimum, radius in settings:
        orders = {
            uid: anchored(data[uid]["docs"], all_ranked[uid], minimum, radius) for uid in ids
        }
        results.append(dict(minimum=minimum, radius=radius, **coverage(data, ids, orders)))
    return results


if __name__ == "__main__":
    import argparse

    from report_split import OUT, dump, load

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--test", action="store_true", help="Use the frozen validation selection")
    folder = OUT / "gpu"
    folder.mkdir(exist_ok=True)
    if cli.parse_args().test:
        best = load(folder / "selection.json")["chosen"]
        results = evaluate("test", [(0, 1), (best["minimum"], best["radius"])])
        dump(folder / "retrieval.json", results)
    else:
        results = evaluate("validation")
        best = max(results, key=lambda item: (item["complete"], item["mean_recall"]))
        dump(folder / "selection.json", {"validation": results, "chosen": best})
    print(results, "chosen", best, flush=True)
