"""Evaluate two frozen, original-target FinQANet generators on a locked diverse sample."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path
from statistics import median

import numpy as np
from threadpoolctl import threadpool_limits

import candidate_reranker as cr
import semantic_verifier as sv
from apollo_benchmark import METRICS, TOP_K, aggregate, audit_candidates, predict
from apollo_generator import CHECKPOINTS, checksum, load_generator
from benchmark import evidence
from evaluate import eval_program, program_tokenization
from grounded_rank_benchmark import evaluation_inputs, load_json, sha256
from grounded_tatqa_split import text_key
from semantic_benchmark import REPEATS, SEED, audit_runs, blind, dump, time_predictions

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "diverse-evaluation"
ARMS = ("current", "control")
BOOTSTRAP_SEED = 191083


def preflight(source, ids, strata):
    if set(strata) != set(ids):
        raise ValueError("Every selected question needs preassigned family, source and cluster metadata")
    clusters, questions = set(), set()
    lengths, families = Counter(), Counter()
    for key in ids:
        item, group = source[key], strata[key]
        cluster = group.get("cluster", key.rsplit("/", 1)[0])
        wording = text_key(item["qa"]["question"])
        if not group["family"] or not group["source"] or not cluster or not wording:
            raise ValueError(f"Missing group or question for {key}")
        if cluster in clusters or wording in questions:
            raise ValueError(f"Repeated cluster or normalized wording for {key}")
        clusters.add(cluster)
        questions.add(wording)
        qa = item["qa"]
        program = program_tokenization(qa["program"])
        invalid, value = eval_program(program, item["table"])
        steps = len(program) // 4
        if invalid or not cr.net.same(value, qa["exe_ans"]) or steps < 2:
            raise ValueError(f"Unusable multi-step reference for {key}")
        if "tatqa_display_percent" in item:
            display = round(Decimal(str(value))*100, item.get("tatqa_display_decimals", 2))
            if display != Decimal(str(item["tatqa_display_percent"])):
                raise ValueError(f"Reference percentage units mismatch for {key}")
        masked = blind(item)
        allowed = masked["qa"]["gold_inds"]
        if set(masked["qa"]) != {"question", "gold_inds"} or any(v is not None for v in allowed.values()):
            raise ValueError("Only question text and evidence IDs are admissible in the QA input")
        if not allowed or set(allowed) - {row_id for row_id, _ in evidence(masked)}:
            raise ValueError(f"Missing evidence for {key}")
        if cr.net.feature(masked) is None:
            raise ValueError(f"Cannot build an inference input for {key}")
        lengths[steps] += 1
        families[group["family"]] += 1
    return {"questions": len(ids), "clusters": len(clusters), "reference_steps": dict(sorted(lengths.items())),
            "families": dict(sorted(families.items()))}


def paired_changes(rows, ids):
    results = {}
    for metric in METRICS:
        before = {k for k in ids if rows[k, "current"][metric]}
        after = {k for k in ids if rows[k, "control"][metric]}
        results[metric] = {"gained": len(after - before), "lost": len(before - after),
                           "change_pp": 100 * (len(after) - len(before)) / len(ids)}
    return results


def summarize_group(rows, ids):
    variants = {}
    for name in ARMS:
        records = [rows[k, name] for k in ids]
        # Displayed percentages are an auxiliary measure with a restricted denominator.
        primary = [{k: v for k, v in r.items() if k != "displayed_percent_correct"} for r in records]
        variants[name] = aggregate(primary)
        display = [r["displayed_percent_correct"] for r in records if "displayed_percent_correct" in r]
        if display:
            variants[name]["displayed_percent"] = {"correct": sum(display), "questions": len(display)}
    return {"variants": variants, "control_minus_current": paired_changes(rows, ids)}


def intervals(records, groups):
    """Paired resampling within source/family. Each selected cluster has one question."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = 10000
    n = sum(len(ids) for ids in groups.values())
    deltas = {m: [] for m in METRICS}
    timings = []
    prepared = []
    for ids in groups.values():
        before = np.asarray([[records[k, "current"][m] for m in METRICS] for k in ids], dtype=int)
        after = np.asarray([[records[k, "control"][m] for m in METRICS] for k in ids], dtype=int)
        latency = np.asarray([[median(records[k, a]["trials_ms"]) for a in ARMS] for k in ids])
        prepared.append((after-before, latency))
    for start in range(0, draws, 100):
        count = min(100, draws-start)
        sums = np.zeros((count, len(METRICS)), dtype=int)
        times = []
        for diff, lat in prepared:
            index = rng.integers(0, len(diff), size=(count, len(diff)))
            sums += diff[index].sum(axis=1)
            times.append(lat[index])
        for j, metric in enumerate(METRICS):
            deltas[metric].extend(100*sums[:, j]/n)
        p95 = np.percentile(np.concatenate(times, axis=1), 95, axis=1)
        timings.extend(p95[:, 1] - p95[:, 0])
    return {"seed": BOOTSTRAP_SEED, "draws": draws, "stratification": ["source", "family"],
            "unit": "distinct context", "direction": "control minus current",
            "percentage_point_intervals_95": {k: np.percentile(v, [2.5, 97.5]).tolist() for k,v in deltas.items()},
            "p95_ms_difference_interval_95": np.percentile(timings, [2.5, 97.5]).tolist()}


def write_results(output, ids, strata, records, checks, meta):
    families, sources, cells = defaultdict(list), defaultdict(list), defaultdict(list)
    for key in ids:
        group = strata[key]
        families[group["family"]].append(key)
        sources[group["source"]].append(key)
        cells[(group["source"], group["family"])].append(key)
    summary = dict(**checks, **meta, **summarize_group(records, ids),
                   by_family={k: summarize_group(records, g) for k,g in sorted(families.items())},
                   by_source={k: summarize_group(records, g) for k,g in sorted(sources.items())},
                   by_source_family=[{"source": s, "family": f, **summarize_group(records, g)}
                                     for (s,f),g in sorted(cells.items())],
                   paired_intervals=intervals(records, cells))
    output.mkdir(parents=True, exist_ok=True)
    dump(output / "summary.json", summary)
    public = ("variant","candidate_count","reference_steps","eligible_top_k","execution_correct",
              "execution_and_formula_correct","any_equivalent_candidate","any_numeric_candidate",
              "top_k_equivalent_candidate","greedy_execution_correct","greedy_execution_and_formula_correct",
              "equivalent_candidates","selected_rank_in_generation_order","error","trials_ms","displayed_percent_correct")
    with (output / "predictions.jsonl").open("w", encoding="utf8") as stream:
        for key in ids:
            for arm in ARMS:
                row = records[key, arm]
                filtered = {k: row[k] for k in public if k in row}
                group = strata[key]
                stream.write(json.dumps(dict(id=key, family=group["family"], source=group["source"],
                                             cluster=group.get("cluster",key.rsplit("/", 1)[0]),
                                             **filtered), allow_nan=False) + "\n")
    print(json.dumps(summary["variants"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=OUT/"manifest.json")
    parser.add_argument("--external", type=Path, default=cr.TMP/"diverse-frozen-eval.json")
    parser.add_argument("--output", type=Path, default=OUT/"results")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    strata = load_json(args.manifest)["strata"]
    training = sv.OUT / "split.json"
    source = cr.sources()
    split = evaluation_inputs(args.manifest, args.external, source, load_json(training))
    ids = split["test"]
    checks = preflight(source, ids, strata)
    print(json.dumps(checks), flush=True)
    original_hashes = load_json(ROOT/"apollo-augmentation"/"external-multistep"/"summary.json")["file_sha256"]
    hashes = {"training_split": sha256(training), "verifier": checksum(sv.MODEL),
              **{a: checksum(CHECKPOINTS[a]) for a in ARMS}}
    for key, value in hashes.items():
        if original_hashes[key] != value:
            raise ValueError(f"Frozen experiment artifact changed: {key}")
    hashes.update(manifest=sha256(args.manifest), local_external_records=sha256(args.external))
    if args.check_only:
        return
    with threadpool_limits(limits=2):
        current, bundle = sv.load_predictor()
        models = {"current": current, "control": load_generator("control")}
        # Use the same uncached preprocessing measured on fresh, individual inputs.
        if hasattr(cr.net.tok.tokenize, "__wrapped__"):
            cr.net.tok.tokenize = cr.net.tok.tokenize.__wrapped__
        def run(item, arm):
            return predict(item, models[arm], bundle)
        records = time_predictions(source, split, run, cr.net.torch.cuda.synchronize, arms=ARMS)
        audit_runs(records, source)
        audit_candidates(source, ids, records, models, bundle)
        meta = {"file_sha256": hashes, "gpu": cr.net.torch.cuda.get_device_name(),
                "repetitions": REPEATS, "timing_seed": SEED, "max_matched_top_k": TOP_K,
                "verifier_margin": bundle["numeric_margin"]}
        write_results(args.output, ids, strata, records, checks, meta)


if __name__ == "__main__":
    main()
