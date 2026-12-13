"""Re-execute paired FinQANet predictions and audit the differences against gold programs."""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

from benchmark import same

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "tmp" / "finqa-source" / "dataset"
CATEGORIES = ("correct", "operands", "order", "scale", "operation", "mixed", "invalid", "unresolved")
COMMUTATIVE = {"add(", "multiply("}
SCALES = {100, 1_000, 1_000_000, 1_000_000_000}


def atom(token):
    if token.startswith("#"):
        return token
    value = token.replace(",", "").replace("const_m1", "-1").removeprefix("const_")
    try:
        return float(value[:-1]) / 100 if value.endswith("%") else float(value)
    except ValueError:
        return token


def steps(tokens):
    if not tokens or tokens[-1] != "EOF" or (len(tokens) - 1) % 4:
        return []
    out = []
    for i in range(0, len(tokens)-1, 4):
        op, x, y, close = tokens[i:i+4]
        if close != ")" or not op.endswith("("):
            return []
        out.append((op, atom(x), atom(y)))
    return out


def tree(ops, strip_scale):
    """Inline step references to compare a change confined to a unit multiplier."""
    history = []
    for op, x, y in ops:
        def dereference(v):
            return history[int(v[1:])] if isinstance(v, str) and v.startswith("#") else v
        x, y = dereference(x), dereference(y)
        if strip_scale and op in {"multiply(", "divide("} and y in SCALES:
            expr = x
        elif strip_scale and op == "multiply(" and x in SCALES:
            expr = y
        elif op in COMMUTATIVE:
            expr = (op, *sorted([x, y], key=repr))
        else:
            expr = (op, x, y)
        history.append(expr)
    return history[-1]


def classify(gold, tokens, answer, original, ref_answer):
    if same(answer, gold):
        return "correct"
    if answer is None:
        return "invalid"
    ref, pred = steps(original), steps(tokens)
    if not same(ref_answer, gold) or not ref or not pred:
        return "unresolved"
    try:
        if tree(ref, False) != tree(pred, False) and tree(ref, True) == tree(pred, True):
            return "scale"
    except (IndexError, ValueError):
        return "unresolved"
    ref_ops = [op for op, _, _ in ref]
    pred_ops = [op for op, _, _ in pred]
    if ref_ops == pred_ops:
        # Reordering addends or factors can accompany a meaningful reversal.
        swapped_only = all((x, y) in ((a, b), (b, a))
                           for (_, x, y), (_, a, b) in zip(ref, pred))
        if swapped_only:
            return "order" if any(op not in COMMUTATIVE and x != a
                                  for (op, x, _), (_, a, _) in zip(ref, pred)) else "unresolved"
        return "operands"
    def source_values(ops):
        return {v for _, x, y in ops for v in (x, y)
                if not (isinstance(v, str) and v.startswith("#"))}
    return "operation" if source_values(ref) == source_values(pred) else "mixed"


def percentile95(values):
    data = sorted(values)
    pos = (len(data)-1) * .95
    return data[int(pos)] + (pos % 1) * (data[math.ceil(pos)] - data[int(pos)])


def summarize(rows, dataset_dir=None, expected_n=120):
    directory = Path(dataset_dir or DATA).resolve()
    sys.path.insert(0, str(directory.parent / "code" / "evaluate"))
    from evaluate import eval_program, program_tokenization
    source = {x["id"]: x for split in ("train", "dev", "test")
              for x in json.loads((directory / f"{split}.json").read_text(encoding="utf8"))}
    def execute(tokens, table):
        invalid, answer = eval_program(tokens, table)
        return answer if not invalid and type(answer) in (float, int) and math.isfinite(answer) else None
    group = {"base": {}, "grpo": {}}
    details = []
    for row in rows:
        pid, variant = row["id"], row["variant"]
        assert variant in group and pid not in group[variant], (variant, pid)
        item = source[pid]
        gold, program = item["qa"]["exe_ans"], item["qa"]["program"]
        assert same(row["gold"], gold) and program == row["program"]
        gold_tokens = program_tokenization(program)
        answer = execute(row["tokens"], item["table"])
        assert answer == row["answer"], (pid, variant, answer, row["answer"])
        ref_answer = execute(gold_tokens, item["table"])
        error = classify(gold, row["tokens"], answer, gold_tokens, ref_answer)
        assert math.isfinite(row["ms"]) and row["ms"] > 0
        result = dict(row, error=error, reference_execution=ref_answer)
        details.append(result)
        group[variant][pid] = result
    ids = set(group["base"])
    assert len(ids) == expected_n and ids == set(group["grpo"])
    out = {}
    for name, by_id in group.items():
        counts = Counter(r["error"] for r in by_id.values())
        out[name] = dict(n=len(ids), counts={c: counts[c] for c in CATEGORIES},
                         p95_ms=percentile95([r["ms"] for r in by_id.values()]))
    paired = Counter()
    examples = {}
    for pid in sorted(ids):
        a, b = group["base"][pid], group["grpo"][pid]
        key = ("both_correct" if b["error"] == "correct" else "lost") if a["error"] == "correct" else (
            "gained" if b["error"] == "correct" else "both_wrong")
        paired[key] += 1
        if key in {"gained", "lost"}:
            examples.setdefault(key, []).append(dict(id=pid, question=a["question"], gold=a["gold"],
                                                     base=a["answer"], grpo=b["answer"]))
    out["paired"] = {c: paired[c] for c in ("both_correct", "both_wrong", "gained", "lost")}
    out["changed_programs"] = sum(group["base"][i]["tokens"] != group["grpo"][i]["tokens"] for i in ids)
    out["delta_p95_ms"] = out["grpo"]["p95_ms"] - out["base"]["p95_ms"]
    out["examples"] = examples
    return out, details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.predictions.read_text(encoding="utf8").splitlines() if line.strip()]
    result, audit = summarize(rows, args.data_dir)
    folder = args.predictions.parent
    (folder / "audit.jsonl").write_text("".join(json.dumps(r)+"\n" for r in audit), encoding="utf8")
    (folder / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))
