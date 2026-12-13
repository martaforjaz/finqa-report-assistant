"""Lock a family-balanced, mean-free transfer test before running either system."""
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
from pathlib import Path
import random
import re

from benchmark import same
from grounded_tatqa_split import eval_program, program_tokenization, text_key

ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parent / "tmp"
POOLS = {"TAT-QA": CACHE / "diverse-tatqa-pool.json"}

OUT = ROOT / "diverse-evaluation"
SEED = 219714
CAP = 32
OPS = {"add", "subtract", "multiply", "divide"}
DEFINITIONS = {
    "total": "Sum of at least three amounts.",
    "net_amount": "Two or more additions/subtractions, including at least one subtraction.",
    "relative_change": "Change divided by one of its endpoints, or a ratio minus one.",
    "ratio_of_amounts": "Division involving a calculated amount, including ratios of sums or differences.",
    "combined_ratios": "Addition or subtraction combining two independently calculated ratios.",
    "change_in_ratio": "Change relative to an endpoint where an endpoint itself is a calculated ratio.",
    "sum_with_products": "A sum or difference involving a calculated product, with no division.",
    "sum_with_ratio": "A sum or difference involving a ratio in one branch.",
    "compound_product": "A product involving a previously calculated amount.",
}


def number(arg):
    try:
        return Decimal(arg.removeprefix("const_").replace("m1", "-1"))
    except (InvalidOperation, AttributeError):
        return None


def arithmetic_tree(program):
    steps = []
    for match in re.finditer(r"([a-z_]+)\(([^,()]+),\s*([^,()]+)\)", program):
        op, a, b = (x.strip() for x in match.groups())
        if op not in OPS:
            return None
        a, b = (steps[int(x[1:])] if x.startswith("#") else x for x in (a, b))
        # Strip presentation-only conversions. The original program is retained for scoring.
        unit = {"const_m1", "const_1", "const_100", "const_1000", "const_1000000"}
        # These nodes affect signage/scale but cannot qualify an example as multi-step.
        if op == "multiply" and a in unit:
            expr = b
        elif op in ("multiply", "divide") and b in unit:
            expr = a
        elif op == "multiply" and (a in ("1", "-1") or b in ("1", "-1")):
            expr = b if a in ("1", "-1") else a
        elif op == "divide" and b in ("1", "-1"):
            expr = a
        else:
            expr = (op, a, b)
        steps.append(expr)
    return steps[-1] if steps else None


def operators(tree):
    if not isinstance(tree, tuple):
        return []
    op, a, b = tree
    return [op, *operators(a), *operators(b)]


def family(program, question):
    tree = arithmetic_tree(program)
    ops = operators(tree)
    if len(ops) < 2:
        return None
    op, a, b = tree
    left, right = operators(a), operators(b)
    # Some source authors spell the mean denominator as an ordinary literal.
    if ((op == "divide" and left and set(left) == {"add"} and number(b) == len(left)+1)
            or re.search(r"\b(average|averages|averaged|mean)\b", question, flags=re.I)):
        return None
    if (op == "divide" and left and a[0] == "subtract" and b in a[1:]
            or op == "subtract" and left and a[0] == "divide" and number(b) == 1):
        inner = operators(a[1]) + operators(a[2])
        return "change_in_ratio" if "divide" in inner else "relative_change"
    if op == "divide":
        return "ratio_of_amounts"
    if op == "multiply":
        return "compound_product"
    if op in ("add", "subtract"):
        if "divide" in left and "divide" in right:
            return "combined_ratios"
        if "divide" in ops:
            return "sum_with_ratio"
        if "multiply" in ops:
            return "sum_with_products"
        return "total" if set(ops) == {"add"} else "net_amount"
    return None


def source_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    pools = {name: json.loads(path.read_bytes()) for name, path in POOLS.items()}
    buckets = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    for name, records in pools.items():
        for item in records:
            qa = item["qa"]
            group = family(qa["program"], qa["question"])
            if group is None:
                continue
            invalid, val = eval_program(program_tokenization(qa["program"]), item["table"])
            if invalid or not same(val, qa["exe_ans"]) or not qa["gold_inds"]:
                raise ValueError(f"Invalid grounded reference in {item['id']}")
            counts[name, group] += 1
            buckets[group][name].append(item)
    rng = random.Random(SEED)
    for group in sorted(buckets):
        for name in sorted(buckets[group]):
            bucket = buckets[group][name]
            bucket.sort(key=lambda r: r["id"])
            rng.shuffle(bucket)
    # Give sparse families first choice of contexts and alternate the sources in each family.
    order = sorted(buckets, key=lambda g: (sum(len(v) for v in buckets[g].values()), g))
    selected, strata, clusters, wording = [], {}, set(), set()
    families, cells = Counter(), Counter()
    changed = True
    while changed:
        changed = False
        for group in order:
            if families[group] == CAP:
                continue
            for name in sorted(buckets[group], key=lambda n: (cells[group,n], n)):
                bucket = buckets[group][name]
                while bucket:
                    item = bucket.pop()
                    key = item["id"]
                    context = name + "/" + str(item["source_context_id"])
                    phrase = text_key(item["qa"]["question"])
                    if context in clusters or phrase in wording:
                        continue
                    if key in strata:
                        raise ValueError(f"Duplicated identifier: {key}")
                    strata[key] = {"source": name, "family": group, "cluster": context}
                    clusters.add(context)
                    wording.add(phrase)
                    selected.append(item)
                    families[group] += 1
                    cells[group,name] += 1
                    changed = True
                    break
                else:
                    continue
                break
    rng.shuffle(selected)
    OUT.mkdir(exist_ok=True)
    external = CACHE / "diverse-frozen-eval.json"
    external.write_text(json.dumps(selected, ensure_ascii=False), encoding="utf8")
    manifest = {"seed": SEED, "cap_per_family": CAP, "definitions": DEFINITIONS,
                "exclusions": "Arithmetic means, questions explicitly about averages, single effective operations and unit-only extra steps.",
                "adapter_pool_sha256": {n:source_digest(p) for n,p in POOLS.items()},
                "external_sha256": source_digest(external),
                "eligible": {n:{g:counts[n,g] for g in order} for n in POOLS},
                "selected_counts": dict(sorted(families.items())), "test":[r["id"] for r in selected],
                "strata": dict(sorted(strata.items()))}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf8")
    print("Eligible", counts)
    print("Selected", len(selected), sorted(cells.items()))


if __name__ == "__main__":
    main()

