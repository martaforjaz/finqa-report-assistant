"""Identify unused multi-step TAT-QA items with independently checkable evidence and answers."""
import ast
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
import re

from apollo_eval_split import (
    CONFIRM_MANIFEST, DATA, DEV_DIGEST, DEV_SOURCE, DIGEST, MANIFEST, Overlap, ROOT,
    SOURCE, TAT_SOURCE, TEST_DIGEST, checked_source,
)
from grounded_tatqa_dev import OPERATORS, sum_size
from grounded_tatqa_split import (
    ALLOWED_SCALES, canonical_number, eval_program, format_table, load,
    program_from_tree, program_tokenization, text_key,
)

RELEASES = {"train": (SOURCE, DIGEST), "dev": (DEV_SOURCE, DEV_DIGEST),
            "test_gold": (TAT_SOURCE, TEST_DIGEST)}
OLD = [MANIFEST, CONFIRM_MANIFEST, ROOT / "apollo-augmentation/new-percentage-change.json",
       ROOT / "grounded-ranking/new/tatqa-manifest.json",
       ROOT / "grounded-ranking/new/tatqa-dev-manifest.json"]
EXPORT = ROOT.parent / "tmp/diverse-tatqa-pool.json"
NUMBER = re.compile(r"(?<![\w.])[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w%]|\.\d)")


def literal(node):
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        sign, node = -1, node.operand
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return canonical_number(sign * node.value)
    return None


def parse(q):
    raw = q["derivation"].strip().translate(str.maketrans("−×÷[]", "-*/()"))
    raw = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", raw)
    try:
        node = ast.parse(raw, mode="eval").body
    except (SyntaxError, ValueError):
        raise ValueError("unsupported_expression")
    if q["scale"] == "percent" and isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        if literal(node.right) == "100":
            node = node.left
        elif literal(node.left) == "100":
            node = node.right
    ops = [n for n in ast.walk(node) if isinstance(n, ast.BinOp)]
    if len(ops) < 2:
        raise ValueError("single_step")
    # Reject calculations made to look multi-step by a sign, identity, or scale conversion.
    if any(isinstance(n.op, (ast.Div, ast.Mult)) and literal(n.right) in {"1", "-1", "100", "1000", "1000000"}
           or isinstance(n.op, ast.Mult) and literal(n.left) in {"1", "-1", "100", "1000", "1000000"}
           for n in ops):
        raise ValueError("explicit_scale_or_identity_step")
    return node


def sources(ctx, q, start):
    raw = ctx["table"]["table"]
    paras = ctx["paragraphs"]
    relevant = {str(n) for n in q.get("rel_paragraphs", [])}
    rows = defaultdict(set)
    def record(value, row):
        n = canonical_number(value)
        if n is not None:
            rows[n].add(row)
    if q.get("mappings"):
        for m in q["mappings"]:
            key, pair = next(iter(m.items()))
            if key == "table":
                r, col = pair
                if r < start or col < 1 or r >= len(raw) or col >= len(raw[r]):
                    raise ValueError("unsupported_cell")
                record(raw[r][col], f"table_{r-start+1}")
            elif key.startswith("paragraph_"):
                order = key.split("_")[1]
                match = [(i,p) for i,p in enumerate(paras) if str(p["order"]) == order]
                if len(match) != 1:
                    raise ValueError("unsupported_paragraph")
                ix, p = match[0]
                record(p["text"][pair[0]:pair[1]], f"text_{ix}")
            else:
                raise ValueError("unsupported_mapping")
        return rows
    if q["answer_from"] in {"table", "table-text"}:
        for ix,row in enumerate(raw[start:], 1):
            for cell in row[1:]:
                record(cell, f"table_{ix}")
    if q["answer_from"] in {"text", "table-text"}:
        for ix,p in enumerate(paras):
            if str(p["order"]) in relevant:
                for m in NUMBER.finditer(p["text"]):
                    record(m[0], f"text_{ix}")
    return rows


def adapt(ctx, q, part):
    node = parse(q)
    table, start = format_table(ctx["table"]["table"])
    locations = sources(ctx, q, start)
    facts, constants, gold = set(), set(), set()
    annotations = {canonical_number(c) for c in q.get("consts", [])}

    def walk(n, structural_constant=False):
        num = literal(n)
        if num is not None:
            if structural_constant or num in annotations:
                if locations[num]:
                    raise ValueError("ambiguous_fact_or_constant")
                constants.add(num)
            else:
                if len(locations[num]) != 1:
                    raise ValueError("missing_or_ambiguous_row_for_operand")
                gold.update(locations[num])
                facts.add(num)
            return [num]
        if not isinstance(n, ast.BinOp) or type(n.op) not in OPERATORS:
            raise ValueError("unsupported_expression")
        mean_const = (isinstance(n.op, ast.Div) and sum_size(n.left) > 1
                      and literal(n.right) == str(sum_size(n.left))
                      and re.search(r"average|mean", q["question"], re.I))
        change_const = (isinstance(n.op, ast.Sub) and isinstance(n.left, ast.BinOp)
                        and isinstance(n.left.op, ast.Div) and literal(n.right) == "1")
        return [OPERATORS[type(n.op)], *walk(n.left), *walk(n.right, mean_const or change_const)]

    tree = walk(node)
    if len(facts) < 2:
        raise ValueError("insufficient_distinct_observed_operands")
    if "facts" in q and facts != {canonical_number(n) for n in q["facts"]}:
        raise ValueError("missed_annotated_fact")
    program = program_from_tree(tree, facts, constants)
    bad, result = eval_program(program_tokenization(program), table)
    shown = canonical_number(q["answer"])
    if bad or shown is None:
        raise ValueError("invalid_reference")
    answer = Decimal(shown)
    display = Decimal(str(result)) * (100 if q["scale"] == "percent" else 1)
    # TAT-QA convention is a signed result rounded to 2 decimals in the stated unit.
    if display != answer and round(display, 2) != answer:
        raise ValueError("published_answer_mismatch")
    table_id = ctx["table"]["uid"]
    return dict(id=f"TATQA/{table_id}/{q['uid']}", source="TATQA", source_context_id=table_id,
                source_partition=part, tatqa_scale=q["scale"], tatqa_table_id=table_id,
                tatqa_display_answer=float(answer), tatqa_evidence_source=q["answer_from"],
                table=table, pre_text=[p["text"] for p in ctx["paragraphs"]], post_text=[],
                qa=dict(question=q["question"], program=program, exe_ans=result,
                        gold_inds={k: None for k in sorted(gold)}))


def main():
    prev = Overlap()
    for part in ("train", "dev", "test"):
        for x in load(DATA / f"{part}.json"):
            prev.add_context(x["table"], x["pre_text"] + x["post_text"])
            prev.questions.add(text_key(x["qa"]["question"]))
    pages = {part: checked_source(path, sha) for part,(path,sha) in RELEASES.items()}
    used = {key.split("/")[1] for path in OLD for key in load(path)["test"]}
    for contexts in pages.values():
        for ctx in contexts:
            if ctx["table"]["uid"] in used:
                prev.add_tatqa(ctx)
    if used != prev.table_ids:
        raise ValueError("incomplete_prior_table_exclusions")
    pool = []
    counts = Counter()
    for part, contexts in pages.items():
        for ctx in contexts:
            if prev.includes_context(ctx):
                continue
            for q in ctx["questions"]:
                if q["answer_type"] != "arithmetic" or q["scale"] not in ALLOWED_SCALES | {"percent"}:
                    continue
                if prev.includes_question(q):
                    continue
                try:
                    record = adapt(ctx, q, part)
                except ValueError as reason:
                    counts[str(reason)] += 1
                    continue
                pool.append(record)
    ordered = sorted(pool, key=lambda x:x["id"])
    EXPORT.write_text(json.dumps(ordered, allow_nan=False), encoding="utf8")
    print("Eligible questions", len(pool), "distinct tables", len({x["source_context_id"] for x in pool}),
          "prior excluded tables",len(used))
    print("Evidence", Counter(x["tatqa_evidence_source"] for x in pool))
    print("Excluded", counts)
    print("SHA256", hashlib.sha256(EXPORT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
