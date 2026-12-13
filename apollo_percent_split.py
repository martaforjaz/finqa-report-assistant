"""Reserve a disjoint TAT-QA challenge for genuine two-step percentage changes."""
import ast
from collections import Counter, defaultdict
from decimal import Decimal
import json
import random
import re

from apollo_eval_split import (
    CONFIRM_MANIFEST, DIGEST, LIMIT, MANIFEST, ROOT, SOURCE, URL, checked_source, previous_data,
)
from grounded_tatqa_split import canonical_number, convert, format_table, load, text_key

OUT = ROOT / "apollo-augmentation/new-percentage-change.json"
EXPORT = ROOT.parent / "tmp/apollo-percent-finqa.json"
SEED = 717293
CHANGE = re.compile(r"chang|grow|grew|increas|decreas|declin|gain|drop|fell|fall|reduc|ris[ei]|rose|variation|improv|difference|lower|higher|more|less|year.over.year")


def number(node):
    sign = ""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node, sign = node.operand, "-"
    if not isinstance(node, ast.Constant) or type(node.value) not in (int, float):
        raise ValueError("unsupported_change_derivation")
    return canonical_number(sign + str(node.value))


def change_program(formula):
    raw = formula.strip().replace("−", "-").replace("÷", "/").replace("[", "(").replace("]", ")")
    raw = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", raw)
    try:
        node = ast.parse(raw, mode="eval").body
    except SyntaxError as exc:
        raise ValueError("unsupported_change_derivation") from exc
    if not isinstance(node, ast.BinOp) or not isinstance(node.left, ast.BinOp):
        raise ValueError("unsupported_change_derivation")
    a, b, denominator = number(node.left.left), number(node.left.right), number(node.right)
    if a == b:
        raise ValueError("identical_input_values")
    da, db = Decimal(a), Decimal(b)
    if isinstance(node.op, ast.Div) and isinstance(node.left.op, ast.Sub) and denominator in (a, b):
        if Decimal(denominator) == 0:
            raise ValueError("zero_denominator")
        return ["/", "-", a, b, denominator], [a,b], [], (da-db)/Decimal(denominator)
    if isinstance(node.op, ast.Sub) and isinstance(node.left.op, ast.Div) and denominator == "1":
        if db == 0:
            raise ValueError("zero_denominator")
        return ["-", "/", a, b, "1"], [a,b], ["1"], da/db-Decimal(1)
    raise ValueError("unsupported_change_derivation")


def adapt(context, q):
    if not CHANGE.search(q["question"].casefold()):
        raise ValueError("no_change_language_in_question")
    tree, facts, constants, ratio = change_program(q["derivation"])
    shown = canonical_number(q["answer"])
    if shown is None:
        raise ValueError("unsupported_display_value")
    target = Decimal(shown)
    # Both the exact expression and FinQA's native five-decimal output must
    # agree with the released percentage when displayed to two decimal places.
    five = round(ratio, 5)
    if round(ratio*100, 2) != target or round(five*100, 2) != target:
        raise ValueError("percentage_display_mismatch")
    raw_table = context["table"]["table"]
    _, data_start = format_table(raw_table)
    positions = defaultdict(list)
    for i, row in enumerate(raw_table[data_start:], data_start):
        for j, cell in enumerate(row[1:], 1):
            value = canonical_number(cell)
            if value is not None:
                positions[value].append([i,j])
    if any(len(positions[n]) != 1 for n in facts) or any(positions[c] for c in constants):
        raise ValueError("nonunique_source_or_constant")
    annotation = dict(q, tree_derivation=tree, facts=facts, consts=constants, answer=float(five),
                      mappings=[{"table":positions[n][0]} for n in facts])
    item = convert(context, annotation)
    item["tatqa_display_percent"] = float(target)
    item["tatqa_display_decimals"] = 2
    return item


def main():
    corpus = checked_source(SOURCE, DIGEST)
    previous = previous_data()
    used = {k.split("/")[1] for file in (MANIFEST, CONFIRM_MANIFEST) for k in load(file)["test"]}
    for ctx in corpus:
        if ctx["table"]["uid"] in used:
            previous.add_tatqa(ctx)
    counts = Counter()
    groups = defaultdict(list)
    context_by_id = {ctx["table"]["uid"]:ctx for ctx in corpus}
    for ctx in corpus:
        duplicate = previous.includes_context(ctx)
        for q in ctx["questions"]:
            if q["answer_type"] != "arithmetic" or q["answer_from"] != "table" or q["scale"] != "percent":
                continue
            counts["table_arithmetic_percentage_questions"] += 1
            if duplicate or previous.includes_question(q):
                counts["overlap_with_prior_source_or_questions"] += 1
                continue
            try:
                item = adapt(ctx, q)
            except ValueError as exc:
                counts[str(exc)] += 1
                continue
            counts["eligible_questions"] += 1
            groups[item["tatqa_table_id"]].append((q,item))
    rng = random.Random(SEED)
    tables = sorted(groups)
    counts["eligible_tables"] = len(tables)
    rng.shuffle(tables)
    chosen = []
    for table in tables:
        ctx = context_by_id[table]
        if previous.includes_context(ctx):
            continue
        remaining = [(q,item) for q,item in groups[table] if not previous.includes_question(q)]
        if not remaining:
            continue
        q,item = rng.choice(sorted(remaining,key=lambda pair:pair[1]["id"]))
        chosen.append(item)
        previous.add_context(ctx["table"]["table"], (p["text"] for p in ctx["paragraphs"]), table)
        previous.question_ids.add(q["uid"])
        previous.questions.add(text_key(q["question"]))
        if len(chosen) == LIMIT:
            break
    assert chosen and len(chosen) == len({x["tatqa_table_id"] for x in chosen})
    counts["selected"] = len(chosen)
    data = dict(source_url=URL, sha256=DIGEST, seed=SEED, counts=dict(counts),
                primary_unit="decimal ratio, rounded to 5 decimal places as in FinQA",
                display_check="ratio times 100, rounded to 2 decimals, equals the signed released percent",
                excluded_previous_tables=len(used), test=[x["id"] for x in chosen])
    OUT.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    EXPORT.write_text(json.dumps(chosen),encoding="utf8")
    print(dict(counts))


if __name__ == "__main__":
    main()
