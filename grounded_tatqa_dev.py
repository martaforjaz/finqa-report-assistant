"""Reserve distinct arithmetic questions from the untouched TAT-QA dev release.

This release supplies formulas but does not identify the operand cells. Only
use a derivation when each source number points to exactly one row in its table.
"""
import ast
from collections import Counter, defaultdict
import hashlib
import json
import re

from grounded_tatqa_split import (
    ALLOWED_SCALES, DATA, DIGEST as TEST_DIGEST, REVISION, ROOT, TAT_SOURCE,
    canonical_number, convert, format_table, load, numeric_row_key,
    sample_distinct_tables, table_key, text_key,
)

SOURCE = ROOT.parent/"tmp/tatqa_dataset_dev.json"
EXPORT = ROOT.parent/"tmp/grounded-tatqa-dev-finqa.json"
MANIFEST = ROOT/"grounded-ranking/new/tatqa-dev-manifest.json"
DIGEST = "8da095a819af6db3c14877c6df2d4d29960e41d1a63dd1fa853507bd2a616af5"
URL = f"https://raw.githubusercontent.com/NExTplusplus/TAT-QA/{REVISION}/dataset_raw/tatqa_dataset_dev.json"
SEED = 118921
OPERATORS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


def sum_size(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return sum_size(node.left) + sum_size(node.right)
    return 1


def recover_rows(context, qa):
    raw = qa["derivation"].strip().replace("−", "-").replace("×", "*").replace("÷", "/")
    raw = raw.replace("[","(").replace("]",")")
    # Remove only grouping commas between a digit and a three-digit group.
    raw = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", raw)
    try:
        expression = ast.parse(raw, mode="eval").body
    except SyntaxError as exc:
        raise ValueError("unsupported_infix_derivation") from exc
    original = context["table"]["table"]
    _, boundary = format_table(original)
    cells = defaultdict(list)
    for row_idx, row in enumerate(original[boundary:],boundary):
        for col_idx, cell in enumerate(row[1:],1):
            number = canonical_number(cell)
            if number is not None:
                cells[number].append((row_idx,col_idx))
    mapping = {}
    constants = set()
    def walk(node, mean_divisor=False):
        if isinstance(node,ast.BinOp) and type(node.op) in OPERATORS:
            # Accept a mean's divisor as a constant only if it is the number of
            # terms in the sum and it has no competing occurrence in the table.
            is_mean = (isinstance(node.op,ast.Div) and isinstance(node.right,ast.Constant)
                       and sum_size(node.left) > 1 and sum_size(node.left)==node.right.value)
            return [OPERATORS[type(node.op)], *walk(node.left), *walk(node.right,is_mean)]
        sign = 1
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
            node = node.operand
            sign = -1
        if not isinstance(node,ast.Constant) or type(node.value) not in (int,float):
            raise ValueError("unsupported_infix_derivation")
        number = canonical_number(sign*node.value)
        candidates = cells.get(number,[])
        if mean_divisor:
            if candidates:
                raise ValueError("ambiguous_constant_or_table_value")
            constants.add(number)
        else:
            if not candidates or len({row for row,_ in candidates}) != 1:
                raise ValueError("missing_or_ambiguous_source_row")
            # All coordinates below identify the same row. Prediction receives
            # the whole row and does not see this representative coordinate.
            mapping[number] = candidates[0]
        return [number]
    tree = walk(expression)
    extended = dict(qa, facts=sorted(mapping), consts=sorted(constants),
                    tree_derivation=tree, mappings=[{"table":list(v)} for v in mapping.values()])
    return convert(context,extended)


def long_passages(paragraphs):
    return {text for value in paragraphs if len((text := text_key(value)).split()) >= 15}


def main():
    source = SOURCE.read_bytes()
    test_source = TAT_SOURCE.read_bytes()
    assert hashlib.sha256(source).hexdigest() == DIGEST
    assert hashlib.sha256(test_source).hexdigest() == TEST_DIGEST
    all_test = json.loads(test_source)
    prior = [item for part in ("train","dev","test") for item in load(DATA/f"{part}.json")]
    prior_q = {text_key(x["qa"]["question"]) for x in prior}
    prior_q.update(text_key(q["question"]) for c in all_test for q in c["questions"])
    prior_ids = {x["table"]["uid"] for x in all_test}
    prior_qids = {q["uid"] for x in all_test for q in x["questions"]}
    prior_tables = [x["table"] for x in prior] + [c["table"]["table"] for c in all_test]
    prior_table_keys = {table_key(tab) for tab in prior_tables}
    prior_rows = {v for tab in prior_tables for r in tab[1:] if (v := numeric_row_key(r)) is not None}
    prior_text = set()
    for x in prior:
        prior_text.update(long_passages(x["pre_text"] + x["post_text"]))
    for c in all_test:
        prior_text.update(long_passages(p["text"] for p in c["paragraphs"]))
    counts = Counter()
    groups = defaultdict(list)
    for context in json.loads(source):
        tab = context["table"]["table"]
        table_id = context["table"]["uid"]
        duplicate = (table_id in prior_ids or table_key(tab) in prior_table_keys
                     or any(numeric_row_key(r) in prior_rows for r in tab[1:])
                     or bool(long_passages(p["text"] for p in context["paragraphs"]) & prior_text))
        for q in context["questions"]:
            counts["release_questions"] += 1
            if (q["answer_type"] != "arithmetic" or q["answer_from"] != "table"
                    or q["scale"] not in ALLOWED_SCALES):
                continue
            counts["numeric_table_nonpercent"] += 1
            if duplicate or q["uid"] in prior_qids or text_key(q["question"]) in prior_q:
                counts["matches_finqa_or_tatqa_test_question_or_context"] += 1
                continue
            try:
                item = recover_rows(context,q)
            except ValueError as exc:
                counts[str(exc)] += 1
                continue
            counts["eligible_questions"] += 1
            groups[table_id].append(item)
    counts["eligible_tables"] = len(groups)
    chosen = sample_distinct_tables(groups,SEED)
    assert chosen and len(chosen)==len({x["tatqa_table_id"] for x in chosen})
    counts["selected"] = len(chosen)
    manifest = dict(source_url=URL, sha256=DIGEST, seed=SEED, counts=dict(counts),
                    prior_tatqa_test_sha256=TEST_DIGEST,
                    evidence="Unique source rows inferred from human-authored derivations",
                    test=[x["id"] for x in chosen])
    EXPORT.write_text(json.dumps(chosen),encoding="utf8")
    MANIFEST.parent.mkdir(parents=True,exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")
    print(json.dumps(counts,indent=2))


if __name__ == "__main__":
    main()
