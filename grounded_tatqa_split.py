"""Lock a transfer test using the released TAT-QA test annotations.

The converted financial tables stay in the local cache. Only the source IDs,
provenance and eligibility counts are written to the public manifest.
"""
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import random
import re
import sys

from benchmark import same
from operand_grpo_split import DATA, ROOT, load

TAT_SOURCE = ROOT.parent / "tmp/tatqa_dataset_test_gold.json"
LOCAL_EXPORT = ROOT.parent / "tmp/grounded-tatqa-finqa.json"
MANIFEST = ROOT / "grounded-ranking/new/tatqa-manifest.json"
REVISION = "870accc41953dcde885aabeb963d94aabdc0fbc3"
DIGEST = "c4d08418359c1d76468dec420ee748a37f48c06b63cb8ec2766f19d5d314b597"
URL = f"https://raw.githubusercontent.com/NExTplusplus/TAT-QA/{REVISION}/dataset_raw/tatqa_dataset_test_gold.json"
SEED = 772911
OPS = {"+": "add", "-": "subtract", "*": "multiply", "/": "divide"}
ALLOWED_SCALES = {"", "thousand", "million", "billion"}
sys.path.insert(0, str(DATA.parent / "code/evaluate"))
from evaluate import eval_program, program_tokenization


def canonical_number(value):
    text = str(value).strip().replace("−", "-")
    text = re.sub(r"[$€£¥,\s]", "", text)
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    if not re.fullmatch(r"-?(?:\d+(?:\.\d*)?|\.\d+)", text):
        return None
    try:
        normalized = Decimal(text).normalize()
    except InvalidOperation:
        return None
    return format(normalized, "f") if normalized else "0"


def text_key(value):
    return " ".join(re.findall(r"[a-z0-9]+", str(value).casefold()))


def numeric_row_key(row):
    values = tuple(canonical_number(cell) for cell in row[1:])
    label = text_key(row[0])
    if label and sum(value is not None for value in values) >= 2:
        return label, values
    return None


def table_key(table):
    return tuple(tuple(canonical_number(c) or text_key(c) for c in row) for row in table)


def format_table(table):
    """Join leading multi-row headers by column, independent of the question."""
    width = max(map(len, table))
    padded = [[str(cell).strip() for cell in row] + [""]*(width-len(row)) for row in table]
    header = padded[0].copy()
    boundary = 1
    for row in padded[1:5]:
        if row[0] or not any(row):
            break
        numeric = [v for c in row[1:] if (v := canonical_number(c)) is not None]
        if any(not re.fullmatch(r"(?:19|20)\d{2}", v) for v in numeric):
            break
        for i, text in enumerate(row):
            if text and text != header[i]:
                header[i] = (header[i] + " " + text).strip()
        boundary += 1
    data = [[canonical_number(v) or v for v in r] for r in padded[boundary:]]
    return [header] + data, boundary


def program_from_tree(tree, facts, constants):
    """Translate the annotated prefix tree to FinQA binary steps."""
    steps = []
    position = 0

    def visit():
        nonlocal position
        if position >= len(tree):
            raise ValueError("unsupported_derivation")
        token = tree[position]
        position += 1
        if token in OPS:
            a, b = visit(), visit()
            steps.append(f"{OPS[token]}({a}, {b})")
            return f"#{len(steps)-1}"
        number = canonical_number(token)
        if number is None or (number in facts) == (number in constants):
            raise ValueError("ambiguous_or_unsupported_operand")
        if number in constants:
            return "const_m1" if number == "-1" else "const_" + number
        return number

    visit()
    if position != len(tree) or not steps:
        raise ValueError("unsupported_derivation")
    return ", ".join(steps)


def convert(context, annotation):
    source_table = context["table"]["table"]
    table, first_data_row = format_table(source_table)
    evidence_rows = set()
    mapped_values = set()
    for mapping in annotation["mappings"]:
        cell = mapping.get("table")
        if not cell or len(cell) != 2:
            raise ValueError("unsupported_cell_mapping")
        row, col = cell
        if row < first_data_row or col < 1 or row >= len(source_table) or col >= len(source_table[row]):
            raise ValueError("unsupported_cell_mapping")
        mapped_values.add(canonical_number(source_table[row][col]))
        evidence_rows.add(row-first_data_row+1)
    facts = {canonical_number(v) for v in annotation["facts"]}
    if not facts or None in facts or not facts <= mapped_values:
        raise ValueError("unreconciled_source_facts")
    constants = {canonical_number(v) for v in annotation["consts"]}
    program = program_from_tree(annotation["tree_derivation"], facts, constants)
    invalid, value = eval_program(program_tokenization(program), table)
    if invalid or not same(value, annotation["answer"]):
        raise ValueError("reference_display_precision_or_mismatch")
    table_id = context["table"]["uid"]
    return dict(id=f"TATQA/{table_id}/{annotation['uid']}", table=table, pre_text=[], post_text=[],
                tatqa_scale=annotation["scale"], tatqa_table_id=table_id,
                qa=dict(question=annotation["question"], program=program, exe_ans=annotation["answer"],
                        gold_inds={f"table_{i}": None for i in sorted(evidence_rows)}))


def sample_distinct_tables(by_table, seed, limit=120):
    rng = random.Random(seed)
    tables = sorted(by_table)
    rng.shuffle(tables)
    seen_questions = set()
    chosen = []
    for table_id in tables:
        options = [x for x in by_table[table_id] if text_key(x["qa"]["question"]) not in seen_questions]
        if options:
            item = rng.choice(sorted(options,key=lambda x:x["id"]))
            chosen.append(item)
            seen_questions.add(text_key(item["qa"]["question"]))
        if len(chosen) == limit:
            break
    return chosen


def main():
    source = TAT_SOURCE.read_bytes()
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise ValueError("Unexpected TAT-QA revision or incomplete file")
    prior_items = [x for split in ("train","dev","test") for x in load(DATA/f"{split}.json")]
    prior_q = {text_key(x["qa"]["question"]) for x in prior_items}
    prior_tables = {table_key(x["table"]) for x in prior_items}
    prior_rows = {signature for x in prior_items for row in x["table"][1:]
                  if (signature := numeric_row_key(row)) is not None}

    counts = Counter()
    by_table = defaultdict(list)
    for context in json.loads(source):
        table = context["table"]["table"]
        overlaps = table_key(table) in prior_tables or any(numeric_row_key(r) in prior_rows for r in table[1:])
        for q in context["questions"]:
            counts["release_questions"] += 1
            if q["answer_type"] != "arithmetic" or q["answer_from"] != "table" or q["scale"] not in ALLOWED_SCALES:
                continue
            counts["numeric_table_nonpercent"] += 1
            if text_key(q["question"]) in prior_q or overlaps:
                counts["matches_finqa_question_table_or_numeric_row"] += 1
                continue
            try:
                item = convert(context, q)
            except ValueError as exc:
                counts[str(exc)] += 1
                continue
            counts["eligible_questions"] += 1
            by_table[item["tatqa_table_id"]].append(item)
    counts["eligible_tables"] = len(by_table)
    chosen = sample_distinct_tables(by_table, SEED)
    assert len(chosen) == 120 == len({x["tatqa_table_id"] for x in chosen})
    counts["selected"] = len(chosen)
    manifest = dict(source_url=URL, sha256=DIGEST, seed=SEED, counts=dict(counts),
                    test=[x["id"] for x in chosen])
    LOCAL_EXPORT.write_text(json.dumps(chosen),encoding="utf8")
    MANIFEST.parent.mkdir(parents=True,exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")
    print(json.dumps(counts,indent=2))


if __name__ == "__main__":
    main()
