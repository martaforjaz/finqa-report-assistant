"""Find every fresh FinQA question on a report excluded from the current model.

Pin the inventory of earlier experiments so future results cannot silently
change this supplementary sample. Report and page exposure to previous project
assessments is reported separately from the current model's data partitions.
"""
from collections import Counter
import csv
from io import StringIO
import json
import subprocess

from grounded_tatqa_split import text_key, table_key
from semantic_verifier_split import DATA, ROOT, evidence, load, page_content, report

PRIOR_COMMIT = "42b5713f916db47dfcb429ac217704abd66d900e"
EXPERIMENT_SPLITS = ("argument-set-split.json", "agent-tool-results/split.json",
                     "operand-grpo/split.json", "semantic-verifier/split.json")


def history():
    paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", PRIOR_COMMIT],
                                    cwd=ROOT, text=True).splitlines()
    used = set()
    def historical_text(name):
        content = subprocess.check_output(["git", "show", f"{PRIOR_COMMIT}:{name}"], cwd=ROOT)
        return content.decode("utf-8-sig")

    for name in paths:
        path = ROOT/name
        if path.suffix == ".jsonl":
            for line in historical_text(name).splitlines():
                used.add(json.loads(line).get("id"))
        elif name.endswith("-manifest.json"):
            used.update(json.loads(historical_text(name))["ids"])
        elif name == "operand-grpo/confirmation-ids.json":
            used.update(json.loads(historical_text(name)))
        elif name in EXPERIMENT_SPLITS:
            split = json.loads(historical_text(name))
            used.update(split["validation"])
            used.update(split["test"])
        elif name == "finqanet-training-summary.json":
            used.update(json.loads(historical_text(name))["validation"])
        elif name == "audit.csv":
            with StringIO(historical_text(name)) as stream:
                used.update(row["id"] for row in csv.DictReader(stream))
        elif name.endswith(("/coverage.json","/program-audit.json")):
            data = json.loads(historical_text(name))
            rows = data.get("questions",data.get("numeric_only",[]))
            used.update(x["id"] for x in rows)
    used.discard(None)
    return used


def run():
    pool = {item["id"]:(part,item) for part in ("train","dev","test")
            for item in load(DATA/f"{part}.json")}
    previous = history()
    current = load(ROOT/"semantic-verifier/split.json")
    current_used = {k for part in ("train","validation","test") for k in current[part]}
    forbidden_reports = {report(k) for k in current_used}
    prior_questions = {text_key(pool[k][1]["qa"]["question"]) for k in previous | current_used if k in pool}
    current_pages = {page_content(pool[k][1]) for k in current_used}
    current_tables = {table_key(pool[k][1]["table"]) for k in current_used}
    previous_pages = {page_content(pool[k][1]) for k in previous if k in pool}
    previous_reports = {report(k) for k in previous}
    selected = []
    official_partitions = Counter()
    known_pages = set()
    seen_reports = set()
    for key,(part,item) in sorted(pool.items()):
        if key in previous or report(key) in forbidden_reports or page_content(item) in current_pages:
            continue
        if table_key(item["table"]) in current_tables:
            continue
        text = text_key(item["qa"]["question"])
        qa = item["qa"]
        row_ids = set(qa["gold_inds"])
        if text in prior_questions or type(qa["exe_ans"]) not in (float,int) or not row_ids:
            continue
        if not row_ids <= {rid for rid,_ in evidence(item)}:
            continue
        selected.append(key)
        official_partitions[part] += 1
        prior_questions.add(text)
        if report(key) in previous_reports:
            seen_reports.add(report(key))
        if page_content(item) in previous_pages:
            known_pages.add(key)
    manifest = dict(test=selected, history_commit=PRIOR_COMMIT,
                    questions=len(selected), reports=len({report(k) for k in selected}),
                    source_partitions=dict(official_partitions),
                    questions_on_previously_evaluated_pages=len(known_pages),
                    reports_with_a_previous_evaluation=len(seen_reports))
    target = ROOT/"grounded-ranking/new/finqa-fresh.json"
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in manifest.items() if k!="test"}, indent=2))


if __name__ == "__main__":
    run()
