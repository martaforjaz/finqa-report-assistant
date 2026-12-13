"""Train two program verifiers on the same FinQANet checkpoint.

The numerical incumbent uses the previous training and validation procedure.
The alternative uses executable symbolic agreement plus hard training pairs.
Both see exactly the same candidate programs at validation and inference.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from itertools import product

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import candidate_reranker as cr
from evaluate import equal_program, program_tokenization
from semantic_runtime import configure

OUT = configure()
MODEL = cr.TMP / "finqa-semantic-verifiers.joblib"
MARGINS = (0, .25, .5, 1, 2, 3)
OPERATIONS = ("add(", "subtract(", "multiply(", "divide(")


def program_ok(reference, tokens, numeric_correct):
    """Require both execution agreement and FinQA symbolic equivalence."""
    if not numeric_correct or not tokens or tokens[-1] != "EOF":
        return False
    return tuple(reference) == tuple(tokens) or bool(equal_program(reference, tokens))


def arithmetic(op, a, b):
    if op == "add(":
        return a + b
    if op == "subtract(":
        return a - b
    if op == "multiply(":
        return a * b
    if b != 0:
        return a / b
    return None


def hard_programs(x, base, ref):
    """Construct alternatives during training only. Numbers come from the input."""
    by_kind = defaultdict(set)
    if len(ref) < 5 or ref[-1] != "EOF":
        return by_kind
    by_kind["reference"].add(tuple(ref))
    _, cells = cr.grounding(x)
    observed = {}
    for d in base[2]:
        for n in sorted(d, key=d.get, reverse=True):
            observed.setdefault(n, cr.atom(n))
    for i in range(0, len(ref)-1, 4):
        op, a, b, _ = ref[i:i+4]
        if op in ("subtract(", "divide(", "exp(", "greater(") and a != b:
            swapped = list(ref)
            swapped[i+1], swapped[i+2] = b, a
            by_kind["order"].add(tuple(swapped))
        for j in (i+1, i+2):
            original = cr.atom(ref[j])
            origin = cells.get(original, [])
            for n, val in observed.items():
                if val == original:
                    continue
                dest = cells.get(val, [])
                if any(u[0] == v[0] and u[2] and v[2] and u[2] != v[2] for u in origin for v in dest):
                    moved = list(ref)
                    moved[j] = n
                    by_kind["year"].add(tuple(moved))
                    if len(by_kind["year"]) >= 8:
                        break
    # Mine synthetic one-operation formulas using the actual observed inputs.
    # Official equivalence below decides which same-answer alternatives are negatives.
    gold = x["qa"]["exe_ans"]
    numbers = list(observed.items())[:12]
    for (a, va), (b, vb) in product(numbers, repeat=2):
        for op in OPERATIONS:
            result = arithmetic(op, va, vb)
            if cr.net.same(result, gold):
                by_kind["same_value"].add((op,a,b,")","EOF"))
                if len(by_kind["same_value"]) >= 12:
                    return by_kind
    return by_kind


def classifier():
    return HistGradientBoostingClassifier(max_iter=125, max_leaf_nodes=23,
        min_samples_leaf=45, learning_rate=.09, l2_regularization=1,
        early_stopping=False, random_state=33)


def weights(target, hardness=None):
    """Give equal total weight to each represented class within each question."""
    hardness = np.ones(len(target)) if hardness is None else np.asarray(hardness,dtype=float)
    positive = hardness * target
    negative = hardness * (~target)
    return positive/max(1,positive.sum()) + negative/max(1,negative.sum())


def training_tables(cache, source, index):
    native_x, native_y, native_w = [], [], []
    sem_x, sem_y, sem_w = [], [], []
    counts = Counter()
    for key, base in cache.items():
        x = source[key]
        ref = program_tokenization(x["qa"]["program"])
        extras = hard_programs(x,base,ref)
        # Score the ordinary candidate list first. The numerical comparator
        # trains on exactly its original distribution and feature order.
        features, answers, tokens = cr.candidate_set(x,base,index)
        numeric = np.array([cr.net.same(v,x["qa"]["exe_ans"]) for v in answers])
        native_x.append(features); native_y.append(numeric); native_w.append(weights(numeric))
        extra = set.union(set(), *extras.values()) - set(tokens)
        if extra:
            features, answers, tokens = cr.candidate_set(x,base,index,sorted(extra))
        correct = [cr.net.same(v,x["qa"]["exe_ans"]) for v in answers]
        target = np.array([program_ok(ref,t,c) for t,c in zip(tokens,correct)],dtype=bool)
        difficulty = []
        for t,c,num in zip(tokens,target,correct):
            swapped = t in extras["order"] and not c
            year = t in extras["year"] and not c
            collision = num and not c
            counts["swapped_negative"] += swapped
            counts["year_negative"] += year
            counts["same_answer_inequivalent_negative"] += collision
            counts["synthetic_collision_negative"] += collision and t in extra
            difficulty.append(6 if collision else 3 if swapped or year else 1)
        counts["questions"] += 1
        counts["native_candidates"] += len(native_y[-1])
        counts["semantic_training_candidates"] += len(tokens)
        counts["equivalent_training_positives"] += int(target.sum())
        counts["questions_without_semantic_positives"] += not target.any()
        sem_x.append(features)
        sem_y.append(target)
        sem_w.append(weights(target,difficulty))
    tables = [(np.concatenate(a),np.concatenate(b),np.concatenate(c))
              for a,b,c in [(native_x,native_y,native_w),(sem_x,sem_y,sem_w)]]
    return tables, dict(counts)


def select(scores, margin):
    boosted = scores.copy()
    boosted[0] += margin
    return int(np.argmax(boosted))


def choose_validation(calibration):
    numeric_scores, semantic_scores = {}, {}
    for arm,scores in [("numeric",numeric_scores),("semantic",semantic_scores)]:
        for margin in MARGINS:
            ex = eq = 0
            for row in calibration:
                j = select(row[arm], margin)
                ex += row["correct"][j]
                eq += row["equivalent"][j]
            scores[margin] = (int(ex),int(eq))
    # Incumbent retains its earlier execution-only calibration rule.
    numerical_margin=max(MARGINS,key=lambda m:(numeric_scores[m][0],m))
    # Semantic selection maximizes equivalence; ties prefer the original
    # prediction more strongly. Test answers never participate.
    semantic_margin=max(MARGINS,key=lambda m:(semantic_scores[m][1],m))
    baseline=(sum(int(r["correct"][0]) for r in calibration),sum(int(r["equivalent"][0]) for r in calibration))
    fixed={"base":baseline,"numeric":numeric_scores[numerical_margin],"semantic":semantic_scores[semantic_margin]}
    # Strict improvement over both alternatives; prefer numerical incumbent on ties.
    selected=max(("numeric","base","semantic"),key=lambda arm:fixed[arm][1])
    info={"metric_order":["execution_correct","execution_and_program_equivalent"],
          "validation_count":len(calibration),"numeric_margin":numerical_margin,
          "semantic_margin":semantic_margin,"numeric_validation_grid":numeric_scores,
          "semantic_validation_grid":semantic_scores,"validation":fixed,"selected_arm":selected}
    return info


def fit():
    split_path=OUT/"split.json"
    split=json.loads(split_path.read_text(encoding="utf8"))
    source=cr.sources()
    cache=joblib.load(cr.CACHE)
    assert set(cache)<=set(split["train"])
    train=[source[k] for k in split["train"] if type(source[k]["qa"]["exe_ans"]) in (int,float)]
    index=cr.TemplateIndex(train)
    print("Building training pairs",len(cache),flush=True)
    tables,counts=training_tables(cache,source,index)
    models={}
    for name,(x,y,w) in zip(("numeric","semantic"),tables):
        print("Training",name,x.shape,flush=True)
        models[name]=classifier().fit(x,y,sample_weight=w)
    gen=cr.init_model()
    calibration=[]
    for k in split["validation"]:
        item=source[k]
        base=cr.infer_batch(gen,[item])[0]
        mat,ans,tokens=cr.candidate_set(item,base,index)
        ok=[cr.net.same(v,item["qa"]["exe_ans"]) for v in ans]
        ref=program_tokenization(item["qa"]["program"])
        equivalent=[program_ok(ref,t,c) for t,c in zip(tokens,ok)]
        calibration.append(dict(correct=ok,equivalent=equivalent,
            numeric=models["numeric"].decision_function(mat),
            semantic=models["semantic"].decision_function(mat)))
    result=choose_validation(calibration)
    result.update(training=counts,split_sha256=hashlib.sha256(split_path.read_bytes()).hexdigest())
    joblib.dump(dict(index=index,models=models,**result),MODEL)
    (OUT/"training.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result,indent=2),flush=True)


def load_predictor():
    configure()
    bundles=joblib.load(MODEL)
    assert hashlib.sha256((OUT/"split.json").read_bytes()).hexdigest()==bundles["split_sha256"]
    return cr.init_model(),bundles


def predict(item,generator,bundles,arm):
    base=cr.infer_batch(generator,[item])[0]
    if arm=="base":
        return base[0],base[1],1
    mat,ans,tokens=cr.candidate_set(item,base,bundles["index"])
    scores=bundles["models"][arm].decision_function(mat)
    j=select(scores,bundles[arm+"_margin"])
    return list(tokens[j]),ans[j],len(tokens)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["fit"])
    parser.parse_args()
    with threadpool_limits(limits=2):
        fit()
