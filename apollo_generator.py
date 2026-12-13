"""Train matched FinQANet generators with original or equivalent multi-step targets."""
import argparse
from collections import Counter
import copy
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import random
import tempfile
from pathlib import Path

import candidate_reranker as cr
from candidate_reranker import net
from evaluate import equal_program, eval_program, program_tokenization
from finqa_utils import prog_token_to_indices

OUT = net.ROOT / "apollo-augmentation"
SPLIT = net.ROOT / "semantic-verifier" / "split.json"
CHECKPOINTS = {
    "current": net.TMP / "finqa-semantic-base.pt",
    "control": net.TMP / "finqa-apollo-control.pt",
    "augmented": net.TMP / "finqa-apollo-augmented.pt",
}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_generator(arm):
    previous = net.CKPT
    try:
        net.CKPT = CHECKPOINTS[arm]
        return cr.init_model()
    finally:
        net.CKPT = previous


def inputs():
    manifest = json.loads(SPLIT.read_text(encoding="utf8"))
    source = cr.sources()
    return [source[k] for k in manifest["train"]], [net.feature(source[k]) for k in manifest["validation"]]


def initialize():
    net.torch.set_num_threads(2)
    net.torch.set_float32_matmul_precision("high")
    net.torch.manual_seed(net.SEED)
    random.seed(net.SEED)
    return net.Bert_model(1, 768, .1, net.L, net.P, net.ops, net.const).cuda()


def train_control():
    train, validation = inputs()
    model = initialize()
    net.CKPT = CHECKPOINTS["control"]
    with tempfile.TemporaryDirectory(dir=net.TMP) as directory:
        net.OUT = Path(directory)
        net.fit_base(model, train, validation)
        metrics = json.loads((net.OUT / "supervised.json").read_text(encoding="utf8"))
    current = net.torch.load(CHECKPOINTS["current"], weights_only=True, map_location="cpu")
    reproduced = net.torch.load(net.CKPT, weights_only=True, map_location="cpu")
    metrics["identical_weight_tensors"] = sum(net.torch.equal(current[k], t) for k, t in reproduced.items())
    metrics["total_weight_tensors"] = len(current)
    metrics["sha256"] = {k: checksum(CHECKPOINTS[k]) for k in ("current","control")}
    metrics["split_sha256"] = checksum(SPLIT)
    OUT.mkdir(exist_ok=True)
    (OUT/"training-control.json").write_text(json.dumps(metrics,indent=2),encoding="utf8")
    print(metrics,flush=True)


ARITHMETIC = {"add(", "subtract(", "multiply(", "divide("}


def parse_tree(tokens):
    """Resolve step references without evaluating or replacing any input value."""
    if tokens[-1:] != ["EOF"] or (len(tokens)-1) % 4:
        return None
    steps = []
    for i in range(0,len(tokens)-1,4):
        op, a, b, close = tokens[i:i+4]
        if op not in ARITHMETIC or close != ")":
            return None
        def resolve(arg):
            return steps[int(arg[1:])] if arg.startswith("#") else arg
        steps.append((op, resolve(a), resolve(b)))
    return steps[-1] if steps else None


def compile_tree(tree, right_first=False):
    """Emit a topological program and renumber shared intermediates consistently."""
    memo, tokens = {}, []
    def visit(node):
        if isinstance(node,str):
            return node
        if node not in memo:
            op, a, b = node
            if right_first:
                b, a = visit(b), visit(a)
            else:
                a, b = visit(a), visit(b)
            memo[node] = "#" + str(len(tokens)//4)
            tokens.extend((op,a,b,")"))
        return memo[node]
    visit(tree)
    return tuple(tokens + ["EOF"])


def rewrites(node):
    """Algebraic identities on one subtree, recursively available at every step."""
    if isinstance(node,str):
        return
    op, left, right = node
    if op in ("add(", "multiply(") and left != right:
        yield "commute", (op,right,left)
    if isinstance(left,tuple):
        inner, a, b = left
        if op == inner and op in ("add(", "multiply("):
            yield "associate", (op,a,(op,b,right))
        if op == "divide(":
            if inner in ("add(", "subtract("):
                yield "distribute", (inner,("divide(",a,right),("divide(",b,right))
            if inner == "divide(":
                yield "rearrange_quotient", ("divide(",a,("multiply(",b,right))
            if inner == "multiply(":
                yield "rearrange_quotient", ("multiply(",("divide(",a,right),b)
        if inner == "divide(" and op == "multiply(":
            yield "rearrange_quotient", ("divide(",("multiply(",a,right),b)
        if inner == "subtract(" and op == "add(":
            yield "rearrange_sum", ("subtract(",("add(",a,right),b)
        if inner == "add(" and op == "subtract(":
            yield "rearrange_sum", ("add(",("subtract(",a,right),b)
    if isinstance(right,tuple):
        inner, a, b = right
        if op == "subtract(" and inner == "subtract(":
            yield "rearrange_sum", ("add(",("subtract(",left,a),b)
        if op == "subtract(" and inner == "add(":
            yield "rearrange_sum", ("subtract(",("subtract(",left,a),b)
        if op == "divide(" and inner == "multiply(":
            yield "rearrange_quotient", ("divide(",("divide(",left,a),b)
        if op == "multiply(" and inner == "divide(":
            yield "rearrange_quotient", ("divide(",("multiply(",left,a),b)
    for kind, changed in rewrites(left):
        yield kind, (op,changed,right)
    for kind, changed in rewrites(right):
        yield kind, (op,left,changed)


@lru_cache(maxsize=40000)
def verify_symbolic(reference, candidate):
    return bool(equal_program(list(reference),list(candidate)))


def symbolic_equivalence(reference,candidate):
    # The official checker treats each distinct source token as one independent
    # symbol. Canonical names let the same algebraic proof be shared across rows.
    names = {}
    def rename(program):
        out = []
        for i,t in enumerate(program):
            if i % 4 in (1,2) and not t.startswith("#"):
                t = names.setdefault(t, str(len(names)+10))
            out.append(t)
        return tuple(out)
    return verify_symbolic(rename(reference),rename(candidate))


def substitution_check(reference, candidate):
    """Verify demo pairs on new exact rational inputs, independent of report values."""
    trees = [parse_tree(list(tokens)) for tokens in (reference,candidate)]
    terms = sorted({t for i,t in enumerate(reference) if i % 4 in (1,2) and not t.startswith("#")})
    rng = random.Random(920)
    successes = 0
    def evaluate(node, leaves):
        if isinstance(node,str):
            return leaves[node]
        op, a, b = node
        a, b = evaluate(a,leaves), evaluate(b,leaves)
        if op == "add(":
            return a+b
        if op == "subtract(":
            return a-b
        if op == "multiply(":
            return a*b
        return a/b
    for _ in range(64):
        leaves = {t:Fraction(rng.randint(1,1000),rng.randint(1,11)) for t in terms}
        try:
            left, right = [evaluate(tree,leaves) for tree in trees]
        except ZeroDivisionError:
            continue
        assert left == right
        successes += 1
        if successes == 12:
            break
    if successes != 12:
        raise ValueError("Could not validate example away from undefined inputs")
    return successes


def training_targets(entry):
    feature, example, item = entry
    qa = item["qa"]
    reference = program_tokenization(qa["program"])
    if len(reference)<9 or type(qa["exe_ans"]) not in (int,float):
        return []
    tree = parse_tree(reference)
    if tree is None:
        return []
    seen = {tuple(reference)}
    proposals = []
    for reverse in (False,True):
        scheduled = compile_tree(tree,reverse)
        kind = "schedule" if len(scheduled)==len(reference) else "elide_unused_or_shared_steps"
        proposals.append((kind,scheduled))
    proposals.extend((kind,compile_tree(node)) for kind,node in rewrites(tree))
    results = []
    for kind, tokens in proposals:
        if tokens in seen or len(tokens)>net.P:
            continue
        seen.add(tokens)
        invalid, value = eval_program(list(tokens),item["table"])
        if invalid or not net.same(value,qa["exe_ans"]) or not symbolic_equivalence(reference,tokens):
            continue
        try:
            ids = prog_token_to_indices(tokens,example.numbers,example.number_indices,net.L,
                                        net.ops,len(net.ops),net.const,len(net.const))
        except (AssertionError,IndexError,ValueError):
            continue
        if any(t >= len(feature.option_mask) or not feature.option_mask[t] for t in ids):
            continue
        # The generator can merge equivalent-looking surface numbers at one
        # pointer index. Recheck the actual token strings that supervision emits.
        round_trip = net.indices_to_prog(ids,example.numbers,example.number_indices,net.L,
                                         net.ops,len(net.ops),net.const,len(net.const))
        invalid, value = eval_program(round_trip,item["table"])
        if invalid or not net.same(value,qa["exe_ans"]) or not symbolic_equivalence(reference,round_trip):
            continue
        replacement = copy.copy(feature)
        replacement.program_ids = ids + [0]*(net.P-len(ids))
        replacement.program_mask = [1]*len(ids) + [0]*(net.P-len(ids))
        results.append((kind,(replacement,example,item),tokens))
    return results


def evaluate_checkpoint(model, validation):
    """Use exactly the incumbent's checkpoint-selection rule and decoder."""
    score = 0
    model.eval()
    with net.torch.no_grad():
        for start in range(0,len(validation),12):
            batch = validation[start:start+12]
            values = net.forward(model,batch if len(batch)>1 else batch*2,False)
            for logits, entry in zip(values,batch):
                _, answer = net.decode(logits.argmax(-1).tolist(),entry,logits)
                score += net.same(answer,entry[2]["qa"]["exe_ans"])
    return score


def train_augmented():
    train, validation = inputs()
    model = initialize()
    rows = net.train_rows(train)
    alternatives = {}
    available, used = Counter(),Counter()
    examples = {}
    for row in rows:
        targets = training_targets(row)
        if targets:
            alternatives[row[2]["id"]] = targets
            for kind, _, tokens in targets:
                available[kind] += 1
                if kind not in examples:
                    reference = row[2]["qa"]["program"]
                    checks = substitution_check(program_tokenization(reference),tokens)
                    examples[kind] = dict(id=row[2]["id"], reference=reference, equivalent=tokens,
                                          exact_rational_substitutions=checks)
    print("Training questions with verified alternatives:",len(alternatives),dict(available),flush=True)
    # A separate RNG changes only which target is presented, preserving the
    # incumbent's sequence of shuffled questions and its number of updates.
    target_rng = random.Random(825)
    opt = net.torch.optim.AdamW(model.parameters(),lr=2e-5)
    history = []
    exposures = []
    best = -1
    for epoch in range(4):
        model.train()
        random.shuffle(rows)
        replaced = updates = 0
        for start in range(0,len(rows)-1,12):
            batch = []
            for row in rows[start:start+12]:
                variants = alternatives.get(row[2]["id"])
                if variants and target_rng.random() < .5:
                    kind, row, _ = target_rng.choice(variants)
                    used[kind] += 1
                    replaced += 1
                batch.append(row)
            opt.zero_grad(set_to_none=True)
            net.forward(model,batch,True).backward()
            net.torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            opt.step()
            updates += 1
        score = evaluate_checkpoint(model,validation)
        history.append(score)
        exposures.append(dict(updates=updates,replaced=replaced))
        print("Epoch",epoch+1,"validation",score,"replacements",replaced,flush=True)
        if score>best:
            best = score
            net.torch.save(model.state_dict(),CHECKPOINTS["augmented"])
    info = dict(split_sha256=checksum(SPLIT), sha256=checksum(CHECKPOINTS["augmented"]),
                seed=net.SEED, target_seed=825, replacement_probability=.5, train_examples=len(rows),
                multistep_train_examples=sum(len(program_tokenization(r[2]["qa"]["program"]))>=9 for r in rows),
                augmented_questions=len(alternatives), eligible_by_transformation=dict(available),
                used_by_transformation=dict(used), examples=examples, epochs=exposures,
                validation_correct=history, selected_epoch=1+history.index(max(history)))
    OUT.mkdir(exist_ok=True)
    (OUT/"training-augmented.json").write_text(json.dumps(info,indent=2),encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["control","augmented"])
    stage = parser.parse_args().stage
    if stage == "control":
        train_control()
    else:
        train_augmented()
