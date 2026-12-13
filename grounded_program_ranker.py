"""Rank FinQANet candidate programs jointly with questions and source contexts.

The neural scorer learns a within-question softmax over a reference-equivalent
program and hard, executable alternatives. Test-time inputs have no answers or
program annotations. The previous generator and its candidate set are frozen.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import random
import re

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

import candidate_reranker as cr
import semantic_verifier as sv
from evaluate import program_tokenization
import torch
from torch import nn
from transformers import BertModel, BertTokenizerFast

OUT = cr.ROOT / "grounded-ranking"
BERT = cr.TMP / "finqanet-bert"
WEIGHTS = cr.TMP / "finqa-grounded-ranker.pt"
GROUPS = cr.TMP / "finqa-grounded-ranker-training.joblib"
SEED = 12949
EPOCHS = 4
DEPTH = 4
LIMIT = 128
GROUP_SIZE = 5
YEARS = re.compile(r"\b(?:19|20)\d{2}\b")
UNITS = re.compile(r"\b(?:billions?|millions?|thousands?|dollars?|shares?|euros?|percent(?:age)?|basis points?)\b|[%$]", re.I)


class GroundedText:
    """Resolve numeric literals to labeled cells or local prose on the allowed rows."""
    def __init__(self, item):
        self.question = item["qa"]["question"]
        self.year_mentions = [int(y) for y in YEARS.findall(self.question)]
        self.descriptions = defaultdict(list)
        table = item["table"]
        for key, line in cr.net.rows_for(item):
            if key.startswith("table_"):
                row = table[int(key[6:])]
                for index, cell in enumerate(row[1:], 1):
                    header = table[0][index] if index < len(table[0]) else ""
                    unit = " ".join(dict.fromkeys(UNITS.findall(" ".join([table[0][0], row[0], cell]))))
                    context = " ".join((row[0], header, unit))
                    for hit in cr.NUMBER.finditer(cell):
                        value = cr.atom(hit.group())
                        self.add(value, context)
                        if "(" in cell and isinstance(value, (float, int)):
                            self.add(-abs(value), context)
            else:
                for hit in cr.NUMBER.finditer(line):
                    left = line[:hit.start()].split()[-7:]
                    right = line[hit.end():].split()[:7]
                    self.add(cr.atom(hit.group()), " ".join(left + ["value"] + right))
        self.labels = {}
        self.formulas = {}

    def add(self, value, context):
        context = " ".join(context.lower().split())
        if context not in self.descriptions[value]:
            self.descriptions[value].append(context)

    def year_tag(self, m):
        year = int(m.group())
        if not self.year_mentions:
            return str(year)
        if year == self.year_mentions[0]:
            return f"{year} first date"
        if year == self.year_mentions[-1]:
            return f"{year} last date"
        if year == min(self.year_mentions) - 1:
            return f"{year} previous year"
        return str(year)

    def binding(self, word):
        if word in self.labels:
            return self.labels[word]
        value = cr.atom(word)
        contexts = self.descriptions.get(value, [])
        sign = "negative " if isinstance(value, (int, float)) and value < 0 else ""
        if contexts:
            snippet = " or ".join(YEARS.sub(self.year_tag, c) for c in contexts[:2])
            label = sign + " ".join(snippet.split()[:23])
        else:
            label = sign + word.replace(",", "")
        self.labels[word] = label
        return label

    def render(self, tokens):
        """Place the operation skeleton first, then each ordered operand's origin."""
        if tokens in self.formulas:
            return self.formulas[tokens]
        variables, steps = {}, []
        for k in range(0, len(tokens) - 3, 4):
            op, a, b, _ = tokens[k:k+4]
            step = [op.rstrip("(").replace("_", " ")]
            for arg in (a, b):
                if arg.startswith("#"):
                    step.append("result " + arg[1:])
                elif arg.startswith("const_"):
                    step.append("constant " + arg[6:])
                elif arg == "none":
                    step.append("none")
                else:
                    if arg not in variables:
                        variables[arg] = chr(97 + len(variables))
                    step.append(variables[arg])
            steps.append(" ".join(step))
        mapping = [symbol + " is " + self.binding(arg) for arg, symbol in variables.items()]
        sentence = " then ".join(steps) + " . " + " . ".join(mapping)
        self.formulas[tokens] = sentence
        return sentence


class CrossEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained(str(BERT), add_pooling_layer=False)
        self.bert.encoder.layer = self.bert.encoder.layer[:DEPTH]
        self.output = nn.Linear(self.bert.config.hidden_size, 1)

    def forward(self, batch):
        contextual = self.bert(**batch).last_hidden_state[:, 0, :]
        return self.output(contextual).flatten()


def tokenizer():
    return BertTokenizerFast(vocab_file=str(BERT / "vocab.txt"), do_lower_case=True)


def encode(tok, pairs):
    questions, formulas = zip(*pairs)
    encoded = tok(list(questions), list(formulas), max_length=LIMIT, truncation=True,
                  return_attention_mask=False, padding=False)
    return list(zip(encoded["input_ids"], encoded["token_type_ids"]))


def pad(examples):
    length = ((max(len(ids) for ids, _ in examples) + 7) // 8) * 8
    ids = np.zeros((len(examples), length), dtype=np.int64)
    types = np.zeros_like(ids)
    for i, (tokens, segments) in enumerate(examples):
        ids[i, :len(tokens)] = tokens
        types[i, :len(segments)] = segments
    tokens = torch.from_numpy(ids).cuda()
    return dict(input_ids=tokens, token_type_ids=torch.from_numpy(types).cuda(), attention_mask=tokens.ne(0))


def raw_scores(model, encoded):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        return np.concatenate([model(pad(encoded[i:i+64])).float().cpu().numpy()
                               for i in range(0, len(encoded), 64)])


def score_prior(features, bundles):
    value = bundles["models"]["numeric"].decision_function(features)
    value[0] += bundles["numeric_margin"]
    return value


def combined(neural, prior, mix, greedy):
    if mix is None:
        return prior.copy()
    value = neural + mix * (prior - prior.max()) / max(1., prior.std())
    value[0] += greedy
    return value


@dataclass
class Ranker:
    model: nn.Module
    tokenizer: BertTokenizerFast
    mix: float
    greedy: float


def load_ranker():
    package = torch.load(WEIGHTS, weights_only=True)
    assert package["split"] == split_hash()
    model = CrossEncoder().cuda()
    model.load_state_dict(package["model"])
    return Ranker(model.eval(), tokenizer(), package["mix"], package["greedy"])


def scores(item, base, features, answers, tokens, bundles, ranker):
    prior = score_prior(features, bundles)
    if ranker.mix is None:
        return prior
    context = GroundedText(item)
    examples = encode(ranker.tokenizer, [(context.question, context.render(tuple(t))) for t in tokens])
    neural = raw_scores(ranker.model, examples)
    return combined(neural, prior, ranker.mix, ranker.greedy)


def choose(item, base, features, answers, tokens, bundles, ranker):
    return int(np.argmax(scores(item, base, features, answers, tokens, bundles, ranker)))


def split_hash():
    return hashlib.sha256((sv.OUT / "split.json").read_bytes()).hexdigest()


def examples(item, base, bundles, rng):
    gold = item["qa"]
    reference = tuple(program_tokenization(gold["program"]))
    features, answers, tokens = cr.candidate_set(item, base, bundles["index"])
    prior = score_prior(features, bundles)
    positives, negatives = [], []
    for j, (candidate, answer) in enumerate(zip(tokens, answers)):
        ok = cr.net.same(answer, gold["exe_ans"])
        if sv.program_ok(reference, candidate, ok):
            positives.append(j)
        else:
            negatives.append(j)
    if not negatives:
        return None
    # Hardest generated error, then near-miss operands, alternate formulas and
    # ordinary samples. None of these candidate labels enter the score inputs.
    errors = sorted(negatives, key=lambda j: -prior[j])
    ref_shape = cr.skeleton(list(reference))
    same_shape = [j for j in errors if cr.skeleton(list(tokens[j])) == ref_shape]
    other_shape = [j for j in errors if cr.skeleton(list(tokens[j])) != ref_shape]
    choices = [errors[0]]
    for group in (same_shape, other_shape):
        if group:
            choices.append(group[0])
            choices.append(rng.choice(group[:10]))
    rng.shuffle(negatives)
    selected = list(dict.fromkeys(choices + negatives))[:10]
    context = GroundedText(item)
    positive_texts = list(dict.fromkeys(context.render(t) for t in [reference] + [tokens[j] for j in positives]))
    negative_texts = list(dict.fromkeys(context.render(tokens[j]) for j in selected))
    # A literal may have multiple occurrences which collapse in the rendering.
    negative_texts = [t for t in negative_texts if t not in positive_texts]
    if not negative_texts:
        return None
    return context.question, positive_texts, negative_texts, bool(positives)


def training_cache(generator, bundles, source, manifest):
    cache = joblib.load(cr.CACHE)
    assert set(cache) <= set(manifest["train"])
    # Add the remainder of the numeric training partition to reduce overfitting
    # to the relatively small original verifier sample.
    missing = [k for k in manifest["train"] if k not in cache and type(source[k]["qa"]["exe_ans"]) in (int, float)]
    for offset in range(0, len(missing), 12):
        keys = missing[offset:offset+12]
        cache.update(zip(keys, cr.infer_batch(generator, [source[k] for k in keys])))
    rng = random.Random(SEED)
    groups = []
    for i, (key, base) in enumerate(cache.items()):
        group = examples(source[key], base, bundles, rng)
        if group is not None:
            groups.append(group)
        if i % 1000 == 0:
            print("Built candidate groups", i, flush=True)
    joblib.dump((split_hash(), groups), GROUPS, compress=3)
    return groups


def calibration(generator, bundles, source, manifest, tok):
    rows = []
    for k in manifest["validation"]:
        item = source[k]
        gold = item["qa"]
        ref = tuple(program_tokenization(gold["program"]))
        base = cr.infer_batch(generator, [item])[0]
        features, answers, candidates = cr.candidate_set(item, base, bundles["index"])
        ok = np.array([cr.net.same(v, gold["exe_ans"]) for v in answers])
        equiv = np.array([sv.program_ok(ref, t, c) for t, c in zip(candidates, ok)])
        context = GroundedText(item)
        inputs = encode(tok, [(context.question, context.render(t)) for t in candidates])
        rows.append((inputs, score_prior(features, bundles), ok, equiv))
    return rows


def validate(model, calibration_rows):
    params = [(mix, margin) for mix in (0., .5, 1.5, 3.) for margin in (0., 1., 3.)]
    grid = {p: [0, 0] for p in [(None, 0.)] + params}
    for inputs, prior, ok, equiv in calibration_rows:
        neural = raw_scores(model, inputs)
        for p in grid:
            j = int(np.argmax(combined(neural, prior, *p)))
            grid[p][0] += int(equiv[j])
            grid[p][1] += int(ok[j])
    # Prefer the established verifier on ties, then the more conservative prior.
    best = max(grid, key=lambda p: (*grid[p], p[0] is None, p[0] or 0., p[1]))
    return best, grid


def fit():
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    generator, bundles = sv.load_predictor()
    manifest = json.loads((sv.OUT / "split.json").read_text(encoding="utf8"))
    source = cr.sources()
    if GROUPS.exists():
        digest, groups = joblib.load(GROUPS)
        assert digest == split_hash()
    else:
        groups = training_cache(generator, bundles, source, manifest)
    tok = tokenizer()
    calibration_rows = calibration(generator, bundles, source, manifest, tok)
    del generator
    encoded = []
    for question, positives, negatives, _ in groups:
        records = encode(tok, [(question, t) for t in positives + negatives])
        encoded.append((records[:len(positives)], records[len(positives):]))
    print("Training groups", len(encoded), flush=True)
    model = CrossEncoder().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01)
    best_metric, history = None, []
    best_epoch = None
    for epoch in range(1, EPOCHS+1):
        model.train()
        order = list(range(len(encoded)))
        rng.shuffle(order)
        losses = []
        for offset in range(0, len(order), 12):
            examples_batch = []
            for idx in order[offset:offset+12]:
                good, bad = encoded[idx]
                hard = [bad[0]]
                random_pool = bad[1:] or bad
                additional = rng.sample(random_pool, min(GROUP_SIZE-2, len(random_pool)))
                hard.extend(additional)
                while len(hard) < GROUP_SIZE-1:
                    hard.append(rng.choice(bad))
                examples_batch.extend([rng.choice(good)] + hard)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(pad(examples_batch)).float().reshape(-1, GROUP_SIZE)
                loss = -logits.log_softmax(dim=-1)[:, 0].mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(loss.detach())
        model.eval()
        best, grid = validate(model, calibration_rows)
        metric = (*grid[best], best[0] is None)
        history.append(dict(epoch=epoch, loss=float(torch.stack(losses).mean().item()),
                            validation=[dict(mix=m, greedy=g, formula=eq, numeric=ex) for (m,g),(eq,ex) in grid.items()]))
        print("Epoch", epoch, "validation (equiv, numeric)", grid[best], "mix and greedy", best, flush=True)
        if best_metric is None or metric > best_metric:
            best_metric, best_epoch, selected = metric, epoch, best
            torch.save(dict(model=model.state_dict(), mix=best[0], greedy=best[1], split=split_hash()), WEIGHTS)
    summary = dict(split_sha256=split_hash(), seed=SEED, train_groups=len(groups),
                   groups_with_generated_positive=sum(g[-1] for g in groups), bert_layers=DEPTH, max_tokens=LIMIT,
                   epochs=EPOCHS, selected_epoch=best_epoch, selected_numeric_prior_weight=selected[0],
                   selected_greedy_bonus=selected[1], validation_formula=best_metric[0], validation_numeric=best_metric[1],
                   validation_incumbent_formula=grid[(None,0.)][0], validation_incumbent_numeric=grid[(None,0.)][1], history=history)
    OUT.mkdir(exist_ok=True)
    (OUT / "training.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit"])
    parser.parse_args()
    with threadpool_limits(limits=2):
        fit()
