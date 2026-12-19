"""Retrieve source cells and paragraphs with BM25, BGE and a training-only reranker."""

import argparse
import re
import time
from collections import Counter, defaultdict
from math import log

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from report_index import PROMPT, index_path, items, unique_texts
from report_split import CACHE, OUT, dump, load

K = 8
MODEL = CACHE / "multihiertt-ranker.joblib"
STOP = set(
    "a an and at by for from in is of on or the to was what which how are were would did does".split()
)
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")


def words(text):
    return [w for w in re.findall(r"[a-z]+|\d+", text.lower()) if w not in STOP]


def lexical(query, indices):
    n = len(indices)
    df = Counter(w for row in indices for w in set(row))
    weights = {w: log((n + 1) / (df[w] + 0.5)) for w in set(query)}
    avg = max(1, sum(map(len, indices)) / n)
    scores = []
    for row in indices:
        counts = Counter(row)
        norm = 1.2 * (0.25 + 0.75 * len(row) / avg)
        scores.append(
            sum(weights[w] * 2.2 * tf / (tf + norm) for w, tf in counts.items() if w in weights)
        )
    return np.array(scores), weights


def rank_features(scores):
    rank = np.argsort(np.argsort(-scores, kind="stable"), kind="stable")
    return [scores, scores - scores.max(), 1 / (1 + rank)]


def features(question, docs, cosines):
    """Only visible text, structural identifiers and embedding similarities enter fitting/inference."""
    query = words(question)
    qset = set(query)
    pairs = set(zip(query, query[1:]))
    years = set(YEAR.findall(question))
    tables = set(re.findall(r"\btable\s+(\d+)", question.lower()))
    tokens = [words(v) for v in docs.values()]
    scores, weights = lexical(query, tokens)
    threshold = re.search(
        r"(greater|larger|higher|more|less|lower|smaller) than \$?([\d,.]+)", question.lower()
    )
    extra = []
    groups = defaultdict(list)
    for i, ((key, line), tokens_i) in enumerate(zip(docs.items(), tokens)):
        cell = not key.startswith("p")
        table, row, col = key.split("-") if cell else ("p", key, key)
        for group in ((table,), (table, row), (table, "col", col)):
            groups[group].append(i)
        matches = set(tokens_i) & qset
        doc_years = set(YEAR.findall(line))
        amount = NUMBER.findall(line.rsplit(" is ", 1)[-1].replace(",", ""))
        fits = -1
        if threshold and amount:
            bound = float(threshold[2].replace(",", "").rstrip("."))
            value = float(amount[-1])
            fits = value < bound if threshold[1] in ("less", "lower", "smaller") else value > bound
        extra.append(
            [
                cell,
                len(tokens_i),
                len(matches),
                len(matches) / max(1, len(qset)),
                sum(weights[w] for w in sorted(matches)),
                len(pairs.intersection(zip(tokens_i, tokens_i[1:]))),
                len(years),
                len(years & doc_years),
                len(doc_years - years),
                table in tables,
                len(tables),
                "total" in tokens_i,
                "total" in qset,
                len(amount),
                fits,
                len(query),
                bool(qset & {"rate", "change", "growth", "increase", "decrease"}),
                bool(qset & {"sum", "combined", "amount"}),
                "if" in qset,
                "%" in line,
            ]
        )
    contextual = np.zeros((len(docs), 9))
    for group, idx in groups.items():
        j = 3 * (len(group) - 1)
        contextual[idx, j : j + 3] = [scores[idx].max(), cosines[idx].max(), cosines[idx].mean()]
    return np.column_stack(
        [*rank_features(scores), *rank_features(cosines), extra, contextual]
    ).astype("f")


def descending(scores):
    return np.argsort(-scores, kind="stable")


def rankings(matrix, probabilities):
    bm25, dense = matrix[:, 0], matrix[:, 3]
    return {
        "bm25": descending(bm25),
        "bge": descending(dense),
        "fusion": descending(matrix[:, 2] + matrix[:, 5]),
        "learned": descending(probabilities),
    }


def retrieve(question, docs, sims, ranker):
    matrix = features(question, docs, sims)
    scores = ranker.predict_proba(matrix)[:, 1]
    keys = list(docs)
    orders = rankings(matrix, scores)
    return {name: [keys[i] for i in order[:K]] for name, order in orders.items()}, dict(
        zip(keys, scores)
    )


def run(reuse=False):
    data = items()
    split = load(OUT / "split.json")
    texts = unique_texts(data)
    positions = {s: i for i, s in enumerate(texts)}
    embeddings = np.load(index_path(texts), mmap_mode="r")

    def similarity(x):
        doc = embeddings[[positions[d] for d in x["docs"].values()]].astype("f")
        return doc @ embeddings[positions[PROMPT + x["question"]]].astype("f")

    if not reuse:
        samples, labels = [], []
        for i, uid in enumerate(split["train"]):
            x = data[uid]
            samples.append(features(x["question"], x["docs"], similarity(x)))
            labels.extend([k in x["evidence"] for k in x["docs"]])
            if i % 800 == 0:
                print("fit examples", i, flush=True)
        ranker = HistGradientBoostingClassifier(
            max_iter=110,
            max_leaf_nodes=24,
            learning_rate=0.1,
            l2_regularization=0.6,
            early_stopping=False,
            random_state=808,
        )
        ranker.fit(np.vstack(samples), labels)
        joblib.dump(ranker, MODEL)
    ranker = joblib.load(MODEL)
    for part in ("validation", "test", "train"):
        records = {}
        for uid in split[part]:
            x = data[uid]
            start = time.perf_counter()
            orders, scores = retrieve(x["question"], x["docs"], similarity(x), ranker)
            records[uid] = dict(
                orders=orders, scores=scores, cached_rank_ms=1000 * (time.perf_counter() - start)
            )
        dump(CACHE / f"report-ranking-{part}.json", records)
        if part == "validation":
            for name in orders:
                for k in (4, K):
                    coverage = [
                        len(set(r["orders"][name][:k]) & set(data[uid]["evidence"]))
                        / len(data[uid]["evidence"])
                        for uid, r in records.items()
                    ]
                    print(name, k, np.mean(coverage), coverage.count(1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--reuse", action="store_true", help="Use your own existing local fitting run."
    )
    with threadpool_limits(limits=3):
        run(cli.parse_args().reuse)
