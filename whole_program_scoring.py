"""Rescore full candidate programs under the frozen FinQANet recurrent decoder.

For a repeated literal, sum its probability at all matching valid pointer
positions. Feed the most probable matching pointer embedding to the next step.
This is a deterministic approximation to marginalizing every pointer history.
Count EOF, ignore padding, and assign unsupported or incomplete candidates no
likelihood. The full candidate set and the numeric incumbent stay unchanged.
"""
import argparse
from collections import defaultdict
import hashlib
import json

import numpy as np
from threadpoolctl import threadpool_limits
import torch

import candidate_reranker as cr
from evaluate import program_tokenization
from operand_grpo_policy import attend, rollout
import semantic_verifier as sv

OUT = cr.ROOT / "grounded-ranking" / "decoder"
POWERS = (0., .5, 1.)
WEIGHTS = (.5, 2., 8., None)  # None selects the decoder alone.
INCUMBENT = (None, 0.)


def digest():
    return hashlib.sha256((sv.OUT / "split.json").read_bytes()).hexdigest()


def encode_and_generate(item, generator):
    encoded = []
    def capture(_module, _args, result):
        encoded.append(result.last_hidden_state)
    handle = generator.bert.register_forward_hook(capture)
    try:
        predictions, entries = cr.infer_batch(generator, [item], return_entries=True)
    finally:
        handle.remove()
    if len(encoded) != 1:
        raise ValueError("Expected one encoder call per question")
    return predictions[0], entries[0], encoded[0]


def vocabulary(entry, length, generator):
    feature, example, _ = entry
    size = generator.reserved_token_size
    valid = np.flatnonzero(np.asarray(feature.option_mask[:size+length]))
    full_to_local = {global_id: idx for idx, global_id in enumerate(valid)}
    reserved = generator.op_list + generator.const_list
    by_token = defaultdict(list)
    by_value = defaultdict(list)
    for global_id in valid:
        if global_id < size:
            by_token[reserved[global_id]].append(full_to_local[global_id])
    # A valid source position decodes to its first listed surface form, as in
    # FinQA indices_to_prog. Avoid double-counting duplicate position entries.
    surface = {}
    for literal, offset in zip(example.numbers, example.number_indices):
        surface.setdefault(offset, literal)
    for offset, literal in surface.items():
        global_id = size + offset
        if global_id not in full_to_local:
            continue
        local = full_to_local[global_id]
        by_token[literal].append(local)
        value = cr.atom(literal)
        if isinstance(value, (int, float)):
            by_value[value].append(local)
    return valid, by_token, by_value


def targets_for(programs, valid, direct, aliases, generator):
    n = len(programs)
    max_length = min(generator.program_length, max(len(t) for t in programs))
    matches = np.zeros((n, max_length, len(valid)), dtype=bool)
    supported = np.ones(n, dtype=bool)
    lengths = np.array([len(p) for p in programs], dtype=int)
    for i, row in enumerate(programs):
        if not row or row[-1] != 'EOF' or (len(row)-1) % 4 or len(row) > max_length or 'EOF' in row[:-1]:
            supported[i] = False
            continue
        for step, word in enumerate(row):
            hits = direct.get(word)
            if not hits and word not in generator.op_list and word not in generator.const_list:
                hits = aliases.get(cr.atom(word), [])
            if not hits:
                supported[i] = False
                break
            positions = valid[hits]
            phase = step % 4
            if phase == 0:
                allowed = positions < generator.op_list_size
            elif phase == 3:
                allowed = positions == generator.op_list.index(")")
            else:
                allowed = positions >= generator.op_list_size
            filtered = np.asarray(hits)[allowed]
            if not filtered.size:
                supported[i] = False
                break
            matches[i, step, filtered] = True
    return matches, supported, lengths


def forced_batch(model, seq, options_initial, global_ids, matches, lengths, capture=False):
    """Advance each decoder row on its own prefix, sharing one encoded page."""
    device = seq.device
    b, steps, _ = matches.shape
    seq = seq.expand(b, -1, -1)
    initial = options_initial.expand(b, -1, -1)
    options = initial
    state = model.reserved_token_embedding(model.reserved_go).expand(b, 1, -1)
    history = state
    h = torch.zeros(1, b, model.hidden_size, device=device)
    c = torch.zeros_like(h)
    total = torch.zeros(b, device=device)
    raw_trace = []
    close = model.op_list.index(")")
    for step in range(steps):
        hist = attend(history, model.decoder_history_attn_prj(state))
        question = attend(seq, model.question_attn_prj(state))
        summary = attend(seq, model.question_summary_attn_prj(state))
        context = torch.cat([hist, question, state], dim=-1)
        decoder_query = model.input_embeddings_layernorm(model.input_embeddings_prj(context))
        opt = model.option_embeddings_prj(torch.cat([options, options*summary], dim=-1))
        raw = torch.bmm(opt, decoder_query.transpose(1,2)).squeeze(-1).float()
        phase = step % 4
        if phase == 0:
            allow = global_ids < model.op_list_size
        elif phase == 3:
            allow = global_ids == close
        else:
            allow = global_ids >= model.op_list_size
        logits = raw.masked_fill(~allow, -1e8)
        if capture:
            raw_trace.append(logits.detach().cpu())
        visible = matches[:, step]
        # The sentinel is finite so inactive (padded) rows can be discarded
        # cleanly at the accumulation below.
        matching = logits.masked_fill(~visible, -1e8)
        token_logp = matching.logsumexp(-1) - logits.logsumexp(-1)
        total += torch.where(step < lengths, token_logp, 0.)
        if step == steps-1:
            break
        action = matching.argmax(dim=-1)
        if phase == 3:
            step_id = (model.op_list + model.const_list).index("#" + str(step//4))
            options = torch.where((global_ids == step_id)[None,:,None], model.decoder_step_proj(context), initial)
        chosen = opt.gather(1, action[:,None,None].expand(-1,1,model.hidden_size))
        state, (h,c) = model.rnn(chosen, (h,c))
        history = torch.cat([history, chosen], dim=1)
    return total, raw_trace


@torch.inference_mode()
def sequence_scores(model, entry, hidden, programs, audit_ids=None):
    valid, direct, aliases = vocabulary(entry, hidden.shape[1], model)
    matches, supported, lengths = targets_for(programs, valid, direct, aliases, model)
    if audit_ids is not None:
        # Fix a single exact pointer trajectory when checking raw greedy logits.
        matches = np.zeros((1, len(audit_ids), len(valid)), dtype=bool)
        for j, token in enumerate(audit_ids):
            matches[0,j,np.flatnonzero(valid == token)[0]] = True
        supported = np.ones(1, dtype=bool)
        lengths = np.array([len(audit_ids)])
    device = hidden.device
    values = np.full(len(supported), -np.inf)
    raw_trace = []
    with torch.autocast(device.type, dtype=torch.bfloat16):
        seq = model.seq_dropout(model.seq_prj(hidden))
        ids = torch.as_tensor(valid, device=device)
        opts = torch.cat([model.reserved_token_embedding(model.reserved_ind)[None], seq], dim=1)
        initial = opts.index_select(1, ids)
        order = np.flatnonzero(supported)
        order = order[np.argsort(lengths[order], kind="stable")]
        for start in range(0, len(order), 48):
            rows = order[start:start+48]
            size = int(lengths[rows].max())
            batch = torch.from_numpy(matches[rows, :size]).to(device)
            lens = torch.as_tensor(lengths[rows], device=device)
            likelihood, raw_trace = forced_batch(model, seq, initial, ids, batch, lens, capture=audit_ids is not None)
            values[rows] = likelihood.cpu().numpy()
    return values, lengths, raw_trace


def combine(prior, likelihood, lengths, parameters):
    power, weight = parameters
    good = np.isfinite(likelihood)
    if power is None or not np.any(good):
        return prior.copy()
    values = likelihood[good] / lengths[good] ** power
    values = (values-values.max()) / max(.25, values.std())
    result = np.full_like(prior, -np.inf)
    result[good] = values if weight is None else prior[good] + weight*values
    return result


def score_parts(item, generator, bundles):
    base, entry, hidden = encode_and_generate(item, generator)
    features, answers, programs = cr.candidate_set(item, base, bundles["index"])
    prior = bundles["models"]["numeric"].decision_function(features)
    prior[0] += bundles["numeric_margin"]
    likelihood, lengths, _ = sequence_scores(generator, entry, hidden, programs)
    return answers, programs, prior, likelihood, lengths


def candidates(item, generator, bundles, ranker):
    answers, programs, prior, likelihood, lengths = score_parts(item, generator, bundles)
    return answers, programs, combine(prior, likelihood, lengths, ranker)


def load_ranker():
    config = json.loads((OUT/"validation.json").read_text(encoding="utf8"))
    assert config["split_sha256"] == digest()
    return tuple(config["best_active"])


@torch.inference_mode()
def check_trace(item, model):
    """Independently capture the existing rollout's option and query vectors."""
    entry = cr.net.feature(item)
    encodings, options, queries = [], [], []
    def save(output_list, result_attr=None):
        def hook(_module, _args, result):
            output_list.append(getattr(result, result_attr) if result_attr else result)
        return hook
    handles = [
        model.bert.register_forward_hook(save(encodings, "last_hidden_state")),
        model.option_embeddings_prj.register_forward_hook(save(options)),
        model.input_embeddings_layernorm.register_forward_hook(save(queries)),
    ]
    try:
        ids, _ = rollout(model, [entry])
    finally:
        for h in handles:
            h.remove()
    ids = ids[0]
    valid, _, _ = vocabulary(entry, encodings[0].shape[1], model)
    _, _, trace = sequence_scores(model, entry, encodings[0], [("EOF",)], audit_ids=ids)
    max_error = 0.
    matched = 0
    for step, (opts, query, forced) in enumerate(zip(options, queries, trace)):
        phase = step % 4
        if phase == 0:
            ok = valid < model.op_list_size
        elif phase == 3:
            ok = valid == model.op_list.index(")")
        else:
            ok = valid >= model.op_list_size
        with torch.autocast("cuda", dtype=torch.bfloat16):
            native = torch.bmm(opts, query.transpose(1,2)).squeeze(-1).cpu().float()
        max_error = max(max_error, (native[:,ok]-forced[:,ok]).abs().max().item())
        matched += int(valid[int(forced.argmax())] == ids[step])
    assert len(trace) == len(ids) and matched == len(ids) and max_error <= .0625, (matched, len(ids), max_error)
    return dict(id=item["id"], steps=matched, max_absolute_logit_difference=max_error)


def calibrate():
    generator, bundles = sv.load_predictor()
    source = cr.sources()
    keys = json.loads((sv.OUT / "split.json").read_text(encoding="utf8"))["validation"]
    audit = [check_trace(source[k], generator) for k in keys[:5]]
    print("Validated native greedy logits", audit, flush=True)
    grid = {key:[0,0] for key in [INCUMBENT] + [(p,w) for p in POWERS for w in WEIGHTS]}
    total_supported = total_candidates = 0
    for k in keys:
        item = source[k]
        qa = item["qa"]
        answers, programs, prior, likelihood, lengths = score_parts(item, generator, bundles)
        total_supported += int(np.isfinite(likelihood).sum())
        total_candidates += len(answers)
        correct = [cr.net.same(a, qa["exe_ans"]) for a in answers]
        ref = program_tokenization(qa["program"])
        equivalent = [sv.program_ok(ref,t,c) for t,c in zip(programs, correct)]
        for key, counts in grid.items():
            chosen = int(np.argmax(combine(prior, likelihood, lengths, key)))
            counts[0] += int(equivalent[chosen])
            counts[1] += int(correct[chosen])
    # Ties keep the incumbent. When active settings tie, prefer the smaller
    # likelihood mixing weight, then the weaker length penalty.
    def preference(key):
        power, weight = key
        weight_tie = -weight if weight is not None else -float("inf")
        return (*grid[key], power is None, weight_tie, -(power or 0.))
    best = max(grid, key=preference)
    active = max((key for key in grid if key != INCUMBENT), key=preference)
    info = dict(split_sha256=digest(), validation_questions=len(keys), selected=best, best_active=active,
                validation_selected=grid[best], validation_active=grid[active], validation_incumbent=grid[INCUMBENT],
                metric_order=["execution_and_equivalent","execution"], greedy_prefix_audit=audit,
                validation_candidates=total_candidates, supported_complete_programs=total_supported,
                grid=[dict(length_power=k[0], decoder_weight=k[1], joint=v[0], numeric=v[1]) for k,v in grid.items()])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"validation.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    print("Selected", best, grid[best], "best active", active, grid[active], "incumbent",grid[INCUMBENT],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["calibrate"])
    parser.parse_args()
    with threadpool_limits(limits=2):
        calibrate()
