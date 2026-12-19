"""Task-specific Qwen output vocabulary. No training, validation or test labels."""

import re

TERMS = (
    "program",
    "add",
    "subtract",
    "multiply",
    "divide",
    "exp",
    "greater",
    "table",
    "max",
    "min",
    "average",
    "sum",
    "none",
    "const",
    "m",
)
ALPHAS = re.compile("[a-z]+")
PROGRAM = re.compile(r"[a-z0-9.,%$#()_+ /:\n`\-]+")


def ids_for_programs(tokenizer):
    """Keep byte-BPE fragments that can spell the arithmetic language, plus stopping tokens."""
    allowed = set()
    for token, index in tokenizer.get_vocab().items():
        spelling = token.replace("Ġ", " ").replace("Ċ", "\n").lower()
        if PROGRAM.fullmatch(spelling) and all(
            any(word in term for term in TERMS) for word in ALPHAS.findall(spelling)
        ):
            allowed.add(index)
    allowed.update(x for x in (tokenizer.pad_token_id, tokenizer.eos_token_id) if x is not None)
    return sorted(allowed)


def truncate_at_stop(tokens, stops):
    for i, token in enumerate(tokens):
        if token in stops:
            return tokens[:i], True
    return tokens, False
